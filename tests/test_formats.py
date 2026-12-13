"""Independent codec interoperability, strip layout, malformed input and YUV tests."""
import io
import struct

import numpy as np
import pytest

import mars_isp as mars


@pytest.mark.parametrize("fmt", ["png", "bmp", "ppm", "webp", "tiff", "bigtiff"])
def test_rgb_roundtrip_and_pillow(fmt, tmp_path):
    pil = pytest.importorskip("PIL.Image")
    rgb = np.random.default_rng(42).integers(256, size=(31, 26, 3), dtype=np.uint8)[:, ::2]
    data = mars.imencode(rgb, fmt)
    np.testing.assert_array_equal(mars.imdecode(memoryview(data)), rgb)
    with pil.open(io.BytesIO(data)) as decoded:
        np.testing.assert_array_equal(decoded, rgb)
    path = tmp_path / "example.other"
    mars.imwrite(path, rgb, format=fmt)
    assert mars.image_info(path)["format"] == fmt
    np.testing.assert_array_equal(mars.imread(path), rgb)
    for reader in (mars.imdecode, mars.image_info):
        with pytest.raises(ValueError, match="max_bytes"):
            reader(data, max_bytes=rgb.nbytes - 1)
    if fmt != "bigtiff":
        buf = io.BytesIO()
        pil.fromarray(rgb).save(buf, format=fmt.upper(), **({"lossless": True} if fmt == "webp" else {}))
        np.testing.assert_array_equal(mars.imdecode(buf.getvalue()), rgb)


@pytest.mark.parametrize("fmt", ["tiff", "bigtiff"])
def test_strips_and_pages(fmt, tmp_path):
    pil = pytest.importorskip("PIL.Image")
    gray = np.arange(221, dtype=np.uint16).reshape(13, 17) * 263
    rgb = np.stack([gray, gray // 2, gray // 4], axis=2)
    path = tmp_path / ("pages." + fmt)
    mars.imwrite(path, [gray, gray + 1, rgb], rows_per_strip=3)
    with pil.open(path) as image:
        assert image.n_frames == 3
        assert image.tag_v2[278] == 3 and len(image.tag_v2[273]) == 5
        image.seek(1)
        np.testing.assert_array_equal(image, gray + 1)
    for page, ref in enumerate((gray, gray + 1, rgb)):
        meta = mars.image_info(path, page=page)
        assert meta["format"] == fmt and meta["has_next"] == (page < 2)
        np.testing.assert_array_equal(mars.imread(path, page=page), ref)
    with pytest.raises(ValueError):
        mars.imread(path, page=3)
    with pytest.raises(ValueError):
        mars.imread(path, page=2, max_bytes=rgb.nbytes - 1)


@pytest.mark.parametrize("endian", ["<", ">"])
def test_tiff_byte_order(endian):
    def pack(fmt, *values):
        return struct.pack(endian + fmt, *values)
    pixels = [0x1234, 0x7fff, 0xbeef]
    entries = [(256, 4, 3), (257, 4, 1), (258, 3, 16), (259, 3, 1), (262, 3, 1),
               (273, 4, 122), (277, 3, 1), (278, 4, 1), (279, 4, 6)]
    buf = (b"II" if endian == "<" else b"MM") + pack("HIH", 42, 8, len(entries))
    for tag, typ, val in entries:
        buf += pack("HHI", tag, typ, 1) + (pack("I", val) if typ == 4 else pack("HH", val, 0))
    buf += pack("I3H", 0, *pixels)
    np.testing.assert_array_equal(mars.imdecode(buf), [pixels])


@pytest.mark.parametrize("channels,fmt", [(1, "pgm"), (3, "ppm")])
def test_pnm_big_endian(channels, fmt):
    a = np.array([0x2001, 0x0a00, 0x2301, 0xffff, 0, 0x8888], np.uint16)
    a = a.reshape(2, 3) if channels == 1 else a.reshape(2, 1, 3)
    data = mars.imencode(a, fmt)
    assert data.endswith(a.astype(">u2").tobytes())
    np.testing.assert_array_equal(mars.imdecode(data), a)
    np.testing.assert_array_equal(mars.imdecode(b"P5\n# comment\n2 1\n15\n\x00\x0f"), [[0, 255]])


def test_errors_and_preserve_file(tmp_path):
    dest = tmp_path / "unchanged.bmp"
    dest.write_bytes(b"before")
    with pytest.raises(ValueError):
        mars.imwrite(dest, np.zeros((2, 2), np.uint16))
    assert dest.read_bytes() == b"before"
    for data in (b"", b"BM", b"P5\n4 3\n255\nx", b"II*\x00", b"MM\x00+", b"RIFF1234WEBP"):
        with pytest.raises(ValueError):
            mars.imdecode(data)
    for fmt in ("webp", "tiff", "bigtiff", "ppm", "bmp"):
        data = mars.imencode(np.zeros((13, 17, 3), np.uint8), fmt)
        with pytest.raises(ValueError):
            mars.imdecode(data[:len(data)//2])


@pytest.mark.parametrize("fmt", ["nv12", "nv21", "yuv420", "yv12"])
@pytest.mark.parametrize("matrix", ["bt601", "bt709"])
@pytest.mark.parametrize("full", [False, True])
def test_420_planes(fmt, matrix, full):
    y = np.array([[16, 235, 81, 92], [20, 200, 125, 70]], np.uint8)
    u, v = [128, 90], [128, 240]
    a, b = (v, u) if fmt in ("nv21", "yv12") else (u, v)
    planes = [np.pad(y, ((0, 0), (0, 3)), constant_values=33).tobytes()]
    strides = [7]
    if fmt.startswith("nv"):
        planes += [bytes([a[0], b[0], a[1], b[1]])]
        strides += [6]
    else:
        planes += [bytes(a) + b"ab", bytes(b)]
        strides += [4, 5]
    kr, kb = (0.299, 0.114) if matrix == "bt601" else (0.2126, 0.0722)
    yy = y.astype(float) if full else (y.astype(float) - 16) * 255 / 219
    scale = 1 if full else 255 / 224
    r = (np.repeat(v, 2) - 128) * 2 * (1-kr) * scale
    blue = (np.repeat(u, 2) - 128) * 2 * (1-kb) * scale
    g = -(kr*r + kb*blue)/(1-kr-kb)
    ref = np.stack((yy+r, yy+g, yy+blue), axis=2).round().clip(0, 255).astype(np.uint8)
    for src in (tuple(planes), bytearray(b"".join(planes))):
        out = mars.decode_camera(src, 4, 2, fmt, strides=strides, matrix=matrix, full_range=full)
        np.testing.assert_array_equal(out, ref)


def test_packed_camera():
    yuyv = bytes([81, 90, 145, 240])
    uyvy = bytes([90, 81, 240, 145])
    rgb = mars.decode_camera(yuyv, 2, 1, "yuyv")
    np.testing.assert_array_equal(rgb, [[[254, 0, 0], [255, 74, 74]]])
    np.testing.assert_array_equal(mars.decode_camera(uyvy, 2, 1, "uyvy", bgr=True), rgb[..., ::-1])
    for fmt, order in [("rgb565", "<"), ("rgb565be", ">")]:
        packed = struct.pack(order + "3H", 0xf800, 0x07e0, 0x001f)
        np.testing.assert_array_equal(mars.decode_camera(packed, 3, 1, fmt)[0], np.eye(3)*255)
    src = np.random.default_rng(42).integers(256, size=(19, 23, 3), dtype=np.uint8)
    data = mars.imencode(src, "jpeg")
    np.testing.assert_array_equal(mars.decode_camera(data, 23, 19, "mjpeg"), mars.decode_jpeg(data))
    with pytest.raises(ValueError):
        mars.decode_camera(data, 23, 20, "mjpeg")
    for fmt, w, h in [("nv12", 3, 2), ("uyvy", 3, 1), ("rgb565", 5, 1), ("i420", 4, 4)]:
        with pytest.raises(ValueError):
            mars.decode_camera(b"1234", w, h, fmt)
