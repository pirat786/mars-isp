"""Tests for extended mars_isp modules and new native kernels."""
from __future__ import annotations

import numpy as np
import pytest

import mars_isp


def test_estimate_cfa_black_native():
    plane = np.full((64, 64), 40, dtype=np.uint16)
    levels = mars_isp.estimate_cfa_black(plane, "RGGB", 1023.0)
    assert levels is not None
    assert all(abs(v - 40.0) < 1e-2 for v in levels)


def test_temporal_denoise_bgra_native():
    prev = np.full((16, 16, 4), 100, dtype=np.uint8)
    cur = np.full((16, 16, 4), 104, dtype=np.uint8)
    cur[:4, :4, :3] = 200
    out = mars_isp.temporal_denoise_bgra(cur, prev, alpha=0.25, motion_threshold=10)
    assert out is not None
    assert out[0, 0, 0] == 200
    assert out[12, 12, 0] == 101


def test_stream_roi_jpeg_tag_and_pipeline():
    assert mars_isp.parse_stream_roi("0.25,0.3,0.75,0.8") == (0.25, 0.3, 0.75, 0.8)
    assert mars_isp.flip_roi_norm((0.1, 0.2, 0.3, 0.4), hflip=True, vflip=False) == (0.7, 0.2, 0.9, 0.4)

    arr = np.zeros((1000, 1000), dtype=np.uint8)
    cropped, norm = mars_isp.crop_roi_with_norm(arr, (0.251, 0.333, 0.503, 0.667))
    assert cropped.shape[0] % 2 == 0 and cropped.shape[1] % 2 == 0
    assert 0.0 <= norm[0] < norm[2] <= 1.0

    jpeg_bytes = mars_isp.encode_jpeg(np.zeros((16, 16, 3), dtype=np.uint8), quality=80)
    if jpeg_bytes is None:
        jpeg_bytes = b"\xff\xd8\xff\xe0\x00\x04\x00\x00\xff\xd9"
    tagged = mars_isp.embed_jpeg_roi_tag(jpeg_bytes, (0.2, 0.3, 0.8, 0.9))
    assert mars_isp.extract_jpeg_roi_tag(tagged) == (True, (0.2, 0.3, 0.8, 0.9))

    pool = mars_isp.PlanePool(max_planes=2)
    p = pool.acquire((8, 8))
    pool.release(p)
    assert pool.acquire((8, 8)) is p

    import threading

    results = []
    done_ev = threading.Event()

    def _on_write(v, m):
        results.append((v, m))
        done_ev.set()

    with mars_isp.LatestFramePipeline(lambda x: x * 2, _on_write, workers=1) as pipe:
        assert pipe.submit(21, "ok")
        assert done_ev.wait(timeout=2.0)
    assert results == [(42, "ok")]


def test_raw_stacker_defect_map_and_dng(tmp_path):
    stacker = mars_isp.RawStacker()
    for val in (10, 100, 12, 14):
        stacker.add(np.full((8, 8), val, dtype=np.uint16))
    res = stacker.result()
    assert res is not None and np.allclose(res, 13.0)

    dark = np.zeros((32, 32), dtype=np.uint16)
    dark[5, 7] = 500
    dmap = mars_isp.build_defect_map(dark, white_level=1023.0)
    assert dmap.tolist() == [[5, 7]]

    npy_path = tmp_path / "defects.npy"
    np.save(npy_path, dmap)
    loaded = mars_isp.load_defect_map(str(npy_path))
    assert loaded is not None and loaded[0].tolist() == [5] and loaded[1].tolist() == [7]

    dng_path = tmp_path / "test.dng"
    mars_isp.write_dng(str(dng_path), np.zeros((8, 8), dtype=np.uint16), kind="rggb")
    data = dng_path.read_bytes()
    assert data[:4] == b"II*\x00" and len(data) > 8 * 8 * 2


def test_encode_jpeg_roundtrip_and_bayer8_stream_and_dpc_u16():
    import io

    h, w = 64, 96
    rng = np.random.default_rng(7)
    yy, xx = np.meshgrid(np.linspace(0, 255, h), np.linspace(0, 255, w), indexing="ij")
    smooth = np.stack([xx, yy, 255.0 - 0.5 * (xx + yy)], axis=-1).astype(np.uint8)
    for full_chroma in (False, True):
        jpg = mars_isp.encode_jpeg(smooth, quality=92, full_chroma=full_chroma)
        assert jpg is not None and jpg[:2] == b"\xff\xd8" and jpg[-2:] == b"\xff\xd9"
        Image = pytest.importorskip("PIL.Image")
        im = Image.open(io.BytesIO(jpg))
        assert im.size == (w, h)
        dec = np.asarray(im)
        assert float(np.mean(np.abs(dec.astype(np.float32) - smooth.astype(np.float32)))) < 5.0

    bayer8 = rng.integers(0, 256, (h, w), dtype=np.uint8)
    mat = np.eye(3, dtype=np.float32)
    wb = np.broadcast_to(np.arange(256, dtype=np.uint8)[:, None], (256, 3)).copy()
    tone = np.arange(256, dtype=np.uint8)
    ref_rgb = mars_isp.demosaic(bayer8, "rggb", method="ea")
    ref_out = np.empty_like(ref_rgb)
    assert mars_isp.try_apply(None, ref_rgb, ref_out, mat, wb, tone, hflip=True, vflip=False)
    fused_out = np.empty_like(ref_rgb)
    assert mars_isp.bayer8_stream_color(bayer8, "rggb", fused_out, mat, wb, tone, hflip=True, vflip=False)
    assert np.array_equal(fused_out, ref_out)

    bayer10 = np.full((h, w), 300, dtype=np.uint16)
    bayer10[10, 10] = 1020
    fixed, count = mars_isp.correct_defect_pixels(bayer10, 1023.0)
    assert count >= 1 and abs(float(fixed[10, 10]) - 300.0) < 1e-3
