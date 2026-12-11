"""Tests for mars_isp configurability, diagnostics, thread control, and extended APIs."""
from __future__ import annotations

import numpy as np
import mars_isp


def test_version_info_threads_and_simd():
    assert mars_isp.__version__ == "0.10.1"
    assert mars_isp.abi_version() >= 4
    caps = mars_isp.simd_caps()
    assert set(caps) == {"avx2", "neon"}

    prev = mars_isp.get_num_threads()
    assert prev >= 1
    try:
        assert mars_isp.set_num_threads(2) == 2
        assert mars_isp.get_num_threads() == 2
        info = mars_isp.info()
        assert info["available"] is True
        assert info["threads"] == 2
        assert info["abi_version"] >= 4
        assert info["library_path"] is not None
    finally:
        mars_isp.set_num_threads(0)


def test_pipeline_presets_and_configurable_filters():
    std = mars_isp.IspPipeline.standard()
    assert std.ring == (0.0, 1.0)
    assert std.post_steps == ("chroma_nr",)

    fish = mars_isp.IspPipeline.fisheye(defringe_params={"bright_lo": 0.25})
    assert fish.ring == (0.32, 0.78)
    raw = np.full((32, 32), 200, dtype=np.uint16)
    out = fish.run(raw)
    assert out.shape == (32, 32, 3)

    img = np.full((16, 16, 3), 230, dtype=np.uint8)
    img[8, :, 0] = 140
    img[8, :, 1] = 80
    img[8, :, 2] = 140
    res_df = mars_isp.defringe(img.copy(), strength=0.85, bright_lo=0.20, contrast_lo=0.05)
    assert res_df is not None and res_df[8, 8, 0] < 140

    out_buf = np.empty_like(img)
    res_cnr = mars_isp.denoise_chroma(img, strength=4, gray_floor=True, gray_y_lo=5.0, gray_y_span=20.0, out=out_buf)
    assert res_cnr is out_buf

    flip_buf = np.empty_like(img)
    res_flip = mars_isp.flip_rgb(img, hflip=True, out=flip_buf)
    assert res_flip is flip_buf


def test_raw_stats_black_dpc_and_wb_configs():
    raw = np.full((32, 32), 950, dtype=np.uint16)
    st_98 = mars_isp.frame_stats(raw, white_level=1023.0, clip_frac=0.98, step=1)
    st_90 = mars_isp.frame_stats(raw, white_level=1023.0, clip_frac=0.90, step=1)
    assert st_98["clipped_pct"] == 0.0
    assert st_90["clipped_pct"] == 100.0

    dark = np.full((64, 64), 35, dtype=np.uint16)
    levels = mars_isp.estimate_cfa_black(dark, "RGGB", 1023.0, rim_frac=0.0, percentile=0.10)
    assert levels is not None and all(abs(v - 35.0) < 1e-2 for v in levels)

    dpc_out = np.empty((64, 64), dtype=np.float32)
    fixed, _ = mars_isp.correct_defect_pixels(dark, 1023.0, out=dpc_out)
    assert fixed is dpc_out

    rgb_u16 = np.full((32, 32, 3), 900, dtype=np.uint16)
    rgb_u16[:, :, 0] = 950
    mars_isp.neutralize_clipped(rgb_u16, 1023.0, (1.2, 1.0, 1.0), green_frac=0.80)
    assert rgb_u16[0, 0, 1] > 900

    dim = np.full((32, 32, 3), 20.0, dtype=np.float32)
    _, lift = mars_isp.auto_wb_lift(
        dim, np.eye(3, dtype=np.float32), 1023.0,
        ring=(0.0, 1.0), target_med=0.30, lift_max=5.0, lift_deadband=1.01,
    )
    assert lift > 3.5


def test_dng_2x2_black_pool_optics_and_cti(tmp_path):
    dng_path = tmp_path / "custom.dng"
    mars_isp.write_dng(
        str(dng_path),
        np.full((8, 8), 100, dtype=np.uint16),
        kind="bggr",
        white_level=4095,
        black_level=(10, 12, 12, 15),
        camera_make="TestMake",
        camera_model="TestCam",
        color_matrix=np.eye(3),
        as_shot_neutral=(0.8, 1.0, 0.7),
        illuminant=17,
        orientation=3,
    )
    data = dng_path.read_bytes()
    assert data[:4] == b"II*\x00" and b"TestMake" in data and b"TestCam" in data

    pool = mars_isp.PlanePool(max_planes=2)
    buf16 = pool.acquire((16, 16, 3), dtype=np.uint16)
    assert buf16.dtype == np.uint16 and buf16.shape == (16, 16, 3)
    pool.release(buf16)
    assert pool.acquire((16, 16, 3), dtype="uint16") is buf16

    mx, my = mars_isp.build_borehole_wall_maps(
        50.0, 50.0, 10.0, 40.0, 30.0, out_width=120, out_height=24, min_rho_ratio=0.25,
    )
    assert mx.shape == (24, 120) and my.shape == (24, 120)

    mars_isp.register_cti_dirs(str(tmp_path))
    assert isinstance(mars_isp.discover_cti_files(), list)


def test_png_jpeg_formats_dpi_direct_save_and_strict(tmp_path):
    rng = np.random.default_rng(7)
    rgb = rng.integers(0, 255, (64, 96, 3), dtype=np.uint8)
    b1 = mars_isp.encode_png(rgb, level=1)
    b9 = mars_isp.encode_png(rgb, level=9, dpi=300)
    assert b1 is not None and b9 is not None
    assert b9.startswith(b"\x89PNG\r\n\x1a\n") and b"pHYs" in b9

    gray8 = np.full((24, 32), 123, dtype=np.uint8)
    rgba8 = np.full((24, 32, 4), 210, dtype=np.uint8)
    assert mars_isp.encode_png(gray8, level=6) is not None
    assert mars_isp.encode_png(rgba8, level=6) is not None

    png_path = tmp_path / "тест_керн.png"
    jpg_path = tmp_path / "тест_керн.jpg"
    assert mars_isp.save_png(png_path, rgb, level=9, dpi=300) is True
    assert mars_isp.save_jpeg(jpg_path, rgb, quality=85, dpi=300) is True
    png_bytes = png_path.read_bytes()
    jpg_bytes = jpg_path.read_bytes()
    assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n") and b"pHYs" in png_bytes
    assert jpg_bytes.startswith(b"\xff\xd8\xff\xe0") and jpg_bytes[13] == 1

    import pytest
    with pytest.raises(ValueError):
        mars_isp.encode_png(np.zeros((4, 4, 2), dtype=np.uint8), strict=True)
    with pytest.raises(ValueError):
        mars_isp.resize(rgb, 32, 32, interpolation="invalid")

    resized_rgba = mars_isp.resize(rgba8, 12, 10, interpolation="area")
    assert resized_rgba is not None and resized_rgba.shape == (10, 12, 4)
    assert np.all(resized_rgba == 210)
    rotated_rgba = mars_isp.rotate(rgba8, 15.0)
    assert rotated_rgba is not None and rotated_rgba.shape == (24, 32, 4)

    for arr in (
        np.arange(20, dtype=np.uint8).reshape(4, 5),
        np.arange(60, dtype=np.uint16).reshape(4, 5, 3),
        np.linspace(0.0, 1.0, 80, dtype=np.float32).reshape(4, 5, 4),
    ):
        for k in (0, 1, 2, 3, -1):
            got = mars_isp.rot90(arr, k)
            assert got is not None and np.array_equal(got, np.rot90(arr, k))


def test_decoders_flip_transpose_crop_pad_convert_and_hist():
    rng = np.random.default_rng(42)
    rgb = rng.integers(10, 240, (24, 32, 3), dtype=np.uint8)
    rgba = rng.integers(10, 240, (24, 32, 4), dtype=np.uint8)
    gray16 = rng.integers(100, 60000, (24, 32), dtype=np.uint16)

    # decode_png / decode_jpeg roundtrips
    for src in (rgb, rgba, gray16):
        png_data = mars_isp.encode_png(src, level=6)
        assert png_data is not None
        dec = mars_isp.decode_png(png_data, strict=True)
        assert dec is not None and np.array_equal(dec, src)

    jpg_data = mars_isp.encode_jpeg(rgb, quality=95)
    assert jpg_data is not None
    dec_jpg = mars_isp.decode_jpeg(jpg_data, strict=True)
    assert dec_jpg is not None and dec_jpg.shape == rgb.shape and dec_jpg.dtype == np.uint8

    # flip & transpose
    assert np.array_equal(mars_isp.flip(rgba, hflip=True, vflip=True), rgba[::-1, ::-1])
    assert np.array_equal(mars_isp.flip(gray16, hflip=True), gray16[:, ::-1])
    assert np.array_equal(mars_isp.transpose(rgb), np.transpose(rgb, (1, 0, 2)))
    assert np.array_equal(mars_isp.transpose(gray16, transverse=True), np.transpose(gray16)[::-1, ::-1])

    # crop & pad
    assert np.array_equal(mars_isp.crop(rgb, 5, 4, 12, 10), rgb[4:14, 5:17])
    assert np.array_equal(mars_isp.pad(gray16, (2, 3), mode="constant", value=7), np.pad(gray16, ((2, 2), (3, 3)), constant_values=7))
    assert np.array_equal(mars_isp.pad(rgb, 2, mode="edge"), np.pad(rgb, ((2, 2), (2, 2), (0, 0)), mode="edge"))

    # convert
    assert np.array_equal(mars_isp.convert(rgb, "rgb_to_bgr"), rgb[:, :, ::-1])
    assert np.array_equal(mars_isp.convert(rgba, "rgba_to_rgb"), rgba[:, :, :3])
    rgb_a = mars_isp.convert(rgb, "rgb_to_rgba")
    assert rgb_a is not None and np.array_equal(rgb_a[:, :, :3], rgb) and np.all(rgb_a[:, :, 3] == 255)
    g = mars_isp.convert(rgb, "rgb_to_gray")
    assert g is not None and g.shape == (24, 32)
    assert np.array_equal(mars_isp.convert(g, "gray_to_rgb")[:, :, 0], g)
    u16 = mars_isp.convert(rgb, "u8_to_u16")
    assert u16 is not None and u16.dtype == np.uint16 and np.array_equal(mars_isp.convert(u16, "u16_to_u8"), rgb)

    # invert, autocontrast, equalize
    assert np.array_equal(mars_isp.invert(rgb), 255 - rgb)
    assert np.array_equal(mars_isp.invert(gray16), 65535 - gray16)
    ac = mars_isp.autocontrast(rgba, cutoff=0.05)
    assert ac is not None and np.array_equal(ac[:, :, 3], rgba[:, :, 3])
    assert ac[:, :, :3].min() == 0 and ac[:, :, :3].max() == 255
    eq = mars_isp.equalize(rgba)
    assert eq is not None and np.array_equal(eq[:, :, 3], rgba[:, :, 3])


def test_array_ops_absdiff_weighted_scale_lut_median_split_merge_minmax_hist():
    rng = np.random.default_rng(99)
    a8 = rng.integers(0, 256, (32, 48, 3), dtype=np.uint8)
    b8 = rng.integers(0, 256, (32, 48, 3), dtype=np.uint8)
    assert np.array_equal(mars_isp.absdiff(a8, b8), np.abs(a8.astype(np.int16) - b8).astype(np.uint8))

    w8 = mars_isp.add_weighted(a8, 0.3, b8, 0.7, 5.0)
    ref_w8 = np.clip(np.rint(a8 * 0.3 + b8 * 0.7 + 5.0), 0, 255).astype(np.uint8)
    assert w8 is not None and np.max(np.abs(w8.astype(np.int16) - ref_w8)) <= 1

    f32 = rng.uniform(-10.0, 300.0, (32, 48)).astype(np.float32)
    sc = mars_isp.scale_clamp(f32, gain=1.5, bias=-5.0, lo=0.0, hi=255.0, dtype=np.uint8)
    ref_sc = np.rint(np.clip(f32 * 1.5 - 5.0, 0.0, 255.0)).astype(np.uint8)
    assert sc is not None and np.array_equal(sc, ref_sc)

    lut8 = np.arange(255, -1, -1, dtype=np.uint8)
    assert np.array_equal(mars_isp.apply_lut(a8, lut8), lut8[a8])

    med, mad = mars_isp.median_mad(f32)
    assert abs(med - float(np.median(f32))) < 1e-4
    assert abs(mad - float(np.median(np.abs(f32 - np.median(f32))))) < 1e-4

    r, g, b = mars_isp.split_channels(a8)
    assert np.array_equal(r, a8[:, :, 0]) and np.array_equal(g, a8[:, :, 1]) and np.array_equal(b, a8[:, :, 2])
    assert np.array_equal(mars_isp.merge_channels([r, g, b]), a8)

    mn, mx = mars_isp.minmax(f32)
    assert abs(mn - float(f32.min())) < 1e-5 and abs(mx - float(f32.max())) < 1e-5

    hist = mars_isp.histogram(a8)
    assert hist is not None and np.array_equal(hist, np.bincount(a8.ravel(), minlength=256))


def test_cv_ops_clahe_median_thresh_masks_laplacian_filter2d_integral_match():
    rng = np.random.default_rng(123)
    gray = rng.integers(20, 200, (48, 64), dtype=np.uint8)
    rgba = rng.integers(20, 200, (48, 64, 4), dtype=np.uint8)

    cl = mars_isp.clahe(rgba, clip_limit=2.0, tile_grid=(4, 4))
    assert cl is not None and cl.shape == rgba.shape and np.array_equal(cl[:, :, 3], rgba[:, :, 3])

    noisy = gray.copy()
    noisy[10, 10] = 255
    mb3 = mars_isp.median_blur(noisy, ksize=3)
    mb5 = mars_isp.median_blur(noisy, ksize=5)
    assert mb3 is not None and mb3[10, 10] < 220
    assert mb5 is not None and mb5[10, 10] < 220

    bimodal = np.full((32, 32), 30, dtype=np.uint8)
    bimodal[:, 16:] = 210
    used_thr, bw = mars_isp.threshold(bimodal, mode="otsu")
    assert 30.0 <= used_thr < 210.0 and bw[:, :16].max() == 0 and bw[:, 16:].min() == 255

    mask = mars_isp.in_range(rgba, (30, 30, 30, 0), (180, 180, 180, 255))
    assert mask is not None and mask.shape == (48, 64)
    dst_cm = np.zeros_like(rgba)
    mars_isp.copy_masked(rgba, mask, dst_cm)
    assert np.array_equal(dst_cm[mask == 255], rgba[mask == 255])

    lap_map, var = mars_isp.laplacian(gray)
    assert lap_map.shape == gray.shape and abs(var - mars_isp.focus_score(gray)) < 1e-6

    box_k = np.full((3, 3), 1.0 / 9.0, dtype=np.float32)
    f2d = mars_isp.filter2d(gray, box_k)
    assert f2d is not None and f2d.shape == gray.shape

    integ = mars_isp.integral(gray)
    assert integ is not None and integ.shape == (49, 65)
    assert int(integ[20, 30] - integ[10, 30] - integ[20, 15] + integ[10, 15]) == int(gray[10:20, 15:30].sum())

    tmpl = gray[12:24, 20:36].copy()
    score_map = mars_isp.match_template(gray, tmpl, method="zncc")
    assert score_map is not None
    y_best, x_best = np.unravel_index(np.argmax(score_map), score_map.shape)
    assert (y_best, x_best) == (12, 20) and score_map[12, 20] > 0.999
