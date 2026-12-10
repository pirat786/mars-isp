"""Tests for mars_isp configurability, diagnostics, thread control, and extended APIs."""
from __future__ import annotations

import numpy as np
import mars_isp


def test_version_info_threads_and_simd():
    assert mars_isp.__version__ == "0.9.0"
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
