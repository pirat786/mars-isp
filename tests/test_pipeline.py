import numpy as np
import mars_isp
from mars_isp import IspPipeline


def test_auto_wb_lift_v2_full_frame_and_custom_target():
    # Uniform dim frame (20 out of 1023) -> with ring=(0, 1) and target_med=0.32 should lift more than 0.16
    img = np.full((64, 64, 3), 20.0, dtype=np.float32)
    m = np.eye(3, dtype=np.float32)
    _, lift_lo = mars_isp.auto_wb_lift(img, m, 1023.0, ring=(0.0, 1.0), target_med=0.10)
    _, lift_hi = mars_isp.auto_wb_lift(img, m, 1023.0, ring=(0.0, 1.0), target_med=0.32)
    assert lift_hi >= lift_lo > 1.0


def test_isp_pipeline_modular_and_hooks():
    raw = np.full((64, 64), 256, dtype=np.uint16)

    # raw_only mode
    pipe_raw = IspPipeline(raw_steps=(), demosaic="ea", raw_only=True)
    out_raw = pipe_raw.run(raw, pattern="RGGB", white_level=1023.0)
    assert out_raw.dtype == np.uint8 and out_raw.shape == (64, 64, 3)

    # Custom linear_hook and post_hook + custom step order
    called = []
    pipe = IspPipeline(
        raw_steps=("hotpix", "dpc"),
        demosaic="malvar5x5",
        ring=(0.0, 1.0),
        post_steps=("defringe", "chroma_nr", "flip"),
        hflip=True,
        linear_hook=lambda x: (called.append("linear"), x)[1],
        post_hook=lambda x: (called.append("post"), x)[1],
    )
    out = pipe.run(raw, pattern="RGGB", white_level=1023.0)
    assert out.dtype == np.uint8 and out.shape == (64, 64, 3)
    assert called == ["linear", "post"]
    assert "hotpix" in pipe.describe() and "defringe -> chroma_nr -> flip" in pipe.describe()

    restored = IspPipeline.from_dict(pipe.to_dict())
    assert restored.raw_steps == ("hotpix", "dpc")
    assert restored.post_steps == ("defringe", "chroma_nr", "flip")


def test_key_registry_and_black_level():
    import pytest

    steps = mars_isp.available_steps()
    assert "black_level" in steps["raw"]
    assert "defringe" in steps["post"]
    assert "malvar5x5" in steps["demosaic"]

    with pytest.raises(ValueError):
        IspPipeline(raw_steps=("unknown_step",))
    with pytest.raises(ValueError):
        mars_isp.apply_step(np.zeros((8, 8), dtype=np.uint16), "nonexistent")

    plane = np.array([[100, 1023], [50, 500]], dtype=np.uint16)
    res = mars_isp.apply_step(plane.copy(), "black_level", black_pct=10.0, white_level=1023.0)
    assert res[0, 0] == 0 and res[0, 1] == 1023 and res[1, 0] == 0


def test_workspace_u16_stats_and_geometry():
    raw = np.full((32, 32), 300, dtype=np.uint16)
    ws = mars_isp.IspWorkspace()
    pipe = mars_isp.IspPipeline(raw_steps=("dpc",), post_steps=("defringe",), ring=(0.0, 1.0))
    out1 = pipe.run(raw, workspace=ws)
    out2 = pipe.run(raw, workspace=ws)
    assert out1 is out2 and out1.dtype == np.uint8 and ws._demosaic is not None

    st = mars_isp.frame_stats(raw, white_level=1023.0)
    assert st is not None and st["min"] == 300.0 and st["max"] == 300.0 and st["clipped_pct"] == 0.0

    src = np.full((16, 16, 3), 120, dtype=np.uint8)
    mx = np.full((8, 8), 4.0, dtype=np.float32)
    my = np.full((8, 8), 4.0, dtype=np.float32)
    assert np.all(mars_isp.remap(src, mx, my) == 120)
    assert np.all(mars_isp.remap(src, mx - 100.0, my - 100.0, interpolation="nearest", border_mode="replicate") == 120)
    assert mars_isp.resize(src, 8, 8).shape == (8, 8, 3)
    assert mars_isp.resize(src, fx=0.5, fy=0.5).shape == (8, 8, 3)
    assert mars_isp.polar_unwrap(src, 8.0, 8.0, 2.0, 6.0, 32, 4).shape == (4, 32, 3)
    assert mars_isp.polar_unwrap(src, 8.0, 8.0, 2.0, 6.0, start_angle_deg=90.0, sweep_deg=180.0).shape == (4, 19, 3)
    assert mars_isp.rotate(src, 45.0)[8, 8, 0] == 120

    strip = ((np.arange(96)[None, :] * 7 + np.arange(16)[:, None] * 13) & 0xFF).astype(np.uint8)
    dx, dy, conf = mars_isp.align_sad(strip[:, :64], strip[:, 32:96], min_overlap_x=16, max_overlap_x=48, max_dy=2, stride_step=1)
    assert (dx, dy) == (32, 0) and conf > 0.99
    blended = mars_isp.blend_feather(strip[:, :64], strip[:, 32:96], dx, dy)
    assert np.array_equal(blended, strip)


def test_filters_and_bicubic_remap():
    src = np.full((16, 16, 3), 120, dtype=np.uint8)
    mx = np.full((8, 8), 4.5, dtype=np.float32)
    my = np.full((8, 8), 4.5, dtype=np.float32)
    assert np.all(mars_isp.remap(src, mx, my, interpolation="bicubic") == 120)

    blurred = mars_isp.gaussian_blur(src, 1.5)
    assert blurred is not None and blurred.shape == src.shape and np.all(blurred == 120)

    yy, xx = np.mgrid[0:16, 0:16].astype(np.float32)
    ramp = xx * 2.0 + yy * 3.0
    gx, gy = mars_isp.sobel(ramp)
    assert np.allclose(gx[2:-2, 2:-2], 16.0, atol=1e-4)
    assert np.allclose(gy[2:-2, 2:-2], 24.0, atol=1e-4)

    dots = np.full((11, 11), 10, dtype=np.uint8)
    dots[5, 5] = 220
    dil = mars_isp.dilate(dots, 3)
    ero = mars_isp.erode(dil, 3)
    assert dil[4, 4] == 220 and ero[5, 5] == 220 and ero[4, 4] == 10

    spot = np.full((21, 21), 10.0, dtype=np.float32)
    spot[10, 10] = 200.0
    blur_spot = mars_isp.gaussian_blur(spot, 1.3)
    deconv = mars_isp.richardson_lucy(blur_spot, 1.3, 12)
    assert deconv[10, 10] > blur_spot[10, 10] * 1.5


def test_raw_only_matches_numpy_rounding_and_reuses_workspace():
    ws = mars_isp.IspWorkspace()
    for dtype, white in ((np.uint8, 170), (np.uint16, 510), (np.uint16, 1023),
                         (np.uint16, 4095.5), (np.uint16, 65535)):
        raw = np.arange(65536, dtype=dtype).reshape(256, 256)
        rgb = mars_isp.demosaic(raw, "RGGB", method="ea")
        for out16 in (False, True):
            target = np.uint16 if out16 else np.uint8
            maximum = np.iinfo(target).max
            expected = np.clip(np.rint(rgb.astype(np.float32) * (maximum / white)),
                               0, maximum).astype(target)
            pipe = IspPipeline(raw_only=True, raw_steps=(), post_steps=(), demosaic="ea", out16=out16)
            for workspace in (None, ws):
                result = pipe.run(raw, white_level=white, workspace=workspace)
                assert isinstance(result, np.ndarray) and result.dtype == target
                np.testing.assert_array_equal(result, expected)
                if workspace:
                    assert pipe.run(raw, white_level=white, workspace=ws) is result
