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
