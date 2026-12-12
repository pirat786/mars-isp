"""Configuration integration with the native calling thread and its workers."""
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import numpy as np
import pytest

import mars_isp as mars


def test_save_camera(tmp_path):
    cfg = mars.Config("quality").set_bit_depth(12)
    cfg.isp.ccm = np.eye(3).tolist()
    cfg.isp.sharpen.amount = .8
    cfg.configure("resize", width=40, height=20, strict=True)
    cfg.remember_camera("A")
    cfg.reset("fast")
    path = tmp_path / "cameras.json"
    cfg.save(path)
    restored = mars.Config.load(path)
    assert restored.to_dict() == cfg.to_dict()
    a = restored.for_camera("A")
    assert a.profile == "quality" and a.isp.white_level == 4095
    a.isp.sharpen.amount = 2
    assert restored.for_camera("A").isp.sharpen.amount == .8
    im = np.zeros((128, 128), np.uint8)
    assert a.call("resize", im).shape == (20, 40)
    assert a.call("resize", im, 32, height=12).shape == (12, 32)
    assert "isp.build_borehole_unwrap_maps" in cfg.operations()
    assert cfg.ranges()["stitch.pyramid.scale"]["minimum"] == .25


def test_invalid():
    cfg = mars.Config("fast")
    with pytest.raises(AttributeError):
        cfg.isp.exposur = 1
    for value in (True, -1, 1.2, 1025):
        with pytest.raises(ValueError):
            cfg.runtime.threads = value
    with pytest.raises(ValueError):
        cfg.isp.exposure_ev = float("nan")
    with pytest.raises(ValueError):
        cfg.reset("unknown")
    assert cfg.isp.demosaic == "ea"
    with pytest.raises(TypeError):
        cfg.configure("resize", unknown=1)
    for data in ({"settings": {"isp": {"typo": 1}}}, {"operations": []},
                 {"cameras": {"abc": 1}}, {"version": 2}, {"profile": []}):
        with pytest.raises(ValueError):
            cfg.from_dict({"version": 1, **data})
    cfg.isp.awb.floor = .99
    with pytest.raises(ValueError):
        cfg.validate()


def test_runtime_scopes():
    default = mars.get_num_threads()
    a, b = mars.Config(), mars.Config()
    a.runtime.threads, b.runtime.threads = 2, 3
    with a.active():
        with pytest.raises(RuntimeError):
            with b.active():
                assert mars.get_num_threads() == 3
                raise RuntimeError()
        assert mars.get_num_threads() == 2
    assert mars.get_num_threads() == default
    barrier = Barrier(2)
    image = np.full((64, 64), 10, np.uint8)
    a.quality.dark_level = 11

    def work(cfg):
        with cfg.active():
            barrier.wait(timeout=5)
            return mars.get_num_threads(), mars.stitch.frame_quality([image])[0]["dark_pct"]

    with ThreadPoolExecutor(2) as pool:
        assert list(pool.map(work, (a, b))) == [(2, 100.), (3, 0.)]
    assert mars.get_num_threads() == default


def test_blocks_and_scalar():
    cfg = mars.Config()
    cfg.runtime.threads = 4
    cfg.runtime.block_size = 67
    cfg.runtime.simd = "scalar"
    a, b = np.random.default_rng(42).integers(256, size=(2, 551, 557, 3), dtype=np.uint8)
    np.testing.assert_array_equal(cfg.call("absdiff", a, b), np.abs(a.astype(np.int16)-b))


def test_isp_live():
    raw = np.random.default_rng(42).integers(1024, size=(128, 192), dtype=np.uint16)
    cfg = mars.Config()
    expected = mars.IspPipeline().run(raw.copy())
    np.testing.assert_array_equal(cfg.run(raw.copy()), expected)
    assert cfg.timings == {}
    cfg.runtime.timings = cfg.runtime.reuse_buffers = True
    cfg.isp.exposure_ev = -1
    assert cfg.run(raw.copy()).mean() < expected.mean()
    assert {"demosaic", "raw.dpc", "finish", "total_ms"} <= cfg.timings.keys()
    cfg.enable_step("dpc", False).enable_step("sharpen_y")
    cfg.isp.awb.enabled = False
    cfg.run(raw.copy())
    assert "raw.dpc" not in cfg.timings and "post.sharpen_y" in cfg.timings
    cfg.enable_step("sharpen_y", False)
    assert "sharpen_y" not in cfg.pipeline().post_steps
    for key in cfg.profiles:
        assert cfg.reset(key).run(raw.copy()).shape == expected.shape


def test_pyramid_and_quality():
    cfg = mars.Config()
    cfg.runtime.timings = True
    cfg.stitch.phase.enabled = False
    cfg.stitch.pyramid.scale = .75
    cfg.stitch.pyramid.levels = 2
    image = np.random.default_rng(0).integers(256, size=(128, 320), dtype=np.uint8)
    a, b = image[:, :256], image[:, 64:]
    row = cfg.align([a, b])[1]
    assert row["levels"] == 2 and row["method"] == "zncc" and row["x"] == 64
    cfg.stitch.pyramid.levels = 1
    cfg.quality.mode = "filter"
    result, report = cfg.stitch_frames([a, np.zeros_like(a), b])
    np.testing.assert_array_equal(result, image)
    assert report[1]["skipped"] and report[2]["levels"] == 1
    assert {"quality", "alignment", "blend", "total_ms"} <= cfg.timings.keys()
    cfg.stitch.closure.min_overlap = 12
    cfg.stitch.closure.max_overlap = 24
    closed, _ = cfg.close_panorama(np.hstack((image, image[:, :16])))
    np.testing.assert_array_equal(closed, image)


def test_native_rotation_and_clip_thresholds():
    cfg = mars.Config()
    a = np.random.default_rng(42).integers(256, size=(128, 128), dtype=np.uint8)
    b = mars.rotate(a, 1, strict=True)
    assert cfg.call("stitch.estimate_rotation", a, b)["angle_deg"] == pytest.approx(1, abs=.1)
    cfg.stitch.rotation.max_angle = .25
    with pytest.raises(ValueError, match="reliable"):
        cfg.call("stitch.estimate_rotation", a, b)
    cfg.quality.bright_level = 220
    for level, pct in ((219, 0), (220, 100)):
        assert cfg.frame_quality([np.full_like(a, level)])[0]["clipped_pct"] == pct
    assert mars.stitch.frame_quality([np.full_like(a, 220)])[0]["clipped_pct"] == 0
