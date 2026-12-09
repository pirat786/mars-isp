"""Tests for extended mars_isp modules and new native kernels."""
from __future__ import annotations

import io
import numpy as np
from PIL import Image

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

    buf = io.BytesIO()
    Image.new("RGB", (16, 16), (1, 2, 3)).save(buf, format="JPEG")
    tagged = mars_isp.embed_jpeg_roi_tag(buf.getvalue(), (0.2, 0.3, 0.8, 0.9))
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
