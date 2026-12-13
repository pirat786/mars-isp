import json

import numpy as np
import pytest

from bench_recording import replay


@pytest.mark.parametrize("with_mesh", [True, False])
def test_recording(tmp_path, with_mesh):
    w, h = 128, 96
    dark = np.full((h,w), 12, "<u2")
    dark[23,24] = 900
    dark.tofile(tmp_path/"dark.raw")
    flat = np.full((h,w), 500, "<u2")
    flat.tofile(tmp_path/"flat.raw")
    (flat+2).tofile(tmp_path/"check.raw")
    scene = np.random.default_rng(42).integers(50, 450, (h,192), dtype="<u2")
    scene[:,:w].tofile(tmp_path/"left.raw")
    scene[:,64:].tofile(tmp_path/"right.raw")
    (scene[:,:w]*2).tofile(tmp_path/"bright.raw")
    colors = np.eye(3).tolist()
    cfg = dict(sensor="synthetic", width=w, height=h, white_level=1023, pattern="RGGB",
               packing="u16le", dark="dark.raw", check_flat="check.raw",
               frames=[dict(path="left.raw", origin=[0,0]), dict(path="right.raw", origin=[64,0])],
               chart=dict(measured=colors, target=colors),
               bracket=[dict(path="left.raw", exposure_us=100), dict(path="bright.raw", exposure_us=200)])
    if with_mesh:
        cfg["mesh"] = np.ones((2,2,4)).tolist()
    else:
        cfg["flat"] = "flat.raw"
    manifest = tmp_path/"sequence.json"
    manifest.write_text(json.dumps(cfg), encoding="utf8")
    result = replay(manifest)
    json.dumps(result, allow_nan=False)
    assert result["defect_count"] == 1
    assert result["registration"][1]["error_px"] < .1
    assert result["hdr"]["finite"]
    assert result["ccm"] == pytest.approx(np.eye(3).ravel())
    assert len(result["flat_cv"]["after"]) == 4
    (tmp_path/"right.raw").write_bytes(b"short")
    with pytest.raises(ValueError, match="short"):
        replay(manifest)
