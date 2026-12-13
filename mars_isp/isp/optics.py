"""Native fisheye undistortion and borehole 360-degree unwrap map builders."""
from __future__ import annotations

import math
from typing import TYPE_CHECKING

from mars_isp._buffers import default_storage, storage
from mars_isp import _buffers as storage_module

if TYPE_CHECKING:
    import numpy as np


def _linspace(start, stop, count):
    if count == 1:
        return [start]
    return [start + (stop-start)*i/(count-1) for i in range(count)]


_WALL_PROJECTIONS = ("equisolid", "equidistant", "stereographic")


def rho_per_focal(projection: str, theta: np.ndarray | float) -> np.ndarray | float:
    """Return radial distance per focal length (rho / F) for angle theta (rad)."""
    if projection == "equidistant":
        return theta
    if isinstance(theta, (int, float)):
        if projection == "stereographic":
            return 2. * math.tan(theta / 2.)
        return math.sin(theta) if projection == "orthographic" else 2. * math.sin(theta / 2.)
    import numpy as np
    if projection == "stereographic":
        return 2.0 * np.tan(theta / 2.0)
    if projection == "orthographic":
        return np.sin(theta)
    return 2.0 * np.sin(theta / 2.0)  # equisolid


def theta_from_rho_per_focal(projection: str, x: np.ndarray | float) -> np.ndarray | float:
    """Invert rho_per_focal for normalized radius x = rho / F."""
    if projection == "equidistant":
        return x
    if isinstance(x, (int, float)):
        if projection == "stereographic":
            return 2. * math.atan(x / 2.)
        scale = 1. if projection == "orthographic" else 2.
        return scale * math.asin(min(1., max(-1., x/scale)))
    import numpy as np
    if projection == "stereographic":
        return 2.0 * np.arctan(x / 2.0)
    if projection == "orthographic":
        return np.arcsin(np.clip(x, -1.0, 1.0))
    return 2.0 * np.arcsin(np.clip(x / 2.0, -1.0, 1.0))


def build_fisheye_undistort_maps(
    h: int,
    w: int,
    cx: float,
    cy: float,
    radius: float,
    projection: str = "linear",
    fov: float = 360.0,
    theta_min_deg: float = 0.0,
    out_w: int | None = None,
    out_h: int | None = None,
    x0: int = 0,
    x1: int | None = None,
    y0: int = 0,
    y1: int | None = None,
    with_delta: bool = False,
    *, as_image: bool | None = None,
) -> tuple[np.ndarray, np.ndarray, float, float, np.ndarray | None, np.ndarray | None]:
    """Compute float32 remap tables for equirectangular unwrap of a fisheye frame."""
    np = default_storage(as_image)

    out_w = int(out_w or w)
    out_h = int(out_h or h)
    x1 = out_w if x1 is None else int(x1)
    y1 = out_h if y1 is None else int(y1)

    from mars_isp._ffi import _C_FLOAT, _C_INT, _C_PTR, _C_SIZE, _isp_function

    fn = _isp_function(
        "mars_isp_fisheye_maps_v1",
        (
            _C_SIZE, _C_SIZE, _C_SIZE, _C_SIZE, _C_SIZE, _C_SIZE,
            _C_FLOAT, _C_FLOAT, _C_FLOAT, _C_INT, _C_FLOAT, _C_FLOAT,
            _C_PTR, _C_PTR, _C_PTR, _C_PTR,
        ),
    )
    if fn is None:
        raise RuntimeError("mars_isp_fisheye_maps_v1 unavailable")
    rw, rh = max(0, x1 - x0), max(0, y1 - y0)
    if rw == 0 or rh == 0:
        empty = np.empty((rh, rw), dtype=np.float32)
        return empty, empty.copy(), cx, cy, (empty.copy() if with_delta else None), (empty.copy() if with_delta else None)

    proj_id = {"linear": 0, "equidistant": 0, "equisolid": 1, "stereographic": 2, "orthographic": 3}.get(
        str(projection).lower(), 0
    )
    map_x = np.empty((rh, rw), dtype=np.float32)
    map_y = np.empty((rh, rw), dtype=np.float32)
    dx = np.empty((rh, rw), dtype=np.float32) if with_delta else None
    dy = np.empty((rh, rw), dtype=np.float32) if with_delta else None
    rc = fn(
        out_w, out_h, x0, x1, y0, y1,
        float(cx), float(cy), float(radius), proj_id, float(fov), float(theta_min_deg),
        map_x.ctypes.data, map_y.ctypes.data,
        dx.ctypes.data if dx is not None else 0,
        dy.ctypes.data if dy is not None else 0,
    )
    if rc != 0:
        raise RuntimeError(f"mars_isp_fisheye_maps_v1 failed ({rc})")
    return map_x, map_y, cx, cy, dx, dy


def _native_polar_maps(cx: float, cy: float, rhos, n_cols: int):
    np = storage(rhos)
    from mars_isp._ffi import _C_FLOAT, _C_PTR, _C_SIZE, _isp_function

    fn = _isp_function(
        "mars_isp_polar_maps_v1",
        (_C_FLOAT, _C_FLOAT, _C_PTR, _C_SIZE, _C_SIZE, _C_PTR, _C_PTR),
    )
    if fn is None:
        raise RuntimeError("mars_isp_polar_maps_v1 unavailable")
    rhos_c = np.ascontiguousarray(rhos, dtype=np.float32)
    n_rows = int(rhos_c.shape[0])
    if n_rows == 0 or n_cols <= 0:
        empty = np.empty((n_rows, max(0, n_cols)), dtype=np.float32)
        return empty, empty.copy()
    map_x = np.empty((n_rows, n_cols), dtype=np.float32)
    map_y = np.empty((n_rows, n_cols), dtype=np.float32)
    rc = fn(float(cx), float(cy), rhos_c.ctypes.data, n_rows, n_cols, map_x.ctypes.data, map_y.ctypes.data)
    if rc != 0:
        raise RuntimeError(f"mars_isp_polar_maps_v1 failed ({rc})")
    return map_x, map_y


def build_borehole_unwrap_maps(
    cx: float,
    cy: float,
    rho_inner: float,
    rho_outer: float,
    rho_wall: float | None = None,
    out_width: int | None = None,
    out_height: int | None = None,
    gamma_step_deg: float | None = None,
    *, as_image: bool | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build (map_x, map_y, rho_values) remap tables for Scan Circle unwrap."""
    np = default_storage(as_image)

    if out_width is not None:
        n_cols = max(1, int(out_width))
    elif gamma_step_deg is not None and float(gamma_step_deg) > 0.0:
        n_cols = max(1, int(round(360.0 / float(gamma_step_deg))))
    else:
        ref_rho = rho_wall if rho_wall is not None else rho_outer
        n_cols = max(1, int(round(2.0 * math.pi * ref_rho)))
    rho_inner = max(1.0, float(rho_inner))
    rho_outer = max(rho_inner + 1.0, float(rho_outer))

    if np is storage_module:
        values = (_linspace(rho_inner, rho_outer, int(out_height))
                  if out_height is not None and out_height > 0 else
                  range(round(rho_inner), round(rho_outer)+1))
        rho_values = np.array(values, dtype=np.float32)
    elif out_height is not None and int(out_height) > 0:
        rho_values = np.linspace(rho_inner, rho_outer, int(out_height), dtype=np.float32)
    else:
        rho_values = np.arange(int(round(rho_inner)), int(round(rho_outer)) + 1, dtype=np.float32)

    map_x, map_y = _native_polar_maps(cx, cy, rho_values, n_cols)
    return map_x, map_y, rho_values


def build_borehole_wall_maps(
    cx: float,
    cy: float,
    rho_inner: float,
    rho_outer: float,
    rho_wall: float,
    projection: str = "equisolid",
    fov_deg: float = 180.0,
    *,
    out_width: int | None = None,
    out_height: int | None = None,
    min_rho_ratio: float = 0.3,
    max_theta_deg: float = 89.0,
    z_step: float = 1.0,
    as_image: bool | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build (map_x, map_y) remap tables for depth-uniform cylindrical borehole wall unwrap."""
    np = default_storage(as_image)

    proj = {"linear": "equidistant"}.get(projection.lower(), projection.lower())
    proj = proj if proj in _WALL_PROJECTIONS else "equisolid"
    theta_max = math.radians(min(max(float(fov_deg), 10.0), 359.0) / 2.0)
    focal = float(rho_outer) / float(rho_per_focal(proj, theta_max))
    rho_in = max(float(rho_inner), float(min_rho_ratio) * float(rho_outer))
    theta_in = float(theta_from_rho_per_focal(proj, rho_in / focal))
    theta_out = float(theta_from_rho_per_focal(proj, float(rho_outer) / focal))
    n_cols = max(1, int(out_width)) if out_width is not None else max(1, int(round(2.0 * math.pi * float(rho_wall))))
    radius = n_cols / (2.0 * math.pi)
    z_far = radius / math.tan(theta_in)
    z_near = radius / math.tan(min(theta_out, math.radians(float(max_theta_deg))))
    if np is storage_module:
        if out_height is not None and int(out_height) > 0:
            samples = _linspace(z_far, z_near, int(out_height))
        else:
            step = max(float(z_step), 1e-3)
            samples = (z_near + i*step for i in reversed(range(math.ceil((z_far-z_near)/step))))
        rho = np.array([focal * rho_per_focal(proj, math.atan2(radius, z)) for z in samples],
                       dtype=np.float32)
        return _native_polar_maps(cx, cy, rho, n_cols)
    if out_height is not None and int(out_height) > 0:
        z = np.linspace(z_far, z_near, int(out_height), dtype=np.float32)
    else:
        z = np.arange(z_near, z_far, max(float(z_step), 1e-3), dtype=np.float32)[::-1]
    rho = focal * rho_per_focal(proj, np.arctan2(radius, z))
    return _native_polar_maps(cx, cy, rho, n_cols)
