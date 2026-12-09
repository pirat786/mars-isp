"""Pure-NumPy fisheye undistortion and borehole 360-degree unwrap map builders."""
from __future__ import annotations

import math

_WALL_PROJECTIONS = ("equisolid", "equidistant", "stereographic")


def rho_per_focal(projection: str, theta: np.ndarray | float) -> np.ndarray | float:
    """Return radial distance per focal length (rho / F) for angle theta (rad)."""
    import numpy as np

    if projection == "equidistant":
        return theta
    if projection == "stereographic":
        return 2.0 * np.tan(theta / 2.0)
    if projection == "orthographic":
        return np.sin(theta)
    return 2.0 * np.sin(theta / 2.0)  # equisolid


def theta_from_rho_per_focal(projection: str, x: np.ndarray | float) -> np.ndarray | float:
    """Invert rho_per_focal for normalized radius x = rho / F."""
    import numpy as np

    if projection == "equidistant":
        return x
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
) -> tuple[np.ndarray, np.ndarray, float, float, np.ndarray | None, np.ndarray | None]:
    """Compute float32 remap tables for equirectangular unwrap of a fisheye frame."""
    import numpy as np

    out_w = int(out_w or w)
    out_h = int(out_h or h)
    x1 = out_w if x1 is None else int(x1)
    y1 = out_h if y1 is None else int(y1)

    theta_max = np.radians(np.clip(float(fov) / 2.0, 1.0, 180.0))
    theta_min = np.radians(np.clip(float(theta_min_deg), 0.0, 89.0))
    if theta_min >= theta_max:
        theta_min = 0.0

    from mars_isp._ffi import _C_FLOAT, _C_INT, _C_PTR, _C_SIZE, _isp_function

    fn = _isp_function(
        "mars_isp_fisheye_maps_v1",
        (
            _C_SIZE, _C_SIZE, _C_SIZE, _C_SIZE, _C_SIZE, _C_SIZE,
            _C_FLOAT, _C_FLOAT, _C_FLOAT, _C_INT, _C_FLOAT, _C_FLOAT,
            _C_PTR, _C_PTR, _C_PTR, _C_PTR,
        ),
    )
    if fn is not None and x1 > x0 and y1 > y0:
        proj_id = {"linear": 0, "equidistant": 0, "equisolid": 1, "stereographic": 2, "orthographic": 3}.get(
            str(projection).lower(), 0
        )
        rw, rh = x1 - x0, y1 - y0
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
        if rc == 0:
            return map_x, map_y, cx, cy, dx, dy

    u, v = np.meshgrid(
        np.arange(x0, x1, dtype=np.float32),
        np.arange(y0, y1, dtype=np.float32),
    )

    lon = (u / out_w) * (2.0 * np.pi) - np.pi
    theta = (v / out_h) * theta_max

    if projection == "equisolid":
        s = np.sin(theta_max / 2.0)
        r = radius * np.sin(theta / 2.0) / s if abs(s) > 1e-6 else radius * theta / theta_max
    elif projection == "stereographic":
        t = np.tan(theta_max / 2.0)
        if 1e-6 < abs(t) < 1e6:
            r = radius * np.tan(np.minimum(theta, np.pi - 1e-6) / 2.0) / t
        else:
            r = radius * theta / theta_max
    elif projection == "orthographic":
        s = np.sin(theta_max)
        r = radius * np.sin(theta) / s if abs(s) > 1e-6 else radius * theta / theta_max
    else:  # linear / equidistant
        r = radius * (theta / theta_max) if theta_max > 1e-6 else np.zeros_like(theta)

    r = np.nan_to_num(r, nan=0.0, posinf=radius, neginf=0.0)

    dx = r * np.cos(lon)
    dy = r * np.sin(lon)

    map_x = (cx + dx).astype(np.float32)
    map_y = (cy + dy).astype(np.float32)

    if theta_min > 1e-6:
        mask = theta < theta_min
        map_x[mask] = -1.0
        map_y[mask] = -1.0

    if not with_delta:
        return map_x, map_y, cx, cy, None, None
    return map_x, map_y, cx, cy, dx.astype(np.float32), dy.astype(np.float32)


def build_borehole_unwrap_maps(
    cx: float,
    cy: float,
    rho_inner: float,
    rho_outer: float,
    rho_wall: float | None = None,
    out_width: int | None = None,
    out_height: int | None = None,
    gamma_step_deg: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build (map_x, map_y, rho_values) remap tables for Scan Circle unwrap."""
    import numpy as np

    if out_width is not None:
        n_cols = max(1, int(out_width))
    elif gamma_step_deg is not None and float(gamma_step_deg) > 0.0:
        n_cols = max(1, int(round(360.0 / float(gamma_step_deg))))
    else:
        ref_rho = rho_wall if rho_wall is not None else rho_outer
        n_cols = max(1, int(round(2.0 * math.pi * ref_rho)))
    rho_inner = max(1.0, float(rho_inner))
    rho_outer = max(rho_inner + 1.0, float(rho_outer))

    if out_height is not None and int(out_height) > 0:
        rho_values = np.linspace(rho_inner, rho_outer, int(out_height), dtype=np.float32)
    else:
        rho_values = np.arange(int(round(rho_inner)), int(round(rho_outer)) + 1, dtype=np.float32)

    n_rows = int(rho_values.shape[0])
    from mars_isp._ffi import _C_FLOAT, _C_PTR, _C_SIZE, _isp_function

    fn = _isp_function(
        "mars_isp_polar_maps_v1",
        (_C_FLOAT, _C_FLOAT, _C_PTR, _C_SIZE, _C_SIZE, _C_PTR, _C_PTR),
    )
    if fn is not None and n_rows > 0 and n_cols > 0:
        rhos_c = np.ascontiguousarray(rho_values, dtype=np.float32)
        map_x = np.empty((n_rows, n_cols), dtype=np.float32)
        map_y = np.empty((n_rows, n_cols), dtype=np.float32)
        if fn(float(cx), float(cy), rhos_c.ctypes.data, n_rows, n_cols, map_x.ctypes.data, map_y.ctypes.data) == 0:
            return map_x, map_y, rho_values

    angles = np.linspace(0.0, 2.0 * math.pi, n_cols, endpoint=False, dtype=np.float32)
    rho_grid, angle_grid = np.meshgrid(rho_values, angles, indexing="ij")
    map_x = (cx + rho_grid * np.cos(angle_grid)).astype(np.float32)
    map_y = (cy + rho_grid * np.sin(angle_grid)).astype(np.float32)
    return map_x, map_y, rho_values


def build_borehole_wall_maps(
    cx: float,
    cy: float,
    rho_inner: float,
    rho_outer: float,
    rho_wall: float,
    projection: str = "equisolid",
    fov_deg: float = 180.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build (map_x, map_y) remap tables for depth-uniform cylindrical borehole wall unwrap."""
    import numpy as np

    proj = {"linear": "equidistant"}.get(projection.lower(), projection.lower())
    proj = proj if proj in _WALL_PROJECTIONS else "equisolid"
    theta_max = math.radians(min(max(float(fov_deg), 10.0), 359.0) / 2.0)
    focal = float(rho_outer) / float(rho_per_focal(proj, theta_max))
    rho_in = max(float(rho_inner), 0.3 * float(rho_outer))
    theta_in = float(theta_from_rho_per_focal(proj, rho_in / focal))
    theta_out = float(theta_from_rho_per_focal(proj, float(rho_outer) / focal))
    n_cols = max(1, int(round(2.0 * math.pi * float(rho_wall))))
    radius = n_cols / (2.0 * math.pi)
    z_far = radius / math.tan(theta_in)
    z_near = radius / math.tan(min(theta_out, math.radians(89.0)))
    z = np.arange(z_near, z_far, 1.0, dtype=np.float32)[::-1]
    rho = np.ascontiguousarray(focal * rho_per_focal(proj, np.arctan2(radius, z)), dtype=np.float32)
    n_rows = int(rho.shape[0])
    from mars_isp._ffi import _C_FLOAT, _C_PTR, _C_SIZE, _isp_function

    fn = _isp_function(
        "mars_isp_polar_maps_v1",
        (_C_FLOAT, _C_FLOAT, _C_PTR, _C_SIZE, _C_SIZE, _C_PTR, _C_PTR),
    )
    if fn is not None and n_rows > 0 and n_cols > 0:
        map_x = np.empty((n_rows, n_cols), dtype=np.float32)
        map_y = np.empty((n_rows, n_cols), dtype=np.float32)
        if fn(float(cx), float(cy), rho.ctypes.data, n_rows, n_cols, map_x.ctypes.data, map_y.ctypes.data) == 0:
            return map_x, map_y
    angles = np.linspace(0.0, 2.0 * math.pi, n_cols, endpoint=False, dtype=np.float32)
    rr, aa = np.meshgrid(rho.astype(np.float32), angles, indexing="ij")
    return ((cx + rr * np.cos(aa)).astype(np.float32), (cy + rr * np.sin(aa)).astype(np.float32))
