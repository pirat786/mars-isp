import numpy as np
import pytest

import mars_isp
from mars_isp.isp.optics import (
    build_borehole_unwrap_maps,
    build_borehole_wall_maps,
    build_fisheye_undistort_maps,
    rho_per_focal,
    theta_from_rho_per_focal,
)


@pytest.mark.parametrize("proj", ["equidistant", "stereographic", "orthographic", "equisolid"])
def test_projection_roundtrip(proj: str):
    theta = np.linspace(0.05, 1.2, 8, dtype=np.float64)
    rho = rho_per_focal(proj, theta)
    back = theta_from_rho_per_focal(proj, rho)
    assert np.allclose(back, theta, atol=1e-6)


@pytest.mark.parametrize("proj", ["linear", "equisolid", "stereographic", "orthographic"])
def test_fisheye_undistort_maps(proj: str):
    mx, my, cx, cy, dx, dy = build_fisheye_undistort_maps(
        120, 160, 80.0, 60.0, 50.0, projection=proj, fov=180.0, theta_min_deg=15.0, out_w=200, out_h=100, with_delta=True
    )
    assert mx.shape == (100, 200) and my.shape == (100, 200)
    assert mx.dtype == np.float32 and my.dtype == np.float32
    assert dx is not None and dy is not None and dx.shape == (100, 200)
    assert cx == 80.0 and cy == 60.0
    assert np.all(mx[0] == -1.0)


def test_borehole_unwrap_and_wall_maps():
    mx, my, rhos = build_borehole_unwrap_maps(100.0, 100.0, 20.0, 60.0, out_width=64, out_height=21)
    assert mx.shape == (21, 64) and my.shape == (21, 64)
    assert rhos.shape == (21,) and np.isclose(rhos[0], 20.0) and np.isclose(rhos[-1], 60.0)

    wx, wy = build_borehole_wall_maps(500.0, 500.0, 100.0, 450.0, 120.0, "linear", 140.0)
    assert wx.shape == wy.shape and wx.ndim == 2
    assert wx.dtype == np.float32 and wy.dtype == np.float32
    assert mars_isp.build_fisheye_undistort_maps is build_fisheye_undistort_maps
