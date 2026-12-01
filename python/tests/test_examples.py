"""The scripts in examples/ run, and agree with one viewshed per cell or per target."""
import runpy
from pathlib import Path

import numpy as np
import functions

DIR = Path(__file__).parents[2] / "examples"


def test_wind_turbine_ztv():
    ex = runpy.run_path(str(DIR / "wind_turbine_ztv.py"))
    dem = np.random.default_rng(3).normal(0, 60, (12, 14))
    gt = (0.0, 50.0, 0.0, 600.0, 0.0, -50.0)
    turbines = [(110.0, 130.0), (425.0, 375.0)]
    got = ex["farm_ztv"](dem, gt, turbines)
    for height, counts in zip((150.0, 90.0), got):
        want = sum(functions.reverse_viewshed(dem, gt, t, target_height=height,
                                             observer_height=2.0).astype(int) for t in turbines)
        assert np.array_equal(counts, want)
    tips, hubs = ex["main"]()
    assert (tips >= hubs).all() and tips.max() == 3


def test_camera_fov():
    ex = runpy.run_path(str(DIR / "camera_fov.py"))
    dem = np.zeros((41, 41))
    gt = (0.0, 10.0, 0.0, 410.0, 0.0, -10.0)
    seen = ex["camera_view"](dem, gt, (205.0, 205.0), 10.0, 0.0, 0.0, 60.0, 40.0, 45.0, 155.0)
    y, x = np.mgrid[200:-201:-10, -200:201:10]
    d = np.hypot(x, y)
    want = (d >= 45) & (d <= 155) & (np.abs(np.degrees(np.arctan2(x, y))) <= 30) & (d >= 10 / np.tan(np.radians(20)))
    assert np.array_equal(seen, want) and seen.any()
    assert ex["main"]().any()
