"""The isotropic sky view factor against a direct integral over the sky, not the closed form."""
import numpy as np
import pytest
import functions


def integral(gx, gy, horizons, steps=20001):
    """Mean over directions of 2 * integral over elevations from max(horizon, 0) of cos(incidence)+ cos."""
    k = len(horizons)
    total = 0.0
    for i, h in enumerate(horizons):
        a = 2 * np.pi * i / k
        g = gx * np.sin(a) + gy * np.cos(a)
        e = np.linspace(max(h, 0.0), np.pi / 2, steps)
        lit = np.maximum(np.sin(e) - g * np.cos(e), 0.0) / np.sqrt(1 + gx * gx + gy * gy)
        total += 2 * np.trapezoid(lit * np.cos(e), e)
    return total / k


@pytest.mark.parametrize("slope", [0.0, 10.0, 30.0, 60.0])
@pytest.mark.parametrize("turn", [0.0, 25.0])
def test_open_slope(slope, turn):
    s, t = np.tan(np.radians(slope)), np.radians(turn)
    y, x = np.mgrid[20:-21:-1, -20:21]
    z = s * (x * np.sin(t) + y * np.cos(t))
    f = functions.sky_view_factor(z, (0.0, 1.0, 0.0, 41.0, 0.0, -1.0), kind="isotropic", azimuths=64, max_distance=8.0, curvature=False)
    assert abs(f[20, 20] - (1 + np.cos(np.radians(slope))) / 2) < 2e-3


@pytest.mark.parametrize("seed", range(5))
def test_against_the_integral(seed):
    z = np.random.default_rng(seed).normal(0, 0.6, (15, 15)).cumsum(0).cumsum(1) / 2
    gt, k = (0.0, 1.0, 0.0, 15.0, 0.0, -1.0), 12
    f = functions.sky_view_factor(z, gt, kind="isotropic", azimuths=k, curvature=False)
    hs = [np.radians(functions.horizon_map(z, gt, 360.0 * i / k, curvature=False)) for i in range(k)]
    for r in range(1, 14, 3):
        for c in range(1, 14, 3):
            gx, gy = (z[r, c + 1] - z[r, c - 1]) / 2, (z[r - 1, c] - z[r + 1, c]) / 2
            assert abs(f[r, c] - integral(gx, gy, [h[r, c] for h in hs])) < 1e-6
