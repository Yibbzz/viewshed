"""An observer within rounding of a line of cell centres, on one side of it in floats and on the
other exactly: the patch that blocked the previous cell may not be on the sightline at all
(the shortcut that tries it first trusted the float side and hid a visible cell)."""
import random
from fractions import Fraction as F

import numpy as np
import pytest
from conformance import functions

from conformance import oracle_numba as nb


def placements(n):
    rnd, out = random.Random(1), []
    R, c = 9, 7
    while len(out) < n:
        res = rnd.uniform(1.0, 1.2) * 2.0 ** rnd.randrange(-2, 3) / (c + 0.5)
        x0 = rnd.uniform(-1.5, 1.5) * c * res
        x = x0 + (c + 0.5) * res
        for _ in range(rnd.randrange(3)):
            x = np.nextafter(x, rnd.choice([-np.inf, np.inf]))
        x = float(x)
        ue, uex = (x - x0) / res - 0.5, (F(x) - F(x0)) / F(res) - F(1, 2)
        if ue < c < uex:                                  # left of the column in floats, right of it exactly
            out.append((res, x0, x, float(uex - c), R, c))
    return out


def raster(eps, R, c):
    z = -np.ones((R, 10))
    z[7] = 0.0
    z[7, :c - 1] = -1.0
    z[4:6, :c + 1] = 1e6 * eps / 10                       # just above the sightline, left of the column
    z[4:6, c + 1:] = -1e6                                 # right of it a cliff: the exact sightline is clear
    z[:3] = 0.0
    return z


@pytest.mark.parametrize("mode", ["auto", "rows", "horizon", "sector"])
@pytest.mark.parametrize("mirror", [False, True], ids=["columns", "rows"])
def test_previous_blocker_beside_the_sightline(mode, mirror, monkeypatch):
    if mode != "auto":
        monkeypatch.setenv("VIEWSHED_MODE", mode)
    for res, x0, x, eps, R, c in placements(40):
        z, y0 = raster(eps, R, c), R * res
        gt, obs = (x0, res, 0.0, y0, 0.0, -res), (x, y0 - 1.5 * res)
        if mirror:                                        # the same thing along a row: transposed
            z, gt, obs = z.T.copy(), (y0, -res, 0.0, x0, 0.0, res), (obs[1], obs[0])
        want = nb.viewshed(z, gt, obs, 0.0, 0.0, None, curvature=False, clearance=False)[0]
        got = functions.viewshed(z, gt, obs, observer_height=0.0, target_height=0.0, curvature=False, surface="bilinear")
        assert np.array_equal(got, want), (gt, obs, np.argwhere(got != want))


def test_the_hidden_cell_in_rationals():
    # without the oracle: the one cell the shortcut hid, its gap at every crossing and inside every patch
    res, x0, x, eps, R, c = placements(1)[0]
    z, y0 = raster(eps, R, c), R * res
    gt, y = (x0, res, 0.0, y0, 0.0, -res), y0 - 1.5 * res
    u, v = (F(x) - F(x0)) / F(res) - F(1, 2), (F(y0) - F(y)) / F(res) - F(1, 2)

    def ground(cu, rv):
        a, b = int(cu // 1), int(rv // 1)
        p, q = cu - a, rv - b
        at = lambda i, j: F(float(z[min(max(i, 0), R - 1), min(max(j, 0), 9)]))
        return (at(b, a) * (1 - p) + at(b, a + 1) * p) * (1 - q) + (at(b + 1, a) * (1 - p) + at(b + 1, a + 1) * p) * q

    eye, seen = ground(u, v), functions.viewshed(z, gt, (x, y), observer_height=0.0, target_height=0.0, curvature=False, surface="bilinear")
    top = F(float(z[7, c]))
    gaps = [eye + t * (top - eye) - ground(u + t * (c - u), v + t * (7 - v)) for t in (F(k, 997) for k in range(1, 997))]
    if min(gaps) >= 0:                                    # (the surface's definition: touching doesn't block)
        assert seen[7, c]
    assert min(gaps) >= 0


@pytest.mark.parametrize("mode", ["auto", "rows", "horizon", "sector"])
@pytest.mark.parametrize("mirror", [False, True], ids=["columns", "rows"])
def test_patch_skipped_beside_the_sightline(mode, mirror, monkeypatch):
    # the horizon's walk skips what it has proved clear and looks at the rest; where that is was
    # taken from the float side too, and a hidden cell shown
    if mode != "auto":
        monkeypatch.setenv("VIEWSHED_MODE", mode)
    R, C, big = 120, 20, 300                              # auto: large enough for the other mode
    if mode == "auto":
        C = big
    for res, x0, x, eps, _, c in placements(6 if mode == "auto" else 25):
        z, y0 = np.zeros((R, C)), R * res                 # eye and targets 1 m up over flat ground
        z[30, :c + 1] = 1 - 1e11 * eps / 10               # a ridge just below the sightline,
        z[30, c + 1:] = 1e11                              # a cliff on the exact sightline's side
        gt, obs = (x0, res, 0.0, y0, 0.0, -res), (x, y0 - 1.5 * res)
        if mirror:
            z, gt, obs = z.T.copy(), (y0, -res, 0.0, x0, 0.0, res), (obs[1], obs[0])
        # 0.6.1: a 1e11 cliff is past the +-1e7 the exact bounds assume, so it is refused (the case
        # was answered correctly before; the internal Rust functions still accept it)
        with pytest.raises(ValueError, match="beyond"):
            functions.viewshed(z, gt, obs, observer_height=1.0, target_height=1.0, curvature=False, surface="bilinear")
