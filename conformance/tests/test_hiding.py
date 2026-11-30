"""Terrain.hiding_height against an independent rational oracle (small rasters) and against the exact
viewshed at heights either side of it (larger ones, where the stretches that can't matter are skipped)."""
import math
from fractions import Fraction as F

import numpy as np
import pytest
import viewshed

from conformance import hiding_oracle as ho


def tolerance(res, h):
    return 1e-9 * res + 1e-12 * h


@pytest.mark.parametrize("seed", range(120))
def test_matches_the_oracle(seed):
    rng = np.random.default_rng(seed)
    R, C = (int(v) for v in rng.integers(1, 14, 2))
    res = float(rng.choice([1, 10, 0.1, 1 / 3, 30.1]))
    z = [rng.normal(0, 3, (R, C)).cumsum(0), rng.integers(0, 4, (R, C)) * 1.0, rng.normal(0, 1e4, (R, C)), np.zeros((R, C))][seed % 4] * res
    if rng.random() < 0.4:
        z[rng.random((R, C)) < 0.15] = np.nan
    x0, y0 = float(rng.choice([0, 500000.7])), float(rng.choice([0, 4e6 + 0.1]))
    gt = (x0, res, 0.0, y0, 0.0, -res)
    curvature, radius = bool(rng.integers(2)), float(rng.choice([6371008.8, 300 * res]))
    drop = F((1 - 0.13) / (2 * radius) if curvature else 0.0)
    distance = None if rng.random() < 0.7 else float(rng.uniform(1, 12) * res)
    t = viewshed.Terrain(z, gt, curvature=curvature, earth_radius=radius)
    watchers = []
    for _ in range(3):
        cu, rv = rng.uniform(0, C), rng.uniform(0, R)
        snap = rng.integers(4)                             # on a cell centre, a column, a row, or anywhere
        cu, rv = int(cu) + 0.5 if snap < 2 else cu, int(rv) + 0.5 if snap in (0, 2) else rv
        w = (x0 + cu * res, y0 - rv * res, float(rng.choice([0, 0, 1e-9, 1.6, 30])))
        try:
            t.hiding_height([w])
            ho.hiding(z.tolist(), gt, *w, *np.argwhere(~np.isnan(z))[0].tolist(), drop=drop)
        except ValueError:                                 # (on no-data; the oracle knows only the floor side
            continue                                       # of a grid line: the next test has the others)
        watchers.append(w)
    got = t.hiding_height(watchers, max_distance=distance)
    for r in range(R):
        for c in range(C):
            want = ho.hiding_all(z.tolist(), gt, watchers, r, c, drop=drop, max_distance=distance)
            if want is None:
                assert math.isnan(got[r, c])
            elif want == math.inf:
                assert got[r, c] == math.inf
            else:
                assert abs(F(float(got[r, c])) - want[0]) <= tolerance(res, float(want[0])), (r, c, got[r, c], float(want[0]))


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("kind", ["rough", "ridges", "steps", "spikes"])
def test_agrees_with_viewshed_on_larger_rasters(kind, seed):
    rng = np.random.default_rng(seed)
    n, m = 110, 130
    z = {"rough": rng.normal(0, 1, (n, m)), "ridges": rng.normal(0, 1, (n, m)).cumsum(0).cumsum(1) / 8,
         "steps": rng.integers(0, 3, (n, m)) * 1.0, "spikes": np.where(rng.random((n, m)) < 0.002, rng.uniform(1, 40, (n, m)), 0.0)}[kind]
    gt = (0.0, 1.0, 0.0, float(n), 0.0, -1.0)
    t = viewshed.Terrain(z, gt, curvature=seed % 2 == 0, earth_radius=1e5)
    at, eye = (float(rng.uniform(1, m - 1)), float(rng.uniform(1, n - 1))), [0.0, 1.6, 8.0][seed % 3]
    h = t.hiding_height([(*at, eye)])
    for target in (0.0, 0.5, 2.0, 10.0, float(np.median(h)), float(np.quantile(h, 0.9))):
        seen = t.viewshed(at, height=eye, target_height=target)
        sure = np.abs(h - target) > tolerance(1.0, 100.0)  # (within the tolerance either answer will do)
        assert np.array_equal(seen[sure], (h <= target)[sure]), (kind, seed, target)


def test_edges():
    z, gt = np.zeros((3, 3)), (0.0, 1.0, 0.0, 3.0, 0.0, -1.0)
    z[2, 2] = -10.0
    t = viewshed.Terrain(z, gt, curvature=False)
    assert abs(t.hiding_height([(1.9, 1.1, 0.0)])[1, 1] - 1.6) <= 1e-9       # the watcher's own cell can be hidden
    assert t.hiding_height([(1.5, 1.5, 0.0)])[1, 1] == 0.0                    # but not from exactly on its centre
    assert (t.hiding_height([]) == np.inf).all()
    both = np.minimum(t.hiding_height([(0.5, 0.5)]), t.hiding_height([(2.2, 2.7, 3.0)]))
    assert np.array_equal(t.hiding_height([(0.5, 0.5), (2.2, 2.7, 3.0)]), both)
    for bad in ([(0.5, 0.5, -1.0)], [(0.5, 0.5, np.nan)], [(9.0, 9.0)]):
        with pytest.raises(ValueError, match="observer 1"):
            t.hiding_height([(0.5, 0.5)] + bad)
    with pytest.raises(ValueError, match="mode"):
        t.hiding_height([(0.5, 0.5)], mode="fast")


@pytest.mark.parametrize("seed", range(60))
def test_agrees_with_viewshed_on_grid_lines_beside_no_data(seed):
    rng = np.random.default_rng(seed)
    n, m = 9, 11
    z = rng.integers(0, 4, (n, m)) * 1.0
    z[rng.random((n, m)) < 0.25] = np.nan
    t = viewshed.Terrain(z, (0.0, 1.0, 0.0, float(n), 0.0, -1.0), curvature=False)
    for _ in range(30):
        c, r = int(rng.integers(m)) + 0.5, int(rng.integers(n)) + 0.5
        at = [(c, r), (c, float(rng.uniform(0.6, n - 0.6))), (float(rng.uniform(0.6, m - 0.6)), r)][rng.integers(3)]
        eye = float(rng.choice([0.0, 0.5, 2.0]))
        try:
            h = t.hiding_height([(*at, eye)])
        except ValueError:
            with pytest.raises(ValueError):
                t.viewshed(at, height=eye)
            continue
        for target in (0.0, 0.3, 1.1, 2.7, 6.0):
            seen = t.viewshed(at, height=eye, target_height=target)
            sure = ~(np.abs(h - target) <= 1e-8) & ~np.isnan(z)
            assert np.array_equal(seen[sure], (h <= target)[sure]), (at, eye, target, np.argwhere((seen != (h <= target)) & sure).tolist())
