"""A sightline exactly along a line of cell centres, with no data on one side: the surface there is the
other side's, whichever that is, in every function, so nothing depends on how the raster is stored."""
import numpy as np
import pytest
from conformance import functions

from conformance import fresnel_oracle as fo, oracle, oracle_numba as nb


def turned(z):
    """The raster stored other ways round: (z, transform, the map point of (column, row) in the first)."""
    R, C = z.shape
    yield z, (0.0, 1.0, 0.0, float(R), 0.0, -1.0), lambda c, r: (c + 0.5, R - r - 0.5), lambda a: a
    yield z[::-1], (0.0, 1.0, 0.0, 0.0, 0.0, 1.0), lambda c, r: (c + 0.5, R - r - 0.5), lambda a: a[::-1]
    yield z[:, ::-1], (float(C), -1.0, 0.0, float(R), 0.0, -1.0), lambda c, r: (c + 0.5, R - r - 0.5), lambda a: a[:, ::-1]
    yield z[::-1, ::-1], (float(C), -1.0, 0.0, 0.0, 0.0, 1.0), lambda c, r: (c + 0.5, R - r - 0.5), lambda a: a[::-1, ::-1]
    yield z.T, (float(R), -1.0, 0.0, 0.0, 0.0, 1.0), lambda c, r: (R - r - 0.5, c + 0.5), lambda a: a.T


@pytest.mark.parametrize("side", [1, 3])
def test_a_wall_blocks_in_every_function(side):
    z = np.zeros((5, 12))
    z[2, 6] = 3.0
    z[side] = np.nan
    for t, gt, at, back in turned(z):
        t, (a, b) = t.copy(), (at(3, 2), at(9, 2))
        east = np.degrees(np.arctan2(b[0] - a[0], b[1] - a[1])) % 360
        assert not back(functions.viewshed(t, gt, a, observer_height=0.5, surface="bilinear", curvature=False))[2, 9]
        assert not back(functions.reverse_viewshed(t, gt, b, observer_height=0.5, surface="bilinear", curvature=False))[2, 3]
        assert not functions.intervisible(t, gt, (*a, 0.5), (*b, 0.0), curvature=False)
        assert functions.fresnel_clearance(t, gt, (*a, 0.5), (*b, 0.1), 1e9, curvature=False) < 0
        assert abs(back(functions.horizon_map(t, gt, east, curvature=False))[2, 3] - 45) < 1e-6
        assert not back(functions.shadow(t, gt, azimuth=east, elevation=20.0, curvature=False))[2, 3]


@pytest.mark.parametrize("seed", range(40))
@pytest.mark.parametrize("mode", ["auto", "horizon", "sector"])
def test_random_holes(seed, mode, monkeypatch):
    if mode != "auto":
        monkeypatch.setenv("VIEWSHED_MODE", mode)
    rng = np.random.default_rng(seed)
    z = rng.integers(0, 4, (9, 11)) * 1.0
    z[rng.random(z.shape) < 0.3] = np.nan
    if seed % 4 == 0:
        z = np.full((9, 11), np.nan)
        z[3:6] = rng.integers(0, 4, (3, 11))
        z[rng.random(z.shape) < 0.15] = np.nan
    ok = np.argwhere(~np.isnan(z))
    for _ in range(6):
        r, c = (int(v) for v in ok[rng.integers(len(ok))])
        u, v = [(c, r), (c, r + rng.uniform(-0.4, 0.4)), (c + rng.uniform(-0.4, 0.4), r)][rng.integers(3)]
        oh, th = float(rng.choice([0.0, 0.5, 3.0])), float(rng.choice([0.0, 1.0]))
        curv = dict(curvature=bool(rng.integers(2)), earth_radius=60.0)
        first = None
        for t, gt, at, back in turned(z):
            t, p = np.ascontiguousarray(t), at(u, v)
            try:
                want = nb.viewshed(t, gt, p, oh, th, None, clearance=False, **curv)[0]
            except ValueError:
                with pytest.raises(ValueError):
                    functions.viewshed(t, gt, p, observer_height=oh, target_height=th, surface="bilinear", **curv)
                break
            got = functions.viewshed(t, gt, p, observer_height=oh, target_height=th, surface="bilinear", **curv)
            assert np.array_equal(got, want), (seed, (u, v), np.argwhere(got != want).tolist())
            for d in (2.5, 5.0):
                part = functions.cumulative(t, gt, [(*p, oh)], target_height=th, max_distance=d, surface="bilinear", **curv)
                assert np.array_equal(part == 1, functions.viewshed(t, gt, p, observer_height=oh, target_height=th, max_distance=d, surface="bilinear", **curv))
            # stored another way round, the same answer (up to the rounding of p)
            if u == c and v == r:
                first = back(got) if first is None else first
                assert np.array_equal(back(got), first)


@pytest.mark.parametrize("seed", range(40))
def test_links_along_lines(seed):
    rng = np.random.default_rng(seed)
    z = rng.integers(0, 4, (9, 11)) * 1.0
    z[rng.random(z.shape) < 0.3] = np.nan
    for _ in range(12):
        r, (c0, c1) = int(rng.integers(9)), rng.choice(11, 2, replace=False)
        ha, hb = (float(v) for v in rng.uniform(0.1, 4, 2))
        ends = [(float(c0) + rng.choice([0, 0.3]), r), (float(c1), r)]
        for t, gt, at, _back in turned(z):
            t, a, b = np.ascontiguousarray(t), (*at(*ends[0]), ha), (*at(*ends[1]), hb)
            try:
                want = oracle.line_of_sight(t, gt, a, b, curvature=True, earth_radius=60.0)
            except ValueError:
                with pytest.raises(ValueError):
                    functions.intervisible(t, gt, a, b, earth_radius=60.0)
                continue
            assert functions.intervisible(t, gt, a, b, earth_radius=60.0) == want, (seed, a, b)
            rho = fo.fresnel_clearance(t, gt, a, b, 1e9, curvature=True, earth_radius=60.0)[2]
            got = functions.fresnel_clearance(t, gt, a, b, 1e9, earth_radius=60.0)
            assert got == rho or abs(got - rho) <= 1e-9 + 1e-12 * abs(rho), (seed, a, b, got, rho)
