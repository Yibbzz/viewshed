"""min_distance, azimuth and elevation limits: both surfaces must equal their oracle with
the same limits (limits_oracle.py, plain Fractions) on every cell."""

import math
import sys
from fractions import Fraction as F
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from conformance import limits_oracle as lo, oracle, oracle_fast, oracle_rviewshed as orv  # noqa: E402
from conformance.adapters import PythonBindings  # noqa: E402

PY = PythonBindings()
needs_bindings = pytest.mark.skipif(not PY.available(),
                                    reason="viewshed bindings not built (maturin develop in python/)")
FAST = oracle_fast.fastest()
NEXT = math.nextafter

AZIMUTHS = [
    (0, 90), (90, 180), (180, 270), (270, 360), (45, 135), (315, 45), (330, 30), (-30, 30),
    (90, 90), (45, 45), (225, 225), (0, 0), (360, 0), (30, -330),                 # one direction
    (0, 360), (-180, 180), (10, 400),                                             # everything
    (90, 0), (45, 315), (135, 45), (30, 330), (270, 180), (100, 80),              # reflex
    (0, 180), (180, 0), (45, 225), (90, 270), (10, 190), (77, 257), (200, 20),    # half planes
    (44, 46), (89.5, 90), (0, 0.5), (359.5, 0), (45, 45.25), (134.75, 135),       # narrow
    (45, NEXT(45, 90)), (NEXT(45, 0), 45), (NEXT(45, 90), 45), (45, NEXT(45, 0)),  # ulps apart
    (NEXT(90, 0), NEXT(90, 180)), (NEXT(90, 180), NEXT(90, 0)), (0, NEXT(360, 0)),
    (NEXT(0, 1), 0), (0, NEXT(0, 1)), (-1e-20, 1e-20), (1e-20, 360.0), (1e-20, -1e-20),
    (180, NEXT(0, 1)), (100, NEXT(280, 0)), (100, NEXT(280, 360)), (NEXT(30, 90), 30),
    (30, NEXT(30, 90)), (-1e6, 1e6), (725, 810), (1e15, 1e15 + 90),
]
ELEVATIONS = [
    (-45, 45), (45, 45), (-45, -45), (0, 0), (0, 90), (-90, 0), (-90, 90), (-45, 0),
    (90, 90), (-90, -90), (0, 45), (-90, -45), (45, 90), (-20, 10), (-89.99, 89.99),
    (NEXT(45, 0), NEXT(45, 90)), (NEXT(45, 90), 90), (-90, NEXT(-45, -90)), (NEXT(0, 1), 90),
]


def scene(k, rng):
    """Integer heights, so eye-to-target angles of 0 and +-45 degrees are common, every
    sign of the geotransform's steps, holes, observers on and off cell centres."""
    n, m = (int(v) for v in rng.integers(7, 18, 2))
    res = [1.0, 2.0, 0.5, 0.3, 30.0][k % 5]
    if k % 4 == 3:
        z = rng.normal(0, 2 * res, (n, m)).cumsum(0)
    else:
        z = np.round(rng.normal(0, 1.5, (n, m)).cumsum(1) / 2) * res
    if k % 3 == 1:
        z[rng.random((n, m)) < 0.12] = np.nan
    r, c = int(rng.integers(1, n - 1)), int(rng.integers(1, m - 1))
    z[r - 1:r + 2, c - 1:c + 2] = np.where(np.isnan(z[r - 1:r + 2, c - 1:c + 2]), 0.0,
                                           z[r - 1:r + 2, c - 1:c + 2])
    sx, sy = [(1, -1), (1, 1), (-1, -1), (1, -1), (-1, 1)][(k // 2) % 5]
    x0, y0 = [(0.0, 64.0), (431007.37, 5400123.61)][(k // 3) % 2]
    gt = (x0, sx * res, 0.0, y0, 0.0, sy * res)
    fx, fy = [(0.5, 0.5), (0.5, 0.5), (0.0, 0.0), (0.5, 0.0), tuple(rng.uniform(0.01, 0.99, 2)),
              (0.5 + 1e-12, 0.5)][(k // 2) % 6]
    obs = (gt[0] + (c + fx) * gt[1], gt[3] + (r + fy) * gt[5])
    oh, th = [(1.0, 0.0), (0.0, 0.0), (2.0, 1.0), (1.6, 0.0)][k % 4]
    # drop factors 2^-k on half the curved scenes, so ties survive the curvature
    curve = [dict(curvature=False), dict(curvature=True, refraction=0.0, earth_radius=8.0 * res),
             dict(curvature=True, refraction=0.13, earth_radius=40.0 * res)][(k // 2) % 3]
    return z, gt, obs, oh * res if k % 4 != 3 else oh, th * res, res, curve


def jobs(n_jobs=200, seed=61):
    rng = np.random.default_rng(seed)
    for k in range(n_jobs):
        z, gt, obs, oh, th, res, curve = scene(k, rng)
        lim = {}
        what = k % 4
        if what in (0, 3):
            lim["azimuth"] = AZIMUTHS[(k // 2) % len(AZIMUTHS)] if k % 8 != 7 else \
                tuple(float(v) for v in rng.uniform(-400, 400, 2))
        if what in (1, 3):
            lim["elevation"] = ELEVATIONS[(k // 4) % len(ELEVATIONS)] if k % 5 else \
                tuple(sorted(float(v) for v in rng.uniform(-60, 60, 2)))
        if what in (2, 3):
            # on the distances cells can have: lattice ones, 3-4-5 and sqrt(2) ones
            lim["min_distance"] = [5 * res, 3 * res, math.sqrt(2) * res, 1e-9, math.sqrt(5) * res,
                                   math.sqrt(0.5) * res][(k // 4) % 6]
        md = None if k % 6 else 6 * res
        yield k, z, gt, obs, oh, th, md, curve, lim


JOBS = list(jobs())
ids = lambda j: f"job{j[0]}"  # noqa: E731


def rust(job, surface, **over):
    from conformance import functions
    _, z, gt, obs, oh, th, md, curve, lim = job
    return functions.viewshed(z, gt, obs, oh, th, md, surface=surface,
                             **dict(dict(refraction=0.13), **curve), **dict(lim, **over))


@needs_bindings
@pytest.mark.parametrize("mode", ["rows", "horizon", "sector", "sector4"])
@pytest.mark.parametrize("job", JOBS, ids=ids)
def test_bilinear_equals_oracle(job, mode, monkeypatch):
    monkeypatch.setenv("VIEWSHED_MODE", "sector" if mode == "sector4" else mode)
    if mode.startswith("sector"):
        monkeypatch.setenv("VIEWSHED_CHECK", "1")
    if mode == "sector4":
        monkeypatch.setenv("VIEWSHED_SECN", "4")
    _, z, gt, obs, oh, th, md, curve, lim = job
    kw = {"clearance": False} if FAST is not oracle else {}
    want = FAST.viewshed(z, gt, obs, oh, th, md, **curve, **lim, **kw)[0]
    got = rust(job, "bilinear")
    assert (got == want).all(), np.argwhere(got != want)[:5].tolist()


@needs_bindings
@pytest.mark.parametrize("job", JOBS, ids=ids)
def test_rviewshed_equals_oracle(job):
    _, z, gt, obs, oh, th, md, curve, lim = job
    want = orv.viewshed(z, gt, obs, oh, th, md, **curve, **lim)
    got = rust(job, "rviewshed")
    assert (got == want).all(), np.argwhere(got != want)[:5].tolist()


def flat(n, sy=-1, sx=1):
    return np.zeros((n, n)), (0.0 if sx > 0 else float(n), float(sx), 0.0,
                              float(n) if sy < 0 else 0.0, 0.0, float(sy))


@needs_bindings
@pytest.mark.parametrize("surface", ["rviewshed", "bilinear"])
@pytest.mark.parametrize("az", AZIMUTHS, ids=str)
@pytest.mark.parametrize("sx, sy", [(1, -1), (1, 1), (-1, -1), (-1, 1)])
@pytest.mark.parametrize("off", [(0.0, 0.0), (0.25, -0.375)])
def test_every_azimuth_on_flat_ground(surface, az, sx, sy, off):
    z, gt = flat(13, sy, sx)
    obs = (6.5 + off[0], 6.5 + off[1])
    from conformance import functions
    got = functions.viewshed(z, gt, obs, 2.0, azimuth=az, curvature=False, surface=surface)
    want = (oracle.viewshed(z, gt, obs, 2.0, azimuth=az)[0] if surface == "bilinear"
            else orv.viewshed(z, gt, obs, 2.0, azimuth=az))
    assert (got == want).all(), np.argwhere(got != want)[:5].tolist()


@needs_bindings
@pytest.mark.parametrize("surface", ["rviewshed", "bilinear"])
@pytest.mark.parametrize("el", ELEVATIONS, ids=str)
@pytest.mark.parametrize("curve", [dict(curvature=False),
                                   dict(curvature=True, refraction=0.0, earth_radius=8.0)], ids=str)
def test_every_elevation_on_tied_terrain(surface, el, curve):
    """Every target is the eye's height, or exactly 45 degrees up or down from it, or one
    step off, at its own distance (a cone or a plane around the observer), on the axes and
    on 3-4-5 triangles; targets 100 units up, so nothing blocks them."""
    from conformance import functions
    rr, cc = np.mgrid[0:15, 0:15] - 7
    d = np.sqrt(rr * rr + cc * cc)
    gt = (0.0, 1.0, 0.0, 15.0, 0.0, -1.0)
    kd = (d * d / 16 if curve["curvature"] else 0)
    for steep in (-1, 0, 1):
        for step in (-2.0 ** -40, 0.0, 2.0 ** -40):
            z = steep * d + kd + step * (d > 0)
            z = np.where((d == np.round(d)) | (d < 2), z, np.nan)  # exact ties, ground underfoot
            # the target is z + 100 - drop, the eye z[7, 7] + 100 = 100
            args = (z, gt, (7.5, 7.5), 100.0, 100.0)
            got = functions.viewshed(*args, elevation=el, surface=surface, **curve)
            want = (oracle.viewshed(*args, elevation=el, **curve)[0] if surface == "bilinear"
                    else orv.viewshed(*args, elevation=el, **curve))
            assert (got == want).all(), (steep, step, np.argwhere(got != want)[:5].tolist())


# --- the oracle itself, against answers worked out by hand -------------------------

def offsets(n=13, sy=-1):
    return [(c - 6, (r - 6) * sy, r, c) for r in range(n) for c in range(n)]


@pytest.mark.parametrize("sy", [-1, 1])
@pytest.mark.parametrize("az, rule", [
    ((0, 90), lambda e, n: e >= 0 and n >= 0),
    ((315, 45), lambda e, n: n >= abs(e)),
    ((45, 315), lambda e, n: n <= abs(e)),
    ((90, 0), lambda e, n: e <= 0 or n <= 0),
    ((45, 45), lambda e, n: e == n and e > 0),
    ((225, 225), lambda e, n: e == n and e < 0),
    ((0, 180), lambda e, n: e >= 0),
    ((45, 225), lambda e, n: e >= n),
    ((0, 360), lambda e, n: True),
    ((360, 0), lambda e, n: e == 0 and n > 0),
], ids=str)
def test_oracle_sectors_by_hand(az, rule, sy):
    z, gt = flat(13, sy)
    m = lo.mask(z, gt, F(6), F(6), F(1), 0.0, 0.0, 0.0, az, None, snapped=False)
    for e, n, r, c in offsets(13, sy):
        assert m[r, c] == ((e, n) == (0, 0) or rule(e, n)), (e, n)


def test_oracle_elevation_and_min_distance_by_hand():
    # eye at 0; heights equal to the distance on the axes: exactly 45 degrees up
    rr, cc = np.mgrid[0:13, 0:13] - 6
    z = np.maximum(abs(rr), abs(cc)).astype(float)
    gt = (0.0, 1.0, 0.0, 13.0, 0.0, -1.0)
    run = lambda el, d=0.0: lo.mask(z, gt, F(6), F(6), F(0), 0.0, 0.0, d, None, el, False)  # noqa: E731
    axis = (rr == 0) ^ (cc == 0)
    own = (rr == 0) & (cc == 0)
    assert (run((45, 45)) == (axis | own)).all()
    assert (run((45, 90)) == (axis | own)).all()
    assert run((-90, 45)).all()
    assert (run((-90, 44.9)) == ~axis | own)[axis | own].all() and not run((-90, 44.9))[axis].any()
    assert (run((-45, -45)) == own).all()
    assert (run((90, 90)) == own).all() and (run((-90, -90)) == own).all()
    assert (run(None, 5.0) == (rr * rr + cc * cc >= 25)).all()
    assert not run((45, 45), 1e-300)[6, 6]


def test_the_jobs_really_hit_the_limits():
    """Cells exactly on an azimuth edge, on an elevation limit and at min_distance."""
    on_edge = on_angle = on_dist = 0
    for _, z, gt, obs, oh, th, _, curve, lim in JOBS:
        ground = oracle._ground_exact(z, gt, *obs)
        u = (F(obs[0]) - F(gt[0])) / F(gt[1]) - F(1, 2)
        v = (F(obs[1]) - F(gt[3])) / F(gt[5]) - F(1, 2)
        drop = oracle.drop_factor(**dict(dict(refraction=0.13, earth_radius=6371008.8), **curve))
        for r, c in np.ndindex(*z.shape):
            du, dv = (c - u) * (1 if gt[1] > 0 else -1), (r - v) * (1 if gt[5] > 0 else -1)
            if math.isnan(z[r, c]) or (du, dv) == (0, 0):
                continue
            d2 = (du * du + dv * dv) * F(gt[1]) ** 2
            if "azimuth" in lim:
                on_edge += any(lo._turn(lo.direction(a), (du, dv))[1] == 0 for a in lim["azimuth"])
            if "elevation" in lim:
                dz = F(z[r, c]) + F(th) - F(drop) * d2 - ground - F(oh)
                on_angle += any(abs(a) != 90 and lo._steepness(dz, d2) == lo._steepness(lo._tangent(a), F(1))
                                for a in lim["elevation"])
            if "min_distance" in lim:
                on_dist += d2 == F(lim["min_distance"]) ** 2
    assert on_edge > 200 and on_angle > 50 and on_dist > 20, (on_edge, on_angle, on_dist)


@needs_bindings
@pytest.mark.parametrize("surface", ["rviewshed", "bilinear"])
def test_large_raster_limits_only_filter(surface):
    """The crate's large-raster path (sectors without targets are skipped): the limited
    result is the unlimited one and the oracle's mask."""
    from conformance import functions
    rng = np.random.default_rng(9)
    n = 257
    z = np.round(rng.normal(0, 1, (n, n)).cumsum(0).cumsum(1) * 0.05 + rng.normal(0, 1, (n, n)), 1)
    z[rng.random((n, n)) < 0.01] = np.nan
    z[120:124, 130:134] = 5.0
    gt = (0.0, 1.0, 0.0, float(n), 0.0, -1.0)
    obs = (131.5, n - 121.5)
    kw = dict(curvature=True, refraction=0.13, earth_radius=1e5)
    full = functions.viewshed(z, gt, obs, 20.0, surface=surface, **kw)
    assert 0.05 < full.mean() < 0.95
    drop = oracle.drop_factor(**kw)
    for lim in [dict(azimuth=(45, 30)), dict(azimuth=(200, 290), elevation=(-20, -1)),
                dict(azimuth=(359, 1)), dict(min_distance=50.0)]:
        a = dict(dict(min_distance=0.0, azimuth=None, elevation=None), **lim)
        if surface == "bilinear":
            m = lo.bilinear_mask(z, gt, obs, oracle._ground_exact(z, gt, *obs), 20.0, 0.0, drop, **a)
        else:
            m = lo.rviewshed_mask(z, gt, 121, 131, 20.0, 0.0, drop, **a)
        got = functions.viewshed(z, gt, obs, 20.0, surface=surface, **kw, **lim)
        assert (got == (full & m)).all() and got.any(), lim


@needs_bindings
@pytest.mark.parametrize("surface", ["bilinear"])
def test_cumulative_and_index_take_min_distance(surface):
    from conformance import functions
    z, gt = flat(9)
    z[4, 2] = 3.0
    obs = [(1.5, 1.5), (4.5, 4.5), (7.5, 2.5)]
    kw = dict(min_distance=3.0, surface=surface, curvature=False)
    want = sum(functions.viewshed(z, gt, o, **kw).astype(np.uint32) for o in obs)
    assert (functions.cumulative(z, gt, obs, **kw) == want).all()
    allobs = [(c + 0.5, 8.5 - r) for r in range(0, 9, 4) for c in range(0, 9, 4)]
    want = functions.cumulative(z, gt, allobs, **kw) / 9
    assert (functions.visibility_index(z, gt, stride=4, **kw) == want).all()


@pytest.mark.parametrize("surface", ["bilinear"])
@pytest.mark.parametrize("max_distance", [2.5, 6.0, 12.0])
def test_windowed_sums_take_min_distance(surface, max_distance):
    from conformance import functions
    z = np.random.default_rng(5).integers(0, 4, (40, 37)).astype(float)
    gt = (1e5, 1.0, 0.0, 4e6, 0.0, -1.0)
    obs = [(1e5 + 37 * a, 4e6 - 40 * b) for a, b in np.random.default_rng(6).uniform(0.001, 0.999, (25, 2))]
    obs += [(1e5 + 4.5, 4e6 - 8.5), (1e5 + 36.5, 4e6 - 39.5)]
    for lo in (0.5, 1.0, 2.0, 5.0, 20.0):
        kw = dict(min_distance=lo, max_distance=max_distance, surface=surface)
        want = sum(functions.viewshed(z, gt, o, **kw).astype(np.uint32) for o in obs)
        assert (functions.cumulative(z, gt, obs, **kw) == want).all()
