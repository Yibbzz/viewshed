"""The rest of viewshed.Terrain: every method gives the answer of the 0.5 function it replaces (recorded.py)."""
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
import functions
import viewshed

from recorded import f, thin

EARTH = dict(curvature=True, refraction=0.2, earth_radius=5e4)
ROWS, COLS = 48, 57
GT = (100.0, 2.0, 0.0, 900.0, 0.0, -2.0)


def hills(seed, holes=0.02):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:ROWS, :COLS]
    z = sum(a * np.sin(x * fx + p) * np.cos(y * fy + q)
            for a, fx, fy, p, q in zip([9, 5, 2, 1], *rng.uniform(0.02, 0.35, (2, 4)), *rng.uniform(0, 6, (2, 4))))
    z = np.round(z * 1024) / 1024     # the same on every platform (sines differ in the last bits)
    z[rng.random(z.shape) < holes] = np.nan
    z[18:30, 20:40] = np.where(np.isnan(z[18:30, 20:40]), 0.0, z[18:30, 20:40])
    return z


POINTS = [(152.3, 851.1), (161.0, 855.0), (170.7, 849.9)]
TALL = [(x, y, h) for (x, y), h in zip(POINTS, (3.0, 6.0, 1.5))]


@pytest.fixture(scope="module")
def z():
    return hills(1)


@pytest.fixture(params=[EARTH, dict(curvature=False)], ids=["curved", "flat"], scope="module")
def earth(request):
    return request.param


@pytest.fixture(scope="module")
def t(z, earth):
    return viewshed.Terrain(z, GT, **earth)


def same(got, want):
    got = thin(got)
    assert got.dtype == want.dtype and got.shape == want.shape
    if got.dtype.kind == "f":           # the last digits of sines and arctangents depend on the platform
        np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12)
    else:
        np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("kw", [{}, dict(target_height=12.0, observer_height=2.0), dict(max_distance=31.0)])
def test_reverse_viewshed(z, t, earth, kw):
    same(t.reverse_viewshed(POINTS[0], **kw),
         f.reverse_viewshed(z, GT, POINTS[0], surface="bilinear", **earth, **kw))


@pytest.mark.parametrize("kw", [{}, dict(target_height=2.0, max_distance=40.0), dict(min_distance=9.0)])
def test_cumulative(z, t, earth, kw):
    for obs in (POINTS, TALL, []):
        same(t.cumulative(obs, height=4.0, **kw),
             f.cumulative(z, GT, obs, observer_height=4.0, surface="bilinear", **earth, **kw))


@pytest.mark.parametrize("kw", [{}, dict(target_height=2.0, max_distance=40.0), dict(min_distance=9.0)])
def test_visibility_index(z, t, earth, kw):
    same(t.visibility_index(9, height=2.5, **kw),
         f.visibility_index(z, GT, 9, observer_height=2.5, surface="bilinear", **earth, **kw))


def test_ztv_is_the_sum_of_exact_reverse_viewsheds(z, t, earth):
    for d in (None, 35.0):
        want = sum(f.reverse_viewshed(z, GT, p[:2], target_height=p[2], observer_height=2.0, max_distance=d,
                                             surface="bilinear", **earth).astype(np.uint32) for p in TALL)
        same(t.ztv(TALL, observer_height=2.0, max_distance=d), want)


@pytest.mark.parametrize("sun", [(90, 12), (213.7, 4.5), (315, 33)])
def test_shadow(z, t, earth, sun):
    same(t.shadow(*sun, target_height=1.0), f.shadow(z, GT, *sun, target_height=1.0, **earth))


@pytest.mark.parametrize("kw", [{}, dict(target_height=1.5), dict(max_distance=30.0)])
def test_horizon(z, t, earth, kw):
    for az in (0, 44, 211.3):   # (0.5 took 45 degrees from sin and cos: see test_diagonals_everywhere)
        same(t.horizon(az, **kw), f.horizon_map(z, GT, az, **earth, **kw))


# Recorded on Linux (0.6.2): horizons rounded to 1e-6 degrees and shadows at the four diagonals.
# Multiples of 45 degrees are exact diagonals, the same on every platform; with sin and cos they
# weren't, and where a ray runs through cell corners the answers differed by up to 121 degrees.
DIAGONALS = {
    ('curved', 45): ('3dbebbe88e8d3716', '1d48d2d76dbde170', '0904a6b24a4bfbf3', '65d32b1a2e9f8ff4'),
    ('curved', 135): ('765d11bf805ac4c8', '763f94e600f23632', '34dbf8ab518def25', '63f7f35f354dd438'),
    ('curved', 225): ('d9f98e64c19c0969', '357140ad319cb38f', 'b3439fafb9248566', 'dd10d75d39f24bb5'),
    ('curved', 315): ('ba28183fe18a2136', '0f840e20a8b6d855', 'e6c99e0ac2f1c304', '7f8214a20f8b3fe6'),
    ('flat', 45): ('12ed9ec90a6f9ecd', '11453242c0ec8498', '95f30017a7227ac2', 'f6a2b3ab46e90c7a'),
    ('flat', 135): ('33d66f806d6cebb4', '047441d5aba3fdf8', 'ecac674f4b2c9924', '63f7f35f354dd438'),
    ('flat', 225): ('82bf9e6e198ec892', 'df1d73fb5d68d426', '821625287206955c', '46eebc3acceb01d9'),
    ('flat', 315): ('1229d1255b573825', 'bef64e78bbc3faca', '5d350c78a13e41cc', 'bca2e7f586606f99'),
}


def _digest(a):
    import hashlib
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


@pytest.mark.parametrize("name,earth", [("curved", EARTH), ("flat", dict(curvature=False))])
def test_diagonals_everywhere(z, name, earth):
    t = viewshed.Terrain(z, GT, **earth)
    for az in (45, 135, 225, 315):
        got = tuple(_digest(np.round(t.horizon(az, **kw), 6)) for kw in ({}, dict(target_height=1.5), dict(max_distance=30.0)))
        assert got + (_digest(t.shadow(az, 7.0, target_height=1.0)),) == DIAGONALS[(name, az)], az


@pytest.mark.parametrize("kind", ["visible_sky", "isotropic"])
def test_sky_view_factor(z, t, earth, kind):
    for kw in ({}, dict(target_height=1.0, max_distance=30.0)):
        same(t.sky_view_factor(kind, azimuths=7, **kw), f.sky_view_factor(z, GT, kind, 7, **earth, **kw))


@pytest.mark.parametrize("kind", ["positive", "negative"])
def test_openness_ignores_the_earth_as_the_function_does(z, t, kind):
    for d in (None, 30.0):
        same(t.openness(kind, azimuths=7, max_distance=d), f.openness(z, GT, kind, 7, d))


def test_sun_hours(z, t, earth):
    noon = datetime(2026, 3, 1, 12, tzinfo=timezone.utc)
    kw = dict(step=timedelta(minutes=90), lat=51.0, lon=-2.0, grid_convergence=1.5, target_height=1.0)
    same(t.sun_hours(noon - timedelta(hours=5), noon + timedelta(hours=5), **kw),
         f.sun_hours(z, GT, noon - timedelta(hours=5), noon + timedelta(hours=5), **earth, **kw))
    with pytest.raises(ValueError, match="lat and lon"):
        t.sun_hours(noon, noon + timedelta(hours=1))


def test_line_of_sight_and_fresnel(z, t, earth):
    a, b = np.array(TALL), np.array(TALL)[::-1] + (4.3, 1.1, 2.0)
    same(t.line_of_sight(a, b), f.intervisible(z, GT, a, b, **earth))
    same(t.line_of_sight(TALL[0], b), f.intervisible(z, GT, TALL[0], b, **earth))
    one = t.line_of_sight(TALL[0], TALL[1])
    assert type(one) is bool and one == f.intervisible(z, GT, TALL[0], TALL[1], **earth)
    got = t.fresnel_clearance(a, b, 2.4e9, return_position=True)
    want = f.fresnel_clearance(z, GT, a, b, 2.4e9, return_position=True, **earth)
    same(got[0], want[0])
    same(got[1], want[1])
    assert type(t.fresnel_clearance(TALL[0], b[0], 2.4e9)) is float


NOON = datetime(2026, 3, 1, 12, tzinfo=timezone.utc)
CALLS = {
    "reverse_viewshed": lambda t, **k: t.reverse_viewshed(POINTS[0], **k),
    "cumulative": lambda t, **k: t.cumulative(POINTS, **k),
    "visibility_index": lambda t, **k: t.visibility_index(9, **k),
    "ztv": lambda t, **k: t.ztv(TALL, **k),
    "shadow": lambda t, **k: t.shadow(90, 10, **k),
    "horizon": lambda t, **k: t.horizon(90, **k),
    "sky_view_factor": lambda t, **k: t.sky_view_factor(azimuths=4, **k),
    "openness": lambda t, **k: t.openness(azimuths=4, **k),
    "sun_hours": lambda t, **k: t.sun_hours(NOON, NOON + timedelta(hours=1), lat=51, lon=0, **k),
    "fresnel_clearance": lambda t, **k: t.fresnel_clearance(TALL[0], TALL[1], 1e9, **k),
    "line_of_sight": lambda t, **k: t.line_of_sight(TALL[0], TALL[1], **k),
}


@pytest.mark.parametrize("name", CALLS)
def test_modes(name):
    t = viewshed.Terrain(hills(1), GT)
    CALLS[name](t, mode="exact")
    with pytest.raises(ValueError, match="mode"):
        CALLS[name](t, mode="fast")
    with pytest.raises(ValueError, match="mode must be"):
        CALLS[name](t, mode="quick")


@pytest.mark.parametrize("name", ["reverse_viewshed", "cumulative", "visibility_index", "shadow", "horizon", "sky_view_factor", "sun_hours"])
@pytest.mark.parametrize("bad", [-1.0, float("nan"), float("inf")])
def test_bad_heights(name, bad):
    with pytest.raises(ValueError):
        CALLS[name](viewshed.Terrain(hills(1), GT), target_height=bad)


def test_bad_input():
    t = viewshed.Terrain(hills(1), GT)
    for call in (lambda: t.cumulative([POINTS[0], (0.0, 0.0)]), lambda: t.cumulative([(1.0,)]),
                 lambda: t.cumulative([(152.0, 851.0, -1.0)]), lambda: t.visibility_index(0),
                 lambda: t.ztv([(152.0, 851.0)]), lambda: t.ztv([(152.0, 851.0, -2.0)]),
                 lambda: t.sky_view_factor("clear"), lambda: t.sky_view_factor(azimuths=0),
                 lambda: t.openness("both"), lambda: t.openness(azimuths=2.5), lambda: t.shadow(90, 0),
                 lambda: t.reverse_viewshed((0.0, 0.0)), lambda: t.fresnel_clearance(TALL[0], TALL[1], 0.0)):
        with pytest.raises(ValueError):
            call()


def test_progress_and_cancelling():
    t = viewshed.Terrain(hills(1), GT)
    for run, total in ((lambda p: t.cumulative(TALL, progress=p), 3), (lambda p: t.ztv(TALL, progress=p), 3)):
        seen = []
        run(lambda done, n: seen.append((done, n)))
        assert seen[-1] == (total, total)
        with pytest.raises(viewshed.Cancelled):
            run(lambda done, n: False)
    seen = []
    t.visibility_index(9, progress=lambda done, n: seen.append((done, n)))
    assert seen[-1][0] == seen[-1][1] > 0


def test_the_terrain_keeps_its_own_heights():
    z = hills(1)
    t = viewshed.Terrain(z, GT)
    want = t.horizon(45)
    z[:] = 0.0
    np.testing.assert_array_equal(t.horizon(45), want)


def test_float32_and_strided_input():
    z = hills(2)
    same(viewshed.Terrain(np.repeat(z, 2, axis=1)[:, ::2].astype("f4"), GT).horizon(30),
         f.horizon_map(z.astype("f4").astype("f8"), GT, 30))


INF_CALLS = {
    "viewshed": lambda z, s, **k: functions.viewshed(z, GT, POINTS[0], surface=s, **k),
    "rviewshed": lambda z, s, **k: viewshed.rviewshed(z, GT, POINTS[0], **k),
    "reverse_viewshed": lambda z, s, **k: functions.reverse_viewshed(z, GT, POINTS[0], surface=s, **k),
    "cumulative": lambda z, s, **k: functions.cumulative(z, GT, POINTS, surface=s, **k),
    "visibility_index": lambda z, s, **k: functions.visibility_index(z, GT, 9, surface=s, **k),
}


@pytest.mark.parametrize("name", INF_CALLS)
@pytest.mark.parametrize("surface", ["bilinear"])
@pytest.mark.parametrize("which", ["observer_height", "target_height"])
def test_the_functions_reject_infinite_heights(name, surface, which):
    """0.5.0 panicked (PanicException) on the bilinear surface."""
    with pytest.raises(ValueError, match="finite|>= 0"):
        INF_CALLS[name](hills(1), surface, **{which: float("inf")})


def test_an_infinite_observer_is_named():
    t = viewshed.Terrain(hills(1), GT)
    with pytest.raises(ValueError, match="observer 1"):
        t.cumulative([POINTS[0], (*POINTS[1], float("inf"))])
