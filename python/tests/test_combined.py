"""Options that came in separately, together."""
import numpy as np
import pytest
import viewshed


@pytest.mark.parametrize("surface", ["rviewshed", "bilinear"])
def test_huge_distance_is_no_limit(surface):
    dem, gt = np.zeros((9, 9)), (0.0, 1.0, 0.0, 9.0, 0.0, -1.0)
    for d in (9.3e18, 1e300, float("inf")):
        assert viewshed.viewshed(dem, gt, (4.5, 4.5), max_distance=d, surface=surface).all()


@pytest.mark.parametrize("surface", ["rviewshed", "bilinear"])
def test_crop_with_limits(surface):
    dem = np.random.default_rng(2).normal(0, 1, (30, 41))
    gt = (500.0, 10.0, 0.0, 900.0, 0.0, -10.0)
    kw = dict(surface=surface, max_distance=80.0, min_distance=25.0, azimuth=(330, 80),
              elevation=(-30, 2), observer_height=9.0)
    full = viewshed.viewshed(dem, gt, (705.0, 765.0), **kw)
    part, window = viewshed.viewshed(dem, gt, (705.0, 765.0), crop=True, **kw)
    assert np.array_equal(part, full[window]) and part.sum() == full.sum() > 0


@pytest.mark.parametrize("stride", [1, 3])
def test_visibility_index_beside_no_data(stride):
    z = np.random.default_rng(1).integers(0, 3, (25, 25)).astype(float)
    z[7, 11] = np.nan
    z[12, 3:6] = np.nan
    z[14, 3:6] = z[13, 3] = z[13, 5] = np.nan           # a cell on its own
    vi = viewshed.visibility_index(z, (0.0, 0.1, 0.0, 5.0, 0.0, -0.1), stride=stride, surface="bilinear")
    assert np.array_equal(np.isnan(vi), np.isnan(z))
    assert vi[13, 4] > 0


@pytest.mark.parametrize("h", [np.inf, -np.inf])
def test_infinite_heights_are_errors(h):
    z = np.zeros((9, 9))
    z[2, 3] = h
    gt = (0.0, 1.0, 0.0, 9.0, 0.0, -1.0)
    a, b = (4.5, 4.5, 1.0), (6.5, 6.5, 1.0)
    for call in (lambda: viewshed.viewshed(z, gt, a[:2]), lambda: viewshed.horizon_map(z, gt, 30.0),
                 lambda: viewshed.shadow(z, gt, azimuth=30.0, elevation=5.0), lambda: viewshed.intervisible(z, gt, a, b),
                 lambda: viewshed.fresnel_clearance(z, gt, a, b, 1e9), lambda: viewshed.sky_view_factor(z, gt),
                 lambda: viewshed.cumulative(z, gt, [a]), lambda: viewshed.ztv(z, gt, [a])):
        with pytest.raises(ValueError, match="row 2, column 3 is infinite"):
            call()


@pytest.mark.parametrize("kw", [dict(refraction=np.nan), dict(refraction=np.inf), dict(earth_radius=np.nan), dict(earth_radius=0.0)])
@pytest.mark.parametrize("surface", ["rviewshed", "bilinear"])
def test_curvature_that_is_not_a_number_is_an_error(kw, surface):
    z, gt = np.zeros((9, 9)), (0.0, 1.0, 0.0, 9.0, 0.0, -1.0)
    a, b = (4.5, 4.5, 1.0), (6.5, 6.5, 1.0)
    s = dict(surface=surface)
    calls = [lambda k: viewshed.viewshed(z, gt, a[:2], **s, **k), lambda k: viewshed.reverse_viewshed(z, gt, a[:2], **s, **k),
             lambda k: viewshed.cumulative(z, gt, [a], **s, **k), lambda k: viewshed.visibility_index(z, gt, stride=4, **s, **k),
             lambda k: viewshed.ztv(z, gt, [a], **k), lambda k: viewshed.ztv(z, gt, [a], method="reciprocal", **k),
             lambda k: viewshed.intervisible(z, gt, a, b, **k), lambda k: viewshed.fresnel_clearance(z, gt, a, b, 1e9, **k),
             lambda k: viewshed.horizon_map(z, gt, 30.0, **k), lambda k: viewshed.sky_view_factor(z, gt, azimuths=4, **k),
             lambda k: viewshed.shadow(z, gt, azimuth=30.0, elevation=5.0, **k)]
    for call in calls:
        with pytest.raises(ValueError, match="curvature"):
            call(kw)
        call(dict(kw, curvature=False))                   # not used then
        call(dict(earth_radius=np.inf))                   # a flat earth
