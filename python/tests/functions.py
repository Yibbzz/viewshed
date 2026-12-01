"""Test helper: one call per question, dem and transform first, on viewshed.Terrain (the package had
functions like these up to 0.5). surface="rviewshed" is viewshed.rviewshed; the rest is bilinear."""
import viewshed as _v

Cancelled = _v.Cancelled


def _terrain(dem, transform, kw):
    return _v.Terrain(dem, transform, **{k: kw.pop(k) for k in ("curvature", "refraction", "earth_radius") if k in kw})


def _bilinear(kw):
    assert kw.pop("surface", "bilinear") == "bilinear"


def viewshed(dem, transform, observer, observer_height=1.6, target_height=0.0, max_distance=None, surface="rviewshed", **kw):
    if surface == "rviewshed":
        return _v.rviewshed(dem, transform, observer, observer_height, target_height, max_distance, **kw)
    assert surface == "bilinear"
    t = _terrain(dem, transform, kw)
    return t.viewshed(observer, observer_height, target_height, max_distance, **kw)


def reverse_viewshed(dem, transform, target, target_height=0.0, observer_height=1.6, **kw):
    _bilinear(kw)
    return _terrain(dem, transform, kw).reverse_viewshed(target, target_height, observer_height, **kw)


def cumulative(dem, transform, observers, observer_height=1.6, **kw):
    _bilinear(kw)
    return _terrain(dem, transform, kw).cumulative(observers, observer_height, **kw)


def visibility_index(dem, transform, stride=10, observer_height=1.6, **kw):
    _bilinear(kw)
    return _terrain(dem, transform, kw).visibility_index(stride, observer_height, **kw)


def intervisible(dem, transform, a, b, **kw):
    return _terrain(dem, transform, kw).line_of_sight(a, b, **kw)


def horizon_map(dem, transform, azimuth, **kw):
    return _terrain(dem, transform, kw).horizon(azimuth, **kw)


def _method(name):
    def call(dem, transform, *args, **kw):
        return getattr(_terrain(dem, transform, kw), name)(*args, **kw)
    return call


ztv, shadow, sun_hours, sky_view_factor, openness, fresnel_clearance = map(
    _method, ["ztv", "shadow", "sun_hours", "sky_view_factor", "openness", "fresnel_clearance"])
