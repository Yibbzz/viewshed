"""Fast, exact line-of-sight viewsheds.

    import viewshed
    seen = viewshed.viewshed(dem, transform, observer=(x, y))

`dem` is a 2-D NumPy array of surface heights (first row = top, NaN = no
data) and `transform` a GDAL-style geotransform (x0, cell width, 0, y0, 0,
-cell height). Cells must be square and the raster north-up. Heights and
distances are in the raster's units, which must be metres when `curvature`
is on.

The default surface model is the one GRASS `r.viewshed` uses, and results
match it cell for cell. The observer stands at the centre of its cell. Every
cell closer than a target is reduced to three height samples (its centre and
the two corners that bound it as seen from the observer, each corner
averaged from the four cells meeting there), and a target is hidden when a
closer cell's gradient, interpolated by angle in the target's direction, is
steeper. `surface="bilinear"` is exact line of sight on the bilinear surface instead.

`intervisible` answers exactly, for many pairs of points at once, whether each
pair can see each other (radio links).

`cumulative` counts, for every cell, how many of a list of observers see it, and
`visibility_index` how visible each cell is from observers spread over the raster.

`reverse_viewshed` turns the question round: from which cells can a target
(a mast top, a roof) be seen?

`shadow` gives exact cast shadows on the same bilinear surface for a sun at a
given azimuth and elevation, and `sun_hours` adds them up over a time range: hours
of direct sun per cell. `horizon_map` gives, for every cell, the exact elevation angle of
the skyline in one direction. `sky_view_factor` and `openness` aggregate exact horizons
over several directions to measure sky exposure and terrain openness.

Earth curvature and refraction are on by default: every point is lowered by
d^2 / (2 R) * (1 - refraction) at horizontal distance d, as in GRASS
`r.viewshed -c -r` and GDAL's curvature coefficient.

The work is done in Rust on all CPU cores, with the GIL released.
"""

import math
from collections import namedtuple
from datetime import datetime, timedelta

import numpy as np

from . import _viewshed, reference

__version__ = "0.5.0"
__all__ = ["Terrain", "viewshed", "reverse_viewshed", "intervisible", "fresnel_clearance", "cumulative", "visibility_index", "ztv", "shadow", "horizon_map", "sky_view_factor", "openness", "sun_hours", "sun_position", "Cancelled", "MEAN_EARTH_RADIUS", "reference"]

MEAN_EARTH_RADIUS = _viewshed.MEAN_EARTH_RADIUS
"""IUGG mean earth radius in metres, the default `earth_radius`. GRASS uses the
semi-major axis of its location's ellipsoid instead (6377563.396 for EPSG:27700)."""


Cancelled = _viewshed.Cancelled
"""Raised by `cumulative` and `visibility_index` when their `progress` callback returns
False (a RuntimeError)."""


def _progress(progress):
    if progress is not None and not callable(progress):
        raise TypeError("progress must be callable (or None)")
    return progress


def _dem(dem):
    dem = np.ascontiguousarray(dem, dtype=np.float64)
    if dem.ndim != 2:
        raise ValueError(f"dem must be a 2-D array, got {dem.ndim}-D")
    return dem


def _transform(transform):
    t = tuple(float(v) for v in transform)
    if len(t) != 6:
        raise ValueError("transform must have 6 numbers (a GDAL geotransform)")
    return t


def _distance(max_distance):
    if max_distance is None:
        return None
    if not max_distance > 0:
        raise ValueError("max_distance must be positive or None")
    return float(max_distance)


def _range(name, limits):
    if limits is None:
        return None
    try:
        low, high = (float(v) for v in limits)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be None or two numbers") from None
    return low, high


def _heights(*pairs):
    for name, value in pairs:
        if not (0 <= value < math.inf):
            raise ValueError(f"{name} must be finite and >= 0")


def _window(gt, shape, x, y, distance):
    """Slices holding every cell within distance of (x, y), with two cells to spare for
    rounding and for observers moved to their cell's centre."""
    if distance is None:
        return slice(0, shape[0]), slice(0, shape[1])
    det = gt[1] * gt[5] - gt[2] * gt[4]
    dx, dy = x - gt[0], y - gt[3]

    def side(u, v, n):
        at, r = (u * dx + v * dy) / det, distance * math.hypot(u, v) / abs(det) + 2
        return slice(math.floor(min(max(at - r, 0), n)), math.ceil(min(max(at + r, 0), n)))

    return side(-gt[4], gt[1], shape[0]), side(gt[5], -gt[2], shape[1])


def viewshed(dem, transform, observer, observer_height=1.6, target_height=0.0,
             max_distance=None, curvature=True, refraction=0.13,
             earth_radius=MEAN_EARTH_RADIUS, surface="rviewshed", min_distance=0.0,
             azimuth=None, elevation=None, crop=False):
    """Which cells can be seen from `observer` = (x, y)? A bool array shaped like `dem`.

    observer_height: eye height above the surface at the observer.
    target_height: height above each cell's surface that has to be visible.
    max_distance: cells farther than this are not visible (None = no limit).
    curvature, refraction, earth_radius: earth curvature correction (see module docs).
    surface: "rviewshed" (default, matches GRASS) or "bilinear" (exact bilinear line of sight).

    The field of view can be limited. These limits only filter the target cells (ground
    outside them still blocks), include their ends, and are decided exactly:
    min_distance: cells nearer than this are not visible.
    azimuth: None, or (start, end): only cells in the sector from start clockwise to end,
        degrees clockwise from grid north; it may wrap, e.g. (330, 30). end - start >= 360
        means every direction; otherwise start and end equal modulo 360 mean that single
        direction.
    elevation: None, or (low, high): only cells whose target point is seen from the eye at
        low to high degrees above the horizontal (curvature included), -90 <= low <= high
        <= 90. -90 and 90 don't limit their end.
    Directions and distances run from the observer (the centre of its cell for "rviewshed")
    to the cell's centre. At distance 0 there is no direction, so only min_distance applies.
    Cells count as exactly square, with the column width; for "rviewshed", min_distance is compared
    with the rounded distance (as max_distance is).

    crop: return (visible, window) instead: window is the (rows, columns) slices around every
        cell within max_distance, and visible is the full result's `[window]`.
    """
    _heights(("observer_height", observer_height), ("target_height", target_height))
    x, y = (float(v) for v in observer)
    azimuth, elevation = _range("azimuth", azimuth), _range("elevation", elevation)
    visible = _viewshed.viewshed(_dem(dem), _transform(transform), x, y, float(observer_height),
                                 float(target_height), _distance(max_distance), bool(curvature),
                                 float(refraction), float(earth_radius), str(surface),
                                 float(min_distance), azimuth, elevation)
    if not crop:
        return visible
    window = _window(_transform(transform), visible.shape, x, y, _distance(max_distance))
    return visible[window].copy(), window


def reverse_viewshed(dem, transform, target, target_height=0.0, observer_height=1.6,
                     max_distance=None, curvature=True, refraction=0.13,
                     earth_radius=MEAN_EARTH_RADIUS, surface="rviewshed"):
    """From which cells can `target` = (x, y) be seen? A bool array shaped like `dem`.

    target_height: the target's height above the surface at (x, y) (a mast, a roof).
    observer_height: eye height above the surface at every cell.
    max_distance, curvature, refraction, earth_radius, surface: as for `viewshed`.

    A cell is True when an observer standing there sees the target: for every cell,
    the same answer as `viewshed` from that cell, read at the target's cell.
    With surface="bilinear" this costs one exact viewshed (sightlines, the blocking
    rule and the curvature drop are the same in both directions, so it is a viewshed
    from the target with the two heights swapped); the target stays at its exact
    point. The default "rviewshed" model is not symmetric, so every cell looks at the
    target's cell centre in turn (as `ztv` does): exact for the model, but slower.
    No-data cells are False. There are no azimuth, elevation or min_distance limits here:
    they describe one observer's field of view, and every cell is an observer.
    """
    _heights(("target_height", target_height), ("observer_height", observer_height))
    x, y = (float(v) for v in target)
    try:
        return _viewshed.reverse_viewshed(_dem(dem), _transform(transform), x, y,
                                          float(observer_height), float(target_height),
                                          _distance(max_distance), bool(curvature),
                                          float(refraction), float(earth_radius), str(surface))
    except ValueError as e:
        msg = str(e).replace("the observer", "the target")
        raise ValueError(msg) from None


def _pairs(a, b):
    """Point pairs from a, b: one point (x, y, height) each, or arrays of shape (n, 3), with a
    single point broadcast against many. Returns (list of pairs, whether both were single)."""
    pa, pb = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    single = pa.ndim == 1 and pb.ndim == 1
    pa, pb = np.atleast_2d(pa), np.atleast_2d(pb)
    if pa.shape[1:] != (3,) or pb.shape[1:] != (3,):
        raise ValueError("points must be (x, y, height) or arrays of shape (n, 3)")
    if len(pa) != len(pb):
        if len(pa) == 1:
            pa = np.repeat(pa, len(pb), axis=0)
        elif len(pb) == 1:
            pb = np.repeat(pb, len(pa), axis=0)
        else:
            raise ValueError(f"a has {len(pa)} points and b has {len(pb)}")
    return [(tuple(p), tuple(q)) for p, q in zip(pa.tolist(), pb.tolist())], single


def intervisible(dem, transform, a, b, curvature=True, refraction=0.13,
                 earth_radius=MEAN_EARTH_RADIUS):
    """Can each point in `a` see the matching point in `b`? Exact line of sight.

    a, b: points (x, y, height above the surface), one point or an array of shape (n, 3)
        each (radio masts, sensors, ...). Points can be anywhere in the raster.
    curvature, refraction, earth_radius: as for `viewshed`.
    Returns a bool, or a bool array of length n.

    Exact on the bilinear surface (as `surface="bilinear"`): visible when the segment
    between the two points is nowhere strictly below the surface along a stretch of
    positive length. The answer doesn't depend on which point is `a`. Pairs are decided
    in parallel; a point outside the raster or over no-data raises ValueError naming its
    pair.
    """
    pairs, single = _pairs(a, b)
    seen = _viewshed.intervisible(_dem(dem), _transform(transform), pairs, bool(curvature),
                                  float(refraction), float(earth_radius))
    return bool(seen[0]) if single else seen


def fresnel_clearance(dem, transform, a, b, frequency, curvature=True, refraction=0.13,
                      earth_radius=MEAN_EARTH_RADIUS, return_position=False):
    """Fresnel clearance of radio links: the worst fraction of the first Fresnel zone left clear.

    a, b: link ends (x, y, height above the surface), one point or arrays of shape (n, 3)
        each, as for `intervisible`. Heights must be > 0. Map units must be metres.
    frequency: in Hz (e.g. 2.4e9).
    curvature, refraction, earth_radius: as for `viewshed`. The default refraction 0.13 is
        for light; radio planning usually takes k = 4/3, which is refraction=0.25
        (k = 1 / (1 - refraction)).
    return_position: also return t, where along the link (0 at a, 1 at b) the worst point is.

    Returns the ratio (a float, or an array of length n): the smallest value along the
    link of (vertical clearance between sightline and terrain) / (first Fresnel zone
    radius), with the zone radius sqrt(lambda d1 d2 / D). 1 = the first zone is clear,
    0.6 the usual planning target,
    0 grazing, below 0 the line itself is blocked; inf if there is no data under the link.
    The ITU-R P.526 diffraction parameter of the worst point is nu = -sqrt(2) * ratio.

    Exact on the bilinear surface (as `intervisible`), certified to within 1e-9 + 1e-12 |ratio|.
    """
    pairs, single = _pairs(a, b)
    ratio, t = _viewshed.fresnel_clearance(_dem(dem), _transform(transform), pairs, float(frequency),
                                           bool(curvature), float(refraction), float(earth_radius))
    if single:
        ratio, t = float(ratio[0]), float(t[0])
    return (ratio, t) if return_position else ratio


def _observers(observers, height):
    obs = []
    for i, p in enumerate(observers):
        p = [float(v) for v in p]
        if len(p) == 2:
            p.append(float(height))
        if len(p) != 3:
            raise ValueError(f"observer {i}: expected (x, y) or (x, y, height)")
        if not (0 <= p[2] < math.inf):
            raise ValueError(f"observer {i}: height must be finite and >= 0")
        obs.append(tuple(p))
    return obs


def cumulative(dem, transform, observers, observer_height=1.6, target_height=0.0,
               max_distance=None, curvature=True, refraction=0.13,
               earth_radius=MEAN_EARTH_RADIUS, surface="rviewshed",
               min_distance=0.0, progress=None):
    """For every cell, how many of `observers` can see it. A uint32 array shaped like `dem`.

    observers: (x, y) or (x, y, eye height above the surface) each, e.g. points along a
        walking route or a set of viewpoints; (x, y) points use `observer_height`.
    target_height, max_distance, curvature, refraction, earth_radius, surface,
    min_distance: as for `viewshed`.
    progress: None, or a function called as progress(done, total) while observers finish,
        on the calling thread. `done` increases from call to call and ends at `total`;
        values can be skipped (a slow callback doesn't slow the work down). If it returns
        False the run stops and raises `Cancelled`; if it raises, the run stops and the
        exception propagates. Don't modify `dem` from it.

    Exactly the sum of one `viewshed` per observer (so exact in the same sense), spread
    over all cores; the result doesn't depend on the number of cores. With a max_distance
    each observer only costs the window within it, in time and memory. No-data cells are
    0. A bad observer raises ValueError naming its index (the lowest, if several are bad).
    Ctrl-C stops the run (from the main thread); stopping waits for the observers in
    flight, at most one per core.
    """
    _heights(("observer_height", observer_height), ("target_height", target_height))
    obs = _observers(observers, observer_height)
    return _viewshed.cumulative(_dem(dem), _transform(transform), obs, float(target_height),
                                _distance(max_distance), bool(curvature), float(refraction),
                                float(earth_radius), str(surface), float(min_distance),
                                _progress(progress))


def visibility_index(dem, transform, stride=10, observer_height=1.6, target_height=0.0,
                     max_distance=None, curvature=True, refraction=0.13,
                     earth_radius=MEAN_EARTH_RADIUS, surface="rviewshed", min_distance=0.0,
                     progress=None):
    """How visible is each cell from the landscape around it? A float64 array shaped like
    `dem`: the fraction (0 to 1) of sample observers that can see the cell; NaN on no-data.

    The sample observers stand on every `stride`-th cell with data (rows and columns 0,
    stride, 2 stride, ...), `observer_height` above the surface. stride=1 makes every cell
    an observer (the "total viewshed"). The cost is one viewshed per observer, so on large
    rasters use a stride and a `max_distance` (cells beyond it count as not seen, so values
    near the raster's edge are lower).
    progress: as for `cumulative` (called with the number of sample observers).
    Other arguments as for `viewshed`. Exact: the sum of exact viewsheds.
    """
    _heights(("observer_height", observer_height), ("target_height", target_height))
    if int(stride) < 1:
        raise ValueError("stride must be at least 1")
    frac, _ = _viewshed.visibility_index(_dem(dem), _transform(transform), int(stride),
                                         float(observer_height), float(target_height),
                                         _distance(max_distance), bool(curvature),
                                         float(refraction), float(earth_radius), str(surface),
                                         float(min_distance),
                                 _progress(progress))
    return frac


def _targets(targets):
    tg = []
    for t in targets:
        x, y, h = (float(v) for v in t)
        _heights(("target height", h))
        tg.append((x, y, h))
    return tg


def ztv(dem, transform, targets, observer_height=2.0, max_distance=None, method="forward",
        curvature=True, refraction=0.13, earth_radius=MEAN_EARTH_RADIUS):
    """Zone of theoretical visibility: for every cell, how many targets it can see.

    targets: sequence of (x, y, height above the surface), e.g. blade tips.
    observer_height: eye height above every cell.
    method: "forward" (default; every cell is an observer looking at every target,
        which is the definition) or "reciprocal" (one viewshed from each target down
        to every cell: about 5 times faster on a wind farm, and agrees with "forward"
        on all but a few cells at shadow edges).
    Returns a uint32 array shaped like `dem`; no-data cells are 0.
    """
    _heights(("observer_height", observer_height))
    tg = _targets(targets)
    return _viewshed.ztv(_dem(dem), _transform(transform), tg, float(observer_height),
                         _distance(max_distance), str(method), bool(curvature),
                         float(refraction), float(earth_radius))


def shadow(dem, transform, azimuth, elevation, target_height=0.0, curvature=True,
           refraction=0.13, earth_radius=MEAN_EARTH_RADIUS):
    """Which cells are lit by a sun at (azimuth, elevation)? A bool array shaped like `dem`.

    azimuth: degrees clockwise from north (90 = east). elevation: degrees above the
    horizon, strictly between 0 and 90.
    target_height: height above each cell's surface that has to be lit.
    curvature, refraction, earth_radius: as for `viewshed`; refraction above 1 with
    curvature on is not supported.

    Exact on the bilinear surface (heights at cell centres, bilinear between them): a
    cell is shadowed when its ray towards the sun passes strictly below the surface
    along a stretch of positive length. Exact for the direction vector computed from
    the two angles (cardinal azimuths are exact). Rays leaving the raster are lit; no-data
    cells are False and never cast shadow.
    """
    _heights(("target_height", target_height))
    return _viewshed.shadow(_dem(dem), _transform(transform), float(azimuth), float(elevation),
                            float(target_height), bool(curvature), float(refraction),
                            float(earth_radius))


def horizon_map(dem, transform, azimuth, target_height=0.0, curvature=True, refraction=0.13,
                earth_radius=MEAN_EARTH_RADIUS, max_distance=None):
    """Elevation angle of the horizon, in degrees, seen from every cell towards `azimuth`.
    A float64 array shaped like `dem`.

    azimuth: degrees clockwise from grid north (90 = east).
    target_height: height above each cell's surface that the horizon is seen from.
    curvature, refraction, earth_radius: as for `viewshed` (terrestrial refraction).
    max_distance: only terrain within this horizontal distance counts (None = all of it).

    On the bilinear surface, the same model as `shadow`: the highest elevation angle of
    any point of the terrain ahead (on stretches of positive length; no-data never
    counts; the surface continues one cell beyond the outer cell centres, at the edge heights).
    -90 where only no-data lies ahead, NaN on no-data cells. Not clamped at 0: a
    horizon below the horizontal is negative (GRASS r.horizon clamps at 0; use
    np.maximum(h, 0) to compare). Consistent with `shadow`: a cell is shadowed by a sun
    at that azimuth exactly when the sun is lower than its horizon.

    Exact to within 1e-9 of a cell size in height per cell size of distance (certified
    per cell), up to the final arctangent.
    """
    _heights(("target_height", target_height))
    return _viewshed.horizon_map(_dem(dem), _transform(transform), float(azimuth),
                                 float(target_height), bool(curvature), float(refraction),
                                 float(earth_radius), _distance(max_distance))


def sky_view_factor(dem, transform, kind="visible_sky", azimuths=32, max_distance=None,
                    target_height=0.0, curvature=True, refraction=0.13,
                    earth_radius=MEAN_EARTH_RADIUS):
    """The fraction of the sky hemisphere visible from every cell. A float64 array shaped
    like `dem` (NaN on no-data).

    kind: "visible_sky" (the visible-sky fraction of Zaksek et al. 2011) or "isotropic"
        (the isotropic diffuse sky view factor of Dozier & Frew 1990, for the local
        sloped surface).
    azimuths: number of evenly spaced directions from grid north, clockwise (32 by default).
        Each direction's horizon is exact; only the azimuth sampling is approximate.
    max_distance: only terrain within this horizontal distance counts (None = all of it).
    target_height: height above the surface from which the sky is seen.
    curvature, refraction, earth_radius: as for `viewshed`.

    The visible-sky value is 1 - mean(sin(max(horizon, 0))). The isotropic value uses
    the directional terrain slope and the horizon raised to the local tangent plane and the
    horizontal, so an open slope S gives (1 + cos S) / 2. The
    isotropic estimate can slightly exceed 1 with few directions; it is not clamped.
    """
    _heights(("target_height", target_height))
    if int(azimuths) != azimuths or azimuths < 1:
        raise ValueError("azimuths must be an integer of at least 1")
    return _viewshed.sky_view_factor(_dem(dem), _transform(transform), str(kind), int(azimuths),
                                     _distance(max_distance), float(target_height),
                                     bool(curvature), float(refraction), float(earth_radius))


def openness(dem, transform, kind="positive", azimuths=32, max_distance=None):
    """Terrain openness in degrees for every cell: a float64 array shaped like `dem`
    (NaN on no-data).

    kind: "positive" (openness above the surface) or "negative" (the same on the
        surface turned upside down).
    azimuths: number of evenly spaced directions from grid north, clockwise (32 by default).
    max_distance: the search radius in horizontal distance (None = unlimited).

    Positive openness is the mean of 90 degrees minus the horizon elevation angle.
    Negative openness measures the largest depression angles below the surface. Openness
    is measured at the surface, without earth curvature.
    """
    if int(azimuths) != azimuths or azimuths < 1:
        raise ValueError("azimuths must be an integer of at least 1")
    return _viewshed.openness(_dem(dem), _transform(transform), str(kind), int(azimuths),
                              _distance(max_distance))


SunPosition = namedtuple("SunPosition", "azimuth elevation elevation_true")
SunPosition.__doc__ = """Degrees: azimuth clockwise from true north, apparent (refracted)
elevation and true (geometric) elevation above the horizon."""


def _unix(t, name):
    if isinstance(t, datetime):
        if t.tzinfo is None or t.utcoffset() is None:
            raise ValueError(f"{name} needs a time zone (e.g. datetime(..., tzinfo=timezone.utc))")
        return t.timestamp()
    if isinstance(t, (int, float, np.integer, np.floating)) and not isinstance(t, bool):
        return float(t)
    raise TypeError(f"{name} must be a timezone-aware datetime or seconds since 1970-01-01 UTC")


def _seconds(step):
    if isinstance(step, timedelta):
        return step.total_seconds()
    return float(step)


def sun_position(lat, lon, time):
    """Where is the sun at latitude/longitude (degrees, east positive) and `time`?

    time: a timezone-aware datetime, or seconds since 1970-01-01 UTC.
    Returns SunPosition(azimuth, elevation, elevation_true) in degrees. NOAA solar
    calculator equations (after Meeus): within about 0.02 degrees of NREL's SPA for
    1950-2050. The apparent elevation includes astronomical refraction (sunlight bending
    near the horizon), which is separate from the terrestrial `refraction` of sightlines.
    """
    return SunPosition(*_viewshed.sun_position(float(lat), float(lon), _unix(time, "time")))


def _centre_and_convergence(dem, transform, crs):
    try:
        from pyproj import CRS, Transformer
    except ImportError:
        raise ImportError("crs= needs pyproj (pip install pyproj); or pass lat, lon and "
                          "grid_convergence yourself") from None
    rows, cols = np.shape(dem)
    gt = _transform(transform)
    x, y = gt[0] + gt[1] * cols / 2, gt[3] + gt[5] * rows / 2
    crs = CRS.from_user_input(crs)
    to_geo = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    from_geo = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    lon, lat = to_geo.transform(x, y)
    d = 1e-4 if lat < 89.0 else -1e-4
    x2, y2 = from_geo.transform(lon, lat + d)
    if d < 0:
        x2, y2 = 2 * x - x2, 2 * y - y2
    # grid bearing of true north, clockwise from grid north; grid azimuth = true azimuth -
    # convergence, so the convergence is minus that bearing
    north = math.degrees(math.atan2(x2 - x, y2 - y))
    return lat, lon, -north


def _samples(dem, transform, start, end, step, lat, lon, crs, grid_convergence):
    if crs is not None:
        c_lat, c_lon, c_conv = _centre_and_convergence(dem, transform, crs)
        lat = c_lat if lat is None else lat
        lon = c_lon if lon is None else lon
        if grid_convergence is None:
            grid_convergence = c_conv
    if lat is None or lon is None:
        raise ValueError("pass lat and lon, or crs= to take them from the raster's centre")
    return _viewshed.sun_samples(float(lat), float(lon), _unix(start, "start"),
                                 _unix(end, "end"), _seconds(step),
                                 float(grid_convergence or 0.0))


def sun_hours(dem, transform, start, end, step=timedelta(minutes=15), lat=None, lon=None,
              crs=None, grid_convergence=None, target_height=0.0, curvature=True,
              refraction=0.13, earth_radius=MEAN_EARTH_RADIUS):
    """Hours of direct sun per cell between `start` and `end`. A float64 array shaped
    like `dem`; no-data cells are NaN.

    start, end: timezone-aware datetimes (or seconds since 1970-01-01 UTC).
    step: sampling interval (timedelta or seconds, default 15 minutes). Each sample is
        taken at the middle of its interval and counts for the whole interval; samples
        with the sun below the horizon count for nothing.
    lat, lon: where the sun's position is computed (degrees); one position per sample
        for the whole raster (across 50 km the azimuth varies by about 0.3 degrees).
    crs: the raster's coordinate reference system (anything pyproj accepts, e.g.
        "EPSG:32630"). With it, lat/lon default to the raster's centre and the grid
        convergence (the angle between grid north and true north, a few degrees in UTM
        away from the central meridian) is computed there. Needs pyproj.
    grid_convergence: degrees, grid azimuth = true azimuth - grid_convergence. Overrides
        the value from `crs`; without `crs` it defaults to 0 (grid north = true north).
    target_height, curvature, refraction, earth_radius: as for `shadow`.

    Each sample's shadow map is exact (see `shadow`) for the sun position computed by
    the package; the sum over time is a midpoint-rule estimate, as fine as `step`.
    """
    samples = _samples(dem, transform, start, end, step, lat, lon, crs, grid_convergence)
    _heights(("target_height", target_height))
    return _viewshed.sun_hours(_dem(dem), _transform(transform), samples, float(target_height),
                               bool(curvature), float(refraction), float(earth_radius))


class Terrain:
    """A raster of heights and the earth it lies on, checked and copied once. Everything asked
    of it is on the bilinear surface.

    dem: 2-D heights, NaN for no data. transform: a GDAL geotransform.
    curvature, refraction, earth_radius: earth curvature correction (see module docs).

    Every method takes `mode`. "exact" (the default) is the answer for the bilinear surface,
    decided with error bounds and rational arithmetic. "fast" answers the same question in
    floats and from samples: some cells are wrong (mostly hidden ones shown), with no bound on
    how many. A method without a fast version raises ValueError. Neither says anything about
    errors in the heights, or about vegetation and buildings they leave out.
    """

    def __init__(self, dem, transform, curvature=True, refraction=0.13, earth_radius=MEAN_EARTH_RADIUS):
        dem = _dem(dem)
        self.shape, self.transform = dem.shape, _transform(transform)
        self._terrain = _viewshed.Terrain(dem, self.transform, bool(curvature), float(refraction),
                                          float(earth_radius))

    def viewshed(self, observer, height=1.6, target_height=0.0, max_distance=None, min_distance=0.0,
                 azimuth=None, elevation=None, crop=False, mode="exact"):
        """Which cells can be seen from `observer` = (x, y)? The options are as for the function
        `viewshed` with surface="bilinear"; both modes have the same targets."""
        _heights(("height", height), ("target_height", target_height))
        x, y = (float(v) for v in observer)
        distance = _distance(max_distance)
        visible = self._terrain.viewshed(x, y, float(height), float(target_height), distance,
                                         float(min_distance), _range("azimuth", azimuth),
                                         _range("elevation", elevation), str(mode))
        if not crop:
            return visible
        window = _window(self.transform, visible.shape, x, y, distance)
        return visible[window].copy(), window

    def line_of_sight(self, a, b, mode="exact"):
        """Does each point in `a` see the matching point in `b`? (x, y, height above the surface),
        one point or an array of shape (n, 3) each, as for `intervisible`. A bool, or a bool
        array of length n. Exact only."""
        pairs, single = _pairs(a, b)
        seen = self._terrain.lines_of_sight(pairs, str(mode))
        return bool(seen[0]) if single else seen

    def fresnel_clearance(self, a, b, frequency, return_position=False, mode="exact"):
        """The worst fraction of the first Fresnel zone left clear, per link, as the function
        `fresnel_clearance`. Radio planning usually takes refraction=0.25 (k = 4/3): set it on
        the Terrain. Exact only."""
        pairs, single = _pairs(a, b)
        ratio, t = self._terrain.fresnel_clearance(pairs, float(frequency), str(mode))
        if single:
            ratio, t = float(ratio[0]), float(t[0])
        return (ratio, t) if return_position else ratio

    def reverse_viewshed(self, target, target_height=0.0, observer_height=1.6, max_distance=None, mode="exact"):
        """From which cells can a target at (x, y) be seen? As the function `reverse_viewshed`
        with surface="bilinear". Exact only."""
        _heights(("target_height", target_height), ("observer_height", observer_height))
        x, y = (float(v) for v in target)
        try:
            return self._terrain.reverse_viewshed((x, y, float(target_height)), float(observer_height),
                                                  _distance(max_distance), str(mode))
        except ValueError as e:
            raise ValueError(str(e).replace("the observer", "the target")) from None

    def cumulative(self, observers, height=1.6, target_height=0.0, max_distance=None, min_distance=0.0,
                   mode="exact", progress=None):
        """For every cell, how many of `observers`, (x, y) or (x, y, eye height) each, can see it:
        as the function `cumulative` with surface="bilinear". (x, y) ones use `height`. Exact only."""
        _heights(("height", height), ("target_height", target_height))
        return self._terrain.cumulative(_observers(observers, height), float(target_height), _distance(max_distance),
                                        float(min_distance), str(mode), _progress(progress))

    def visibility_index(self, stride=10, height=1.6, target_height=0.0, max_distance=None, min_distance=0.0,
                         mode="exact", progress=None):
        """The fraction of observers on every `stride`-th cell that can see each cell: as the
        function `visibility_index` with surface="bilinear". Exact only."""
        _heights(("height", height), ("target_height", target_height))
        if int(stride) < 1:
            raise ValueError("stride must be at least 1")
        return self._terrain.visibility_index(int(stride), float(height), float(target_height), _distance(max_distance),
                                              float(min_distance), str(mode), _progress(progress))[0]

    def ztv(self, targets, observer_height=2.0, max_distance=None, mode="exact", progress=None):
        """Zone of theoretical visibility: for every cell, how many of `targets`, (x, y, height
        above the surface) each, an eye `observer_height` above it can see. The sum of the
        targets' reverse viewsheds on the bilinear surface (the function `ztv` is on another
        surface, r.viewshed's). Exact only."""
        _heights(("observer_height", observer_height))
        return self._terrain.ztv(_targets(targets), float(observer_height), _distance(max_distance), str(mode),
                                 _progress(progress))

    def shadow(self, azimuth, elevation, target_height=0.0, mode="exact"):
        """Which cells are lit by a sun at (azimuth, elevation)? As the function `shadow`. Exact only."""
        _heights(("target_height", target_height))
        return self._terrain.shadow(float(azimuth), float(elevation), float(target_height), str(mode))

    def sun_hours(self, start, end, step=timedelta(minutes=15), lat=None, lon=None, crs=None, grid_convergence=None,
                  target_height=0.0, mode="exact"):
        """Hours of direct sun from `start` to `end`, as the function `sun_hours`. Exact only."""
        samples = _samples(np.broadcast_to(0.0, self.shape), self.transform, start, end, step, lat, lon, crs, grid_convergence)
        _heights(("target_height", target_height))
        return self._terrain.sun_hours(samples, float(target_height), str(mode))

    def horizon(self, azimuth, target_height=0.0, max_distance=None, mode="exact"):
        """The horizon's elevation angle in degrees towards `azimuth`, from every cell: as the
        function `horizon_map`. Exact only."""
        _heights(("target_height", target_height))
        return self._terrain.horizon(float(azimuth), float(target_height), _distance(max_distance), str(mode))

    def sky_view_factor(self, kind="visible_sky", azimuths=32, target_height=0.0, max_distance=None, mode="exact"):
        """The fraction of the sky visible from every cell, as the function `sky_view_factor`.
        The horizons are exact; the directions are a sample. Exact only."""
        _heights(("target_height", target_height))
        if int(azimuths) != azimuths or azimuths < 1:
            raise ValueError("azimuths must be an integer of at least 1")
        return self._terrain.sky_view_factor(str(kind), int(azimuths), float(target_height), _distance(max_distance), str(mode))

    def openness(self, kind="positive", azimuths=32, max_distance=None, mode="exact"):
        """Terrain openness in degrees, as the function `openness`: always without earth
        curvature, whatever the Terrain's. Exact only."""
        if int(azimuths) != azimuths or azimuths < 1:
            raise ValueError("azimuths must be an integer of at least 1")
        return self._terrain.openness(str(kind), int(azimuths), _distance(max_distance), str(mode))

    def hiding_height(self, watchers, height=1.6, max_distance=None, mode="exact"):
        """How tall can a target be and stay hidden from every watcher? A float64 array: per
        cell, the lowest height above the surface at which any of them sees it. Exact only.

        watchers: (x, y) or (x, y, eye height) each; (x, y) ones use `height`.
        0: the ground itself is seen. inf: no watcher within max_distance. NaN: no data.
        Within 1e-9 cells + 1e-12 of the height, on the bilinear surface through the given
        heights; not a statement about the real ground, so not a safety guarantee.
        """
        w = [tuple(float(v) for v in p) for p in watchers]
        w = [p if len(p) == 3 else (*p, float(height)) for p in w]
        return self._terrain.hiding_height(w, _distance(max_distance), str(mode))
