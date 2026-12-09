"""Experimental: exact visibility on a TIN, and viewsheds under a bounded DEM error.

Both are exact in the same sense as the rest of the package and are checked against independent
oracles, but their interface may change in a minor release without notice. Pin the version you
cite.

- `Tin`: the surface of a triangulation of points (x, y, z), e.g. lidar ground points.
- `bounded_viewshed`: which cells are visible, or hidden, for every DEM within an error bound.
"""

import numpy as np

from . import _viewshed
from . import _dem, _distance, _transform

__all__ = ["Tin", "bounded_viewshed", "VISIBLE", "HIDDEN", "UNCERTAIN", "OUTSIDE", "NO_DATA"]

# Codes in the arrays returned here.
VISIBLE = 1
HIDDEN = -1
UNCERTAIN = 0
OUTSIDE = 2  # Tin: outside the triangulation or beyond max_distance
NO_DATA = 2  # bounded_viewshed: no data at the target or beyond max_distance


def _points(a, n, name):
    a = np.ascontiguousarray(a, dtype=np.float64)
    if a.ndim == 1 and a.size == n:
        a = a.reshape(1, n)
    if a.ndim != 2 or a.shape[1] != n:
        raise ValueError(f"{name} must have shape (k, {n})")
    return a


class Tin:
    """The surface made of the planar triangles of a triangulation.

    points: (n, 3) x, y, z (finite). triangles: (m, 3) indices into points, any orientation;
    zero-area triangles are dropped. The triangles must not overlap (a triangulation such as
    scipy.spatial.Delaunay): not checked.

    Triangulate in coordinates centred near zero: at map coordinates in the millions, qhull
    (scipy's Delaunay) silently drops points.

    Visibility rule (as on the bilinear surface): the eye is at the surface height under the
    observer plus `height`, a target at the surface under it plus `target_height` (both >= 0);
    a target is hidden iff the segment between them passes strictly below the surface somewhere
    (touching is visible). Outside the triangulation there is no surface: nothing blocks there.
    No earth curvature. Exact: every test is a sign decided in outward-rounded interval arithmetic,
    or in exact rational arithmetic when the interval contains zero.
    """

    def __init__(self, points, triangles):
        points = _points(points, 3, "points")
        triangles = np.ascontiguousarray(triangles, dtype=np.int64)
        if triangles.ndim != 2 or triangles.shape[1] != 3:
            raise ValueError("triangles must have shape (m, 3)")
        self._tin = _viewshed._Tin(points, triangles)

    @property
    def triangle_count(self):
        """Triangles kept (those with positive area)."""
        return self._tin.triangle_count

    def height(self, x, y):
        """The surface height at (x, y) (exact, rounded to the nearest float), or None outside."""
        return self._tin.height(float(x), float(y))

    def line_of_sight(self, a, b):
        """Can (x, y, height) `a` see (x, y, height) `b`? True / False, or None if either end is
        outside the triangulation."""
        a, b = tuple(map(float, a)), tuple(map(float, b))
        if len(a) != 3 or len(b) != 3:
            raise ValueError("a and b are (x, y, height above the surface)")
        return self._tin.line_of_sight(a, b)

    def viewshed(self, observer, targets, height=1.6, target_height=0.0, max_distance=None):
        """Visibility of each target (x, y) from `observer` (x, y): an int8 array with VISIBLE (1),
        HIDDEN (-1) or OUTSIDE (2: outside the triangulation or farther than max_distance)."""
        targets = _points(targets, 2, "targets")
        x, y = map(float, observer)
        out = self._tin.viewshed((x, y), float(height), targets, float(target_height), _distance(max_distance))
        codes = np.full(out.shape, OUTSIDE, dtype=np.int8)
        codes[out == 1] = VISIBLE
        codes[out == 0] = HIDDEN
        return codes


def bounded_viewshed(dem, transform, observer, error, height=1.6, target_height=0.0, curvature=True,
                     refraction=0.13, earth_radius=_viewshed.MEAN_EARTH_RADIUS, max_distance=None):
    """Which cells are visible from `observer` = (x, y) for EVERY DEM within `error` of `dem`?

    error: one bound for every cell, or an array shaped like dem (each >= 0): the true height at
    each cell centre is within it of the given one, and the surface is bilinear between centres
    (the observer's and target's own cells move with their errors).

    Returns an int8 array shaped like dem:
      VISIBLE (1): visible for every DEM within the bound. Exact: a cell is marked so if and only
          if this holds (up to a relative margin of 1e-9 that only moves borderline cells to
          UNCERTAIN).
      HIDDEN (-1): hidden for every DEM within the bound. Always correct, and exact when the
          observer is at a cell centre (see viewshed.certain_viewshed, the same function).
      UNCERTAIN (0): neither shown.
      NO_DATA (2): no data at the cell, or farther than max_distance.

    With error 0 the result agrees with Terrain.viewshed (exact). North-up rasters with square
    cells only. Earth curvature and refraction as for Terrain.
    """
    dem = _dem(dem)
    e = np.asarray(error, dtype=np.float64)
    if e.ndim == 0:
        e = e.reshape(1)
    elif e.shape == dem.shape:
        e = e.ravel()
    else:
        raise ValueError("error must be one number or shaped like dem")
    e = np.ascontiguousarray(e)
    t = list(_transform(transform))
    x, y = map(float, observer)
    return _viewshed._bounded_viewshed(dem, t, (x, y), float(height), float(target_height), e,
                                       curvature=bool(curvature), refraction=float(refraction),
                                       earth_radius=float(earth_radius), max_distance=_distance(max_distance))
