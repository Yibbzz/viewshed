"""Which target cells pass the field-of-view limits (min_distance, azimuth, elevation).

Plain Fractions throughout, written independently of the crate's limits.rs. The limits
only filter targets: a limited viewshed is the unlimited one and this mask.

- azimuth (start, end): the sector from start clockwise to end, degrees clockwise from
  grid north, both edges in. end - start >= 360: every direction. start and end equal
  modulo 360 otherwise: that one direction. The edges are the float vectors of
  `direction` taken exactly; a cell's direction is its offset in cells (columns and rows,
  with the geotransform's signs).
- elevation (low, high): low <= angle from the eye to the target point <= high, with the
  float tangent of each limit taken exactly (0 and +-45 degrees exactly).
- min_distance: distance >= min_distance. Exact for the bilinear surface; for the
  r.viewshed model the float distance, the same one its max_distance compares.
- at distance 0 there is no azimuth or elevation, so only min_distance applies.
"""

import math
from fractions import Fraction as F

import numpy as np

_EIGHTHS = {0.0: (0, 1), 45.0: (1, 1), 90.0: (1, 0), 135.0: (1, -1),
            180.0: (0, -1), 225.0: (-1, -1), 270.0: (-1, 0), 315.0: (-1, 1)}


def direction(azimuth):
    """(east, north), exact for multiples of 45 degrees, else the float sin and cos."""
    a = math.fmod(float(azimuth), 360.0)
    if a < 0:
        a += 360.0
    if a == 360.0:
        a = 0.0
    if a in _EIGHTHS:
        return tuple(F(v) for v in _EIGHTHS[a])
    return F(math.sin(math.radians(a))), F(math.cos(math.radians(a)))


def _turn(a, b):
    """(how far b points along a, how far to its right), scaled."""
    return a[0] * b[0] + a[1] * b[1], a[1] * b[0] - a[0] * b[1]


def _first_half(p):
    """Clockwise angle from the start direction in [0, 180)?"""
    return p[1] > 0 or (p[1] == 0 and p[0] > 0)


def _not_after(p, q):
    """Is angle(p) <= angle(q), both clockwise from the start in [0, 360)?"""
    if _first_half(p) != _first_half(q):
        return _first_half(p)
    return p[0] * q[1] - p[1] * q[0] >= 0


def in_sector(azimuth, east, north):
    """Does direction (east, north) != (0, 0) lie in the sector?"""
    span = F(azimuth[1]) - F(azimuth[0])
    if span >= 360:
        return True
    span %= 360
    a, b, t = direction(azimuth[0]), direction(azimuth[1]), (east, north)
    pb, pt = _turn(a, b), _turn(a, t)
    same = pb[1] == 0 and pb[0] > 0
    if span == 0:
        return pt[1] == 0 and pt[0] > 0
    # the two edges' floats can coincide or change places when the edges are a few ulp
    # apart (or a few ulp short of a full turn): the angles say which it is
    if span < 90 and (same or not _first_half(pb)):
        return any(q[1] == 0 and q[0] > 0 for q in (pt, _turn(b, t)))
    if span > 270 and _first_half(pb):
        return True
    return _not_after(pt, pb)


def _tangent(angle):
    if angle in (0, 45, -45):
        return F(int(angle), 45)
    return F(math.tan(math.radians(angle)))


def _steepness(dz, d2):
    """Increases with the angle: the signed square of dz / d."""
    return dz * abs(dz) / d2


def in_elevation(elevation, dz, d2):
    """Is the angle of dz up over a horizontal distance sqrt(d2) > 0 within the limits?"""
    low, high = elevation
    s = _steepness(dz, d2)
    above = low == -90 or (low != 90 and s >= _steepness(_tangent(low), F(1)))
    below = high == 90 or (high != -90 and s <= _steepness(_tangent(high), F(1)))
    return above and below


def mask(z, transform, u, v, eye, drop, target_height, min_distance, azimuth, elevation,
         snapped):
    """The cells that pass. (u, v): the observer's exact column and row (cell centres are
    integers); eye: its exact height; snapped: the r.viewshed model (float distances)."""
    res = F(abs(transform[1]))
    sx, sy = (1 if transform[1] > 0 else -1), (1 if transform[5] > 0 else -1)
    out = np.zeros(z.shape, dtype=bool)
    for r, c in np.ndindex(*z.shape):
        if math.isnan(z[r, c]):
            continue
        du, dv = F(c) - u, F(r) - v
        n2 = du * du + dv * dv
        d2 = n2 * res * res
        if snapped:
            ok = math.sqrt(int(n2)) * abs(transform[1]) >= min_distance
        else:
            ok = d2 >= F(min_distance) ** 2
        if ok and n2 != 0:
            if azimuth is not None:
                ok = in_sector(azimuth, du * sx, dv * sy)
            if ok and elevation is not None:
                dz = F(float(z[r, c])) + F(target_height) - F(drop) * d2 - eye
                ok = in_elevation(elevation, dz, d2)
        out[r, c] = ok
    return out


def bilinear_mask(z, transform, observer, ground, observer_height, target_height, drop,
                  min_distance, azimuth, elevation):
    """`mask` from the exact observer point (ground: the exact surface height there)."""
    u = (F(float(observer[0])) - F(transform[0])) / F(transform[1]) - F(1, 2)
    v = (F(float(observer[1])) - F(transform[3])) / F(transform[5]) - F(1, 2)
    return mask(z, transform, u, v, ground + F(observer_height), drop, target_height,
                min_distance, azimuth, elevation, snapped=False)


def rviewshed_mask(z, transform, rv, cv, observer_height, target_height, drop,
                   min_distance, azimuth, elevation):
    """`mask` from the centre of cell (rv, cv)."""
    return mask(z, transform, F(cv), F(rv), F(float(z[rv, cv])) + F(observer_height), drop,
                target_height, min_distance, azimuth, elevation, snapped=True)


def limited(min_distance, azimuth, elevation):
    return min_distance != 0 or azimuth is not None or elevation is not None
