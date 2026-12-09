"""Viewsheds under DEM error: certain and probable visibility.

- `certain_viewshed`: which cells are visible, or hidden, for EVERY DEM within a hard error bound.
- `probable_viewshed`: the probability that each cell is visible under a random error model,
  computed with the exact viewshed on every realisation, so the result shows the effect of the
  DEM error alone, with no bias from an approximate algorithm.

Both use the package's surface model: the true heights at the cell centres are the given ones
plus an error, and the surface is bilinear between centres. The observer's and target's own
heights move with their errors, as they would on a real DEM.
"""

import numpy as np

from . import Terrain, _viewshed
from .experimental import bounded_viewshed as _bounded

__all__ = ["certain_viewshed", "probable_viewshed", "error_field", "CERTAIN_VISIBLE", "CERTAIN_HIDDEN",
           "UNCERTAIN", "NO_DATA", "MIXED_LIDAR"]

CERTAIN_VISIBLE = 1
CERTAIN_HIDDEN = -1
UNCERTAIN = 0
NO_DATA = 2

MIXED_LIDAR = ((0.08, 0.0), (0.44, 3.0), (0.48, 100.0))
"""(variance share, kernel s.d. in metres) of the 'mixed' error model, fitted to the difference of
two lidar surveys of one site (Maiden Castle, UK, 2008 and 2010): 8 % uncorrelated, 44 % short range
and 48 % long range. A reasonable default for 1 m lidar when nothing better is known; on coarser
grids the 3 m part acts as uncorrelated."""


def certain_viewshed(dem, transform, observer, error, height=1.6, target_height=0.0, curvature=True,
                     refraction=0.13, earth_radius=_viewshed.MEAN_EARTH_RADIUS, max_distance=None):
    """Which cells are visible from `observer` = (x, y) for EVERY DEM within `error` of `dem`?

    error: one bound for every cell, or an array shaped like dem (each >= 0, metres).

    Returns an int8 array shaped like dem:
      CERTAIN_VISIBLE (1): visible for every DEM within the bound. Exact.
      CERTAIN_HIDDEN (-1): hidden for every DEM within the bound. Always correct; exact when the
          observer is at a cell centre (see below), otherwise some always-hidden cells may be
          reported UNCERTAIN.
      UNCERTAIN (0): visible for some DEMs within the bound and hidden for others (when exact).
      NO_DATA (2): no data at the cell, or farther than max_distance.
    "Exact" is up to a relative margin of 1e-9, which only moves borderline cells to UNCERTAIN, so
    a certain class is never wrong.

    Why one field decides each cell. Along the sight line to a target T, surface minus line is
    f0(s) + sum_k d_k c_k(s), where d_k is the error at cell k. When the observer is at the centre
    of its cell O, the sign of each c_k does not depend on s: c_k >= 0 for every cell other than O
    and T, and c_O, c_T <= 0 (a bilinear weight falls at least linearly with distance from its
    centre). So one error field is the worst case at every point of the line at once: +error
    everywhere and -error at O and T hides T as much as possible, and the mirror field shows it as
    much as possible. T is certainly visible iff it is visible under the first, and certainly hidden
    iff it is hidden under the second. The engine computes, at each point, the worst case over the
    bound, which is these fields. With an off-centre observer the weights of the observer's patch
    can change sign along the line; visible stays exact, hidden stays correct but may miss cells.

    With error 0 the result agrees with Terrain.viewshed. North-up rasters with square cells only.
    """
    return _bounded(dem, transform, observer, error, height=height, target_height=target_height,
                    curvature=curvature, refraction=refraction, earth_radius=earth_radius,
                    max_distance=max_distance)


def _unit_field(shape, res, L, rng):
    """Zero-mean, unit-s.d. Gaussian field with Gaussian kernel s.d. L metres (L = 0: uncorrelated).
    Generated on a grid padded by 3L so the FFT does not wrap."""
    if L <= 0:
        w = rng.standard_normal(shape)
    else:
        pad = int(np.ceil(3 * L / res))
        R, C = shape[0] + 2 * pad, shape[1] + 2 * pad
        w = rng.standard_normal((R, C))
        ky = np.fft.fftfreq(R)[:, None]
        kx = np.fft.fftfreq(C)[None, :]
        w = np.real(np.fft.ifft2(np.fft.fft2(w) * np.exp(-2 * (np.pi * L / res) ** 2 * (kx ** 2 + ky ** 2))))
        w = w[pad:pad + shape[0], pad:pad + shape[1]]
    w = w - w.mean()
    sd = w.std()
    return w / sd if sd > 0 else w


def _parts(model, range_m):
    if isinstance(model, str):
        if model == "white":
            return ((1.0, 0.0),)
        if model == "smooth":
            if not range_m > 0:
                raise ValueError("range_m must be > 0")
            return ((1.0, float(range_m)),)
        if model == "mixed":
            return MIXED_LIDAR
        raise ValueError("model must be 'white', 'smooth', 'mixed' or ((share, kernel_sd_m), ...)")
    try:
        parts = tuple((float(a), float(L)) for a, L in model)
    except (TypeError, ValueError):
        raise ValueError("model must be 'white', 'smooth', 'mixed' or ((share, kernel_sd_m), ...)") from None
    if not parts or any(a < 0 or L < 0 for a, L in parts) or sum(a for a, _ in parts) <= 0:
        raise ValueError("model shares and kernel s.d.s must be >= 0, with a positive total share")
    return parts


def _sigma(sigma, shape):
    sig = np.asarray(sigma, dtype=np.float64)
    if sig.ndim and sig.shape != shape:
        raise ValueError("sigma must be one number or shaped like dem")
    if not np.isfinite(sig).all() or (sig < 0).any():
        raise ValueError("sigma must be finite and >= 0")
    return sig


def error_field(shape, res, sigma, model="mixed", range_m=30.0, rng=None):
    """One realisation of DEM error in metres, shaped `shape`, for cells `res` metres wide.

    model: 'white' (uncorrelated), 'smooth' (Gaussian kernel s.d. `range_m` metres), 'mixed'
        (MIXED_LIDAR), or ((variance share, kernel s.d. in metres), ...) with s.d. 0 meaning
        uncorrelated. sigma: the error s.d., one number or an array shaped like the field.
    Each realisation is scaled to s.d. exactly sigma and mean 0 over the raster (a uniform shift
    of the whole DEM barely changes visibility).
    """
    shape = tuple(int(v) for v in shape)
    if not res > 0:
        raise ValueError("res must be > 0")
    parts = _parts(model, range_m)
    sig = _sigma(sigma, shape)
    rng = np.random.default_rng(rng)
    w = sum(np.sqrt(a) * _unit_field(shape, res, L, rng) for a, L in parts)
    w = w - w.mean()
    sd = w.std()
    return (w / sd if sd > 0 else w) * sig


def probable_viewshed(dem, transform, observer, sigma, model="mixed", range_m=30.0, n=200, seed=0,
                      clip=None, height=1.6, target_height=0.0, curvature=True, refraction=0.13,
                      earth_radius=_viewshed.MEAN_EARTH_RADIUS, max_distance=None):
    """Probability that each cell is visible from `observer` = (x, y) under random DEM error.

    Each of `n` realisations adds an `error_field(model, sigma, range_m)` to the DEM and runs the
    exact viewshed, so p reflects the DEM error only.

    sigma: error s.d. in metres, one number or an array shaped like dem.
    seed: the same seed gives the same result.
    clip: None, or k > 0: each field is clipped to +-k sigma. Then certain_viewshed with error
        k sigma holds in every realisation; it is returned, and p is checked to be exactly 1 on its
        certainly visible cells and 0 on its certainly hidden ones.

    Returns a dict:
      p        float64 array, the share of realisations in which the cell is visible (NaN at no data
               and beyond max_distance);
      se       its Monte Carlo standard error, sqrt(p (1 - p) / n);
      certain  the certain_viewshed classes for error clip * sigma, or None without clip;
      n, model, sigma, seed, clip  as used.
    """
    dem = np.asarray(dem, dtype=np.float64)
    if dem.ndim != 2:
        raise ValueError("dem must be 2-D")
    t = tuple(float(v) for v in transform)
    res = abs(t[1])
    if t[2] != 0 or t[4] != 0 or not res > 0 or abs(abs(t[5]) - res) > 1e-9 * res:
        raise ValueError("north-up rasters with square cells only")
    sig = _sigma(sigma, dem.shape)
    _parts(model, range_m)
    n = int(n)
    if n < 1:
        raise ValueError("n must be >= 1")
    if clip is not None:
        clip = float(clip)
        if not clip > 0:
            raise ValueError("clip must be > 0")
    rng = np.random.default_rng(seed)
    nodata = ~np.isfinite(dem)
    base = np.where(nodata, np.nan, dem)
    count = np.zeros(dem.shape, dtype=np.int64)
    for _ in range(n):
        f = error_field(dem.shape, res, sig, model, range_m, rng) if sig.any() else 0.0
        if clip is not None:
            f = np.clip(f, -clip * sig, clip * sig)
        vs = Terrain(base + f, t, curvature=curvature, refraction=refraction, earth_radius=earth_radius).viewshed(
            observer, height=height, target_height=target_height, max_distance=max_distance)
        count += np.asarray(vs, dtype=bool)
    p = count / n
    certain = None
    if clip is not None:
        certain = certain_viewshed(base, t, observer, clip * sig, height=height, target_height=target_height,
                                   curvature=curvature, refraction=refraction, earth_radius=earth_radius,
                                   max_distance=max_distance)
        bad = ((certain == CERTAIN_VISIBLE) & (p < 1)) | ((certain == CERTAIN_HIDDEN) & (p > 0))
        if bad.any():  # cannot happen if the engine is right: a check, not a filter
            raise AssertionError(f"{int(bad.sum())} certain cells contradicted by a clipped realisation")
        nodata = nodata | (certain == NO_DATA)
    elif max_distance is not None:
        nodata = nodata | (certain_viewshed(base, t, observer, 0.0, height=height, target_height=target_height,
                                            curvature=curvature, refraction=refraction, earth_radius=earth_radius,
                                            max_distance=max_distance) == NO_DATA)
    p[nodata] = np.nan
    return dict(p=p, se=np.sqrt(p * (1 - p) / n), certain=certain, n=n, model=model, sigma=sigma, seed=seed,
                clip=clip)
