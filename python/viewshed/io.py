"""Read DEMs from, and write results to, raster files (needs rasterio: `pip install viewshed[io]`).

    from viewshed import io, viewshed
    dem = io.read_dem("dem.tif")
    seen = viewshed(dem.z, dem.transform, (x, y))
    io.write_raster("seen.tif", seen, dem)
"""
from collections import namedtuple

import numpy as np

__all__ = ["Dem", "read_dem", "write_raster"]

Dem = namedtuple("Dem", "z transform crs")
Dem.__doc__ = """A raster read by `read_dem`: heights (float64, NaN = no data), GDAL geotransform
and CRS (a rasterio CRS, or None)."""


def _rasterio():
    try:
        import rasterio
    except ImportError as e:
        raise ImportError("viewshed.io needs rasterio: pip install viewshed[io]") from e
    return rasterio


def read_dem(path, band=1, bounds=None):
    """Read one band of a raster file as a `Dem`.

    No-data cells (the file's no-data value or mask) become NaN, and the file's scale and
    offset are applied. bounds: (left, bottom, right, top) in map units: only the cells that
    overlap it are read (it is clipped to the raster). ValueError if nothing overlaps, if the
    raster is rotated, or if its cells aren't square.
    """
    rasterio = _rasterio()
    with rasterio.open(path) as src:
        a = src.transform
        if a.b != 0 or a.d != 0:
            raise ValueError("rotated rasters are not supported")
        if abs(abs(a.a) - abs(a.e)) > 1e-9 * abs(a.a):
            raise ValueError("cells must be square")
        r0, r1, c0, c1 = 0, src.height, 0, src.width
        if bounds is not None:
            left, bottom, right, top = bounds
            if not (left < right and bottom < top):
                raise ValueError("bounds must be (left, bottom, right, top)")
            c0, c1 = _span((left - a.c) / a.a, (right - a.c) / a.a, src.width)
            r0, r1 = _span((bottom - a.f) / a.e, (top - a.f) / a.e, src.height)
        window = rasterio.windows.Window(c0, r0, c1 - c0, r1 - r0)
        raw = src.read(band, window=window, masked=True)
        z = np.ma.getdata(raw).astype(np.float64)
        scale, offset = src.scales[band - 1], src.offsets[band - 1]
        if scale != 1 or offset != 0:
            z = z * scale + offset
        z[np.ma.getmaskarray(raw)] = np.nan
        transform = (a.c + c0 * a.a, a.a, 0.0, a.f + r0 * a.e, 0.0, a.e)
        return Dem(z, transform, src.crs)


def _span(p, q, n):
    lo, hi = min(p, q), max(p, q)
    lo, hi = max(int(np.floor(max(lo, 0))), 0), int(np.ceil(min(hi, n)))
    if lo >= hi:
        raise ValueError("bounds don't overlap the raster")
    return lo, hi


def write_raster(path, array, like, nodata=None, **options):
    """Write a 2-D result to a GeoTIFF on the grid of `like` (a `Dem`).

    Booleans are written as uint8 (1 = visible, 0 = not). Float arrays get NaN as the
    no-data value unless `nodata` is given. options: rasterio creation options, e.g.
    compress="deflate".
    """
    rasterio = _rasterio()
    array = np.asarray(array)
    if array.shape != like.z.shape:
        raise ValueError(f"array has shape {array.shape}, the DEM has {like.z.shape}")
    if array.dtype == bool:
        array = array.astype(np.uint8)
    if nodata is None and array.dtype.kind == "f":
        nodata = np.nan
    kw = dict(driver="GTiff", height=array.shape[0], width=array.shape[1], count=1,
              dtype=array.dtype, crs=like.crs, nodata=nodata,
              transform=rasterio.Affine.from_gdal(*like.transform))
    kw.update(options)
    with rasterio.open(path, "w", **kw) as dst:
        dst.write(array, 1)
