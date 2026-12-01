import numpy as np
import pytest

import functions
from viewshed import io

rasterio = pytest.importorskip("rasterio")

GT = (5e5, 2.0, 0.0, 4e6, 0.0, -2.0)


def _file(path, z, gt=GT, nodata=-9999, scale=None, dtype="float32"):
    with rasterio.open(path, "w", driver="GTiff", height=z.shape[0], width=z.shape[1], count=1,
                       dtype=dtype, crs="EPSG:32633", nodata=nodata,
                       transform=rasterio.Affine.from_gdal(*gt)) as dst:
        dst.write(z.astype(dtype), 1)
        if scale:
            dst.scales, dst.offsets = (scale[0],), (scale[1],)
    return path


@pytest.fixture
def z():
    return np.random.default_rng(1).integers(0, 50, (12, 17)).astype(float)


def test_round_trip_and_nodata(tmp_path, z):
    z[3, 4] = -9999
    d = io.read_dem(_file(tmp_path / "a.tif", z))
    want = z.copy()
    want[3, 4] = np.nan
    np.testing.assert_array_equal(d.z, want)
    assert d.z.dtype == np.float64 and d.transform == GT and d.crs.to_epsg() == 32633
    seen = functions.viewshed(d.z, d.transform, (5e5 + 11, 4e6 - 9), surface="bilinear")
    io.write_raster(tmp_path / "b.tif", seen, d, compress="deflate")
    with rasterio.open(tmp_path / "b.tif") as src:
        assert src.dtypes == ("uint8",) and src.nodata is None and src.crs.to_epsg() == 32633
        np.testing.assert_array_equal(src.read(1), seen)
        assert src.transform.to_gdal() == GT


def test_float_result_has_nan_nodata(tmp_path, z):
    d = io.read_dem(_file(tmp_path / "a.tif", z))
    a = d.z.copy()
    a[0, 0] = np.nan
    io.write_raster(tmp_path / "b.tif", a, d)
    np.testing.assert_array_equal(io.read_dem(tmp_path / "b.tif").z, a)


def test_scale_and_offset(tmp_path, z):
    d = io.read_dem(_file(tmp_path / "a.tif", z, nodata=7, scale=(0.5, 100.0), dtype="int16"))
    want = np.where(z == 7, np.nan, z * 0.5 + 100)
    np.testing.assert_array_equal(d.z, want)


def test_nan_cells_without_nodata(tmp_path, z):
    z[2, 2] = np.nan
    d = io.read_dem(_file(tmp_path / "a.tif", z, nodata=None))
    np.testing.assert_array_equal(d.z, z)


@pytest.mark.parametrize("gt", [GT, (5e5, 2.0, 0.0, 4e6 - 24, 0.0, 2.0)])
def test_bounds_read_every_overlapping_cell(tmp_path, z, gt):
    p = _file(tmp_path / "a.tif", z, gt)
    rng = np.random.default_rng(2)
    for _ in range(50):
        x = np.sort(rng.integers(-4, 40, 2)) + 5e5
        y = np.sort(rng.integers(-30, 6, 2)) + 4e6
        if x[0] == x[1] or y[0] == y[1]:
            continue
        cx = gt[0] + np.arange(17) * gt[1]
        cy = gt[3] + np.arange(12) * gt[5]
        cols = np.flatnonzero((cx < x[1]) & (cx + 2 > x[0]))
        top = np.maximum(cy, cy + gt[5])
        rows = np.flatnonzero((top - 2 < y[1]) & (top > y[0]))
        b = (x[0], y[0], x[1], y[1])
        if len(cols) == 0 or len(rows) == 0:
            with pytest.raises(ValueError, match="overlap"):
                io.read_dem(p, bounds=b)
            continue
        d = io.read_dem(p, bounds=b)
        np.testing.assert_array_equal(d.z, z[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1])
        assert d.transform == (cx[cols[0]], gt[1], 0, cy[rows[0]], 0, gt[5])


def test_errors(tmp_path, z):
    p = _file(tmp_path / "a.tif", z)
    d = io.read_dem(p)
    with pytest.raises(ValueError, match="shape"):
        io.write_raster(tmp_path / "b.tif", z[1:], d)
    with pytest.raises(ValueError, match="bounds"):
        io.read_dem(p, bounds=(10, 0, 0, 10))
    with pytest.raises(ValueError, match="rotated"):
        io.read_dem(_file(tmp_path / "r.tif", z, (0, 2, 0.1, 0, 0.1, -2)))
    with pytest.raises(ValueError, match="square"):
        io.read_dem(_file(tmp_path / "n.tif", z, (0, 2, 0, 0, 0, -3)))
