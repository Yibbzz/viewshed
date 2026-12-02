"""viewshed.Terrain: exact answers are the functions'; the fast mode has the same targets and errors."""
import numpy as np
import pytest
from recorded import f, thin
import viewshed


def grid(rows, cols, res=1.0):
    return (0.0, res, 0.0, rows * res, 0.0, -res)


def hills(rows, cols, seed, holes=0.0):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:rows, :cols]
    z = sum(a * np.sin(x * fx + p) * np.cos(y * fy + q)
            for a, fx, fy, p, q in zip([9, 5, 2, 1], *rng.uniform(0.02, 0.35, (2, 4)), *rng.uniform(0, 6, (2, 4))))
    z = np.round(z * 1024) / 1024     # the same on every platform (sines differ in the last bits)
    z[rng.random(z.shape) < holes] = np.nan
    return z


OPTIONS = [{}, dict(target_height=2.0), dict(max_distance=17.5), dict(min_distance=4.0, azimuth=(300, 75)),
           dict(elevation=(-20, 5), max_distance=25.0)]


@pytest.mark.parametrize("kw", OPTIONS)
@pytest.mark.parametrize("curvature", [True, False])
def test_exact_is_the_function(kw, curvature):
    z, gt = hills(60, 75, 1, 0.02), grid(60, 75)
    z[30, 30:33] = z[31, 30:33] = 0.0
    t = viewshed.Terrain(z, gt, curvature=curvature, earth_radius=5e4)
    want = f.viewshed(z, gt, (31.2, 29.3), observer_height=3.0, surface="bilinear", curvature=curvature, earth_radius=5e4, **kw)
    assert np.array_equal(thin(t.viewshed((31.2, 29.3), height=3.0, **kw)), want)


@pytest.mark.parametrize("kw", OPTIONS)
@pytest.mark.parametrize("seed", range(4))
def test_fast_is_close_on_smooth_hills_and_has_the_same_targets(kw, seed):
    z, gt = hills(160, 190, seed), grid(160, 190)
    t = viewshed.Terrain(z, gt)
    at = (40.3 + 25 * seed, 77.9)
    fast, exact = (t.viewshed(at, height=5.0, mode=m, **kw) for m in ("fast", "exact"))
    top = viewshed.Terrain(np.zeros_like(z), gt, curvature=False)
    near = {k: v for k, v in kw.items() if k != "elevation"}
    targets = top.viewshed(at, height=5.0, **near)
    assert not (fast & ~targets).any()
    assert (fast != exact).sum() <= 0.03 * targets.sum() + 5


@pytest.mark.parametrize("shape", [(1, 1), (1, 2), (2, 1), (1, 9), (2, 2), (3, 2), (7, 40)])
@pytest.mark.parametrize("holes", [0.0, 0.3, 0.8])
def test_fast_small_rasters_and_every_observer(shape, holes):
    rng = np.random.default_rng(3)
    z = rng.normal(0, 1, shape)
    z[rng.random(shape) < holes] = np.nan
    t, gt = viewshed.Terrain(z, grid(*shape)), grid(*shape)
    rows, cols = shape
    for u in np.linspace(0, cols, 9):
        for v in np.linspace(0, rows, 9):
            out = []
            for mode in ("exact", "fast"):
                try:
                    out.append(t.viewshed((u, v), mode=mode))
                except ValueError as e:
                    out.append(str(e))
            if isinstance(out[0], str):
                assert out[0] == out[1]
            else:
                assert out[1].shape == shape and not out[1][np.isnan(z)].any()


def test_fast_flat_ground_is_all_visible_and_a_wall_hides():
    z = np.zeros((101, 151))
    t = viewshed.Terrain(z, grid(101, 151), curvature=False)
    assert t.viewshed((40.5, 50.5), mode="fast").all()
    assert t.viewshed((40.3, 50.9), height=0.0, mode="fast").all()
    z[:, 70] = 10.0
    seen = viewshed.Terrain(z, grid(101, 151), curvature=False).viewshed((40.5, 50.5), mode="fast")
    # approximate at the wall's foot, where one of the rays beside a cell is already on the wall
    assert (~seen[:, :71]).sum() <= 10 and not seen[:, 71:].any()


def test_fast_sees_through_no_data_as_exact_does():
    z = np.zeros((61, 61))
    z[:, 30] = 50.0
    z[20:40, 28:33] = np.nan
    t = viewshed.Terrain(z, grid(61, 61), curvature=False)
    fast, exact = (t.viewshed((10.5, 30.5), mode=m) for m in ("fast", "exact"))
    assert exact[30, 50] and (fast != exact).sum() <= 0.02 * z.size


def test_fast_steep_ground_beside_the_observer():
    z = np.zeros((21, 21))
    z[10, 11] = 30.0                                       # a spike next to the eye
    t = viewshed.Terrain(z, grid(21, 21), curvature=False)
    fast, exact = (t.viewshed((10.5, 10.5), height=1.0, mode=m) for m in ("fast", "exact"))
    assert not exact[10, 12] and not fast[10, 12] and (fast != exact).sum() <= 6


def test_errors():
    z, gt = np.zeros((9, 9)), grid(9, 9)
    t = viewshed.Terrain(z, gt)
    for bad in (dict(mode="quick"), dict(azimuth=(0, np.inf)), dict(elevation=(5, 2)), dict(min_distance=-1), dict(max_distance=0)):
        with pytest.raises(ValueError):
            t.viewshed((4.5, 4.5), **bad)
    with pytest.raises(ValueError, match="mode"):
        t.line_of_sight((1.5, 1.5, 1), (5.5, 5.5, 1), mode="fast")
    assert t.line_of_sight((1.5, 1.5, 1), (5.5, 5.5, 1)) is True
    for mode in ("exact", "fast"):
        with pytest.raises(ValueError, match="curvature"):
            viewshed.Terrain(z, gt, refraction=np.nan).viewshed((4.5, 4.5), mode=mode)
    z[0, 0] = 99.0                                         # a copy: later changes don't matter
    assert t.viewshed((4.5, 4.5)).all()


def test_crop():
    t = viewshed.Terrain(hills(50, 60, 2), grid(50, 60))
    for mode in ("exact", "fast"):
        full = t.viewshed((20.2, 30.1), max_distance=8.0, mode=mode)
        part, window = t.viewshed((20.2, 30.1), max_distance=8.0, crop=True, mode=mode)
        assert np.array_equal(full[window], part) and part.sum() == full.sum()
