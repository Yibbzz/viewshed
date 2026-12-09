import numpy as np
import pytest

import viewshed
from viewshed import Terrain
from viewshed import uncertainty as u

RES = 2.0
GT = (0.0, RES, 0.0, 160.0, 0.0, -RES)
OBS = (81.0, 79.0)  # centre of cell (40, 40)


def hills(n=80, seed=1):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:n, 0:n] * RES
    return 5 * np.sin(x / 23) + 4 * np.cos(y / 17) + 0.3 * rng.standard_normal((n, n))


def exact(z, obs=OBS, **kw):
    return np.asarray(Terrain(z, GT).viewshed(obs, **kw), dtype=bool)


def test_exported():
    assert viewshed.certain_viewshed is u.certain_viewshed
    assert viewshed.probable_viewshed is u.probable_viewshed


def test_sigma_zero_is_exact():
    z = hills()
    r = u.probable_viewshed(z, GT, OBS, 0.0, n=3)
    assert np.array_equal(r["p"] == 1, exact(z)) and set(np.unique(r["p"])) <= {0.0, 1.0}


def test_reproducible_and_seed_matters():
    z = hills()
    a = u.probable_viewshed(z, GT, OBS, 0.3, n=8, seed=5)["p"]
    b = u.probable_viewshed(z, GT, OBS, 0.3, n=8, seed=5)["p"]
    c = u.probable_viewshed(z, GT, OBS, 0.3, n=8, seed=6)["p"]
    assert np.array_equal(a, b) and not np.array_equal(a, c)


@pytest.mark.parametrize("model", ["white", "smooth", "mixed", ((0.5, 0.0), (0.5, 5.0))])
def test_field_sd_and_correlation(model):
    f = u.error_field((200, 200), 1.0, 0.15, model, range_m=10, rng=3)
    assert abs(f.std() - 0.15) < 1e-12 and abs(f.mean()) < 1e-12
    lag1 = np.corrcoef(f[:, :-1].ravel(), f[:, 1:].ravel())[0, 1]
    if model == "white":
        assert abs(lag1) < 0.03
    elif model == "smooth":
        assert lag1 > 0.9
    else:
        assert 0.3 < lag1 < 0.92


def test_per_cell_sigma():
    s = np.full((100, 100), 0.1)
    s[:, 50:] = 1.0
    f = u.error_field(s.shape, 1.0, s, "white", rng=0)
    assert f[:, 50:].std() > 5 * f[:, :50].std()


@pytest.mark.parametrize("model", ["white", "mixed"])
def test_clipped_realisations_respect_certain_classes(model):
    z = hills()
    r = u.probable_viewshed(z, GT, OBS, 0.2, model=model, n=20, clip=3.0, seed=2)
    c = r["certain"]
    assert (r["p"][c == u.CERTAIN_VISIBLE] == 1).all()
    assert (r["p"][c == u.CERTAIN_HIDDEN] == 0).all()
    assert all((c == k).any() for k in (u.UNCERTAIN, u.CERTAIN_VISIBLE, u.CERTAIN_HIDDEN))


def test_max_distance_is_nan():
    z = hills()
    r = u.probable_viewshed(z, GT, OBS, 0.2, n=2, max_distance=30.0)
    y, x = np.mgrid[0:80, 0:80]
    far = np.hypot((x + 0.5) * RES - OBS[0], 160 - (y + 0.5) * RES - OBS[1]) > 30.0
    assert np.isnan(r["p"][far]).all() and not np.isnan(r["p"][~far]).any()


def test_certain_zero_error_matches_exact():
    z = hills()
    c = u.certain_viewshed(z, GT, OBS, 0.0)
    assert np.array_equal(c == u.CERTAIN_VISIBLE, exact(z)) and (c != u.UNCERTAIN).sum() >= c.size - 1


@pytest.mark.parametrize("seed,e,th", [(1, 0.3, 0.0), (2, 0.6, 1.6), (3, 0.15, 0.0)])
def test_single_field_is_exact(seed, e, th):
    """Observer at a cell centre: both classes equal the exact viewshed under one field per target
    (+e everywhere, -e at observer and target cells to hide; the mirror to show)."""
    z = hills(40, seed)
    gt = (0.0, RES, 0.0, 80.0, 0.0, -RES)
    obs, (ro, co) = (41.0, 39.0), (20, 20)
    c = u.certain_viewshed(z, gt, obs, e, target_height=th)
    rng = np.random.default_rng(seed)
    cells = [(r, k) for r, k in rng.integers(0, 40, (150, 2)) if (r, k) != (ro, co)]
    margin = 1e-6  # stay away from cells the 1e-9 margin may push to UNCERTAIN
    for r, k in cells:
        hide = z + e
        hide[ro, co] -= 2 * e
        hide[r, k] -= 2 * e
        show = 2 * z - hide
        v_hide = Terrain(hide, gt).viewshed(obs, target_height=th)[r, k]
        v_show = Terrain(show, gt).viewshed(obs, target_height=th)[r, k]
        assert (c[r, k] == u.CERTAIN_VISIBLE) == bool(v_hide) or not _robust(hide, gt, obs, th, r, k, margin)
        assert (c[r, k] == u.CERTAIN_HIDDEN) == (not v_show) or not _robust(show, gt, obs, th, r, k, margin)


def _robust(z, gt, obs, th, r, k, d):
    """The exact answer at (r, k) does not change when the target moves by +-d."""
    a = Terrain(z, gt).viewshed(obs, target_height=th + d)[r, k]
    b = Terrain(z, gt).viewshed(obs, target_height=max(th - d, 0.0))[r, k]
    return a == b


def test_bad_inputs():
    z = hills()
    with pytest.raises(ValueError):
        u.probable_viewshed(z, GT, OBS, -1.0)
    with pytest.raises(ValueError):
        u.probable_viewshed(z, GT, OBS, 0.1, n=0)
    with pytest.raises(ValueError):
        u.probable_viewshed(z, GT, OBS, np.ones((3, 3)))
    with pytest.raises(ValueError):
        u.probable_viewshed(z, GT, OBS, 0.1, clip=0)
    with pytest.raises(ValueError):
        u.error_field((10, 10), 1.0, 0.1, "bogus")
    with pytest.raises(ValueError):
        u.error_field((10, 10), 1.0, 0.1, ((-1.0, 0.0),))
