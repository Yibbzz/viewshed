"""Options that came in separately, together."""
import numpy as np
import pytest
import viewshed


@pytest.mark.parametrize("surface", ["rviewshed", "bilinear"])
def test_crop_with_limits(surface):
    dem = np.random.default_rng(2).normal(0, 1, (30, 41))
    gt = (500.0, 10.0, 0.0, 900.0, 0.0, -10.0)
    kw = dict(surface=surface, max_distance=80.0, min_distance=25.0, azimuth=(330, 80),
              elevation=(-30, 2), observer_height=9.0)
    full = viewshed.viewshed(dem, gt, (705.0, 765.0), **kw)
    part, window = viewshed.viewshed(dem, gt, (705.0, 765.0), crop=True, **kw)
    assert np.array_equal(part, full[window]) and part.sum() == full.sum() > 0
