"""The sky doesn't depend on the order in which a raster's rows and columns are stored."""
import numpy as np
import pytest
import functions

Z = np.random.default_rng(8).normal(0, 1, (12, 15)).cumsum(0).cumsum(1)
GT = (0.0, 2.0, 0.0, 24.0, 0.0, -2.0)
FLIPS = [((0.0, 2.0, 0.0, 0.0, 0.0, 2.0), (slice(None, None, -1), slice(None))),
         ((30.0, -2.0, 0.0, 24.0, 0.0, -2.0), (slice(None), slice(None, None, -1))),
         ((30.0, -2.0, 0.0, 0.0, 0.0, 2.0), (slice(None, None, -1), slice(None, None, -1)))]


@pytest.mark.parametrize("gt,flip", FLIPS)
@pytest.mark.parametrize("f,kind", [(functions.sky_view_factor, "visible_sky"), (functions.sky_view_factor, "isotropic"),
                                    (functions.openness, "positive"), (functions.openness, "negative")])
def test_stored_the_other_way_round(f, kind, gt, flip):
    a, b = f(Z, GT, kind=kind, azimuths=12), f(Z[flip], gt, kind=kind, azimuths=12)
    assert np.allclose(a[flip], b, rtol=0, atol=1e-7)


def test_tiny_distance_returns():
    h = functions.horizon_map(Z, GT, 33.0, max_distance=1e-308)
    assert np.isfinite(h).all()
