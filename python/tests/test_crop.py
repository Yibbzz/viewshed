"""crop=True is the full answer cut to a window that holds every cell within max_distance."""
import numpy as np
import pytest
import functions

GTS = [(500.0, 10.0, 0.0, 900.0, 0.0, -10.0), (0.0, 0.25, 0.0, 0.0, 0.0, 0.25)]


@pytest.mark.parametrize("surface", ["rviewshed", "bilinear"])
@pytest.mark.parametrize("gt", GTS)
@pytest.mark.parametrize("cells", [0.3, 0.6, 1.0, 5.0, 7.3, 40.0, None])
@pytest.mark.parametrize("at", [(0.01, 0.02), (20.5, 13.5), (20.99, 13.0), (40.9, 29.9)])
def test_crop_is_the_full_result_in_a_window(surface, gt, cells, at):
    dem = np.random.default_rng(1).normal(0, 1, (30, 41))
    xy = gt[0] + at[0] * gt[1], gt[3] + at[1] * gt[5]
    kw = dict(surface=surface, observer_height=9.0,
              max_distance=None if cells is None else cells * abs(gt[1]))
    full = functions.viewshed(dem, gt, xy, **kw)
    part, window = functions.viewshed(dem, gt, xy, crop=True, **kw)
    assert np.array_equal(part, full[window]) and part.shape == dem[window].shape
    assert part.sum() == full.sum()
    assert part[int(at[1]) - window[0].start, int(at[0]) - window[1].start].size == 1
    if cells is None:
        assert part.shape == dem.shape
    elif cells < 8:
        assert max(part.shape) <= 2 * cells + 6      # tight
    assert part.base is None                         # doesn't keep the full array alive


def test_infinite_distance_is_the_whole_raster():
    full, window = functions.viewshed(np.zeros((4, 5)), GTS[0], (505.0, 895.0),
                                     max_distance=1e308, crop=True)
    assert full.shape == (4, 5)
