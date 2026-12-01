"""Windowed viewsheds against the oracles: viewshed.cumulative with a max_distance computes
each observer on its own window, so every job here has one, and every bilinear way through
the cells (VIEWSHED_MODE) runs on the window. The oracles work on the whole raster."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from conformance import oracle_fast  # noqa: E402
from conformance import oracle_rviewshed as orv  # noqa: E402
from conformance.adapters import PythonBindings  # noqa: E402

PY = PythonBindings()
pytestmark = pytest.mark.skipif(not PY.available(),
                                reason="viewshed bindings not built (maturin develop in python/)")

import test_rust_bilinear as bilinear_jobs  # noqa: E402
import test_rust_sweep as sweep_jobs  # noqa: E402

ORACLE = oracle_fast.fastest()


def _limited(job, k):
    """The job with a max_distance that cuts its raster (on ties for whole cells)."""
    n, res = max(job.dem.shape), abs(job.gt[1])
    cells = [2.0, n / 3, float(n // 4 + 1), n / 2][k % 4]
    job.max_distance = float(cells * res)
    return job


def _bilinear():
    jobs = [*bilinear_jobs.random_jobs(), *bilinear_jobs.near_lattice_jobs(),
            *bilinear_jobs.near_blocker_jobs(), *bilinear_jobs.beside_nodata_jobs()]
    return [_limited(j, k) for k, j in enumerate(jobs)]


def _seen(job):
    from conformance import functions
    return functions.viewshed(job.dem, job.gt, job.observer, job.observer_height, job.target_height, job.max_distance,
                              surface="rviewshed", **job.curve_kwargs())


def _counts(job, surface):
    from conformance import functions
    x, y = job.observer
    # the observer twice: counts add up
    return functions.cumulative(job.dem, job.gt, [(x, y, job.observer_height)] * 2,
                               target_height=job.target_height, max_distance=job.max_distance,
                               surface=surface, **job.curve_kwargs())


@pytest.mark.parametrize("mode", ["rows", "horizon", "sector", "sector4"])
@pytest.mark.parametrize("job", _bilinear())
def test_bilinear_windows_equal_the_oracle(job, mode, monkeypatch):
    monkeypatch.setenv("VIEWSHED_MODE", "sector" if mode == "sector4" else mode)
    if mode.startswith("sector"):
        monkeypatch.setenv("VIEWSHED_CHECK", "1")
    if mode == "sector4":
        monkeypatch.setenv("VIEWSHED_SECN", "4")
    kw = {"clearance": False} if ORACLE.__name__.endswith("oracle_numba") else {}
    try:
        theirs = ORACLE.viewshed(job.dem, job.gt, job.observer, job.observer_height,
                                 job.target_height, job.max_distance, **job.curve_kwargs(), **kw)[0]
    except ValueError:                    # observer on no-data
        with pytest.raises(ValueError):
            _counts(job, "bilinear")
        return
    assert (_counts(job, "bilinear") == 2 * theirs.astype(np.uint32)).all()


@pytest.mark.parametrize("job", [_limited(j, k) for k, j in enumerate(
    [*sweep_jobs.random_jobs(40, seed=9), *bilinear_jobs.near_lattice_jobs()])])
def test_rviewshed_with_a_distance_equals_the_oracle(job):
    try:
        theirs = orv.viewshed(job.dem, job.gt, job.observer, job.observer_height,
                              job.target_height, job.max_distance, **job.curve_kwargs())
    except ValueError:
        with pytest.raises(ValueError):
            _seen(job)
        return
    assert (_seen(job) == theirs).all()
