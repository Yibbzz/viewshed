"""cumulative and visibility_index: windows, progress, cancelling, exceptions and Ctrl-C."""

import os
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

import functions
import viewshed

GT = (0.0, 1.0, 0.0, 60.0, 0.0, -1.0)


def terrain():
    rng = np.random.default_rng(5)
    z = np.round(rng.normal(0, 1, (60, 60)).cumsum(0))
    z[7, 9] = np.nan
    return z


def observers(n=40):
    return [(1.5 + (i * 13) % 57, 1.5 + (i * 29) % 57, 2.0) for i in range(n)]


BOTH = pytest.mark.parametrize("surface", ["bilinear"])


@BOTH
@pytest.mark.parametrize("max_distance", [0.5, 5.0, 13.0, 1e9, None])
@pytest.mark.parametrize("seed", range(4))
def test_sum_of_viewsheds_on_awkward_rasters(surface, max_distance, seed):
    rng = np.random.default_rng(seed)
    z = rng.integers(0, 4, (31, 27)).astype(float)                # ties everywhere
    if seed % 2:
        z[rng.random(z.shape) < 0.06] = np.nan
    res = [1.0, 0.3][seed % 2]
    gt = (430123.37, res, 0.0, 5412000.71, 0.0, -res)
    obs = []
    for k in range(10):
        r, c = int(rng.integers(0, 31)), int(rng.integers(0, 27))
        z[r, c] = 1.0
        fx, fy = [(0.5, 0.5), (0.0, 0.0), (0.5, 0.0), tuple(rng.random(2))][k % 4]
        obs.append((gt[0] + (c + fx) * res, gt[3] - (r + fy) * res, float(rng.integers(0, 4))))
    kw = dict(target_height=[0.0, 1.0][seed % 2], surface=surface, earth_radius=60.0,
              max_distance=None if max_distance is None else max_distance * res)
    want, good = np.zeros(z.shape, dtype=np.uint32), []
    for x, y, h in obs:
        try:
            want += functions.viewshed(z, gt, (x, y), observer_height=h, **kw)
        except ValueError:                                         # on no-data
            continue
        good.append((x, y, h))
    assert len(good) >= 4
    assert (functions.cumulative(z, gt, good, **kw) == want).all()


@BOTH
def test_progress_counts_up_to_the_total_on_the_calling_thread(surface):
    z, calls = terrain(), []

    def progress(done, total):
        calls.append((done, total, threading.get_ident()))

    got = functions.cumulative(z, GT, observers(), max_distance=12.0, surface=surface, progress=progress)
    assert (got == functions.cumulative(z, GT, observers(), max_distance=12.0, surface=surface)).all()
    done = [c[0] for c in calls]
    assert done == sorted(set(done)) and done[0] >= 1 and done[-1] == 40
    assert {c[1] for c in calls} == {40} and {c[2] for c in calls} == {threading.get_ident()}
    assert [type(v) for v in calls[0][:2]] == [int, int]

    calls.clear()
    vi = functions.visibility_index(z, GT, stride=10, max_distance=12.0, surface=surface, progress=progress)
    assert np.array_equal(vi, functions.visibility_index(z, GT, stride=10, max_distance=12.0, surface=surface),
                          equal_nan=True)
    assert calls[-1][:2] == (36, 36)

    calls.clear()
    assert not functions.cumulative(z, GT, [], progress=progress).any() and not calls


def test_only_false_cancels():
    z = terrain()
    for answer in (None, True, np.True_, 0, "", []):
        functions.cumulative(z, GT, observers(5), max_distance=5.0, progress=lambda d, t: answer)
    for answer in (False, np.False_):
        for fn in (lambda p: functions.cumulative(z, GT, observers(), max_distance=5.0, progress=p),
                   lambda p: functions.visibility_index(z, GT, stride=5, max_distance=5.0, progress=p)):
            calls = []
            with pytest.raises(viewshed.Cancelled):
                fn(lambda d, t: calls.append(d) or answer)
            assert len(calls) == 1                                 # never called again
    assert issubclass(viewshed.Cancelled, RuntimeError)
    # on the very last call too
    with pytest.raises(viewshed.Cancelled):
        functions.cumulative(z, GT, observers(), max_distance=5.0, progress=lambda d, t: d < t)


def test_cancelling_stops_the_work():
    # 3000 full-grid viewsheds would take far longer than the few that are finished
    z = np.random.default_rng(2).normal(0, 1, (200, 200))
    gt = (0.0, 1.0, 0.0, 200.0, 0.0, -1.0)
    obs = [(100.5, 100.5)] * 3000
    t0 = time.monotonic()
    functions.cumulative(z, gt, obs[:30])
    some = time.monotonic() - t0
    t0 = time.monotonic()
    with pytest.raises(viewshed.Cancelled):
        functions.cumulative(z, gt, obs, progress=lambda d, t: False)
    assert time.monotonic() - t0 < 20 * some + 2


def test_exceptions_propagate():
    class Mine(Exception):
        pass

    for at in (1, 20, 40):
        def progress(done, total):
            if done >= at:
                raise Mine(done)

        with pytest.raises(Mine):
            functions.cumulative(terrain(), GT, observers(), max_distance=5.0, progress=progress)
    with pytest.raises(KeyboardInterrupt):
        def progress(done, total):
            raise KeyboardInterrupt
        functions.visibility_index(terrain(), GT, stride=5, max_distance=5.0, progress=progress)
    with pytest.raises(TypeError, match="callable"):
        functions.cumulative(terrain(), GT, observers(), progress=3)
    with pytest.raises(TypeError):                                 # wrong signature
        functions.cumulative(terrain(), GT, observers(), progress=lambda: None)
    # a bad observer is still the error, the lowest one, with or without a callback
    bad = observers()
    bad[17] = bad[30] = (500.0, 1.0, 2.0)
    for progress in (None, lambda d, t: None):
        with pytest.raises(ValueError, match="observer 17: the observer is outside"):
            functions.cumulative(terrain(), GT, bad, max_distance=5.0, progress=progress)


@BOTH
def test_a_callback_may_call_the_package(surface):
    z = terrain()
    inner = functions.cumulative(z, GT, observers(3), surface=surface)

    def progress(done, total):
        assert (functions.cumulative(z, GT, observers(3), surface=surface, progress=lambda d, t: None)
                == inner).all()
        functions.viewshed(z, GT, (30.5, 30.5), surface=surface)

    got = functions.cumulative(z, GT, observers(), max_distance=9.0, surface=surface, progress=progress)
    assert (got == functions.cumulative(z, GT, observers(), max_distance=9.0, surface=surface)).all()


def test_many_threads_with_callbacks_do_not_deadlock():
    z, out, errors = terrain(), [], []

    def run(cancel):
        try:
            out.append(functions.cumulative(z, GT, observers(), max_distance=9.0,
                                           progress=lambda d, t: not cancel or d < 20))
        except viewshed.Cancelled:
            errors.append(1)

    threads = [threading.Thread(target=run, args=(k % 2 == 1,), daemon=True) for k in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(120)
    assert not any(t.is_alive() for t in threads), "deadlock"
    assert len(out) == 4 and len(errors) == 4
    assert all((o == out[0]).all() for o in out)


CTRL_C = """
import os, signal, sys, threading, time
import numpy as np, viewshed
z = np.random.default_rng(2).normal(0, 1, (200, 200))
gt = (0.0, 1.0, 0.0, 200.0, 0.0, -1.0)
def interrupt():
    time.sleep(0.5)
    os.kill(os.getpid(), signal.SIGINT)
progress = None
if sys.argv[1] == "progress":
    progress = lambda d, t: None
threading.Thread(target=interrupt, daemon=True).start()
try:
    viewshed.Terrain(z, gt).cumulative([(100.5, 100.5)] * 1_000_000, progress=progress)
except KeyboardInterrupt:
    print("interrupted")
"""


@pytest.mark.skipif(os.name == "nt", reason="SIGINT to oneself is different on Windows")
@pytest.mark.parametrize("mode", ["progress", "none"])
def test_ctrl_c_stops_a_long_run(mode):
    # the million observers would take hours
    r = subprocess.run([sys.executable, "-c", CTRL_C, mode], capture_output=True, text=True, timeout=120)
    assert r.stdout.strip() == "interrupted", r.stderr
    assert r.returncode == 0
