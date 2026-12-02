"""Links found by the 2026-11-30 review: where rounding decides which patch a link is on, multiple
roots, short links far from the origin, roots next to an end."""
import math
import time
from fractions import Fraction as F

import numpy as np
import pytest
from conformance import functions

from conformance import fresnel_oracle as fo


def check(z, gt, a, b, f=1e9, seconds=20):
    for p, q in ((a, b), (b, a)):
        t0 = time.time()
        got = functions.fresnel_clearance(z, gt, p, q, f, curvature=False)
        assert time.time() - t0 < seconds
        want = fo.fresnel_clearance(z, gt, a, b, f)[2]
        assert got == want or abs(got - want) <= 1e-9 + 1e-12 * abs(want), (a, b, got, want)


def test_column_that_rounds_to_a_grid_line():
    # x = (k + 0.5) res in floats, but below it exactly; no data on one side
    res, hit = 0.1, None
    for k in range(1, 40):
        x = (k + 0.5) * res
        for _ in range(3):
            u = F(x) / F(res) - F(1, 2)
            if u < k and float(u) == k:
                hit = hit or (float(x), k)
            x = np.nextafter(x, 0)
    x, k = hit
    z = np.zeros((12, k + 4))
    z[4:8, k - 1] = np.nan
    z[5:7, k:] = 5.0
    gt = (0.0, res, 0.0, 12 * res, 0.0, -res)
    check(z, gt, (x, gt[3] - 1.5 * res, 1.0), (x, gt[3] - 10.5 * res, 1.0))


@pytest.mark.parametrize("kind", ["line", "diagonal", "slope2"])
@pytest.mark.parametrize("seed", range(40))
def test_inexact_grid_lines_and_vertices(kind, seed):
    rng = np.random.default_rng(seed)
    n, res = 12, float(rng.choice([0.1, 0.3, 1 / 3, 30.1]))
    x0, y0 = float(rng.choice([0, 1000.3, 500000.7])), float(rng.choice([0, 4e6 + 0.1, 77.7]))
    gt = (x0, res, 0.0, y0, 0.0, -res)
    z = rng.integers(0, 5, (n, n)) * res
    z[rng.random((n, n)) < 0.06] = np.nan
    i, j, k = int(rng.integers(0, 6)), int(rng.integers(0, 6)), int(rng.integers(1, 6))
    p, q = {"line": ((0, i), (n - 1, i)), "diagonal": ((i, j), (i + k, j + k)), "slope2": ((i % 2, j), (i % 2 + 2 * k, j + k))}[kind]
    ends = [(float(x0 + (c + 0.5) * res), float(y0 - (r + 0.5) * res), 2 * res) for r, c in (p, q)]
    try:
        fo.fresnel_clearance(z, gt, *ends, 1e9)
    except ValueError:
        pytest.skip("an end on no-data")
    check(z, gt, *ends)


def test_multiple_roots():
    z = np.array([[-1000.0, 0.0, 0.0], [-1000.0, 0.0, 256.0]])
    gt = (0.0, 1.0, 0.0, 2.0, 0.0, -1.0)
    for base in (0.0, 4000.0):
        check(z + base, gt, (1.125, 1.25, 378.0), (2.125, 0.75, 25.0), 8e10)
    z = np.array([[0.0, 0.0], [0.0, 512.0]])
    for base in (0.0, 4000.0):
        check(z + base, gt, (0.75, 1.25, 27.0), (1.25, 0.75, 25.0), 8e10)


def test_oracle_counts_multiple_roots():
    for ends in ((F(0), F(1)), (F(1, 2), F(1)), (F(0), F(1, 2))):
        p = [F(-1, 8), F(3, 4), F(-3, 2), F(1)]                # (t - 1/2)^3
        roots = fo._roots(p, *ends)
        assert len(roots) == (ends[0] < F(1, 2)) and all(u <= F(1, 2) <= v for u, v in roots)


@pytest.mark.parametrize("length", [0.01, 0.03, 0.3])
def test_short_links_far_out(length):
    gt = (0.0, 0.3, 0.0, 1.2, 0.0, -0.3)
    x = 20000 * 0.3 + 0.07
    check(np.zeros((4, 20004)), gt, (x, 0.61, 10.0), (x + length, 0.6, 10.0), 8e10)


@pytest.mark.parametrize("ha,hb,d", [(1e-3, 1e3, 100), (1e-9, 1e3, 100), (1e-20, 1e3, 100), (1e-30, 1e4, 1), (1e-40, 1e6, 100)])
def test_roots_next_to_an_end(ha, hb, d):
    # over flat ground the worst ratio is 2 sqrt(ha hb / (lambda d))
    got = functions.fresnel_clearance(np.zeros((4, 120)), (0.0, 1.0, 0.0, 4.0, 0.0, -1.0),
                                     (1.5, 2.2, ha), (1.5 + d, 2.2, hb), 8e10, curvature=False)
    want = 2 * math.sqrt(ha * hb / (299792458 / 8e10 * d))
    assert abs(got - want) <= 1e-9 + 1e-12 * want, (got, want)


def test_huge_wall():
    z = np.zeros((4, 12))
    z[:, 6] = 1e307
    # 0.6.1: heights past +-1e7 are refused (before, the clearance was < -1e306)
    with pytest.raises(ValueError, match="beyond"):
        functions.fresnel_clearance(z, (0.0, 1.0, 0.0, 4.0, 0.0, -1.0), (1.5, 2.2, 5.0), (10.5, 2.2, 5.0), 1e9, curvature=False)


@pytest.mark.parametrize("wall", [1e150, 1e155, 1e200, 1e306, 1e307, 1.7e308])
def test_huge_walls_never_look_clear(wall):
    # an unmasked no-data value such as DBL_MAX (review 2026-11-30)
    z = np.zeros((12, 30))
    z[:, 14] = wall
    a, b = (1.7, 6.1, 3.0), (27.2, 5.2, 3.0)
    # 0.6.1: refused, as past +-1e7 (before, the clearance was < -wall / 1e3)
    with pytest.raises(ValueError, match="beyond"):
        functions.fresnel_clearance(z, (0.0, 1.0, 0.0, 12.0, 0.0, -1.0), a, b, 1e9, curvature=False)


def walls(cols, wall):
    z = np.zeros((8, cols))
    z[:, cols - 60:] = wall
    z[:, :cols - 110] = wall
    return z


@pytest.mark.parametrize("wall", [30.0, 60.0])
def test_end_beside_a_wall_far_from_the_origin(wall):
    # the end's height has the rounding of its position, times the wall's slope
    gt = (500000.1, 0.1, 0.0, 4000000.1, 0.0, -0.1)
    z, rng = walls(60000, wall), np.random.default_rng(7)
    links = [((505994.05378999707, 3999999.696172383, 1.8936563311955092), (505989.14966865355, 3999999.5976048163, 0.6000350131506521))]
    for _ in range(25):
        (xa, ya, _), (xb, yb, _) = links[0]
        links.append(((xa + rng.uniform(-0.04, 0.04), ya + rng.uniform(-0.1, 0.1), rng.uniform(0.3, 2)),
                      (xb + rng.uniform(-0.04, 0.04), yb + rng.uniform(-0.1, 0.1), rng.uniform(0.3, 2))))
    for a, b in links:
        check(z, gt, a, b, 8e10)


def test_column_difference_that_underflows():
    z = np.zeros((8, 4))
    z[3:5, 0], z[3:5, 1] = np.nan, 5.0
    check(z, (-150.0, 100.0, 0.0, 0.0, 0.0, -100.0), (0.0, -120.0, 10.0), (-5e-324, -720.0, 10.0))


def test_intervisible_end_beside_a_wall():
    # 0.6.1: 1,000,000 columns is past the 100,000 the exact bounds assume, so it is refused (the
    # case, which found a bug in 0.5.0, was answered as the oracle does before)
    cols, res = 1000000, 1 / 3
    z = np.zeros((8, cols))
    z[:, cols - 60:], z[:, cols - 75], z[:, :cols - 90] = 1e5, 0.5, 1e5
    gt = (0.1, res, 0.0, 4000000.1, 0.0, -res)
    a, b = (333313.26666736236, 3999998.331594243, 0.05), (333303.5999991166, 3999999.2639281666, 0.49351068894247624)
    with pytest.raises(ValueError, match="100,000"):
        functions.intervisible(z, gt, a, b, curvature=False)
