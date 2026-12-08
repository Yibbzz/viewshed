"""viewshed.experimental: Tin against an independent Fraction oracle; bounded_viewshed against
the exact viewshed (error 0), random and extreme error fields (soundness), and worst-case fields
(exactness of VISIBLE)."""
from fractions import Fraction as F

import numpy as np
import pytest

import viewshed as v
from viewshed.experimental import HIDDEN, NO_DATA, OUTSIDE, UNCERTAIN, VISIBLE, Tin, bounded_viewshed


# ---------------------------------------------------------------- Tin

def _orient(a, b, c):
    return (a[0] - c[0]) * (b[1] - c[1]) - (a[1] - c[1]) * (b[0] - c[0])


def _height(pts, tris, x, y):
    p = (F(x), F(y))
    for t in tris:
        a, b, c = (tuple(map(F, pts[i][:2])) for i in t)
        if _orient(a, b, c) < 0:
            b, c, t = c, b, (t[0], t[2], t[1])
        wa, wb, wc = _orient(b, c, p), _orient(c, a, p), _orient(a, b, p)
        if wa >= 0 and wb >= 0 and wc >= 0:
            return (wa * F(pts[t[0]][2]) + wb * F(pts[t[1]][2]) + wc * F(pts[t[2]][2])) / (wa + wb + wc)
    return None


def _los(pts, tris, a, b):
    za, zb = _height(pts, tris, a[0], a[1]), _height(pts, tris, b[0], b[1])
    if za is None or zb is None:
        return None
    E = (F(a[0]), F(a[1]), za + F(a[2]))
    P = (F(b[0]), F(b[1]), zb + F(b[2]))
    dx, dy = P[0] - E[0], P[1] - E[1]
    den = dx * dx + dy * dy
    edges = {(min(i, j), max(i, j)) for t in tris for i, j in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0]))}
    for i, j in edges:
        A, B = tuple(map(F, pts[i])), tuple(map(F, pts[j]))
        for V in (A, B):
            if _orient(E, P, V) == 0 and den:
                t = ((V[0] - E[0]) * dx + (V[1] - E[1]) * dy) / den
                if 0 < t < 1 and V[2] > E[2] + t * (P[2] - E[2]):
                    return False
        d1, d2, d3, d4 = _orient(E, P, A), _orient(E, P, B), _orient(A, B, E), _orient(A, B, P)
        if d1 * d2 < 0 and d3 * d4 < 0:
            u, t = d1 / (d1 - d2), d3 / (d3 - d4)
            if A[2] + u * (B[2] - A[2]) > E[2] + t * (P[2] - E[2]):
                return False
    return True


def _lattice_tin(n, rng, ties):
    pts, tris = [], []
    for j in range(n):
        for i in range(n):
            z = float(rng.integers(0, 4)) if ties else float(rng.random() * 3)
            jit = 0.0 if ties or i in (0, n - 1) or j in (0, n - 1) else 0.3
            pts.append((400000.0 + i + jit * (rng.random() - 0.5), 5400000.0 + j + jit * (rng.random() - 0.5), z))
    for j in range(n - 1):
        for i in range(n - 1):
            a = j * n + i
            b, c, d = a + 1, a + n, a + n + 1
            tris += [(a, b, d), (a, d, c)] if rng.random() < 0.5 else [(a, b, c), (b, d, c)]
    return np.array(pts), np.array(tris, dtype=np.int64)


@pytest.mark.parametrize("ties", [False, True])
def test_tin_matches_a_fraction_oracle(ties):
    rng = np.random.default_rng(11 + ties)
    pts, tris = _lattice_tin(7, rng, ties)
    tin = Tin(pts, tris)
    plist, tl = [tuple(map(float, p)) for p in pts], [tuple(map(int, t)) for t in tris]
    for _ in range(120):
        if ties and rng.random() < 0.5:
            a = (400000.0 + rng.integers(0, 7), 5400000.0 + rng.integers(0, 7))
            b = (400000.0 + rng.integers(0, 7), 5400000.0 + rng.integers(0, 7))
        else:
            a = tuple(400000.0 + rng.random(2) * 6)
            b = tuple(400000.0 + rng.random(2) * 6)
            a, b = (a[0], a[1] + 5000000.0), (b[0], b[1] + 5000000.0)
        ha, hb = float(rng.integers(0, 4)) / 2, float(rng.integers(0, 3)) / 2
        assert tin.line_of_sight((*a, ha), (*b, hb)) == _los(plist, tl, (*a, ha), (*b, hb))


def test_tin_viewshed_codes_and_a_touch():
    pts = [(float(i), float(j), 2.0 if i == 5 else 0.0) for j in range(11) for i in range(11)]
    tris = []
    for j in range(10):
        for i in range(10):
            a = j * 11 + i
            tris += [(a, a + 1, a + 12), (a, a + 12, a + 11)]
    tin = Tin(pts, tris)
    assert tin.triangle_count == 200
    assert tin.height(5.0, 3.5) == 2.0
    # eye 3 at x 1, target 1 at x 9: the line is at 2 over the ridge (x 5): touching, visible
    got = tin.viewshed((1.0, 5.0), [(9.0, 5.0), (9.0, 5.5), (20.0, 5.0)], height=3.0, target_height=1.0)
    assert got.tolist() == [VISIBLE, VISIBLE, OUTSIDE]
    assert tin.viewshed((1.0, 5.0), [(9.0, 5.0)], height=3.0, target_height=0.999999999).tolist() == [HIDDEN]
    assert tin.viewshed((1.0, 5.0), [(9.0, 5.0)], height=3.0, target_height=1.0, max_distance=7.9).tolist() == [OUTSIDE]
    assert tin.line_of_sight((-1.0, 5.0, 1.0), (9.0, 5.0, 1.0)) is None


# ---------------------------------------------------------------- bounded_viewshed

def _dems():
    rng = np.random.default_rng(4)
    yy, xx = np.mgrid[0:45, 0:45]
    smooth = 20 * np.sin(xx / 7.0) * np.cos(yy / 9.0) + rng.normal(0, 0.3, xx.shape)
    ties = rng.integers(0, 5, (31, 31)).astype(float)
    holes = smooth[:31, :31].copy()
    holes[5:8, 20:24] = np.nan
    return [("smooth", smooth), ("ties", ties), ("holes", holes)]


def _setup(dem):
    rows, cols = dem.shape
    tr = (0.0, 1.0, 0.0, float(rows), 0.0, -1.0)
    obs = (cols // 2 + 0.8, rows - rows // 2 - 0.1)
    return tr, obs


@pytest.mark.parametrize("name,dem", _dems())
@pytest.mark.parametrize("th", [0.0, 1.6])
def test_bounded_with_no_error_is_the_exact_viewshed(name, dem, th):
    tr, obs = _setup(dem)
    for curv in (False, True):
        exact = v.Terrain(dem, tr, curvature=curv).viewshed(obs, height=1.6, target_height=th)
        b = bounded_viewshed(dem, tr, obs, 0.0, target_height=th, curvature=curv)
        data = ~np.isnan(dem)
        assert ((b == VISIBLE) == (exact & data)).sum() >= data.sum() - 2  # at most a borderline cell or two
        assert not ((b == VISIBLE) & ~exact).any() and not ((b == HIDDEN) & exact).any()
        assert (b[~data] == NO_DATA).all()


@pytest.mark.parametrize("name,dem", _dems())
@pytest.mark.parametrize("e", [0.1, 1.0])
def test_bounded_is_never_contradicted(name, dem, e):
    rng = np.random.default_rng(9)
    tr, obs = _setup(dem)
    for th in (0.0, 1.6):
        b = bounded_viewshed(dem, tr, obs, e, target_height=th, curvature=False)
        assert set(np.unique(b)) <= {VISIBLE, HIDDEN, UNCERTAIN, NO_DATA}
        for k in range(6):
            d = rng.uniform(-e, e, dem.shape) if k % 2 else e * rng.choice([-1.0, 1.0], dem.shape)
            ex = v.Terrain(dem + d, tr, curvature=False).viewshed(obs, height=1.6, target_height=th)
            assert not ((b == VISIBLE) & ~ex).any()
            assert not ((b == HIDDEN) & ex).any()


def _worst(dem, co, ro, rt, ct, s, e):
    """The error field that raises the surface against the sight line most at ray parameter s."""
    rows, cols = dem.shape

    def patch(c, r):
        return min(max(int(np.floor(r)), 0), rows - 2), min(max(int(np.floor(c)), 0), cols - 2)

    def w(u, t):
        return {(0, 0): (1 - u) * (1 - t), (0, 1): u * (1 - t), (1, 0): (1 - u) * t, (1, 1): u * t}

    du, dv = ct - co, rt - ro
    r0o, c0o = patch(co + 1e-9 * du, ro + 1e-9 * dv)
    col, row = co + s * du, ro + s * dv
    r0, c0 = patch(col, row)
    coef = {}
    for (a, b), x in w(col - c0, row - r0).items():
        coef[(r0 + a, c0 + b)] = coef.get((r0 + a, c0 + b), 0.0) + x
    for (a, b), x in w(co - c0o, ro - r0o).items():
        coef[(r0o + a, c0o + b)] = coef.get((r0o + a, c0o + b), 0.0) - (1 - s) * x
    coef[(rt, ct)] = coef.get((rt, ct), 0.0) - s
    d = np.full(dem.shape, e)
    for k, c in coef.items():
        d[k] = e if c >= 0 else -e
    return d


def test_bounded_visible_is_exact():
    """Worst-case fields: no certainly-visible target is hidden by one (soundness), and every
    uncertain target sampled is hidden by one (VISIBLE is the exact set)."""
    rng = np.random.default_rng(17)
    dem = _dems()[0][1][:31, :31].copy()
    rows, cols = dem.shape
    tr, obs = _setup(dem)
    co, ro = obs[0] - 0.5, rows - obs[1] - 0.5
    for th, e in ((0.0, 0.1), (1.6, 0.5)):
        b = bounded_viewshed(dem, tr, obs, e, target_height=th, curvature=False)
        vis, unc = np.argwhere(b == VISIBLE), np.argwhere(b == UNCERTAIN)
        for rt, ct in vis[rng.choice(len(vis), min(15, len(vis)), replace=False)]:
            for s in rng.random(4):
                t = v.Terrain(dem + _worst(dem, co, ro, rt, ct, s, e), tr, curvature=False)
                assert t.line_of_sight((obs[0], obs[1], 1.6), (ct + 0.5, rows - rt - 0.5, th))
        for rt, ct in unc[rng.choice(len(unc), min(15, len(unc)), replace=False)]:
            assert any(not v.Terrain(dem + _worst(dem, co, ro, rt, ct, s, e), tr, curvature=False)
                       .line_of_sight((obs[0], obs[1], 1.6), (ct + 0.5, rows - rt - 0.5, th))
                       for s in np.linspace(0.02, 0.98, 49))


def test_bounded_per_cell_error_and_checks():
    dem = _dems()[0][1][:21, :21]
    tr, obs = _setup(dem)
    one = bounded_viewshed(dem, tr, obs, 0.3)
    per = bounded_viewshed(dem, tr, obs, np.full(dem.shape, 0.3))
    assert (one == per).all()
    with pytest.raises(ValueError):
        bounded_viewshed(dem, tr, obs, -0.1)
    with pytest.raises(ValueError):
        bounded_viewshed(dem, tr, obs, np.zeros((3, 3)))
    with pytest.raises(ValueError):
        bounded_viewshed(dem, tr, (-5.0, 3.0), 0.1)
