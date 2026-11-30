"""Independent oracle for hiding height: rationals only; shares no code with the crate, conformance/, horizon_oracle.py or los.
H_w(cell) = min h >= 0 at which the target at the cell centre, h above its value, is seen. On a patch stretch the surface along the
sightline is quadratic in t, so the h needed is sup N(t)/t with N quadratic, fitted through three rational points (no coefficient
formula). Returns (lo, hi) Fractions with hi - lo <= 2^-200 (equal unless the sup is irrational), math.inf, or None on no-data."""
import math
from fractions import Fraction as F

def sqrt_bounds(q, bits=220):
    k = 1 << (2 * bits); n = math.isqrt(q.numerator * k // q.denominator)
    return F(n, 1 << bits), F(n + 1, 1 << bits)

def hiding(z, gt, x, y, eye, r, c, drop=F(0), max_distance=None):
    R, C = len(z), len(z[0]); z_ = lambda i, j: z[min(max(i, 0), R - 1)][min(max(j, 0), C - 1)]
    if math.isnan(z[r][c]): return None
    u = (F(x) - F(gt[0])) / F(gt[1]) - F(1, 2); v = (F(y) - F(gt[3])) / F(gt[5]) - F(1, 2); res = abs(F(gt[1]))
    def patch(a, b):
        j, i = math.floor(a), math.floor(b); k = (z_(i, j), z_(i, j + 1), z_(i + 1, j), z_(i + 1, j + 1))
        return None if any(math.isnan(q) for q in k) else (i, j, [F(float(q)) for q in k])
    def height(p, a, b):
        i, j, k = p; w = (1 - (a - j), a - j), (1 - (b - i), b - i)
        return sum(k[2 * m + n] * w[1][m] * w[0][n] for m in (0, 1) for n in (0, 1))
    p = next((q for a in ((u, u - 1) if u.denominator == 1 else (u,)) for b in ((v, v - 1) if v.denominator == 1 else (v,)) for q in [patch(a, b)] if q), None)
    if p is None: raise ValueError('watcher on no-data')
    ze = height(p, u, v) + F(eye); du, dv = c - u, r - v; d2 = (du * du + dv * dv) * res * res
    if max_distance is not None and d2 > F(max_distance) ** 2: return math.inf
    if du == 0 and dv == 0: return F(0), F(0)
    bend = F(drop) * d2; zt = F(float(z[r][c]))
    ts = {F(0), F(1)}
    for a, d in ((u, du), (v, dv)):
        if d: ts |= {t for t in ((k - a) / d for k in range(math.floor(min(a, a + d)), math.ceil(max(a, a + d)) + 1)) if 0 < t < 1}
    ts = sorted(ts); lo = hi = F(0)
    for a, b in zip(ts, ts[1:]):
        m = (a + b) / 2; p = patch(u + m * du, v + m * dv)
        if p is None and du == 0 and u.denominator == 1: p = patch(u - 1, v + m * dv)     # along a line of cell centres:
        elif p is None and dv == 0 and v.denominator == 1: p = patch(u + m * du, v - 1)   # the patch on its other side
        if p is None: continue
        N = lambda t: height(p, u + t * du, v + t * dv) - ze - t * (zt - bend - ze) - bend * t * t
        fa, fm, fb = N(a), N(m), N(b); w = b - a
        n2 = 2 * (fa - 2 * fm + fb) / (w * w); n1 = (fb - fa) / w - n2 * (a + b); n0 = fa - n1 * a - n2 * a * a
        cand = [(fb / b, fb / b)]
        if a > 0: cand.append((fa / a, fa / a))
        elif fa > 0: return math.inf                   # the eye is under the surface where this stretch starts
        elif fa == 0: cand.append((n1, n1))            # limit at the eye
        if n0 < 0 and n2 < 0 and a * a < n0 / n2 < b * b:          # interior maximum of n1 + n2 t + n0 / t
            s, e = sqrt_bounds(n0 * n2); cand.append((n1 - 2 * e, n1 - 2 * s))
        lo = max([lo] + [q[0] for q in cand]); hi = max([hi] + [q[1] for q in cand])
    return lo, hi

def hiding_all(z, gt, watchers, r, c, **kw):
    """H over watchers [(x, y, eye)]: None on no-data, inf without watchers"""
    if math.isnan(z[r][c]): return None
    H = [h for h in (hiding(z, gt, x, y, e, r, c, **kw) for x, y, e in watchers) if h != math.inf]
    return (min(h[0] for h in H), min(h[1] for h in H)) if H else math.inf
