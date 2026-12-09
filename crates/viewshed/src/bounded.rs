//! Viewsheds under a bounded DEM error: which cells are visible, or hidden, for EVERY DEM within
//! the error bound of the given one.
//!
//! Model: the true heights are z_k + d_k at the cell centres with |d_k| <= e_k, and the surface is
//! bilinear between them, as in the exact viewshed (eye = surface at the observer + h, target =
//! cell centre height + th, hidden iff the sight line passes strictly below the surface along a
//! stretch of positive length; no-data patches never block). Along the ray X(s) = O + s (T - O),
//! the surface minus the sight line is
//!
//!   f(s; d) = f0(s) + sum_k d_k c_k(s),   c_k(s) = phi_k(X(s)) - (1 - s) phi_k(O) - s [k = T],
//!
//! (phi_k the bilinear weights; the observer's and target's own heights move with the error too),
//! so for each s the worst case over the box is f0(s) +- sum_k e_k |c_k(s)|. Hence:
//!
//! - **certainly visible** iff f0(s) + sum_k e_k |c_k(s)| <= 0 for every s: exact (the worst
//!   error can be chosen per s, and one s is all blocking needs);
//! - **certainly hidden** if f0(s) - sum_k e_k |c_k(s)| > 0 at some s: always sound, and exact
//!   when the observer is at a cell centre: then no c_k changes sign along the ray (c_k >= 0
//!   off the observer's and target's cells, <= 0 on them), so one error field is the worst
//!   case at every s at once. Off centre, the observer patch's c_k can change sign.
//!
//! Near the target every c_k vanishes (the target's own cell carries it), so ground-level targets
//! are not penalised twice; the same holds at the observer.
//!
//! Floats: every piece is evaluated in local coordinates with O(1) coefficients, and a relative
//! margin of 1e-9 (far above the rounding error) is charged against each certificate, so a cell
//! is marked certain only with room to spare; anything closer is "uncertain". So a certain class
//! is never wrong; uncertain may include a few cells that are in fact certain.

use rayon::prelude::*;

/// Classes in the output.
pub const VISIBLE: i8 = 1;
pub const HIDDEN: i8 = -1;
pub const UNCERTAIN: i8 = 0;
/// No data at the target, or beyond max_distance.
pub const NONE: i8 = 2;

const REL: f64 = 1e-9;

#[derive(Clone, Copy, Debug, Default)]
struct Q {
    c0: f64,
    c1: f64,
    c2: f64,
}

impl Q {
    fn at(&self, t: f64) -> f64 {
        self.c0 + t * (self.c1 + t * self.c2)
    }
    fn add(self, o: Q, k: f64) -> Q {
        Q { c0: self.c0 + k * o.c0, c1: self.c1 + k * o.c1, c2: self.c2 + k * o.c2 }
    }
    fn mag(&self) -> f64 {
        self.c0.abs() + self.c1.abs() + self.c2.abs()
    }
    /// Real roots in the open interval (a, b), sorted.
    fn roots_in(&self, a: f64, b: f64, out: &mut Vec<f64>) {
        let (c0, c1, c2) = (self.c0, self.c1, self.c2);
        let scale = c0.abs() + c1.abs() + c2.abs();
        if scale == 0.0 {
            return;
        }
        if c2.abs() <= 1e-14 * scale {
            if c1 != 0.0 {
                let r = -c0 / c1;
                if r > a && r < b {
                    out.push(r);
                }
            }
            return;
        }
        let disc = c1 * c1 - 4.0 * c2 * c0;
        if disc < 0.0 {
            return;
        }
        let sq = disc.sqrt();
        let q = -0.5 * (c1 + c1.signum() * sq);
        let mut rs = [f64::NAN, f64::NAN];
        if q != 0.0 {
            rs[0] = q / c2;
            rs[1] = c0 / q;
        } else {
            rs[0] = 0.0;
        }
        for r in rs {
            if r > a && r < b {
                out.push(r);
            }
        }
    }
}

/// (a0 + a1 t)(b0 + b1 t)
fn mul(a0: f64, a1: f64, b0: f64, b1: f64) -> Q {
    Q { c0: a0 * b0, c1: a0 * b1 + a1 * b0, c2: a1 * b1 }
}

/// Max of a quadratic over [a, b].
fn qmax(q: &Q, a: f64, b: f64) -> f64 {
    let mut m = q.at(a).max(q.at(b));
    if q.c2 < 0.0 {
        let v = -q.c1 / (2.0 * q.c2);
        if v > a && v < b {
            m = m.max(q.at(v));
        }
    }
    m
}

pub struct Setup<'a> {
    pub z: &'a [f64],
    pub rows: usize,
    pub cols: usize,
    /// per cell, or one value for all
    pub e: &'a [f64],
    /// observer in grid coordinates (column, row of cell centres)
    pub co: f64,
    pub ro: f64,
    pub h: f64,
    pub th: f64,
    /// curvature drop per squared distance, (1 - refraction) / (2 R); 0 for none
    pub k: f64,
    pub res: f64,
    pub max_cells: Option<f64>,
}

impl Setup<'_> {
    fn zc(&self, r: usize, c: usize) -> f64 {
        self.z[r * self.cols + c]
    }
    fn ec(&self, r: usize, c: usize) -> f64 {
        if self.e.len() == 1 {
            self.e[0]
        } else {
            self.e[r * self.cols + c]
        }
    }
    fn patch_of(&self, col: f64, row: f64) -> (usize, usize) {
        let c0 = (col.floor().max(0.0) as usize).min(self.cols - 2);
        let r0 = (row.floor().max(0.0) as usize).min(self.rows - 2);
        (r0, c0)
    }
}

/// Corners of a patch, in the order 00, 01, 10, 11 as (row, col).
fn corners(r0: usize, c0: usize) -> [(usize, usize); 4] {
    [(r0, c0), (r0, c0 + 1), (r0 + 1, c0), (r0 + 1, c0 + 1)]
}

/// Bilinear weights of the patch corners as quadratics in t, with u = u0 + du t, v = v0 + dv t.
fn weights(u0: f64, du: f64, v0: f64, dv: f64) -> [Q; 4] {
    [
        mul(1.0 - u0, -du, 1.0 - v0, -dv),
        mul(u0, du, 1.0 - v0, -dv),
        mul(1.0 - u0, -du, v0, dv),
        mul(u0, du, v0, dv),
    ]
}

/// Classify the target at cell (rt, ct).
pub fn classify(s: &Setup, rt: usize, ct: usize) -> i8 {
    let zt = s.zc(rt, ct);
    if zt.is_nan() {
        return NONE;
    }
    let (cf, rf) = (ct as f64, rt as f64);
    let (du, dv) = (cf - s.co, rf - s.ro);
    let dist_cells = (du * du + dv * dv).sqrt();
    if let Some(m) = s.max_cells {
        if dist_cells > m {
            return NONE;
        }
    }
    let n = du.abs() + dv.abs();
    if n == 0.0 {
        return VISIBLE;
    }
    let l2 = dist_cells * dist_cells * s.res * s.res;
    let kl2 = s.k * l2;

    // crossings with the lattice lines between O and T
    let mut ts: Vec<f64> = Vec::with_capacity(n as usize + 4);
    ts.push(0.0);
    for (o, d) in [(s.co, du), (s.ro, dv)] {
        if d != 0.0 {
            let (a, b) = if d > 0.0 { (o, o + d) } else { (o + d, o) };
            let mut c = a.floor() + 1.0;
            while c < b {
                ts.push((c - o) / d);
                c += 1.0;
            }
        }
    }
    ts.push(1.0);
    ts.sort_by(f64::total_cmp);
    ts.dedup();

    // the observer's patch: the one the ray starts into
    let s_first = ts.get(1).copied().unwrap_or(1.0);
    let (ro0, co0) = s.patch_of(s.co + 0.5 * s_first * du, s.ro + 0.5 * s_first * dv);
    let pco = corners(ro0, co0);
    let (uo, vo) = (s.co - co0 as f64, s.ro - ro0 as f64);
    let wo = weights(uo, 0.0, vo, 0.0).map(|q| q.c0);
    if pco.iter().any(|&(r, c)| s.zc(r, c).is_nan()) {
        return NONE; // the observer is on no data (the caller checks this once)
    }
    let zo: f64 = (0..4).map(|i| s.zc(pco[i].0, pco[i].1) * wo[i]).sum();
    let mut visible = true;
    let nseg = ts.len() - 1;
    let mut roots = Vec::new();
    let mut cs: Vec<(Q, f64)> = Vec::with_capacity(8);
    for j in 0..nseg {
        let (sa, sb) = (ts[j], ts[j + 1]);
        if sb <= sa {
            continue;
        }
        let sm = 0.5 * (sa + sb);
        let (r0, c0) = s.patch_of(s.co + sm * du, s.ro + sm * dv);
        let pc = corners(r0, c0);
        let zk = pc.map(|(r, c)| s.zc(r, c));
        if zk.iter().any(|z| z.is_nan()) {
            continue; // no surface here, in any realisation
        }
        let last = j == nseg - 1;
        let first = j == 0 && !last;
        // parameterisation s = sb0 + sig * t / n
        let (sb0, sig) = if last { (1.0, -1.0) } else if first { (0.0, 1.0) } else { (sm, 1.0) };
        let lo_s = (sa - 1e-12).max(0.0);
        let hi_s = (sb + 1e-12).min(1.0);
        let (mut ta, mut tb) = ((lo_s - sb0) * sig * n, (hi_s - sb0) * sig * n);
        if ta > tb {
            std::mem::swap(&mut ta, &mut tb);
        }
        // shrunk interval for witnesses
        let (wa, wb) = {
            let (a, b) = (((sa + 1e-12) - sb0) * sig * n, ((sb - 1e-12) - sb0) * sig * n);
            (a.min(b), a.max(b))
        };
        // local patch coordinates at t = 0 and their rates per unit t
        let (u0, v0) = if last {
            (cf - c0 as f64, rf - r0 as f64)
        } else if first {
            (uo, vo)
        } else {
            (s.co + sb0 * du - c0 as f64, s.ro + sb0 * dv - r0 as f64)
        };
        let (ru, rv) = (sig * du / n, sig * dv / n);
        let w = weights(u0, ru, v0, rv);
        // 1 - s and s as linear functions of t
        let one_minus_s = Q { c0: 1.0 - sb0, c1: -sig / n, c2: 0.0 };
        let s_lin = Q { c0: sb0, c1: sig / n, c2: 0.0 };
        // f0(t)
        let mut zq = Q::default();
        for i in 0..4 {
            zq = zq.add(w[i], zk[i]);
        }
        let f0 = if last {
            // f0 = -th + t [A1 + (zt + th - zo - h + kL^2) / n] + t^2 [A2 - kL^2 / n^2]
            Q { c0: -s.th, c1: zq.c1 + (zt + s.th - zo - s.h + kl2) / n, c2: zq.c2 - kl2 / (n * n) }
        } else if first {
            Q { c0: -s.h, c1: zq.c1 + (zo + s.h - zt - s.th + kl2) / n, c2: zq.c2 - kl2 / (n * n) }
        } else {
            let c0v = zq.c0 - kl2 * (sb0 * sb0 - sb0) - (zo + s.h) * (1.0 - sb0) - (zt + s.th) * sb0;
            let c1v = zq.c1 + (-kl2 * (2.0 * sb0 - 1.0) + (zo + s.h) - (zt + s.th)) / n;
            Q { c0: c0v, c1: c1v, c2: zq.c2 - kl2 / (n * n) }
        };
        // the c_k: corners of this patch (quadratic), the observer patch's others and T (linear, fixed sign)
        cs.clear();
        let mut extra = Q::default(); // sum of e_k |c_k| for corners not in this patch (non-negative linear)
        for i in 0..4 {
            let (r, c) = pc[i];
            let mut q = w[i];
            if let Some(m) = pco.iter().position(|&p| p == (r, c)) {
                q = q.add(one_minus_s, -wo[m]);
            }
            if (r, c) == (rt, ct) {
                q = q.add(s_lin, -1.0);
            }
            if last || first {
                q.c0 = 0.0; // exactly zero at the endpoint (the weights there are exact)
            }
            cs.push((q, s.ec(r, c)));
        }
        for m in 0..4 {
            if !pc.contains(&pco[m]) && wo[m] != 0.0 {
                extra = extra.add(one_minus_s, s.ec(pco[m].0, pco[m].1) * wo[m]);
            }
        }
        if !pc.contains(&(rt, ct)) {
            extra = extra.add(s_lin, s.ec(rt, ct));
        }
        let mag = f0.mag() + zt.abs() + zo.abs() + s.h + s.th + kl2 + extra.mag()
            + cs.iter().map(|(q, e)| e * q.mag()).sum::<f64>() + 1.0;
        let margin = REL * mag;
        // split at the roots of the c_k
        roots.clear();
        roots.push(ta);
        for (q, e) in &cs {
            if *e > 0.0 {
                q.roots_in(ta, tb, &mut roots);
            }
        }
        roots.push(tb);
        roots.sort_by(f64::total_cmp);
        let endpoint = last || first;
        // the eye's height zo is a rounded sum: at the observer end that is a constant offset
        // (not proportional to t); at the target end zt is exact and the offset enters only
        // through the slope, which `margin` covers
        let zo_eps = if first { 1e-12 * (zo.abs() + 1.0) } else { 0.0 };
        let mut hidden = false;
        for p in roots.windows(2) {
            let (a, b) = (p[0], p[1]);
            if b <= a {
                continue;
            }
            let mid = 0.5 * (a + b);
            let mut sum = Q::default();
            for (q, e) in &cs {
                let sgn = if q.at(mid) >= 0.0 { 1.0 } else { -1.0 };
                sum = sum.add(*q, sgn * e);
            }
            sum = sum.add(extra, 1.0);
            let up = f0.add(sum, 1.0);
            let dn = f0.add(sum, -1.0);
            if visible {
                if endpoint {
                    // up = const + t G(t), t >= 0: need t (G(t) + margin) <= -const
                    let g = Q { c0: up.c1 + margin, c1: up.c2, c2: 0.0 };
                    let tg = Q { c0: 0.0, c1: g.c0, c2: g.c1 };
                    if qmax(&tg, a.max(0.0), b) > -up.c0 - zo_eps {
                        visible = false;
                    }
                } else if qmax(&up, a, b) + margin > 0.0 {
                    visible = false;
                }
            }
            if !hidden {
                let (pa, pb) = (a.max(wa), b.min(wb));
                if pa <= pb {
                    let mut cand = vec![pa, pb, 0.5 * (pa + pb)];
                    if dn.c2 < 0.0 {
                        let v = -dn.c1 / (2.0 * dn.c2);
                        if v > pa && v < pb {
                            cand.push(v);
                        }
                    }
                    for t in cand {
                        let m = if endpoint { margin * t.abs() + zo_eps } else { margin };
                        if dn.at(t) > m {
                            hidden = true;
                            break;
                        }
                    }
                }
            }
        }
        if hidden {
            return HIDDEN;
        }
    }
    if visible {
        VISIBLE
    } else {
        UNCERTAIN
    }
}

/// Classify every cell. Errors are checked by the caller (bindings).
pub fn bounded_viewshed(s: &Setup) -> Vec<i8> {
    let (rows, cols) = (s.rows, s.cols);
    (0..rows * cols).into_par_iter().with_min_len(256).map(|i| classify(s, i / cols, i % cols)).collect()
}
