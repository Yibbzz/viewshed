//! Hiding heights: for a cell and a watcher, the lowest height above the cell's surface at which
//! the watcher sees a target there (the target is hidden below it, and seen at it).
//!
//! With t from 0 at the eye to 1 at the target, a target h above the cell is seen when, over every
//! patch the sightline meets, h t >= N(t) = surface(t) - ze - t (zt - bend - ze) - bend t^2
//! (positions on the line, curvature drop included). So the height is the largest of 0 and
//! sup N(t) / t, and N is a quadratic n0 + n1 t + n2 t^2 on each patch: the sup of
//! n1 + n2 t + n0 / t is at an end, or at t^2 = n0 / n2 when both are negative.
//!
//! Floats bracket it: every patch the line may meet (its stretch widened by the rounding) gives an
//! upper bound, every point certainly on one a lower bound, both with the errors added. Stretches
//! that a bound from the highest cell around them puts below what is already needed are skipped.
//! If the bracket is wider than the tolerance, the stretches that matter are settled in rationals.

use crate::bilinear::FLOOR;
use super::*;
use crate::pyramid::MaxPyramid;
use crate::{Observer as Watcher, Options};

/// Heights within `1e-9 res + 1e-12 |h|` of the exact ones.
fn tol(res: f64, h: f64) -> f64 {
    1e-9 * res + 1e-12 * h
}

/// Per cell, the lowest height any of `watchers` sees a target at: +inf if none can (too far, or
/// no watchers), NaN on no-data.
pub(crate) fn hiding_height(grid: &Grid, watchers: &[Watcher], opts: &Options) -> Result<Vec<f64>, Error> {
    let pyr = MaxPyramid::new(grid);
    let mut out: Vec<f64> = grid.z.iter().map(|z| if z.is_nan() { f64::NAN } else { f64::INFINITY }).collect();
    let setups = watchers
        .iter()
        .enumerate()
        .map(|(index, w)| {
            let fail = |e| Error::Observer { index, error: Box::new(e) };
            if !(w.height >= 0.0 && w.height.is_finite()) {
                return Err(fail(Error::InvalidPointHeight { pair: index }));
            }
            let o = Options { observer_height: w.height, ..opts.clone() };
            setup(grid, w.x, w.y, &o).map(|s| (s, w.height)).map_err(fail)
        })
        .collect::<Result<Vec<_>, _>>()?;
    for (s, eye) in &setups {
        let line = Line { grid, pyr: &pyr, s, eye: *eye, whole_u: s.ue_x.is_integer(), whole_v: s.ve_x.is_integer() };
        out.par_chunks_mut(grid.cols).enumerate().for_each(|(r, row)| {
            let mut stack = Vec::new();
            for (c, h) in row.iter_mut().enumerate().filter(|(_, h)| !h.is_nan()) {
                if opts.max_distance.map_or(true, |m| within(s, r as i64, c as i64, m)) {
                    *h = h.min(line.height(r as i64, c as i64, &mut stack));
                }
            }
        });
    }
    Ok(out)
}

struct Line<'a> {
    grid: &'a Grid<'a>,
    pyr: &'a MaxPyramid,
    s: &'a Setup,
    eye: f64,
    /// is the watcher exactly on a line of cell centres?
    whole_u: bool,
    whole_v: bool,
}

/// Bound on the error of g2 = e3 du dv - bend (its bend part is counted with g1's).
fn e_g2(d01: f64, d10: f64, zabs: f64, steep: f64, cells: f64, ep: f64) -> f64 {
    8.0 * U * (zabs + d01.abs() + d10.abs()) * cells * cells + 2.0 * steep * ep * (1.0 + cells) + FLOOR
}

impl Line<'_> {
    fn height(&self, r: i64, c: i64, stack: &mut Vec<(f64, f64)>) -> f64 {
        let (grid, s) = (self.grid, self.s);
        let (rows, cols) = (grid.rows as i64, grid.cols as i64);
        let (du, dv) = (c as f64 - s.ue, r as f64 - s.ve);
        let coord = s.ue.abs() + s.ve.abs() + du.abs() + dv.abs() + 2.0;
        // positions on the line are within this of the exact ones (cells, along either axis)
        let ep = 8.0 * U * coord + 2.0 * (s.e_ue + s.e_ve) + FLOOR;
        let exact_du = self.whole_u && s.e_ue == 0.0;
        let exact_dv = self.whole_v && s.e_ve == 0.0;
        if exact_du && exact_dv && du == 0.0 && dv == 0.0 {
            return 0.0;
        }
        let (zt, ze) = (grid.at(r as usize, c as usize), s.ze);
        let d2 = (du * du + dv * dv) * s.res * s.res;
        let bend = s.drop * d2;
        let e_bend = 16.0 * U * bend.abs() + 4.0 * s.drop.abs() * s.res * s.res * (du.abs() + dv.abs() + ep) * ep + FLOOR;
        let fall = zt - bend - ze;
        let e_fall = 4.0 * U * (zt.abs() + bend.abs() + ze.abs()) + s.e_ze + e_bend + FLOOR;
        let cells = du.abs() + dv.abs();
        let (mut lo, mut hi) = (0.0f64, 0.0f64);
        let mut open: Vec<(f64, f64, f64)> = Vec::new(); // (t0, t1, its upper bound)
        stack.clear();
        stack.push((0.0, 1.0));
        while let Some((t0, t1)) = stack.pop() {
            // the highest cell around the stretch bounds the surface on it
            let (ua, ub) = (s.ue + t0 * du, s.ue + t1 * du);
            let (va, vb) = (s.ve + t0 * dv, s.ve + t1 * dv);
            let (c_lo, c_hi) = (ua.min(ub).floor() as i64, ua.max(ub).floor() as i64);
            let (r_lo, r_hi) = (va.min(vb).floor() as i64, va.max(vb).floor() as i64);
            let top = self.pyr.max_in(r_lo - 1, r_hi + 2, c_lo - 1, c_hi + 2);
            if top == f64::NEG_INFINITY {
                continue; // no surface
            }
            let rise = top - ze + s.e_ze + 4.0 * U * (top.abs() + ze.abs()) + FLOOR;
            let over = if rise > 0.0 { rise / t0 } else { rise / t1 };
            let bound = over - fall - (bend * t0).min(bend * t1);
            if bound + e_fall + e_bend + 1e-14 * (over.abs() + fall.abs() + bend.abs()) <= lo {
                continue;
            }
            if cells * (t1 - t0) > 2.0 {
                let tm = 0.5 * (t0 + t1);
                stack.push((t0, tm));
                stack.push((tm, t1));
                continue;
            }
            for r0 in (r_lo - 1)..=(r_hi + 1) {
                for c0 in (c_lo - 1)..=(c_hi + 1) {
                    if r0 < -1 || c0 < -1 || r0 >= rows || c0 >= cols {
                        continue;
                    }
                    let p = corners(grid, r0, c0);
                    if nodata(&p) {
                        continue;
                    }
                    // the patch's t-range: widened by ep, and shrunk by it. A watcher exactly on a
                    // line of cell centres is at t = 0 on it, exactly: no widening there.
                    // A line of cell centres it is exactly on: the floor side, or the other if that
                    // has no data.
                    let span = |o: f64, d: f64, k: i64, whole: bool, columns: bool, e: f64| -> (f64, f64) {
                        if d == 0.0 && whole {
                            let floor = if columns { corners(grid, r0, c0 + 1) } else { corners(grid, r0 + 1, c0) };
                            return if o as i64 == k || (o as i64 == k + 1 && nodata(&floor)) { (f64::NEG_INFINITY, f64::INFINITY) } else { (1.0, 0.0) };
                        }
                        if d.abs() <= 2.0 * ep {
                            // the direction isn't known: anything within reach, and nothing for sure
                            let near = o >= k as f64 - 4.0 * ep && o <= (k + 1) as f64 + 4.0 * ep;
                            let sure = o >= k as f64 + 4.0 * ep && o <= (k + 1) as f64 - 4.0 * ep;
                            return if (e > 0.0 && near) || sure { (f64::NEG_INFINITY, f64::INFINITY) } else { (1.0, 0.0) };
                        }
                        let at = |k: i64, e: f64| if whole && o == k as f64 { 0.0 } else { (k as f64 + e - o) / d };
                        let (a, b) = (at(k, -e), at(k + 1, e));
                        (a.min(b), a.max(b))
                    };
                    let wide = |e: f64| {
                        let (a, b) = span(s.ue, du, c0, exact_du, true, e);
                        let (x, y) = span(s.ve, dv, r0, exact_dv, false, e);
                        (a.max(x), b.min(y))
                    };
                    let (wa, wb) = wide(ep);
                    let (ta, tb) = (wa.max(t0), wb.min(t1));
                    if !(ta < tb) {
                        continue;
                    }
                    let (d01, d10, e3) = (p.z01 - p.z00, p.z10 - p.z00, p.z00 - p.z01 - p.z10 + p.z11);
                    let zabs = p.z00.abs() + p.z01.abs() + p.z10.abs() + p.z11.abs();
                    let steep = 2.0 * (d01.abs() + d10.abs()) + 4.0 * e3.abs();
                    // N about t = a: g0 + g1 (t - a) + g2 (t - a)^2
                    let a = ta.max(0.0);
                    let (tc, tr) = (s.ue + a * du - c0 as f64, s.ve + a * dv - r0 as f64);
                    let g1 = d01 * du + d10 * dv + e3 * (tc * dv + tr * du) - fall - 2.0 * bend * a;
                    let g2 = e3 * du * dv - bend;
                    let e_g1 = e_fall + 2.0 * e_bend + 32.0 * U * zabs * (1.0 + cells) + 2.0 * steep * ep * (1.0 + cells) + 16.0 * U * (bend.abs() + fall.abs()) + FLOOR;
                    let (ia, ib) = wide(-ep);
                    let (ia, ib) = (ia.max(t0), ib.min(t1));
                    let sure = |o: f64, k: i64, whole: bool| {
                        let w = o - k as f64;
                        (w > 4.0 * ep && w < 1.0 - 4.0 * ep) || (whole && (w == 0.0 || w == 1.0))
                    };
                    let mut seen = |v: f64| {
                        if v > lo && v.is_finite() {
                            lo = v;
                        }
                    };
                    let ub;
                    if a == 0.0 && sure(s.ue, c0, exact_du) && sure(s.ve, r0, exact_dv) {
                        // from the eye: N(0) is exactly minus its height
                        let f = |t: f64| g1 + g2 * t - if self.eye == 0.0 { 0.0 } else { self.eye / t };
                        let err = |t: f64| e_g1 + 32.0 * U * (zabs * cells * (1.0 + cells) * t + g1.abs() + (g2 * t).abs()) + e_g2(d01, d10, zabs, steep, cells, ep) * t + 8.0 * U * self.eye / t + FLOOR;
                        let mut best = f(tb) + err(tb);
                        if self.eye == 0.0 {
                            best = best.max(g1 + err(0.0f64.max(tb * 1e-12)));
                        }
                        if self.eye > 0.0 && g2 < 0.0 {
                            let t = (self.eye / -g2).sqrt();
                            if t < tb * (1.0 + 1e-9) {
                                best = best.max(f(t) + 2.0 * err(t));
                            }
                        } else if self.eye > 0.0 && g2 <= e_g2(d01, d10, zabs, steep, cells, ep) {
                            best = f64::INFINITY; // g2's sign isn't known
                        }
                        ub = best;
                        if ib > 0.0 && ia < ib {
                            seen(f(ib) - err(ib));
                            if self.eye == 0.0 {
                                let t = ib * 1e-9;
                                seen(f(t) - err(t));
                            } else if g2 < 0.0 {
                                let t = (self.eye / -g2).sqrt().clamp(ib * 1e-9, ib);
                                seen(f(t) - err(t));
                            }
                        }
                    } else if a == 0.0 {
                        ub = f64::INFINITY;
                    } else {
                        let g0 = p.z00 + d01 * tc + d10 * tr + e3 * tc * tr - ze - a * fall - bend * a * a;
                        let e_n = steep * ep + 32.0 * U * (zabs + ze.abs() + (a * fall).abs() + bend.abs()) + s.e_ze + tb * e_fall + e_bend + FLOOR;
                        let n = |t: f64| g0 + (t - a) * (g1 + (t - a) * g2);
                        let f = |t: f64| n(t) / t;
                        // (t - a is at most a patch long, so the terms' roundings are those of the heights)
                        let err = |t: f64| (e_n + 8.0 * U * (g0.abs() + ((t - a) * g1).abs() + ((t - a) * (t - a) * g2).abs()) + FLOOR) / t * (1.0 + 4.0 * U);
                        let e = err(a).max(err(tb));
                        let mut best = f(a).max(f(tb)) + e;
                        // f'' = 2 n0 / t^3: convex if n0 >= 0 (the ends decide), concave otherwise (below any tangent)
                        let (n0, e_n0) = (g0 - a * (g1 - a * g2), 8.0 * U * (g0.abs() + (a * g1).abs() + (a * a * g2).abs()) + FLOOR);
                        let t = if n0 < 0.0 && g2 < 0.0 { (n0 / g2).sqrt().clamp(a, tb) } else { 0.5 * (a + tb) };
                        let slope = (g1 + 2.0 * (t - a) * g2 - f(t)) / t;
                        let e_slope = (e_g1 + e + 8.0 * U * (g1.abs() + ((t - a) * g2).abs() + f(t).abs()) + FLOOR) / t;
                        let w = (t - a).max(tb - t);
                        let touch = f(t) + e + (slope.max(0.0) * (tb - t)).max((-slope).max(0.0) * (t - a)) + e_slope * w;
                        if n0 < e_n0 + 1e-9 * g0.abs() + e_n {
                            best = best.max(touch);
                        }
                        ub = best;
                        if ia < ib {
                            for t in [ia, ib, t.clamp(ia, ib)] {
                                seen(f(t) - err(t));
                            }
                        }
                    }
                    if !(ub <= lo) {
                        open.push((a, tb, ub));
                    }
                }
            }
        }
        for &(_, _, ub) in &open {
            hi = if ub.is_nan() { f64::INFINITY } else { hi.max(ub) };
        }
        hi = hi.max(lo);
        if hi - lo <= 0.5 * tol(s.res, lo) {
            return lo;
        }
        let limit = lo + 0.25 * tol(s.res, lo);
        self.exact(r, c, open.iter().filter(|o| !(o.2 <= limit)).map(|o| (o.0, o.1)).collect()).max(lo)
    }

    /// The same in rationals over the stretches that meet `ranges`, rounded (a vertex's square root
    /// to 2^-60 of a cell).
    fn exact(&self, r: i64, c: i64, ranges: Vec<(f64, f64)>) -> f64 {
        let s = self.s;
        let int = |k: i64| BigRational::from_integer(BigInt::from(k));
        let zero = BigRational::zero();
        let one = int(1);
        let (du, dv) = (int(c) - &s.ue_x, int(r) - &s.ve_x);
        let res = rat(s.res);
        let bend = rat(s.drop) * (&du * &du + &dv * &dv) * &res * &res;
        let fall = rat(self.grid.at(r as usize, c as usize)) - &bend - &s.ze_x;
        let wider = rat(1e-9);
        let mut best = zero.clone();
        // each range with every line the sightline crosses in it, so consecutive ts share a patch
        let mut windows: Vec<(BigRational, BigRational)> = Vec::new();
        for &(t0, t1) in &ranges {
            let t0 = (rat(t0) - &wider).max(zero.clone());
            let t1 = (rat(t1) + &wider).min(one.clone());
            let mut ts = vec![t0.clone(), t1.clone()];
            for (o, d) in [(&s.ue_x, &du), (&s.ve_x, &dv)] {
                if d.is_zero() {
                    continue;
                }
                let (a, b) = (o + d * &t0, o + d * &t1);
                let (a, b) = if a < b { (a, b) } else { (b, a) };
                for k in ifloor(&a)..=(ifloor(&b) + 1) {
                    let t = (int(k) - o) / d;
                    if t > t0 && t < t1 {
                        ts.push(t);
                    }
                }
            }
            ts.sort();
            ts.dedup();
            windows.extend(ts.windows(2).map(|w| (w[0].clone(), w[1].clone())));
        }
        for (a, b) in &windows {
            let m = (a + b) / int(2);
            let (c0, r0) = (ifloor(&(&s.ue_x + &m * &du)), ifloor(&(&s.ve_x + &m * &dv)));
            let (mut c0, mut r0) = (c0, r0);
            if nodata(&corners(self.grid, r0, c0)) {
                // exactly on a line of cell centres: the patch on its other side may have data
                if du.is_zero() && s.ue_x.is_integer() {
                    c0 -= 1;
                } else if dv.is_zero() && s.ve_x.is_integer() {
                    r0 -= 1;
                }
            }
            let p = corners(self.grid, r0, c0);
            if nodata(&p) {
                continue;
            }
            let (tc, tr) = (&s.ue_x - int(c0), &s.ve_x - int(r0));
            let (z00, d01, d10) = (rat(p.z00), rat(p.z01) - rat(p.z00), rat(p.z10) - rat(p.z00));
            let e3 = rat(p.z00) - rat(p.z01) - rat(p.z10) + rat(p.z11);
            let n0 = &z00 + &d01 * &tc + &d10 * &tr + &e3 * &tc * &tr - &s.ze_x;
            let n1 = &d01 * &du + &d10 * &dv + &e3 * (&tc * &dv + &tr * &du) - &fall;
            let n2 = &e3 * &du * &dv - &bend;
            let f = |t: &BigRational| &n1 + &n2 * t + &n0 / t;
            best = best.max(f(b));
            if a.is_positive() {
                best = best.max(f(a));
            } else if n0.is_zero() {
                best = best.max(n1.clone());
            }
            if n0.is_negative() && n2.is_negative() {
                let m = &n0 / &n2;
                if &m > &(a * a) && &m < &(b * b) {
                    // n1 - 2 sqrt(n0 n2), the root rounded down
                    let bits = (60.0 - s.res.log2()).ceil().clamp(60.0, 1100.0) as usize;
                    let scale = BigInt::from(1) << bits;
                    let q: BigInt = (&n0 * &n2 * BigRational::from_integer(&scale * &scale)).floor().to_integer().sqrt();
                    best = best.max(&n1 - int(2) * BigRational::new(q, scale));
                }
            }
        }
        best.to_f64().unwrap_or(f64::INFINITY)
    }
}
