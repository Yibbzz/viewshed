//! Exact line of sight on a TIN: the surface made of the planar triangles of a given triangulation
//! of points (x, y, z), for example lidar ground points.
//!
//! Model: the eye is at the surface height under the observer plus `observer_height`, a target at
//! the surface height under it plus `target_height` (both >= 0). A target is hidden iff the
//! segment from the eye to the target passes strictly below the surface somewhere between them
//! (so a sight line that only touches the surface, along a ridge or at a vertex, is visible),
//! the same rule as on the bilinear surface. Outside the triangulation there is no surface:
//! nothing blocks there, and targets there are reported as outside.
//!
//! Exactness: along the segment's projection the surface is piecewise linear, with breakpoints
//! where the projection crosses a triangle edge or passes through a vertex; the sight line is
//! linear, and both end at or above the surface. So the segment passes below the surface iff the
//! surface is strictly above it at one of those breakpoints. Each breakpoint test is a sign;
//! signs are computed in interval arithmetic (every operation rounded outwards) and, when the
//! interval contains zero, in exact rational arithmetic. Surface heights under the observer and
//! targets are exact rationals. No tolerance: the answer is the exact one for the given floats.
//!
//! Speed: edges are bucketed on a uniform grid with a max-height pyramid over the buckets; a
//! block whose highest edge vertex is not above the sight line's lowest point over that block
//! (certified) cannot hold a blocking breakpoint and is skipped.

use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive, Zero};
use rayon::prelude::*;
use std::cmp::Ordering;

fn rat(v: f64) -> BigRational {
    BigRational::from_float(v).expect("finite")
}

fn next_up(v: f64) -> f64 {
    if v.is_nan() || v == f64::INFINITY {
        return v;
    }
    if v == 0.0 {
        return f64::from_bits(1);
    }
    let b = v.to_bits();
    f64::from_bits(if v > 0.0 { b + 1 } else { b - 1 })
}

fn next_down(v: f64) -> f64 {
    -next_up(-v)
}

/// A closed interval of reals, every operation rounded outwards (sound for round-to-nearest:
/// the float result is within half an ulp of the exact one, so one ulp out contains it).
#[derive(Clone, Copy, Debug)]
struct I {
    lo: f64,
    hi: f64,
}

impl I {
    fn p(v: f64) -> I {
        I { lo: v, hi: v }
    }
    fn add(self, o: I) -> I {
        I { lo: next_down(self.lo + o.lo), hi: next_up(self.hi + o.hi) }
    }
    fn sub(self, o: I) -> I {
        I { lo: next_down(self.lo - o.hi), hi: next_up(self.hi - o.lo) }
    }
    fn mul(self, o: I) -> I {
        let c = [self.lo * o.lo, self.lo * o.hi, self.hi * o.lo, self.hi * o.hi];
        let (mut lo, mut hi) = (c[0], c[0]);
        for &x in &c[1..] {
            lo = lo.min(x);
            hi = hi.max(x);
        }
        I { lo: next_down(lo), hi: next_up(hi) }
    }
    /// o must not contain zero.
    fn div(self, o: I) -> I {
        let c = [self.lo / o.lo, self.lo / o.hi, self.hi / o.lo, self.hi / o.hi];
        let (mut lo, mut hi) = (c[0], c[0]);
        for &x in &c[1..] {
            lo = lo.min(x);
            hi = hi.max(x);
        }
        I { lo: next_down(lo), hi: next_up(hi) }
    }
    /// The sign if certain.
    fn sign(self) -> Option<Ordering> {
        if !(self.lo.is_finite() && self.hi.is_finite()) {
            None
        } else if self.lo > 0.0 {
            Some(Ordering::Greater)
        } else if self.hi < 0.0 {
            Some(Ordering::Less)
        } else if self.lo == 0.0 && self.hi == 0.0 {
            Some(Ordering::Equal)
        } else {
            None
        }
    }
}

/// An interval around a rational.
fn rat_iv(q: &BigRational) -> I {
    let v = q.to_f64().unwrap_or(f64::NAN);
    if !v.is_finite() {
        return I { lo: f64::NEG_INFINITY, hi: f64::INFINITY };
    }
    I { lo: next_down(v), hi: next_up(v) }
}

fn sgn(q: &BigRational) -> Ordering {
    if q.is_positive() {
        Ordering::Greater
    } else if q.is_negative() {
        Ordering::Less
    } else {
        Ordering::Equal
    }
}

type P2 = [f64; 2];

fn orient_iv(a: P2, b: P2, c: P2) -> I {
    let (ax, ay) = (I::p(a[0]).sub(I::p(c[0])), I::p(a[1]).sub(I::p(c[1])));
    let (bx, by) = (I::p(b[0]).sub(I::p(c[0])), I::p(b[1]).sub(I::p(c[1])));
    ax.mul(by).sub(ay.mul(bx))
}

fn orient_rat(a: P2, b: P2, c: P2) -> BigRational {
    let (cx, cy) = (rat(c[0]), rat(c[1]));
    (rat(a[0]) - &cx) * (rat(b[1]) - &cy) - (rat(a[1]) - &cy) * (rat(b[0]) - &cx)
}

/// Exact sign of the orientation of (a, b, c): Greater = counter-clockwise.
fn orient(a: P2, b: P2, c: P2) -> Ordering {
    orient_iv(a, b, c).sign().unwrap_or_else(|| sgn(&orient_rat(a, b, c)))
}

/// A point with an exact height (the eye or a target).
struct End {
    xy: P2,
    z: BigRational,
    zi: I,
}

/// The surface: triangles (counter-clockwise, non-degenerate), their edges, and the buckets.
pub struct Tin {
    v: Vec<[f64; 3]>,
    tri: Vec<[u32; 3]>,
    edges: Vec<[u32; 2]>,
    x0: f64,
    y0: f64,
    cs: f64,
    nx: usize,
    ny: usize,
    /// per bucket (row-major), CSR: edges whose bounding box meets the bucket
    e_start: Vec<u32>,
    e_list: Vec<u32>,
    /// per bucket, CSR: triangles whose bounding box meets the bucket
    t_start: Vec<u32>,
    t_list: Vec<u32>,
    /// zmax pyramid: level 0 = buckets; level k has ceil(n / 2^k) per side
    pyr: Vec<(usize, usize, Vec<f64>)>,
}

/// What a target turned out to be.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Seen {
    Hidden = 0,
    Visible = 1,
    /// Outside the triangulation or beyond `max_distance`.
    Outside = 2,
}

fn csr(n: usize, pairs: &[(u32, u32)]) -> (Vec<u32>, Vec<u32>) {
    let mut start = vec![0u32; n + 1];
    for &(b, _) in pairs {
        start[b as usize + 1] += 1;
    }
    for i in 0..n {
        start[i + 1] += start[i];
    }
    let mut fill = start.clone();
    let mut list = vec![0u32; pairs.len()];
    for &(b, x) in pairs {
        list[fill[b as usize] as usize] = x;
        fill[b as usize] += 1;
    }
    (start, list)
}

impl Tin {
    /// `points`: (x, y, z), finite. `triangles`: vertex indices; any orientation; zero-area
    /// triangles are dropped (they cover nothing). The triangles must not overlap (a
    /// triangulation, e.g. Delaunay): not checked.
    pub fn new(points: &[[f64; 3]], triangles: &[[u32; 3]]) -> Result<Tin, String> {
        if points.iter().any(|p| !p.iter().all(|c| c.is_finite())) {
            return Err("every point must be finite".into());
        }
        let n = points.len() as u32;
        let mut tri = Vec::with_capacity(triangles.len());
        for t in triangles {
            if t.iter().any(|&i| i >= n) {
                return Err(format!("triangle {t:?} refers to a point that doesn't exist"));
            }
            let (a, b, c) = (points[t[0] as usize], points[t[1] as usize], points[t[2] as usize]);
            match orient([a[0], a[1]], [b[0], b[1]], [c[0], c[1]]) {
                Ordering::Greater => tri.push(*t),
                Ordering::Less => tri.push([t[0], t[2], t[1]]),
                Ordering::Equal => {}
            }
        }
        if tri.is_empty() {
            return Err("no triangle with positive area".into());
        }
        let mut edges: Vec<[u32; 2]> = tri
            .iter()
            .flat_map(|t| [[t[0], t[1]], [t[1], t[2]], [t[2], t[0]]])
            .map(|[a, b]| if a < b { [a, b] } else { [b, a] })
            .collect();
        edges.par_sort_unstable();
        edges.dedup();

        let (mut x0, mut y0, mut x1, mut y1) = (f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
        for t in &tri {
            for &i in t {
                let p = points[i as usize];
                x0 = x0.min(p[0]);
                y0 = y0.min(p[1]);
                x1 = x1.max(p[0]);
                y1 = y1.max(p[1]);
            }
        }
        let area = ((x1 - x0) * (y1 - y0)).max(f64::MIN_POSITIVE);
        // about two triangles per bucket
        let mut cs = (2.0 * area / tri.len() as f64).sqrt();
        if cs.is_nan() || cs <= 0.0 || cs.is_infinite() {
            cs = ((x1 - x0).max(y1 - y0)).max(1.0);
        }
        let nx = (((x1 - x0) / cs).floor() as usize + 1).min(1 << 15);
        let ny = (((y1 - y0) / cs).floor() as usize + 1).min(1 << 15);
        let cs = cs.max((x1 - x0) / (nx as f64 - 0.5)).max((y1 - y0) / (ny as f64 - 0.5));

        let cell = |x: f64, y: f64| -> (usize, usize) {
            let i = (((x - x0) / cs).floor().max(0.0) as usize).min(nx - 1);
            let j = (((y - y0) / cs).floor().max(0.0) as usize).min(ny - 1);
            (i, j)
        };
        // buckets by bounding box, widened by one bucket so float rounding in `cell` can't drop one
        let boxes = |ids: &[u32]| -> (usize, usize, usize, usize) {
            let (mut a, mut b, mut c, mut d) = (f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
            for &i in ids {
                let p = points[i as usize];
                a = a.min(p[0]);
                b = b.min(p[1]);
                c = c.max(p[0]);
                d = d.max(p[1]);
            }
            let (i0, j0) = cell(a, b);
            let (i1, j1) = cell(c, d);
            (i0.saturating_sub(1), j0.saturating_sub(1), (i1 + 1).min(nx - 1), (j1 + 1).min(ny - 1))
        };
        let mut ep = Vec::new();
        for (k, e) in edges.iter().enumerate() {
            let (i0, j0, i1, j1) = boxes(e);
            for j in j0..=j1 {
                for i in i0..=i1 {
                    ep.push(((j * nx + i) as u32, k as u32));
                }
            }
        }
        let mut tp = Vec::new();
        for (k, t) in tri.iter().enumerate() {
            let (i0, j0, i1, j1) = boxes(t);
            for j in j0..=j1 {
                for i in i0..=i1 {
                    tp.push(((j * nx + i) as u32, k as u32));
                }
            }
        }
        let (e_start, e_list) = csr(nx * ny, &ep);
        let (t_start, t_list) = csr(nx * ny, &tp);
        let mut z0 = vec![f64::NEG_INFINITY; nx * ny];
        for b in 0..nx * ny {
            for &k in &e_list[e_start[b] as usize..e_start[b + 1] as usize] {
                let e = edges[k as usize];
                z0[b] = z0[b].max(points[e[0] as usize][2]).max(points[e[1] as usize][2]);
            }
        }
        let mut pyr = vec![(nx, ny, z0)];
        while pyr.last().map(|l| l.0 > 1 || l.1 > 1).unwrap() {
            let (w, h, z) = pyr.last().unwrap();
            let (w2, h2) = (w.div_ceil(2), h.div_ceil(2));
            let mut z2 = vec![f64::NEG_INFINITY; w2 * h2];
            for j in 0..*h {
                for i in 0..*w {
                    let t = &mut z2[(j / 2) * w2 + i / 2];
                    *t = t.max(z[j * w + i]);
                }
            }
            pyr.push((w2, h2, z2));
        }
        Ok(Tin { v: points.to_vec(), tri, edges, x0, y0, cs, nx, ny, e_start, e_list, t_start, t_list, pyr })
    }

    fn xy(&self, i: u32) -> P2 {
        let p = self.v[i as usize];
        [p[0], p[1]]
    }

    /// The exact surface height at (x, y), or None outside the triangulation.
    pub fn height(&self, x: f64, y: f64) -> Option<BigRational> {
        if !(x.is_finite() && y.is_finite()) {
            return None;
        }
        let i = ((x - self.x0) / self.cs).floor();
        let j = ((y - self.y0) / self.cs).floor();
        if i < -1.0 || j < -1.0 || i > self.nx as f64 || j > self.ny as f64 {
            return None;
        }
        let (i, j) = ((i.max(0.0) as usize).min(self.nx - 1), (j.max(0.0) as usize).min(self.ny - 1));
        let b = j * self.nx + i;
        let p = [x, y];
        for &k in &self.t_list[self.t_start[b] as usize..self.t_start[b + 1] as usize] {
            let t = self.tri[k as usize];
            let (a, bb, c) = (self.xy(t[0]), self.xy(t[1]), self.xy(t[2]));
            if orient(a, bb, p) != Ordering::Less && orient(bb, c, p) != Ordering::Less && orient(c, a, p) != Ordering::Less {
                let (wa, wb, wc) = (orient_rat(bb, c, p), orient_rat(c, a, p), orient_rat(a, bb, p));
                let area = &wa + &wb + &wc;
                let z = |i: u32| rat(self.v[i as usize][2]);
                return Some((wa * z(t[0]) + wb * z(t[1]) + wc * z(t[2])) / area);
            }
        }
        None
    }

    fn end(&self, x: f64, y: f64, h: f64) -> Option<End> {
        let z = self.height(x, y)? + rat(h);
        let zi = rat_iv(&z);
        Some(End { xy: [x, y], z, zi })
    }

    /// Is the surface strictly above the segment e-p at a breakpoint on edge k (a vertex of it
    /// on the open segment, or a proper crossing)?
    fn edge_blocks(&self, e: &End, p: &End, k: u32) -> bool {
        let [ia, ib] = self.edges[k as usize];
        let (a, b) = (self.xy(ia), self.xy(ib));
        let d1 = orient_iv(e.xy, p.xy, a);
        let d2 = orient_iv(e.xy, p.xy, b);
        let s1 = d1.sign().unwrap_or_else(|| sgn(&orient_rat(e.xy, p.xy, a)));
        let s2 = d2.sign().unwrap_or_else(|| sgn(&orient_rat(e.xy, p.xy, b)));
        if s1 == Ordering::Equal && self.vertex_blocks(e, p, ia) {
            return true;
        }
        if s2 == Ordering::Equal && self.vertex_blocks(e, p, ib) {
            return true;
        }
        if s1 == Ordering::Equal || s2 == Ordering::Equal || s1 == s2 {
            return false;
        }
        let d3 = orient_iv(a, b, e.xy);
        let d4 = orient_iv(a, b, p.xy);
        let s3 = d3.sign().unwrap_or_else(|| sgn(&orient_rat(a, b, e.xy)));
        let s4 = d4.sign().unwrap_or_else(|| sgn(&orient_rat(a, b, p.xy)));
        if s3 == Ordering::Equal || s4 == Ordering::Equal || s3 == s4 {
            return false; // the crossing, if any, is at an end of the segment, not between
        }
        // crossing: u = d1 / (d1 - d2) along a-b, t = d3 / (d3 - d4) along e-p;
        // surface - line = za + u (zb - za) - ze - t (zp - ze)
        let (za, zb) = (self.v[ia as usize][2], self.v[ib as usize][2]);
        if s1.is_ne() && s3.is_ne() && d1.sign().is_some() && d2.sign().is_some() && d3.sign().is_some() && d4.sign().is_some() {
            let u = d1.div(d1.sub(d2));
            let t = d3.div(d3.sub(d4));
            let diff = I::p(za).add(u.mul(I::p(zb).sub(I::p(za)))).sub(e.zi).sub(t.mul(p.zi.sub(e.zi)));
            if let Some(s) = diff.sign() {
                return s == Ordering::Greater;
            }
        }
        let (r1, r2) = (orient_rat(e.xy, p.xy, a), orient_rat(e.xy, p.xy, b));
        let (r3, r4) = (orient_rat(a, b, e.xy), orient_rat(a, b, p.xy));
        let u = &r1 / (&r1 - &r2);
        let t = &r3 / (&r3 - &r4);
        let (za, zb) = (rat(za), rat(zb));
        let diff = &za + u * (zb - &za) - &e.z - t * (&p.z - &e.z);
        diff.is_positive()
    }

    /// Vertex i lies on the line through e and p: is it strictly between them and strictly above?
    fn vertex_blocks(&self, e: &End, p: &End, i: u32) -> bool {
        let q = self.xy(i);
        let (ex, ey) = (rat(e.xy[0]), rat(e.xy[1]));
        let (dx, dy) = (rat(p.xy[0]) - &ex, rat(p.xy[1]) - &ey);
        let num = (rat(q[0]) - &ex) * &dx + (rat(q[1]) - &ey) * &dy;
        let den = &dx * &dx + &dy * &dy;
        if !num.is_positive() || num >= den || den.is_zero() {
            return false;
        }
        let t = num / den;
        rat(self.v[i as usize][2]) > &e.z + t * (&p.z - &e.z)
    }

    /// Is the segment from e to p blocked?
    fn blocked(&self, e: &End, p: &End) -> bool {
        let (dx, dy) = (p.xy[0] - e.xy[0], p.xy[1] - e.xy[1]);
        let top = self.pyr.len() - 1;
        let mut stack: Vec<(usize, usize, usize)> = vec![(top, 0, 0)];
        // a margin for every float step below: coordinates and the clip are inexact
        let zmag = e.zi.lo.abs().max(e.zi.hi.abs()).max(p.zi.lo.abs()).max(p.zi.hi.abs());
        let zpad = 1e-9 * (zmag + 1.0) + (e.zi.hi - e.zi.lo) + (p.zi.hi - p.zi.lo);
        while let Some((lev, i, j)) = stack.pop() {
            let (w, h, z) = (self.pyr[lev].0, self.pyr[lev].1, &self.pyr[lev].2);
            if i >= w || j >= h {
                continue;
            }
            let zmax = z[j * w + i];
            if zmax == f64::NEG_INFINITY {
                continue;
            }
            let size = self.cs * (1u64 << lev) as f64;
            let pad = 1e-9 * size;
            let bx0 = self.x0 + i as f64 * size - pad;
            let by0 = self.y0 + j as f64 * size - pad;
            let (bx1, by1) = (bx0 + size + 2.0 * pad, by0 + size + 2.0 * pad);
            // clip the segment to the block (slabs)
            let (mut t0, mut t1) = (0.0f64, 1.0f64);
            for (o, d, lo, hi) in [(e.xy[0], dx, bx0, bx1), (e.xy[1], dy, by0, by1)] {
                if d == 0.0 {
                    if o < lo || o > hi {
                        t0 = 2.0;
                    }
                } else {
                    let (mut a, mut b) = ((lo - o) / d, (hi - o) / d);
                    if a > b {
                        std::mem::swap(&mut a, &mut b);
                    }
                    t0 = t0.max(a - 1e-12);
                    t1 = t1.min(b + 1e-12);
                }
            }
            if t0 > t1 {
                continue;
            }
            let (t0, t1) = (t0.max(0.0), t1.min(1.0));
            let zl = |t: f64| e.zi.lo + t * (p.zi.lo - e.zi.lo);
            let line_min = zl(t0).min(zl(t1)) - zpad;
            if zmax <= line_min {
                continue;
            }
            if lev == 0 {
                let b = j * self.nx + i;
                for &k in &self.e_list[self.e_start[b] as usize..self.e_start[b + 1] as usize] {
                    if self.edge_blocks(e, p, k) {
                        return true;
                    }
                }
            } else {
                for (di, dj) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    stack.push((lev - 1, 2 * i + di, 2 * j + dj));
                }
            }
        }
        false
    }

    /// Every edge, no pruning: the reference for tests.
    #[cfg(test)]
    fn blocked_brute(&self, e: &End, p: &End) -> bool {
        (0..self.edges.len() as u32).any(|k| self.edge_blocks(e, p, k))
    }

    /// Exact line of sight between (x, y) + h pairs. None if either end is outside.
    pub fn line_of_sight(&self, a: (f64, f64, f64), b: (f64, f64, f64)) -> Result<Option<bool>, String> {
        if !(a.2 >= 0.0 && b.2 >= 0.0) {
            return Err("heights above the surface must be >= 0".into());
        }
        let (Some(e), Some(p)) = (self.end(a.0, a.1, a.2), self.end(b.0, b.1, b.2)) else {
            return Ok(None);
        };
        Ok(Some(!self.blocked(&e, &p)))
    }

    /// Exact viewshed at the given target points.
    pub fn viewshed(&self, observer: (f64, f64), observer_height: f64, targets: &[[f64; 2]], target_height: f64, max_distance: Option<f64>) -> Result<Vec<Seen>, String> {
        if !(observer_height >= 0.0 && target_height >= 0.0) {
            return Err("observer_height and target_height must be >= 0".into());
        }
        let e = self.end(observer.0, observer.1, observer_height).ok_or("the observer is outside the triangulation")?;
        let max2 = max_distance.map(|m| m * m);
        Ok(targets
            .par_iter()
            .with_min_len(64)
            .map(|t| {
                if let Some(m2) = max2 {
                    let (dx, dy) = (t[0] - observer.0, t[1] - observer.1);
                    // exact: distance^2 > max^2 in rationals only near the boundary
                    let d2 = dx * dx + dy * dy;
                    if d2 > m2 * (1.0 + 1e-12) {
                        return Seen::Outside;
                    }
                    if d2 > m2 * (1.0 - 1e-12) {
                        let (rx, ry) = (rat(t[0]) - rat(observer.0), rat(t[1]) - rat(observer.1));
                        let m = rat(max_distance.unwrap());
                        if rx.clone() * rx + ry.clone() * ry > m.clone() * m {
                            return Seen::Outside;
                        }
                    }
                }
                match self.end(t[0], t[1], target_height) {
                    None => Seen::Outside,
                    Some(p) => {
                        if self.blocked(&e, &p) {
                            Seen::Hidden
                        } else {
                            Seen::Visible
                        }
                    }
                }
            })
            .collect())
    }

    /// [`Tin::height`] rounded to the nearest float.
    pub fn height_f64(&self, x: f64, y: f64) -> Option<f64> {
        self.height(x, y).and_then(|q| q.to_f64())
    }

    pub fn triangle_count(&self) -> usize {
        self.tri.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);
    impl Rng {
        fn f(&mut self) -> f64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    /// A jittered n x n lattice, each square split into two triangles (diagonal chosen at random).
    fn lattice(n: usize, rng: &mut Rng, zs: f64, jitter: f64, quant: bool) -> (Vec<[f64; 3]>, Vec<[u32; 3]>) {
        let mut pts = Vec::new();
        for j in 0..n {
            for i in 0..n {
                let (mut x, mut y) = (i as f64, j as f64);
                if i > 0 && j > 0 && i + 1 < n && j + 1 < n {
                    x += jitter * (rng.f() - 0.5);
                    y += jitter * (rng.f() - 0.5);
                }
                let mut z = zs * rng.f();
                if quant {
                    z = (z * 2.0).round() / 2.0;
                }
                pts.push([x + 1000.5, y + 5000.25, z]);
            }
        }
        let mut tri = Vec::new();
        for j in 0..n - 1 {
            for i in 0..n - 1 {
                let a = (j * n + i) as u32;
                let (b, c, d) = (a + 1, a + n as u32, a + n as u32 + 1);
                if rng.f() < 0.5 {
                    tri.push([a, b, d]);
                    tri.push([a, d, c]);
                } else {
                    tri.push([a, b, c]);
                    tri.push([b, d, c]);
                }
            }
        }
        (pts, tri)
    }

    #[test]
    fn pruned_equals_every_edge() {
        let mut rng = Rng(0x9e3779b97f4a7c15);
        for case in 0..12 {
            let quant = case % 2 == 1; // ties: heights on a 0.5 grid, lattice points unjittered
            let (pts, tri) = lattice(24, &mut rng, if case < 6 { 3.0 } else { 40.0 }, if quant { 0.0 } else { 0.6 }, quant);
            let tin = Tin::new(&pts, &tri).unwrap();
            for _ in 0..400 {
                let pick = |r: &mut Rng| -> (f64, f64) {
                    if quant && r.f() < 0.5 {
                        // on lattice points / edges: degenerate crossings
                        ((r.f() * 23.0).round() + 1000.5, (r.f() * 23.0).round() / 2.0 * 2.0 + 5000.25)
                    } else {
                        (1000.5 + 23.0 * r.f(), 5000.25 + 23.0 * r.f())
                    }
                };
                let (a, b) = (pick(&mut rng), pick(&mut rng));
                let (ha, hb) = ((rng.f() * 4.0).round() / 2.0, (rng.f() * 2.0).round() / 2.0);
                let (Some(e), Some(p)) = (tin.end(a.0, a.1, ha), tin.end(b.0, b.1, hb)) else { continue };
                assert_eq!(tin.blocked(&e, &p), tin.blocked_brute(&e, &p), "case {case} {a:?} {b:?}");
            }
        }
    }

    #[test]
    fn a_wall_hides_and_a_touch_does_not() {
        // flat square 0..10 at z 0 with a ridge line x = 5 at height 2 (a vertex row)
        let mut pts = Vec::new();
        for j in 0..=10 {
            for i in 0..=10 {
                pts.push([i as f64, j as f64, if i == 5 { 2.0 } else { 0.0 }]);
            }
        }
        let mut tri = Vec::new();
        for j in 0..10u32 {
            for i in 0..10u32 {
                let a = j * 11 + i;
                tri.push([a, a + 1, a + 12]);
                tri.push([a, a + 12, a + 11]);
            }
        }
        let tin = Tin::new(&pts, &tri).unwrap();
        // eye at (1, 5) h 1, target (9, 5) h 1: the line is at z 1 at x 5, the ridge at 2
        assert_eq!(tin.line_of_sight((1.0, 5.0, 1.0), (9.0, 5.0, 1.0)).unwrap(), Some(false));
        // eye h 3 and target h 1: line at x 5 = 3 + (1 - 3) * 0.5 = 2: touches, visible
        assert_eq!(tin.line_of_sight((1.0, 5.0, 3.0), (9.0, 5.0, 1.0)).unwrap(), Some(true));
        // a hair lower: hidden
        assert_eq!(tin.line_of_sight((1.0, 5.0, 3.0), (9.0, 5.0, 0.999_999_999)).unwrap(), Some(false));
        // between lattice points (proper edge crossing, y = 5.5)
        assert_eq!(tin.line_of_sight((1.0, 5.5, 3.0), (9.0, 5.5, 1.0)).unwrap(), Some(true));
        assert_eq!(tin.line_of_sight((1.0, 5.5, 3.0), (9.0, 5.5, 0.999_999_999)).unwrap(), Some(false));
        // outside
        assert_eq!(tin.line_of_sight((-1.0, 5.0, 1.0), (9.0, 5.0, 1.0)).unwrap(), None);
        let v = tin.viewshed((1.0, 5.0), 3.0, &[[9.0, 5.0], [4.0, 5.0], [20.0, 5.0]], 1.0, None).unwrap();
        assert_eq!(v, vec![Seen::Visible, Seen::Visible, Seen::Outside]);
    }

    #[test]
    fn heights_are_exact_on_a_plane() {
        // unjittered, so 0.25 x - 0.5 y is exact at every vertex (an exact plane)
        let (mut pts, tri) = lattice(8, &mut Rng(7), 0.0, 0.0, false);
        for p in &mut pts {
            p[2] = 0.25 * p[0] - 0.5 * p[1];
        }
        let tin = Tin::new(&pts, &tri).unwrap();
        let (x, y) = (1003.3, 5004.7);
        assert_eq!(tin.height(x, y).unwrap(), rat(0.25) * rat(x) - rat(0.5) * rat(y));
        // on a plane every target is visible from any eye at or above it
        let t: Vec<[f64; 2]> = (0..50).map(|k| [1000.6 + 0.13 * k as f64, 5000.4 + 0.11 * k as f64]).collect();
        assert!(tin.viewshed((1002.0, 5003.0), 0.0, &t, 0.0, None).unwrap().iter().all(|&s| s == Seen::Visible));
    }
}
