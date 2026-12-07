//! Exact line of sight on the bilinear surface.
//!
//! Model: heights at cell centres, bilinear between them, clamped at the raster
//! border; the observer at its exact point, the eye `observer_height` above the
//! surface there. A cell is visible when the segment from the eye to its centre
//! (plus `target_height`) is nowhere strictly below the surface, after lowering
//! every point by the curvature drop at its distance. No-data never blocks and is
//! never visible. "Exact" means exact for the inputs as given: every f64 taken at
//! its exact value, everything derived from them in rational arithmetic.
//!
//! Method, per target cell: the sightline is cut where it crosses the lines
//! joining cell centres; in each patch the gap (line minus surface) is a quadratic
//! in t. Each segment is evaluated in floats and certified, from rigorous bounds
//! on the rounding error, as certainly blocking or certainly clear. The walk skips
//! whole blocks of patches when a certified lower bound on the gap over the block
//! (a max-pyramid of heights) is positive, stops at the first certainly blocking
//! segment, and tries the previous cell's blocker first. A cell left undecided is
//! settled in exact rational arithmetic on its undecided patches; every other
//! segment is certified clear, so that is the exact answer.
//!
//! Two ways through the cells, both exact: row-major chunks (cheap sightlines;
//! neighbours share blockers and caches), or rings of increasing distance with a
//! horizon of everything already passed (see `Bins`): per thin angular bin, a lower
//! bound on the horizon and a short list of candidate patches, with analytic bounds
//! from the closed form of a bilinear patch's horizon (sigma = alpha d + beta + gamma/d
//! along a ray). A target is decided by its bin, or by its candidates at its own
//! direction; the walk then only covers the stretches near the observer and the
//! target, and any straddling candidate. Hidden-block culling: as each ring starts,
//! every 4 x 4 block of cells whose nearest point lies in it is tested against the
//! bins; a block certainly below them is hidden, and its patches can never be horizon,
//! so they are never prepared or inserted (only surviving terrain is keyed and
//! sorted). Large rasters run the rings per angular sector, each sector on its own
//! thread with its own bins (no synchronisation between rings); small ones take the
//! row-major walk.
//!
//! This follows the conformance suite's `certify.py` and `oracle_numba.py`, which
//! hold the method to the plain exact oracle (`oracle.py`) cell for cell.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive, Zero};
use rayon::prelude::*;

use crate::limits::{Limits, Observer};
use crate::{Error, Grid, Options, Window};

#[path = "hiding.rs"]
pub(crate) mod hiding;

const U: f64 = f64::EPSILON / 2.0; // 2^-53
const INFL: f64 = 1.0 + 64.0 * U;
/// Absolute floor on every certified error bound: a product can underflow (fl(x y) = x y (1 + d) + e,
/// |e| <= 2^-1075, FLT model) when a height meets a tiny geometric factor (t, tc, tr, ue), and no
/// relative bound covers that. 1e-300 is far above e times any operation count and amplification here.
pub(crate) const FLOOR: f64 = 1e-300;
const G3: f64 = 3.0 * U / (1.0 - 3.0 * U);
const G4: f64 = 4.0 * U / (1.0 - 4.0 * U);
const G12: f64 = 12.0 * U / (1.0 - 12.0 * U);
const SPLIT: f64 = 134_217_729.0; // 2^27 + 1

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum State {
    Clear,
    Blocking,
    Undecided,
    NoData,
}

/// The floats of one sightline, each with a bound on its distance from the exact value.
#[derive(Clone, Copy)]
struct Cell {
    ue: f64,
    ve: f64,
    ze: f64,
    du: f64,
    dv: f64,
    bend: f64,
    dz: f64,
    th: f64,
    e_ue: f64,
    e_ve: f64,
    e_ze: f64,
    e_du: f64,
    e_dv: f64,
    e_bend: f64,
    e_dz: f64,
    delta: f64,
}

/// Per-observer floats and their exactly measured errors.
struct Setup {
    ue: f64,
    ve: f64,
    ze: f64,
    e_ue: f64,
    e_ve: f64,
    e_ze: f64,
    th: f64,
    drop: f64,
    res: f64,
    // exact values for the fallback
    ue_x: BigRational,
    ve_x: BigRational,
    ze_x: BigRational,
}

pub(crate) fn rat(v: f64) -> BigRational {
    BigRational::from_float(v).expect("finite")
}

/// A float >= the non-negative rational q.
fn up(q: &BigRational) -> f64 {
    let v = q.to_f64().unwrap_or(f64::INFINITY);
    if v.is_finite() && rat(v) < *q {
        next_up(v)
    } else {
        v
    }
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

fn two_sum_err(a: f64, b: f64, s: f64) -> f64 {
    let bb = s - a;
    (a - (s - bb)) + (b - bb)
}

fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    let t = SPLIT * a;
    let ah = t - (t - a);
    let al = a - ah;
    let t = SPLIT * b;
    let bh = t - (t - b);
    let bl = b - bh;
    (p, ((ah * bh - p) + ah * bl + al * bh) + al * bl)
}

fn make_cell(s: &Setup, z_rc: f64, r: i64, c: i64) -> Cell {
    let (ue, ve, ze, th, drop, res) = (s.ue, s.ve, s.ze, s.th, s.drop, s.res);
    let (cf, rf) = (c as f64, r as f64);
    let du = cf - ue;
    let dv = rf - ve;
    let e_du = INFL * (two_sum_err(cf, -ue, du).abs() + s.e_ue);
    let e_dv = INFL * (two_sum_err(rf, -ve, dv).abs() + s.e_ve);
    let bend = drop * (du * du + dv * dv) * res * res;
    let e_s = 2.0 * du.abs() * e_du + e_du * e_du + 2.0 * dv.abs() * e_dv + e_dv * e_dv;
    let e_bend = INFL * (6.0 * U * bend.abs() + drop.abs() * res * res * e_s * (1.0 + 8.0 * U) + FLOOR);
    let dz = z_rc - bend + th - ze;
    let e_dz = INFL
        * (3.0 * U * (z_rc.abs() + bend.abs() + th.abs() + ze.abs()) * (1.0 + 4.0 * U)
            + e_bend
            + s.e_ze
            + FLOOR);
    let mut delta: f64 = 0.0;
    for (p0, d, e_p, e_d, end) in [(ue, du, s.e_ue, e_du, cf), (ve, dv, s.e_ve, e_dv, rf)] {
        if d == 0.0 {
            continue;
        }
        if e_d > 1e-3 * d.abs() {
            // too imprecise to place crossings by, but harmless if it has none
            if no_crossings(p0, d, e_p, e_d, end) {
                continue;
            }
            delta = f64::INFINITY;
            break;
        }
        delta = delta.max(INFL * 1.01 * (3.0 * U + (e_p + e_d) / d.abs()) * (1.0 + 2.0 * U));
    }
    Cell {
        ue,
        ve,
        ze,
        du,
        dv,
        bend,
        dz,
        th,
        e_ue: s.e_ue,
        e_ve: s.e_ve,
        e_ze: s.e_ze,
        e_du,
        e_dv,
        e_bend,
        e_dz,
        delta,
    }
}

/// Whether an axis (float start p0, direction d, errors e_p, e_d; exact end `end`, the
/// target's coordinate) certainly has no crossing for t in (0, 1): the floats list
/// none, and no integer is within reach of the exact coordinate (between the exact
/// start and `end`) except `end` itself, which the sightline reaches at exactly t = 1
/// (or lies on throughout, when the exact direction is 0: then no crossing either).
/// Such an axis adds no error to the crossings' positions. Typical case: an observer
/// a rounding error off a cell centre, and targets in its own row or column (before
/// this check, delta was infinite there: every boundary flagged, the whole sightline
/// in rational arithmetic, ~100x slower on such rasters). With `end` an integer and
/// e_d > 1e-3 |d| forcing |d| below ~1e-7, this holds for every valid input; it is
/// checked anyway, and the floats' own crossing list must agree.
fn no_crossings(p0: f64, d: f64, e_p: f64, e_d: f64, end: f64) -> bool {
    if axis(p0, d).2 != 0 {
        return false;
    }
    let m = (e_p + e_d) * (1.0 + 8.0 * U) + 4.0 * U * (p0.abs() + d.abs() + end.abs() + 1.0);
    let lo = p0.min(p0 + d).min(end) - m;
    let hi = p0.max(p0 + d).max(end) + m;
    let k = lo.ceil();
    k > hi || (k == end && k + 1.0 > hi)
}

// boundary labels
const AX0: u8 = 0;
const AX1: u8 = 1;
const AXU: u8 = 2;
const AXV: u8 = 3;

/// True only if two crossings are certainly equal in exact arithmetic.
fn crossings_equal(
    cell: &Cell,
    mut a_ax: u8,
    mut a_k: i64,
    mut b_ax: u8,
    mut b_k: i64,
    r: i64,
    c: i64,
) -> bool {
    if a_ax > b_ax {
        std::mem::swap(&mut a_ax, &mut b_ax);
        std::mem::swap(&mut a_k, &mut b_k);
    }
    if a_ax == b_ax {
        return a_ax < 2;
    }
    if a_ax == AX0 {
        return false;
    }
    if a_ax == AX1 {
        return b_k == if b_ax == AXU { c } else { r };
    }
    if cell.e_ue != 0.0 || cell.e_ve != 0.0 || cell.e_du != 0.0 || cell.e_dv != 0.0 {
        return false;
    }
    let (ak, bk) = (a_k as f64, b_k as f64);
    let a = ak - cell.ue;
    let b = bk - cell.ve;
    if two_sum_err(ak, -cell.ue, a) != 0.0 || two_sum_err(bk, -cell.ve, b) != 0.0 {
        return false;
    }
    let (p1, e1) = two_prod(a, cell.dv);
    let (p2, e2) = two_prod(b, cell.du);
    p1 == p2 && e1 == e2
}

fn round_half(p: f64) -> f64 {
    (p + 0.5).floor()
}

fn near_observer_flag(cell: &Cell) -> bool {
    for (p0, d, e) in [(cell.ue, cell.du, cell.e_ue), (cell.ve, cell.dv, cell.e_ve)] {
        if d != 0.0
            && e > 0.0
            && (p0 - round_half(p0)).abs() <= e * (1.0 + 4.0 * U) + 2.0 * U * p0.abs()
        {
            return true;
        }
    }
    false
}

#[derive(Clone, Copy)]
struct Patch {
    z00: f64,
    z01: f64,
    z10: f64,
    z11: f64,
    c0: f64,
    r0: f64,
}

fn coord_errors(cell: &Cell, c0: f64, r0: f64, t: f64) -> (f64, f64) {
    let at = t.abs();
    let e_tc = 3.0 * U * (cell.ue.abs() + (t * cell.du).abs() + c0.abs()) * (1.0 + 4.0 * U)
        + cell.e_ue
        + at * cell.e_du
        + FLOOR;
    let e_tr = 3.0 * U * (cell.ve.abs() + (t * cell.dv).abs() + r0.abs()) * (1.0 + 4.0 * U)
        + cell.e_ve
        + at * cell.e_dv
        + FLOOR;
    (e_tc, e_tr)
}

/// The float gap at t (the oracle's formula) and a bound on its distance from this
/// patch's exact polynomial at t; also the coordinate error bounds.
fn gap_and_error(cell: &Cell, p: &Patch, t: f64) -> (f64, f64, f64, f64) {
    let (z00, z01, z10, z11) = (p.z00, p.z01, p.z10, p.z11);
    let tc = cell.ue + t * cell.du - p.c0;
    let tr = cell.ve + t * cell.dv - p.r0;
    let bil = (z00 * (1.0 - tc) + z01 * tc) * (1.0 - tr) + (z10 * (1.0 - tc) + z11 * tc) * tr;
    let g = cell.ze + t * cell.dz - bil + cell.bend * t * t;
    let at = t.abs();
    let (e_tc, e_tr) = coord_errors(cell, p.c0, p.r0, t);
    let b_abs = (z00.abs() * (1.0 - tc).abs() + z01.abs() * tc.abs()) * (1.0 - tr).abs()
        + (z10.abs() * (1.0 - tc).abs() + z11.abs() * tc.abs()) * tr.abs();
    let dbc = (z01 - z00).abs() * (1.0 - tr).abs() + (z11 - z10).abs() * tr.abs();
    let dbr = (z10 - z00).abs() * (1.0 - tc).abs() + (z11 - z01).abs() * tc.abs();
    // the exact |e3| is at most |computed e3| + its rounding error (as in `derivatives`)
    let e3m = (z00 - z01 - z10 + z11).abs() + G3 * (z00.abs() + z01.abs() + z10.abs() + z11.abs());
    let pert = (dbc * e_tc + dbr * e_tr + e3m * e_tc * e_tr) * (1.0 + 8.0 * U);
    let err = INFL
        * (G12 * (cell.ze.abs() + at * cell.dz.abs() + b_abs + cell.bend.abs() * t * t)
            + pert
            + cell.e_ze
            + at * cell.e_dz
            + t * t * cell.e_bend
            + FLOOR);
    (g, err, e_tc, e_tr)
}

/// Float slope at ta and curvature, with bounds (e_tc, e_tr: coordinate errors at ta).
fn derivatives(cell: &Cell, p: &Patch, ta: f64, e_tc: f64, e_tr: f64) -> (f64, f64, f64, f64) {
    let (z00, z01, z10, z11) = (p.z00, p.z01, p.z10, p.z11);
    let (du, dv, bend) = (cell.du, cell.dv, cell.bend);
    let e3 = z00 - z01 - z10 + z11;
    let g2 = -e3 * du * dv + bend;
    let tca = cell.ue + ta * du - p.c0;
    let trb = cell.ve + ta * dv - p.r0;
    let g1 = cell.dz - ((z01 - z00) * du + (z10 - z00) * dv + e3 * (tca * dv + trb * du))
        + 2.0 * bend * ta;
    let e3a = e3.abs();
    let e_e3 = G3 * (z00.abs() + z01.abs() + z10.abs() + z11.abs());
    let e3m = e3a + e_e3;
    let a01 = (z01 - z00).abs();
    let a10 = (z10 - z00).abs();
    let e_g1 = INFL
        * (G12
            * (cell.dz.abs()
                + a01 * du.abs()
                + a10 * dv.abs()
                + e3a * ((tca * dv).abs() + (trb * du).abs())
                + 2.0 * bend.abs() * ta.abs())
            + cell.e_dz
            + a01 * cell.e_du
            + a10 * cell.e_dv
            + e_e3 * ((tca * dv).abs() + (trb * du).abs())
            + e3m
                * (e_tc * dv.abs()
                    + tca.abs() * cell.e_dv
                    + e_tc * cell.e_dv
                    + e_tr * du.abs()
                    + trb.abs() * cell.e_du
                    + e_tr * cell.e_du)
            + 2.0 * ta.abs() * cell.e_bend
            + FLOOR)
        * (1.0 + 8.0 * U);
    let e_g2 = INFL
        * (G4 * (e3a * (du * dv).abs() + bend.abs())
            + e_e3 * (du * dv).abs()
            + e3m * (du.abs() * cell.e_dv + dv.abs() * cell.e_du + cell.e_du * cell.e_dv)
            + cell.e_bend
            + FLOOR)
        * (1.0 + 8.0 * U);
    (g1, e_g1, g2, e_g2)
}

/// True if the exact gap is < 0 somewhere in this patch's exact segment (ends within
/// delta of ta, tb), checked at points certainly inside it.
fn blocking_at(cell: &Cell, p: &Patch, ta: f64, tb: f64, g1: f64, g2: f64) -> bool {
    let delta = cell.delta;
    if !(tb - ta > 8.0 * delta) {
        return false;
    }
    let lo_p = ta + 3.0 * delta;
    let hi_p = tb - 3.0 * delta;
    let mut pts = [lo_p, hi_p, lo_p];
    let mut n = 2;
    if g2 > 0.0 {
        pts[2] = (ta + (-g1 / (2.0 * g2))).max(lo_p).min(hi_p);
        n = 3;
    }
    for &t in &pts[..n] {
        let (g, err, _, _) = gap_and_error(cell, p, t);
        if g + err * (1.0 + 16.0 * U) + 16.0 * U * g.abs() < 0.0 {
            return true;
        }
    }
    false
}

fn certainly_blocking(cell: &Cell, p: &Patch, ta: f64, tb: f64) -> bool {
    if !(tb - ta > 8.0 * cell.delta) {
        return false;
    }
    let (e_tc, e_tr) = coord_errors(cell, p.c0, p.r0, ta);
    let (g1, _, g2, _) = derivatives(cell, p, ta, e_tc, e_tr);
    blocking_at(cell, p, ta, tb, g1, g2)
}

fn corners(grid: &Grid, r0: i64, c0: i64) -> Patch {
    let (rows, cols) = (grid.rows as i64, grid.cols as i64);
    let ra = r0.clamp(0, rows - 1) as usize;
    let rb = (r0 + 1).clamp(0, rows - 1) as usize;
    let ca = c0.clamp(0, cols - 1) as usize;
    let cb = (c0 + 1).clamp(0, cols - 1) as usize;
    Patch {
        z00: grid.at(ra, ca),
        z01: grid.at(ra, cb),
        z10: grid.at(rb, ca),
        z11: grid.at(rb, cb),
        c0: c0 as f64,
        r0: r0 as f64,
    }
}

fn nodata(p: &Patch) -> bool {
    p.z00.is_nan() || p.z01.is_nan() || p.z10.is_nan() || p.z11.is_nan()
}

/// Certify one segment of the float boundary list (patch from its midpoint).
fn segment(cell: &Cell, grid: &Grid, ta: f64, tb: f64, last: bool) -> (State, i64, i64) {
    let mid = (ta + tb) / 2.0;
    let c0 = (cell.ue + mid * cell.du).floor() as i64;
    let r0 = (cell.ve + mid * cell.dv).floor() as i64;
    let delta = cell.delta;
    if !delta.is_finite() {
        return (State::Undecided, r0, c0);
    }
    let (e_tc, e_tr) = coord_errors(cell, c0 as f64, r0 as f64, mid);
    let fu = cell.ue + mid * cell.du - c0 as f64;
    let fv = cell.ve + mid * cell.dv - r0 as f64;
    for (f, d, e_d, p0, e_p0, e_t) in [
        (fu, cell.du, cell.e_du, cell.ue, cell.e_ue, e_tc),
        (fv, cell.dv, cell.e_dv, cell.ve, cell.e_ve, e_tr),
    ] {
        if d == 0.0 && e_d == 0.0 {
            if e_p0 > 0.0
                && (p0 - round_half(p0)).abs() <= e_p0 * (1.0 + 4.0 * U) + 2.0 * U * p0.abs()
            {
                return (State::Undecided, r0, c0);
            }
        } else if f.min(1.0 - f) <= 2.0 * (e_t + d.abs() * delta) {
            return (State::Undecided, r0, c0);
        }
    }
    let p = corners(grid, r0, c0);
    if nodata(&p) {
        return (State::NoData, r0, c0);
    }
    let (g0, e0, e_tc, e_tr) = gap_and_error(cell, &p, ta);
    let (g1, e_g1, g2, e_g2) = derivatives(cell, &p, ta, e_tc, e_tr);
    let (g1_lo, g1_hi, g2_lo, g2_hi) = (g1 - e_g1, g1 + e_g1, g2 - e_g2, g2 + e_g2);
    let g1m = g1_lo.abs().max(g1_hi.abs());
    let g2m = g2_lo.abs().max(g2_hi.abs());
    if last && cell.th == 0.0 {
        // exact gap(1) = 0: gap = (1 - t) K(t), K linear; clear iff K(ta) >= 0 and -gap'(1) >= 0
        let shift = (g1m + 2.0 * g2m * delta) * delta;
        let k_ta = g0 - e0 - shift;
        let slope1_hi = if g2_hi > 0.0 {
            g1_hi + 2.0 * g2_hi * ((1.0 - ta) * (1.0 + U) + delta)
        } else {
            g1_hi + 2.0 * g2_hi * (1.0 - ta - delta).max(0.0) * (1.0 - U)
        };
        let slop = 16.0 * U * (g0.abs() + e0 + shift);
        if k_ta - slop > 0.0 && slope1_hi * (1.0 + 16.0 * U) + 16.0 * U * g1.abs() < 0.0 {
            return (State::Clear, r0, c0);
        }
    } else {
        let lh = ((tb - ta) + delta) * (1.0 + 2.0 * U);
        let mut q = (g1_lo * lh + g2_lo * lh * lh).min(0.0);
        if g2_lo > 0.0 {
            let s0 = -g1_lo / (2.0 * g2_lo);
            if 0.0 < s0 && s0 < lh {
                q = q.min(-(g1_lo * g1_lo) / (4.0 * g2_lo) * (1.0 + 4.0 * U));
            }
        }
        q = q.min(-g1m * delta + g2_lo.min(0.0) * delta * delta);
        let slop = 16.0 * U * (g0.abs() + e0 + q.abs() + g1m * lh + g2m * lh * lh);
        if g0 - e0 + q - slop > 0.0 {
            return (State::Clear, r0, c0);
        }
    }
    if blocking_at(cell, &p, ta, tb, g1, g2) {
        return (State::Blocking, r0, c0);
    }
    (State::Undecided, r0, c0)
}

// --- boundaries -------------------------------------------------------------------

/// One axis's crossings as a stream: (k of the first in increasing t, step, count).
fn axis(p0: f64, d: f64) -> (i64, i64, i64) {
    if d == 0.0 {
        return (0, 1, 0);
    }
    let p1 = p0 + d;
    let (lo, hi) = (p0.min(p1), p0.max(p1));
    let first = lo.floor() as i64 + 1;
    let end = hi.ceil() as i64;
    let n = (end - first).max(0);
    if d > 0.0 {
        (first, 1, n)
    } else {
        (end - 1, -1, n)
    }
}

#[inline]
fn xval(k0: i64, step: i64, i: i64, p0: f64, d: f64) -> f64 {
    ((k0 + i * step) as f64 - p0) / d
}

/// Smallest index >= i whose crossing is > t.
fn first_above(k0: i64, step: i64, n: i64, i: i64, p0: f64, d: f64, t: f64) -> i64 {
    let (mut lo, mut hi) = (i, n);
    while lo < hi {
        let mid = (lo + hi) / 2;
        if xval(k0, step, mid, p0, d) > t {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    lo
}

/// The full sorted boundary list with flags (the oracle's order: equal values come
/// 0, 1, u, v). Used for the exact fallback's candidate patches.
fn boundaries(cell: &Cell, r: i64, c: i64, ts: &mut Vec<f64>, fl: &mut Vec<bool>) {
    let (uk, us, un) = axis(cell.ue, cell.du);
    let (vk, vs, vn) = axis(cell.ve, cell.dv);
    let mut raw: Vec<(f64, u8, i64)> = Vec::with_capacity((un + vn + 2) as usize);
    raw.push((0.0, AX0, 0));
    let (mut ui, mut vi, mut one) = (0, 0, false);
    while ui < un || vi < vn || !one {
        let mut best = f64::INFINITY;
        let mut src = (AX1, 0i64);
        if !one {
            best = 1.0;
        }
        if ui < un {
            let t = xval(uk, us, ui, cell.ue, cell.du);
            if t < best {
                best = t;
                src = (AXU, uk + ui * us);
            }
        }
        if vi < vn {
            let t = xval(vk, vs, vi, cell.ve, cell.dv);
            if t < best {
                best = t;
                src = (AXV, vk + vi * vs);
            }
        }
        match src.0 {
            AX1 => one = true,
            AXU => ui += 1,
            _ => vi += 1,
        }
        raw.push((best, src.0, src.1));
    }
    ts.clear();
    fl.clear();
    let lim = 16.0 * cell.delta;
    ts.push(raw[0].0);
    fl.push(false);
    for i in 1..raw.len() {
        let (a, b) = (raw[i - 1], raw[i]);
        if b.0 != a.0 {
            ts.push(b.0);
            fl.push(false);
        }
        if b.0 - a.0 <= lim && !(b.0 == a.0 && crossings_equal(cell, a.1, a.2, b.1, b.2, r, c)) {
            let m = fl.len() - 1;
            fl[m] = true;
            if b.0 != a.0 {
                fl[m - 1] = true;
            }
        }
    }
    if near_observer_flag(cell) {
        fl[0] = true;
    }
    if !cell.delta.is_finite() {
        fl.iter_mut().for_each(|f| *f = true);
    }
}

// --- pyramid ----------------------------------------------------------------------

/// Max-pyramid over patches: patch (r0, c0), r0 in -1..rows, at [r0 + 1, c0 + 1],
/// value the highest of its four (clamped) corners, -inf for no-data; each widened
/// to its 3 x 3 neighbourhood (a float segment's patch can be one off on a sliver).
struct Pyramid {
    data: Vec<f64>,
    offs: Vec<usize>,
    shapes: Vec<(i64, i64)>,
}

impl Pyramid {
    fn new(grid: &Grid) -> Pyramid {
        let (rows, cols) = (grid.rows as i64, grid.cols as i64);
        let (h, w) = ((rows + 1) as usize, (cols + 1) as usize);
        let mut patch = vec![f64::NEG_INFINITY; h * w];
        patch.par_chunks_mut(w).enumerate().for_each(|(pr, row)| {
            for (pc, v) in row.iter_mut().enumerate() {
                let p = corners(grid, pr as i64 - 1, pc as i64 - 1);
                if !nodata(&p) {
                    *v = p.z00.max(p.z01).max(p.z10).max(p.z11);
                }
            }
        });
        let mut lvl = vec![f64::NEG_INFINITY; h * w];
        lvl.par_chunks_mut(w).enumerate().for_each(|(pr, row)| {
            for (pc, v) in row.iter_mut().enumerate() {
                let mut m = f64::NEG_INFINITY;
                for a in pr.saturating_sub(1)..(pr + 2).min(h) {
                    for b in pc.saturating_sub(1)..(pc + 2).min(w) {
                        m = m.max(patch[a * w + b]);
                    }
                }
                *v = m;
            }
        });
        let mut data = lvl.clone();
        let mut offs = vec![0usize];
        let mut shapes = vec![(h as i64, w as i64)];
        let (mut ch, mut cw, mut cur) = (h, w, lvl);
        while ch > 1 || cw > 1 {
            let (nh, nw) = ((ch + 1) / 2, (cw + 1) / 2);
            let mut next = vec![f64::NEG_INFINITY; nh * nw];
            for a in 0..ch {
                for b in 0..cw {
                    let i = (a / 2) * nw + b / 2;
                    next[i] = next[i].max(cur[a * cw + b]);
                }
            }
            offs.push(data.len());
            data.extend_from_slice(&next);
            shapes.push((nh as i64, nw as i64));
            ch = nh;
            cw = nw;
            cur = next;
        }
        Pyramid { data, offs, shapes }
    }
}

// --- the walk ---------------------------------------------------------------------

/// Whether the patch that blocked the previous cell certainly blocks this sightline.
fn reuse_blocks(cell: &Cell, grid: &Grid, r0: i64, c0: i64) -> bool {
    let (mut ta, mut tb) = (0.0f64, 1.0f64);
    for (p0, d, k0, e_p, e_d) in [
        (cell.ue, cell.du, c0, cell.e_ue, cell.e_du),
        (cell.ve, cell.dv, r0, cell.e_ve, cell.e_dv),
    ] {
        if d == 0.0 {
            if !(e_d == 0.0 && e_p == 0.0 && p0.floor() as i64 == k0) {
                return false;
            }
            continue;
        }
        if e_d > 1e-3 * d.abs() {
            // make_cell can leave such an axis out of delta (no_crossings): which side of a grid
            // line the sightline runs on is then unknown
            return false;
        }
        let a = (k0 as f64 - p0) / d;
        let b = ((k0 + 1) as f64 - p0) / d;
        ta = ta.max(a.min(b));
        tb = tb.min(a.max(b));
    }
    let p = corners(grid, r0, c0);
    !nodata(&p) && certainly_blocking(cell, &p, ta, tb)
}

/// Whether the raw boundaries sharing one value (order 1, u, v) are certainly equal.
fn group_ok(cell: &Cell, r: i64, c: i64, members: &[(bool, u8, i64); 3]) -> bool {
    let mut prev: Option<(u8, i64)> = None;
    for &(present, ax, k) in members {
        if !present {
            continue;
        }
        if let Some((pa, pk)) = prev {
            if !crossings_equal(cell, pa, pk, ax, k, r, c) {
                return false;
            }
        }
        prev = Some((ax, k));
    }
    true
}

/// Certified: the sightline at every t in [t1, t2] is above height m, so its gap to
/// any terrain no higher than m is > 0 there.
fn above(cell: &Cell, t1: f64, t2: f64, m: f64) -> bool {
    let (ze, dz) = (cell.ze, cell.dz);
    let bend_lo = cell.bend - cell.e_bend;
    let l1 = ze + t1 * dz - (cell.e_ze + t1.abs() * cell.e_dz + 3.0 * U * (ze.abs() + (t1 * dz).abs()));
    let l2 = ze + t2 * dz - (cell.e_ze + t2.abs() * cell.e_dz + 3.0 * U * (ze.abs() + (t2 * dz).abs()));
    let lo = l1.min(l2);
    let bl = if bend_lo >= 0.0 {
        let t0 = t1.max(0.0);
        bend_lo * t0 * t0 * (1.0 - 4.0 * U)
    } else {
        bend_lo * (t1 * t1).max(t2 * t2) * (1.0 + 4.0 * U)
    };
    let lb = lo - m + bl;
    lb - 16.0 * U * (lo.abs() + m.abs() + bl.abs()) > 0.0
}

/// Certified: the float segment [ta, tb] (consecutive boundaries, so at most one
/// patch long) is clear, whatever the exact order of the crossings near it. Every
/// point of the sightline with t in [ta, tb] is within sqrt(2)/2 cells (plus
/// rounding) of the float midpoint, so in the 3 x 3 patches around the midpoint's
/// float patch, which the pyramid's level 0 bounds; the bilinear surface is never
/// above its patch's highest corner.
fn clear_level0(cell: &Cell, pyr: &Pyramid, ta: f64, tb: f64) -> bool {
    let delta = cell.delta;
    if !delta.is_finite() {
        return false;
    }
    let mid = (ta + tb) / 2.0;
    let pr = (cell.ve + mid * cell.dv).floor() as i64 + 1;
    let pc = (cell.ue + mid * cell.du).floor() as i64 + 1;
    let (h, w) = pyr.shapes[0];
    if pr < 0 || pc < 0 || pr >= h || pc >= w {
        return false;
    }
    let m = pyr.data[pyr.offs[0] + (pr * w + pc) as usize];
    above(cell, ta - delta, tb + delta, m)
}

/// Certified: wherever the sightline (t in [0, 1]) meets the closed patch (r0, c0),
/// its gap to the patch is > 0; or it doesn't meet it. The t range is the float
/// crossings of the patch's faces widened by twice their error bound (delta, which
/// scales with |t| beyond 1), and the patch is never above its highest corner.
fn patch_clear(cell: &Cell, grid: &Grid, r0: i64, c0: i64) -> bool {
    let delta = cell.delta;
    if !delta.is_finite() {
        return false;
    }
    let p = corners(grid, r0, c0);
    if nodata(&p) {
        return false; // the exact routine skips it anyway
    }
    let (mut t1, mut t2) = (0.0f64, 1.0f64);
    for (p0, d, e_p, e_d, k0) in [
        (cell.ue, cell.du, cell.e_ue, cell.e_du, c0 as f64),
        (cell.ve, cell.dv, cell.e_ve, cell.e_dv, r0 as f64),
    ] {
        if d == 0.0 || e_d > 1e-3 * d.abs() {
            // delta doesn't cover this axis: compare the exact coordinate's whole
            // range over t in [0, 1] with the patch's slab
            let m = 2.0 * (e_p + e_d) + 4.0 * U * (p0.abs() + d.abs() + 1.0);
            let (lo, hi) = (p0.min(p0 + d) - m, p0.max(p0 + d) + m);
            if k0 < lo && hi < k0 + 1.0 {
                continue;
            }
            if hi < k0 || lo > k0 + 1.0 {
                return true;
            }
            return false;
        }
        let a = (k0 - p0) / d;
        let b = (k0 + 1.0 - p0) / d;
        let (lo, hi) = (a.min(b), a.max(b));
        t1 = t1.max(lo - 2.0 * delta * lo.abs().max(1.0));
        t2 = t2.min(hi + 2.0 * delta * hi.abs().max(1.0));
    }
    if t1 > t2 {
        return true;
    }
    let m = p.z00.max(p.z01).max(p.z10).max(p.z11);
    above(cell, t1, t2, m)
}

/// One cell: Clear (visible), Blocking (hidden) or Undecided (exact check), and the
/// blocking patch when there is one.
#[allow(clippy::too_many_arguments)]
fn walk(
    cell: &Cell,
    grid: &Grid,
    pyr: &Pyramid,
    r: i64,
    c: i64,
    failed: &mut [i64],
    mid: &[(f64, f64)],
    count: &mut usize,
) -> (State, i64, i64) {
    walk_impl(cell, grid, pyr, r, c, failed, mid, count, true, None)
}

/// walk with the pyramid's skipping optional: off for a sightline certified clear but
/// for its last few cells, where coarse blocks can't skip anything. Decisions are the
/// same either way (the pyramid only skips).
#[allow(clippy::too_many_arguments)]
fn walk_impl(
    cell: &Cell,
    grid: &Grid,
    pyr: &Pyramid,
    r: i64,
    c: i64,
    failed: &mut [i64],
    mid: &[(f64, f64)],
    count: &mut usize,
    pyramid: bool,
    mut und: Option<&mut Vec<(i64, i64)>>,
) -> (State, i64, i64) {
    let (ue, ve, du, dv, delta) = (cell.ue, cell.ve, cell.du, cell.dv, cell.delta);
    let (uk, us, un) = axis(ue, du);
    let (vk, vs, vn) = axis(ve, dv);
    let (mut ui, mut vi, mut one) = (0i64, 0i64, false);
    let lim = 16.0 * delta;
    let nlev = pyr.shapes.len();
    if pyramid {
        failed.iter_mut().for_each(|f| *f = -1);
    }
    let peek = |ui: i64, vi: i64, one: bool| -> f64 {
        let mut best = if one { f64::INFINITY } else { 1.0 };
        if ui < un {
            best = best.min(xval(uk, us, ui, ue, du));
        }
        if vi < vn {
            best = best.min(xval(vk, vs, vi, ve, dv));
        }
        best
    };
    // pyramid level to try first: one coarser after each skip, the finest after
    // each evaluated segment (max-mipmap traversal)
    let mut cur = nlev.saturating_sub(1);
    let mut next_mid = 0usize;
    let mut ta = 0.0f64;
    let mut fa = near_observer_flag(cell) || peek(ui, vi, one) - ta <= lim || !delta.is_finite();
    let mut state = State::Clear;
    loop {
        let b = peek(ui, vi, one);
        if b == f64::INFINITY {
            break;
        }
        let mut members = [(false, AX1, 0i64), (false, AXU, 0), (false, AXV, 0)];
        if !one && b == 1.0 {
            one = true;
            members[0].0 = true;
        }
        if ui < un && xval(uk, us, ui, ue, du) == b {
            members[1] = (true, AXU, uk + ui * us);
            ui += 1;
        }
        if vi < vn && xval(vk, vs, vi, ve, dv) == b {
            members[2] = (true, AXV, vk + vi * vs);
            vi += 1;
        }
        let nxt = peek(ui, vi, one);
        let grouped = members.iter().filter(|m| m.0).count();
        let fb = (grouped > 1 && !group_ok(cell, r, c, &members))
            || b - ta <= lim
            || nxt - b <= lim
            || !delta.is_finite();
        let last = nxt == f64::INFINITY;
        let tb = b;
        // a stretch the horizon certified clear (see Horizon), or else a block of
        // patches on which the exact gap is certainly > 0, is skipped
        let mut skip_to = -1.0f64;
        while next_mid < mid.len() && mid[next_mid].1 <= ta {
            next_mid += 1;
        }
        if next_mid < mid.len() && ta >= mid[next_mid].0 && mid[next_mid].1 > tb {
            skip_to = mid[next_mid].1;
        }
        if pyramid && skip_to < 0.0 && delta.is_finite() {
            let mid = (ta + tb) / 2.0;
            let pr = (ve + mid * dv).floor() as i64 + 1;
            let pc = (ue + mid * du).floor() as i64 + 1;
            for lev in (1..=cur.min(nlev.saturating_sub(1))).rev() {
                let (brr, bcc) = (pr >> lev, pc >> lev);
                let (h, w) = pyr.shapes[lev];
                if brr < 0 || bcc < 0 || brr >= h || bcc >= w {
                    continue;
                }
                let key = brr * w + bcc;
                if failed[lev] == key {
                    continue;
                }
                let m = pyr.data[pyr.offs[lev] + key as usize];
                let mut tx = f64::INFINITY;
                if du > 0.0 {
                    tx = tx.min(((((bcc + 1) << lev) - 1) as f64 - ue) / du);
                } else if du < 0.0 {
                    tx = tx.min((((bcc << lev) - 1) as f64 - ue) / du);
                }
                if dv > 0.0 {
                    tx = tx.min(((((brr + 1) << lev) - 1) as f64 - ve) / dv);
                } else if dv < 0.0 {
                    tx = tx.min((((brr << lev) - 1) as f64 - ve) / dv);
                }
                if tx <= tb {
                    continue;
                }
                if above(cell, ta - delta, tx + delta, m) {
                    skip_to = tx;
                    cur = (lev + 1).min(nlev.saturating_sub(1));
                    break;
                }
                failed[lev] = key;
            }
        }
        if skip_to >= 0.0 {
            // drop every segment ending at or before skip_to; the new ta is the
            // largest raw boundary <= skip_to, its flag worked out afresh
            let ninf = f64::NEG_INFINITY;
            let j = first_above(uk, us, un, ui, ue, du, skip_to);
            let u1 = if j > ui {
                xval(uk, us, j - 1, ue, du)
            } else {
                ninf
            };
            let u2 = if j - 2 >= ui {
                xval(uk, us, j - 2, ue, du)
            } else {
                ninf
            };
            let ku = uk + (j - 1) * us;
            let jv = first_above(vk, vs, vn, vi, ve, dv, skip_to);
            let v1 = if jv > vi {
                xval(vk, vs, jv - 1, ve, dv)
            } else {
                ninf
            };
            let v2 = if jv - 2 >= vi {
                xval(vk, vs, jv - 2, ve, dv)
            } else {
                ninf
            };
            let kv = vk + (jv - 1) * vs;
            let one_now = !one && 1.0 <= skip_to;
            let o1 = if one_now { 1.0 } else { ninf };
            let nta = tb.max(u1).max(v1).max(o1);
            ui = j;
            vi = jv;
            if one_now {
                one = true;
            }
            if nta == tb {
                fa = fb;
            } else {
                let mut prev = tb;
                for val in [u1, u2, v1, v2, o1] {
                    if val < nta && val > prev {
                        prev = val;
                    }
                }
                let members = [
                    (o1 == nta, AX1, 0),
                    (u1 == nta, AXU, ku),
                    (v1 == nta, AXV, kv),
                ];
                let grouped = members.iter().filter(|m| m.0).count();
                let nxt = peek(ui, vi, one);
                fa = (grouped > 1 && !group_ok(cell, r, c, &members))
                    || nta - prev <= lim
                    || nxt - nta <= lim;
            }
            ta = nta;
            continue;
        }
        cur = 1;
        *count += 1;
        if fa || fb {
            // the crossings' exact order is uncertain here, but the terrain under
            // this stretch is no higher than the 3 x 3 patch max around it
            if !clear_level0(cell, pyr, ta, tb) {
                state = State::Undecided;
                if let Some(u) = und.as_deref_mut() {
                    let m = (ta + tb) / 2.0;
                    u.push(((cell.ve + m * cell.dv).floor() as i64, (cell.ue + m * cell.du).floor() as i64));
                }
            }
        } else {
            let (st, r0, c0) = segment(cell, grid, ta, tb, last);
            match st {
                State::Blocking => return (State::Blocking, r0, c0),
                State::Undecided if !clear_level0(cell, pyr, ta, tb) => {
                    state = State::Undecided;
                    if let Some(u) = und.as_deref_mut() {
                        u.push((r0, c0));
                    }
                }
                _ => {}
            }
        }
        ta = tb;
        fa = fb;
    }
    (state, 0, 0)
}

// --- exact fallback ---------------------------------------------------------------

struct Exact {
    ue: BigRational,
    ve: BigRational,
    ze: BigRational,
    du: BigRational,
    dv: BigRational,
    dz: BigRational,
    bend: BigRational,
}

fn exact_setup(s: &Setup, z_rc: f64, r: i64, c: i64) -> Exact {
    let ue = s.ue_x.clone();
    let ve = s.ve_x.clone();
    let du = BigRational::from_integer(BigInt::from(c)) - &ue;
    let dv = BigRational::from_integer(BigInt::from(r)) - &ve;
    let res = rat(s.res);
    let bend = rat(s.drop) * (&du * &du + &dv * &dv) * &res * &res;
    let dz = rat(z_rc) - &bend + rat(s.th) - &s.ze_x;
    Exact {
        ue,
        ve,
        ze: s.ze_x.clone(),
        du,
        dv,
        dz,
        bend,
    }
}

pub(crate) fn ifloor(q: &BigRational) -> i64 {
    q.floor().to_integer().to_i64().expect("patch index fits")
}

/// The exact segment of the sightline inside patch (r0, c0), if any.
fn exact_patch_segment(e: &Exact, r0: i64, c0: i64) -> Option<(BigRational, BigRational)> {
    let mut ta = BigRational::zero();
    let mut tb = BigRational::from_integer(BigInt::from(1));
    for (p0, d, k0) in [(&e.ue, &e.du, c0), (&e.ve, &e.dv, r0)] {
        if d.is_zero() {
            if ifloor(p0) != k0 {
                return None;
            }
            continue;
        }
        let k = BigRational::from_integer(BigInt::from(k0));
        let k1 = BigRational::from_integer(BigInt::from(k0 + 1));
        let a = (&k - p0) / d;
        let b = (&k1 - p0) / d;
        let (lo, hi) = if a < b { (a, b) } else { (b, a) };
        if lo > ta {
            ta = lo;
        }
        if hi < tb {
            tb = hi;
        }
    }
    if ta < tb {
        Some((ta, tb))
    } else {
        None
    }
}

/// The oracle's segment minimum in exact arithmetic (closed segment), None for no-data.
fn exact_segment_min(
    grid: &Grid,
    e: &Exact,
    ta: &BigRational,
    tb: &BigRational,
) -> Option<BigRational> {
    let two = BigRational::from_integer(BigInt::from(2));
    let one = BigRational::from_integer(BigInt::from(1));
    let mid = (ta + tb) / &two;
    let c0 = ifloor(&(&e.ue + &mid * &e.du));
    let r0 = ifloor(&(&e.ve + &mid * &e.dv));
    let p = corners(grid, r0, c0);
    if nodata(&p) {
        return None;
    }
    let (z00, z01, z10, z11) = (rat(p.z00), rat(p.z01), rat(p.z10), rat(p.z11));
    let (c0q, r0q) = (
        BigRational::from_integer(BigInt::from(c0)),
        BigRational::from_integer(BigInt::from(r0)),
    );
    let gap = |t: &BigRational| -> BigRational {
        let tc = &e.ue + t * &e.du - &c0q;
        let tr = &e.ve + t * &e.dv - &r0q;
        let bil = (&z00 * (&one - &tc) + &z01 * &tc) * (&one - &tr)
            + (&z10 * (&one - &tc) + &z11 * &tc) * &tr;
        &e.ze + t * &e.dz - bil + &e.bend * t * t
    };
    let mut m = gap(ta);
    let gb = gap(tb);
    if gb < m {
        m = gb;
    }
    let e3 = &z00 - &z01 - &z10 + &z11;
    let g2 = -(&e3) * &e.du * &e.dv + &e.bend;
    if g2.is_positive() {
        let tca = &e.ue + ta * &e.du - &c0q;
        let trb = &e.ve + ta * &e.dv - &r0q;
        let g1 = &e.dz
            - ((&z01 - &z00) * &e.du + (&z10 - &z00) * &e.dv + &e3 * (&tca * &e.dv + &trb * &e.du))
            + &two * &e.bend * ta;
        let s = -g1 / (&two * &g2);
        if s.is_positive() && s < tb - ta {
            let v = gap(&(ta + s));
            if v < m {
                m = v;
            }
        }
    }
    Some(m)
}

/// Exact decision on the cell's undecided patches (with neighbours); every other
/// segment is certified clear (by `segment`, or by `clear_level0` where the
/// crossings' order is uncertain).
fn blocked_exact(grid: &Grid, s: &Setup, pyr: &Pyramid, cell: &Cell, r: i64, c: i64) -> bool {
    let (mut ts, mut fl) = (Vec::new(), Vec::new());
    boundaries(cell, r, c, &mut ts, &mut fl);
    let mut patches: Vec<(i64, i64)> = Vec::new();
    for j in 0..ts.len() - 1 {
        let (ta, tb) = (ts[j], ts[j + 1]);
        let (st, r0, c0) = if fl[j] || fl[j + 1] {
            let mid = (ta + tb) / 2.0;
            (
                State::Undecided,
                (cell.ve + mid * cell.dv).floor() as i64,
                (cell.ue + mid * cell.du).floor() as i64,
            )
        } else {
            segment(cell, grid, ta, tb, j == ts.len() - 2)
        };
        if st == State::Undecided && !clear_level0(cell, pyr, ta, tb) {
            for a in -1..=1 {
                for b in -1..=1 {
                    patches.push((r0 + a, c0 + b));
                }
            }
        }
    }
    patches.sort_unstable();
    patches.dedup();
    patches.retain(|&(r0, c0)| !patch_clear(cell, grid, r0, c0));
    let e = exact_setup(s, grid.at(r as usize, c as usize), r, c);
    for (r0, c0) in patches {
        if let Some((ta, tb)) = exact_patch_segment(&e, r0, c0) {
            if let Some(m) = exact_segment_min(grid, &e, &ta, &tb) {
                if m.is_negative() {
                    return true;
                }
            }
        }
    }
    false
}

/// blocked_exact for a walk's undecided segments, given as the patches they lie in (the
/// walk certified every other segment clear, or skipped it with a certificate): the
/// same 3 x 3 neighbourhoods, without re-walking the whole sightline in floats.
fn blocked_exact_at(grid: &Grid, s: &Setup, cell_patches: &[(i64, i64)], r: i64, c: i64) -> bool {
    let mut patches: Vec<(i64, i64)> = Vec::with_capacity(9 * cell_patches.len());
    for &(r0, c0) in cell_patches {
        for a in -1..=1 {
            for b in -1..=1 {
                patches.push((r0 + a, c0 + b));
            }
        }
    }
    patches.sort_unstable();
    patches.dedup();
    let cell = make_cell(s, grid.at(r as usize, c as usize), r, c);
    patches.retain(|&(r0, c0)| !patch_clear(&cell, grid, r0, c0));
    let e = exact_setup(s, grid.at(r as usize, c as usize), r, c);
    for (r0, c0) in patches {
        if let Some((ta, tb)) = exact_patch_segment(&e, r0, c0) {
            if let Some(m) = exact_segment_min(grid, &e, &ta, &tb) {
                if m.is_negative() {
                    return true;
                }
            }
        }
    }
    false
}

/// A sightline from (ue, ve) exactly along a line of cell centres (du or dv is 0) belongs to the
/// patches on both sides of it. The rest of this file, and of `los`, looks at the floor side; is it
/// blocked where only the other side has data? There the surface is the straight line between the
/// two cells, and the gap ze + t dz - surface + bend t^2, in rationals.
#[allow(clippy::too_many_arguments)]
pub(crate) fn blocked_beside_line(grid: &Grid, ue: &BigRational, ve: &BigRational, ze: &BigRational, du: &BigRational, dv: &BigRational, dz: &BigRational, bend: &BigRational) -> bool {
    let int = |k: i64| BigRational::from_integer(BigInt::from(k));
    let (zero, one) = (BigRational::zero(), int(1));
    // the line's fixed coordinate, and the one that runs
    let (column, at, p, d) = match (du.is_zero(), dv.is_zero()) {
        (true, false) if ue.is_integer() => (true, ifloor(ue), ve, dv),
        (false, true) if ve.is_integer() => (false, ifloor(ve), ue, du),
        _ => return false,
    };
    let patch = |k: i64, side: i64| if column { corners(grid, k, at - side) } else { corners(grid, at - side, k) };
    let end = p + d;
    let (lo, hi) = if *p < end { (p, &end) } else { (&end, p) };
    for k in ifloor(lo)..=ifloor(hi) {
        let other = patch(k, 1);
        if !nodata(&patch(k, 0)) || nodata(&other) {
            continue;
        }
        let (za, zb) = if column { (other.z01, other.z11) } else { (other.z10, other.z11) };
        let (t0, t1) = ((int(k) - p) / d, (int(k + 1) - p) / d);
        let (t0, t1) = if t0 < t1 { (t0, t1) } else { (t1, t0) };
        let (t0, t1) = (t0.max(zero.clone()), t1.min(one.clone()));
        if t0 >= t1 {
            continue;
        }
        let slope = (rat(zb) - rat(za)) * d;
        let g0 = ze - rat(za) - (p - int(k)) * (rat(zb) - rat(za));
        let g1 = dz - slope;
        let gap = |t: &BigRational| &g0 + t * &g1 + bend * t * t;
        if gap(&t0).is_negative() || gap(&t1).is_negative() {
            return true;
        }
        if bend.is_positive() {
            let t = -&g1 / (bend * int(2));
            if t > t0 && t < t1 && gap(&t).is_negative() {
                return true;
            }
        }
    }
    false
}

/// [`blocked_beside_line`] for the cells still seen on the observer's own column and row.
fn lines_beside_nodata(grid: &Grid, s: &Setup, seen: &mut [bool]) {
    let (column, row) = (s.ue_x.is_integer(), s.ve_x.is_integer());
    if !(column || row) || !grid.z.iter().any(|z| z.is_nan()) {
        return;
    }
    let (u, v) = (ifloor(&s.ue_x), ifloor(&s.ve_x));
    let (rows, cols) = (grid.rows as i64, grid.cols as i64);
    let mut on: Vec<(i64, i64)> = Vec::new();
    if column && (0..cols).contains(&u) && (-1..rows).any(|k| nodata(&corners(grid, k, u)) && !nodata(&corners(grid, k, u - 1))) {
        on.extend((0..rows).map(|r| (r, u)));
    }
    if row && (0..rows).contains(&v) && (-1..cols).any(|k| nodata(&corners(grid, v, k)) && !nodata(&corners(grid, v - 1, k))) {
        on.extend((0..cols).map(|c| (v, c)));
    }
    on.retain(|&(r, c)| seen[(r * cols + c) as usize]);
    let hidden: Vec<(i64, i64)> = on
        .into_par_iter()
        .filter(|&(r, c)| {
            let e = exact_setup(s, grid.at(r as usize, c as usize), r, c);
            blocked_beside_line(grid, &e.ue, &e.ve, &e.ze, &e.du, &e.dv, &e.dz, &e.bend)
        })
        .collect();
    for (r, c) in hidden {
        seen[(r * cols + c) as usize] = false;
    }
}

/// Exact bilinear ground height at the observer, None on no-data.
///
/// A point on a patch edge or at a grid vertex lies in two or four patches; any of
/// them with a surface gives the same height (neighbouring patches agree along a
/// shared edge), so the observer has ground if any patch containing it has a surface.
pub(crate) fn ground_exact(grid: &Grid, ue: &BigRational, ve: &BigRational) -> Option<BigRational> {
    let (c0, r0) = (ifloor(ue), ifloor(ve));
    let on_c = ue.is_integer();
    let on_r = ve.is_integer();
    let rs: &[i64] = if on_r { &[r0, r0 - 1] } else { &[r0] };
    let cs: &[i64] = if on_c { &[c0, c0 - 1] } else { &[c0] };
    let one = BigRational::from_integer(BigInt::from(1));
    for &pr in rs {
        for &pc in cs {
            let p = corners(grid, pr, pc);
            if nodata(&p) {
                continue;
            }
            let tc = ue - BigRational::from_integer(BigInt::from(pc));
            let tr = ve - BigRational::from_integer(BigInt::from(pr));
            let (z00, z01, z10, z11) = (rat(p.z00), rat(p.z01), rat(p.z10), rat(p.z11));
            return Some(
                (&z00 * (&one - &tc) + &z01 * &tc) * (&one - &tr)
                    + (&z10 * (&one - &tc) + &z11 * &tc) * &tr,
            );
        }
    }
    None
}

/// Whether cell (r, c) is within max_distance of the observer, decided exactly:
/// (du^2 + dv^2) res^2 <= max^2 for the exact du, dv. Floats decide when the float
/// distance is clear of max by more than twice a bound on its error (the observer
/// coordinates' errors, plus a few roundings); otherwise rational arithmetic.
/// conformance/oracle.py's `within` is the same rule.
fn within(s: &Setup, r: i64, c: i64, max: f64) -> bool {
    let (du, dv) = (c as f64 - s.ue, r as f64 - s.ve);
    let d = (du * du + dv * dv).sqrt() * s.res;
    let err = s.res * (s.e_ue + s.e_ve + U * (du.abs() + dv.abs())) + 8.0 * U * d;
    if d < max - 2.0 * err {
        return true;
    }
    if d > max + 2.0 * err {
        return false;
    }
    let du = BigRational::from_integer(BigInt::from(c)) - &s.ue_x;
    let dv = BigRational::from_integer(BigInt::from(r)) - &s.ve_x;
    let res = rat(s.res);
    let m = rat(max);
    (&du * &du + &dv * &dv) * &res * &res <= &m * &m
}

// --- horizon filter ---------------------------------------------------------------
//
// A visible cell costs the walk a certified-clear segment for (nearly) every patch
// on its sightline. The horizon filter certifies the middle of the sightline at once:
// cells are processed in rings of increasing distance; before a ring, every patch
// whose nearest point is closer than the ring is inserted into an angular table that
// keeps, per sector, an upper bound on the steepest curvature-adjusted elevation
// slope (h - drop d^2 - ze*) / d of any point of any inserted patch whose angular
// span meets the sector. A sightline crosses only patches whose span contains its
// direction, and a point is above the sightline exactly when its slope beats the
// target's, (z_t + th - drop D^2 - ze*) / D. So if a lower bound on the target's
// slope beats the table's maximum over the sectors around its direction, every exact
// segment in the stretch crossing inserted patches is clear, and the walk skips it
// (walk's `mid`). Patches near the observer are left out (their slope bounds are
// useless), and the walk still does both ends: the near-observer part and the last
// few cells up to the target, which aren't inserted yet.
//
// Rigour: every float bound carries a relative margin of 1e-12 (four orders above
// the rounding error of the few operations involved) plus the observer coordinates'
// measured errors, and angles are widened by 1e-9 rad plus their error.

const NEAR: f64 = 3.0; // patches nearer than this many cells stay with the walk
const SECTORS: usize = 8; // horizon sectors per cell of raster width
// Rasters with at least this many target cells take the sector-parallel horizon; smaller
// ones the row-major walk. Over 219 real-terrain cases (1001^2 and 2001^2, five terrains,
// lake windows and observers from map coordinates) the sector mode was within 1% of the
// fastest of the three modes in total and at most 1.32x slower on any (fully visible
// 1001^2 sea windows, where the walk wins); the single-array horizon mode was 1.30x in
// total, the walk 3.6x. All three agreed on every cell.
const HORIZON_MIN: usize = 32_768;
const RING: f64 = 8.0; // ring width in cells (with culling, wider rings cost less overhead than their longer walked gaps: 8 vs 4 is 2-9% faster on all eight rbench cases)
const TURN: u64 = 1 << 40; // direction steps per turn in the cells' sort key
const REL: f64 = 1e-12;

/// A patch ready for the horizon: its nearest distance (a lower bound), its angular
/// span (widened) and an upper bound on the slope of any of its points.
struct HPatch {
    lo: f64,
    hi: f64,
    slope: f64,
    /// upper bound on the farthest distance, the span shrunk (certainly inside the
    /// true one), and a lower bound on the slope of any point of the patch
    lo_in: f64,
    hi_in: f64,
}

/// Upper bound on (h - drop d^2 - ze*) / d over d in [dl, dh], h <= hmax.
fn slope_hi(hmax: f64, ze_lo: f64, drop: f64, dl: f64, dh: f64) -> f64 {
    let dd = if drop >= 0.0 { dl } else { dh };
    let n = hmax - ze_lo - drop * dd * dd;
    let n = n + REL * (hmax.abs() + ze_lo.abs() + (drop * dd * dd).abs());
    let v = if n >= 0.0 { n / dl } else { n / dh };
    v + REL * v.abs() + FLOOR
}

/// Nearest distance from the observer to patch (r0, c0), before margins.
fn patch_dmin(s: &Setup, r0: i64, c0: i64) -> f64 {
    let (u0, u1, v0, v1) = (c0 as f64 - s.ue, (c0 + 1) as f64 - s.ue, r0 as f64 - s.ve, (r0 + 1) as f64 - s.ve);
    let dx = if u0 > 0.0 { u0 } else if u1 < 0.0 { -u1 } else { 0.0 };
    let dy = if v0 > 0.0 { v0 } else if v1 < 0.0 { -v1 } else { 0.0 };
    (dx * dx + dy * dy).sqrt() * s.res
}

/// The direction (atan2 of v, u) from the observer to every grid vertex (r, c), r in
/// -1..=rows, c in -1..=cols: computed once, shared by the four patches around each
/// vertex (the same formula as computing it per patch, so the same values).
struct Angles {
    data: Vec<f64>,
    w: usize,
}

impl Angles {
    fn new(s: &Setup, rows: usize, cols: usize) -> Angles {
        let (h, w) = (rows + 2, cols + 2);
        let mut data = vec![0.0f64; h * w];
        data.par_chunks_mut(w).enumerate().for_each(|(i, row)| {
            let v = (i as i64 - 1) as f64 - s.ve;
            for (j, a) in row.iter_mut().enumerate() {
                *a = v.atan2((j as i64 - 1) as f64 - s.ue);
            }
        });
        Angles { data, w }
    }

    /// The direction to vertex (r, c) (a cell centre), r in -1..=rows, c in -1..=cols:
    /// the same value as (r - ve).atan2(c - ue), the direction of target cell (r, c).
    #[inline]
    fn vertex(&self, r: i64, c: i64) -> Option<f64> {
        let h = (self.data.len() / self.w) as i64;
        if r < -1 || c < -1 || r + 1 >= h || c + 1 >= self.w as i64 {
            return None;
        }
        Some(self.data[(r + 1) as usize * self.w + (c + 1) as usize])
    }

    /// The four corners of patch (r0, c0), in the order (0, 0), (1, 0), (0, 1), (1, 1)
    /// of (column offset, row offset).
    #[inline]
    fn patch(&self, r0: i64, c0: i64) -> [f64; 4] {
        let i = (r0 + 1) as usize * self.w + (c0 + 1) as usize;
        [self.data[i], self.data[i + 1], self.data[i + self.w], self.data[i + self.w + 1]]
    }
}

/// The horizon record of patch (r0, c0) (nearest distance `d0` from patch_dmin), or
/// None for a patch without data.
fn prepare_patch(grid: &Grid, s: &Setup, ang: &Angles, r0: i64, c0: i64, d0: f64) -> Option<HPatch> {
    let p = corners(grid, r0, c0);
    if nodata(&p) {
        return None;
    }
    let res = s.res;
    let e_pos = (s.e_ue + s.e_ve) * res;
    let (u0, u1, v0, v1) = (c0 as f64 - s.ue, (c0 + 1) as f64 - s.ue, r0 as f64 - s.ve, (r0 + 1) as f64 - s.ve);
    let dmin = d0 * (1.0 - REL) - 2.0 * e_pos;
    // the farthest corner: rounding is monotone, so this is the largest of the four
    let dmax = far_corner(u0, u1, v0, v1);
    // the corners' directions relative to corner (0, 0), wrapped: the patch is NEAR
    // cells away or more, so its span is far below pi
    let ca = ang.patch(r0, c0);
    let centre = ca[0];
    let (mut alo, mut ahi) = (0.0f64, 0.0f64);
    for &a in &ca[1..] {
        let mut a = a - centre;
        if a > std::f64::consts::PI {
            a -= 2.0 * std::f64::consts::PI;
        } else if a < -std::f64::consts::PI {
            a += 2.0 * std::f64::consts::PI;
        }
        alo = alo.min(a);
        ahi = ahi.max(a);
    }
    let dmax = dmax * res * (1.0 + REL) + 2.0 * e_pos;
    let widen = 1e-9 + 8.0 * e_pos / dmin;
    let hmax = p.z00.max(p.z01).max(p.z10).max(p.z11);
    Some(HPatch {
        lo: centre + alo - widen,
        hi: centre + ahi + widen,
        slope: slope_hi(hmax, s.ze - s.e_ze, s.drop, dmin, dmax),
        lo_in: centre + alo + widen,
        hi_in: centre + ahi - widen,
    })
}

/// The distance to the farthest of a patch's corners (u0..u1 by v0..v1, cells from the
/// observer): the same value as the largest of the four corner distances, since
/// squaring, adding and sqrt are monotone in rounding.
fn far_corner(u0: f64, u1: f64, v0: f64, v1: f64) -> f64 {
    let (u, v) = (u0.abs().max(u1.abs()), v0.abs().max(v1.abs()));
    (u * u + v * v).sqrt()
}

/// The ring before which something at distance d (map units) must be inserted: the
/// first ring k with d < (k RING - 1) res.
fn ring_of(d: f64, res: f64) -> usize {
    ((d / res + 1.0) / RING).floor() as usize + 1
}


/// Phase timing for VIEWSHED_DEBUG (stderr): each `lap` prints the time since the last.
struct Lap {
    on: bool,
    t: std::time::Instant,
}

impl Lap {
    fn new() -> Lap {
        Lap { on: crate::knob("VIEWSHED_DEBUG").is_some(), t: std::time::Instant::now() }
    }

    fn lap(&mut self, name: &str) {
        if self.on {
            eprintln!("phase {name} {:.3}s", self.t.elapsed().as_secs_f64());
            self.t = std::time::Instant::now();
        }
    }
}

/// Bounds on the target's slope (z_t + th - drop D^2 - ze*) / D, its direction, and
/// the direction's error margin; None when delta makes the stretch bounds unsafe.
fn target_slope(s: &Setup, cell: &Cell, zt: f64) -> Option<(f64, f64, f64, f64, f64)> {
    target_slope_th(s, cell, zt, cell.dv.atan2(cell.du))
}

/// target_slope with the target's direction `theta` (= cell.dv.atan2(cell.du)) given.
fn target_slope_th(s: &Setup, cell: &Cell, zt: f64, theta: f64) -> Option<(f64, f64, f64, f64, f64)> {
    let res = s.res;
    let e_pos = (s.e_ue + s.e_ve) * res;
    let dist = (cell.du * cell.du + cell.dv * cell.dv).sqrt() * res;
    if !cell.delta.is_finite() || cell.delta * dist > 0.25 * res || dist < 2.0 * res {
        return None;
    }
    let d_lo = dist * (1.0 - REL) - 2.0 * e_pos;
    let d_hi = dist * (1.0 + REL) + 2.0 * e_pos;
    let h = zt + s.th;
    let lo = {
        let dd = if s.drop >= 0.0 { d_hi } else { d_lo };
        let n = h - s.drop * dd * dd - (s.ze + s.e_ze);
        let n = n - REL * (h.abs() + (s.drop * dd * dd).abs() + s.ze.abs() + s.e_ze);
        let v = if n >= 0.0 { n / d_hi } else { n / d_lo };
        v - REL * v.abs() - FLOOR
    };
    let hi = {
        let dd = if s.drop >= 0.0 { d_lo } else { d_hi };
        let n = h - s.drop * dd * dd - (s.ze - s.e_ze);
        let n = n + REL * (h.abs() + (s.drop * dd * dd).abs() + s.ze.abs() + s.e_ze);
        let v = if n >= 0.0 { n / d_lo } else { n / d_hi };
        v + REL * v.abs() + FLOOR
    };
    let widen = 1e-9 + 8.0 * e_pos / d_lo;
    Some((lo, hi, theta, widen, dist))
}


// --- horizon bins: analytic bounds and candidate lists ------------------------------
//
// Per angular bin: `low`, a lower bound on the horizon H(theta) of the inserted patches
// for every theta in the bin, and the candidates: inserted patches whose upper bound
// over the bin exceeds `low`. Invariant: every inserted patch meeting the bin is a
// candidate or has H <= low there. Bounds over an angular interval come from
// `bin_bounds` (closed form on the interval's centre ray plus a lateral slack), so a
// target is decided by its bin's bounds, by its candidates' bounds at its own
// direction, or (rarely) by the walk.

const REL_B: f64 = 1e-10; // margin on closed-form values, relative to the size of their terms
const CAND_CAP: usize = 48;

/// max over d in [d1, d2] of the patch polynomial's sigma = alpha d + beta + gamma / d
/// along (cth, sth), and a bound on the size of the terms that went into it.
fn centre_max(p: &Patch, s: &Setup, cth: f64, sth: f64, d1: f64, d2: f64) -> (f64, f64) {
    let (z00, z01, z10, z11) = (p.z00, p.z01, p.z10, p.z11);
    let res = s.res;
    let e3 = z00 - z01 - z10 + z11;
    let (du0, dv0) = (s.ue - p.c0, s.ve - p.r0);
    let bobs = z00 + (z01 - z00) * du0 + (z10 - z00) * dv0 + e3 * du0 * dv0;
    let alpha = e3 * cth * sth / (res * res) - s.drop;
    let beta = (((z01 - z00) + e3 * dv0) * cth + ((z10 - z00) + e3 * du0) * sth) / res;
    let gamma = bobs - s.ze;
    let d1 = d1.max(1e-300);
    let v1 = alpha * d1 + beta + gamma / d1;
    let v2 = alpha * d2 + beta + gamma / d2;
    let mut best = v1.max(v2);
    if alpha < 0.0 && gamma < 0.0 {
        let ds = (gamma / alpha).sqrt();
        if d1 < ds && ds < d2 {
            best = best.max(beta - 2.0 * (alpha * gamma).sqrt());
        }
    }
    // the polynomial is expanded around the observer: far away its terms are large and
    // cancel, so the rounding error scales with them, not with the result. Each term is
    // a height difference times a distance (each subtraction's rounding is relative to
    // its own result), so these are the magnitudes that matter, not the heights.
    let (gu, gv) = ((z01 - z00).abs(), (z10 - z00).abs());
    let e3a = e3.abs();
    let (eu, ev) = (1.0 + du0.abs(), 1.0 + dv0.abs());
    let size = (e3a / (res * res) + s.drop.abs()) * d2
        + (gu + gv + e3a * (eu + ev)) / res
        + (z00.abs() + s.ze.abs() + gu * eu + gv * ev + e3a * eu * ev) / d1;
    (best, size)
}

/// Ray-square stretch (map units) of direction (cth, sth) in patch (r0, c0).
fn stretch_d(s: &Setup, r0: f64, c0: f64, cth: f64, sth: f64) -> Option<(f64, f64)> {
    let (mut d1, mut d2) = (0.0f64, f64::INFINITY);
    for (p0, w, k0) in [(s.ue, cth, c0), (s.ve, sth, r0)] {
        if w == 0.0 {
            if !(k0 <= p0 && p0 <= k0 + 1.0) {
                return None;
            }
            continue;
        }
        let a = (k0 - p0) * s.res / w;
        let b = (k0 + 1.0 - p0) * s.res / w;
        d1 = d1.max(a.min(b));
        d2 = d2.min(a.max(b));
    }
    if d1 < d2 {
        Some((d1, d2))
    } else {
        None
    }
}

/// (lb, ub) on H_P(theta) for every theta in [ta, tb]; lb = -inf unless `covers` (the
/// patch meets every ray of the interval). Every point of the patch inside the wedge is
/// within lateral distance d tan(half) of the centre ray at the same distance d, so its
/// sigma differs from the centre ray's by at most G tan(half) / res (G: gradient bound
/// of the patch polynomial near the patch); curvature depends on d only. The observer's
/// position and eye-height errors and rounding are covered by further margins.
fn bin_bounds(p: &Patch, s: &Setup, ta: f64, tb: f64, covers: bool) -> (f64, f64) {
    let mut ca = [0.0f64; 4];
    for (i, (a_, b_)) in [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)].into_iter().enumerate() {
        ca[i] = (p.r0 + b_ - s.ve).atan2(p.c0 + a_ - s.ue);
    }
    bin_bounds_with(p, s, &ca, &Interval::new(ta, tb), covers)
}

/// An angular interval [ta, tb] with the trigonometry bin_bounds needs: computed once
/// per bin and reused for every patch (the same values as computing them on the spot).
#[derive(Clone, Copy)]
struct Interval {
    ta: f64,
    tb: f64,
    /// (cos, sin) of ta, tb, tm
    cs: [(f64, f64); 3],
    cos_half: f64,
    tan_half: f64,
}

impl Interval {
    fn new(ta: f64, tb: f64) -> Interval {
        let tm = 0.5 * (ta + tb);
        let half = 0.5 * (tb - ta);
        Interval {
            ta,
            tb,
            cs: [(ta.cos(), ta.sin()), (tb.cos(), tb.sin()), (tm.cos(), tm.sin())],
            cos_half: half.cos(),
            tan_half: half.tan(),
        }
    }
}

/// bin_bounds with the patch's corner directions already known.
fn bin_bounds_with(p: &Patch, s: &Setup, corner_angles: &[f64; 4], iv: &Interval, mut covers: bool) -> (f64, f64) {
    let res = s.res;
    let (ta, tb) = (iv.ta, iv.tb);
    let (cth, sth) = iv.cs[2];
    let (mut d1lo, mut d1hi, mut d2lo, mut d2hi) =
        (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
    // Entry and exit distances are piecewise 1/cos of the angle to an (axis-aligned)
    // face normal: extreme at the interval's ends, where the face crossed changes (patch
    // corner directions), or at a face's normal direction (an axis direction). All of
    // those that fall inside the interval are evaluated, so the extremes are exact.
    // (cos, sin) of each direction: the interval's three from the table, the rest
    // (rarely any) computed here
    let mut dirs = [(0.0f64, 0.0f64); 16];
    dirs[..3].copy_from_slice(&iv.cs);
    let mut n = 3;
    let pi = std::f64::consts::PI;
    let axes = [-pi, -0.5 * pi, 0.0, 0.5 * pi, pi];
    for &a0 in corner_angles.iter().chain(axes.iter()) {
        for wrap in [-2.0 * pi, 0.0, 2.0 * pi] {
            if ta < a0 + wrap && a0 + wrap < tb && n < dirs.len() {
                let t = a0 + wrap;
                dirs[n] = (t.cos(), t.sin());
                n += 1;
            }
        }
    }
    let mut any = false;
    for &(ct, st) in &dirs[..n] {
        match stretch_d(s, p.r0, p.c0, ct, st) {
            Some((d1, d2)) => {
                any = true;
                d1lo = d1lo.min(d1);
                d1hi = d1hi.max(d1);
                d2lo = d2lo.min(d2);
                d2hi = d2hi.max(d2);
            }
            None => covers = false,
        }
    }
    if !any {
        return (f64::NEG_INFINITY, f64::NEG_INFINITY);
    }
    let e3 = (p.z00 - p.z01 - p.z10 + p.z11).abs();
    let g = (p.z01 - p.z00).abs().max((p.z11 - p.z10).abs())
        + (p.z10 - p.z00).abs().max((p.z11 - p.z01).abs())
        + 2.0 * e3;
    let e_pos = (s.e_ue + s.e_ve) * res; // observer position error, map units
    let pad = 1e-9 * res + 2.0 * e_pos;
    let slack = g * iv.tan_half * (1.0 + REL_B) / res;
    let d_near = d1lo * iv.cos_half - pad;
    // the observer's position error moves every point by e_pos, its eye by e_ze
    let err_obs = if d_near > 0.0 { (g * (e_pos / res) + s.e_ze) / d_near } else { f64::INFINITY };
    let (ub_v, size) = centre_max(p, s, cth, sth, d_near.max(0.0), d2hi / iv.cos_half + pad);
    let ub = ub_v + slack + err_obs + REL_B * (size + ub_v.abs() + slack) + FLOOR;
    let mut lb = f64::NEG_INFINITY;
    if covers && d1hi < d2lo {
        let (a, b) = (d1hi / iv.cos_half + pad, d2lo * iv.cos_half - pad);
        if a < b {
            let (lb_v, size) = centre_max(p, s, cth, sth, a, b);
            lb = lb_v - slack - err_obs - REL_B * (size + lb_v.abs() + slack) - FLOOR;
        }
    }
    (lb, ub)
}

/// How far past a bin's ends its lower bounds must hold (Lemma A11 (d)): the exact sightline to
/// a target near the bin's end leaves the float direction by up to asin(e_pos / d) <= w for
/// distances d >= 3 res (nearer patches are in the near table).
fn lb_widen(s: &Setup) -> f64 {
    1.0001 * ((s.e_ue + s.e_ve) * s.res) / (3.0 * s.res) + 1e-15
}

/// A bin's interval widened by [`lb_widen`], for its lower bounds.
fn widened(iv: &Interval, s: &Setup) -> Interval {
    let w = lb_widen(s);
    Interval::new(iv.ta - w, iv.tb + w)
}

/// The bounds a bin keeps for a patch whose directions certainly include [lo_in, hi_in]: the upper
/// bound on the bin, the lower bound on the bin widened by [`lb_widen`] (-inf unless the patch
/// covers all of that). Computed in full only when it could raise `low`.
#[cfg(test)]
fn kept_bounds(p: &Patch, s: &Setup, corner_angles: &[f64; 4], iv: &Interval, lo_in: f64, hi_in: f64) -> (f64, f64) {
    kept_bounds_above(p, s, corner_angles, iv, lo_in, hi_in, f64::NEG_INFINITY)
}

/// [`kept_bounds_above`] from a PatchPoly (the same bounds, bit for bit).
#[allow(clippy::too_many_arguments)]
fn kept_bounds_pp(p: &Patch, q: &PatchPoly, s: &Setup, corner_angles: &[f64; 4], iv: &Interval, lo_in: f64, hi_in: f64, low: f64) -> (f64, f64) {
    let (lb, ub) = bin_bounds_pp(p, q, s, corner_angles, iv, lo_in <= iv.ta && hi_in >= iv.tb);
    if lb <= low || ub <= low {
        return (f64::NEG_INFINITY, ub);
    }
    let wv = widened(iv, s);
    (bin_bounds_pp(p, q, s, corner_angles, &wv, lo_in <= wv.ta && hi_in >= wv.tb).0, ub)
}

fn kept_bounds_above(p: &Patch, s: &Setup, corner_angles: &[f64; 4], iv: &Interval, lo_in: f64, hi_in: f64, low: f64) -> (f64, f64) {
    let (lb, ub) = bin_bounds_with(p, s, corner_angles, iv, lo_in <= iv.ta && hi_in >= iv.tb);
    if lb <= low || ub <= low {
        return (f64::NEG_INFINITY, ub);
    }
    let wv = widened(iv, s);
    (bin_bounds_with(p, s, corner_angles, &wv, lo_in <= wv.ta && hi_in >= wv.tb).0, ub)
}

/// The direction-independent parts of centre_max and bin_bounds_with for one patch,
/// computed once and shared by all the bins the patch meets (the same expressions, so
/// the same values as computing them per bin).
struct PatchPoly {
    e3: f64,
    a: f64,
    b: f64,
    gamma: f64,
    /// centre_max's size = k2 d2 + k0 + k1 / d1
    k2: f64,
    k0: f64,
    k1: f64,
    /// bin_bounds_with's gradient bound g
    g: f64,
}

impl PatchPoly {
    fn new(p: &Patch, s: &Setup) -> PatchPoly {
        let (z00, z01, z10, z11) = (p.z00, p.z01, p.z10, p.z11);
        let res = s.res;
        let e3 = z00 - z01 - z10 + z11;
        let (du0, dv0) = (s.ue - p.c0, s.ve - p.r0);
        let bobs = z00 + (z01 - z00) * du0 + (z10 - z00) * dv0 + e3 * du0 * dv0;
        let (gu, gv) = ((z01 - z00).abs(), (z10 - z00).abs());
        let e3a = e3.abs();
        let (eu, ev) = (1.0 + du0.abs(), 1.0 + dv0.abs());
        PatchPoly {
            e3,
            a: (z01 - z00) + e3 * dv0,
            b: (z10 - z00) + e3 * du0,
            gamma: bobs - s.ze,
            k2: e3a / (res * res) + s.drop.abs(),
            k0: (gu + gv + e3a * (eu + ev)) / res,
            k1: z00.abs() + s.ze.abs() + gu * eu + gv * ev + e3a * eu * ev,
            g: (z01 - z00).abs().max((z11 - z10).abs()) + (z10 - z00).abs().max((z11 - z01).abs()) + 2.0 * e3a,
        }
    }
}

/// centre_max from a PatchPoly (the same values).
#[inline]
fn centre_max_pp(q: &PatchPoly, s: &Setup, cth: f64, sth: f64, d1: f64, d2: f64) -> (f64, f64) {
    let res = s.res;
    let alpha = q.e3 * cth * sth / (res * res) - s.drop;
    let beta = (q.a * cth + q.b * sth) / res;
    let gamma = q.gamma;
    let d1 = d1.max(1e-300);
    let v1 = alpha * d1 + beta + gamma / d1;
    let v2 = alpha * d2 + beta + gamma / d2;
    let mut best = v1.max(v2);
    if alpha < 0.0 && gamma < 0.0 {
        let ds = (gamma / alpha).sqrt();
        if d1 < ds && ds < d2 {
            best = best.max(beta - 2.0 * (alpha * gamma).sqrt());
        }
    }
    (best, q.k2 * d2 + q.k0 + q.k1 / d1)
}

/// bin_bounds_with from a PatchPoly (the same bounds, bit for bit).
fn bin_bounds_pp(p: &Patch, q: &PatchPoly, s: &Setup, corner_angles: &[f64; 4], iv: &Interval, mut covers: bool) -> (f64, f64) {
    let res = s.res;
    let (ta, tb) = (iv.ta, iv.tb);
    let (cth, sth) = iv.cs[2];
    let (mut d1lo, mut d1hi, mut d2lo, mut d2hi) =
        (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
    let mut dirs = [(0.0f64, 0.0f64); 16];
    dirs[..3].copy_from_slice(&iv.cs);
    let mut n = 3;
    let pi = std::f64::consts::PI;
    let axes = [-pi, -0.5 * pi, 0.0, 0.5 * pi, pi];
    for &a0 in corner_angles.iter().chain(axes.iter()) {
        for wrap in [-2.0 * pi, 0.0, 2.0 * pi] {
            if ta < a0 + wrap && a0 + wrap < tb && n < dirs.len() {
                let t = a0 + wrap;
                dirs[n] = (t.cos(), t.sin());
                n += 1;
            }
        }
    }
    let mut any = false;
    for &(ct, st) in &dirs[..n] {
        match stretch_d(s, p.r0, p.c0, ct, st) {
            Some((d1, d2)) => {
                any = true;
                d1lo = d1lo.min(d1);
                d1hi = d1hi.max(d1);
                d2lo = d2lo.min(d2);
                d2hi = d2hi.max(d2);
            }
            None => covers = false,
        }
    }
    if !any {
        return (f64::NEG_INFINITY, f64::NEG_INFINITY);
    }
    let g = q.g;
    let e_pos = (s.e_ue + s.e_ve) * res;
    let pad = 1e-9 * res + 2.0 * e_pos;
    let slack = g * iv.tan_half * (1.0 + REL_B) / res;
    let d_near = d1lo * iv.cos_half - pad;
    let err_obs = if d_near > 0.0 { (g * (e_pos / res) + s.e_ze) / d_near } else { f64::INFINITY };
    let (ub_v, size) = centre_max_pp(q, s, cth, sth, d_near.max(0.0), d2hi / iv.cos_half + pad);
    let ub = ub_v + slack + err_obs + REL_B * (size + ub_v.abs() + slack) + FLOOR;
    let mut lb = f64::NEG_INFINITY;
    if covers && d1hi < d2lo {
        let (a, b) = (d1hi / iv.cos_half + pad, d2lo * iv.cos_half - pad);
        if a < b {
            let (lb_v, size) = centre_max_pp(q, s, cth, sth, a, b);
            lb = lb_v - slack - err_obs - REL_B * (size + lb_v.abs() + slack) - FLOOR;
        }
    }
    (lb, ub)
}

/// bin_bounds for a hairline interval theta +- w (a target's direction and its error):
/// one stretch and one closed-form evaluation, unless a patch corner falls inside the
/// interval (then the full routine).
fn ray_bounds(p: &Patch, s: &Setup, theta: f64, w: f64, covers: bool) -> (f64, f64) {
    let (c, sn) = (theta.cos(), theta.sin());
    // a patch corner or an axis direction inside the interval: the crossing distances
    // may have an extreme inside it, so use the full routine (rare)
    for (a_, b_) in [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)] {
        let (u, v) = (p.c0 + a_ - s.ue, p.r0 + b_ - s.ve);
        let cross = u * sn - v * c;
        if cross.abs() <= (u * u + v * v).sqrt() * (2.0 * w + 1e-12) && u * c + v * sn > 0.0 {
            return bin_bounds(p, s, theta - w, theta + w, covers);
        }
    }
    if c.abs() <= 2.0 * w + 1e-12 || sn.abs() <= 2.0 * w + 1e-12 {
        return bin_bounds(p, s, theta - w, theta + w, covers);
    }
    // otherwise the crossing distances are monotone across the interval: its two ends
    // give their exact ranges (however grazing the faces crossed)
    let (cth, sth) = (c, sn);
    let mut d1 = f64::INFINITY;
    let mut d2 = f64::NEG_INFINITY;
    let (mut d1hi, mut d2lo) = (f64::NEG_INFINITY, f64::INFINITY);
    let mut hit = 0;
    for t in [theta - w, theta, theta + w] {
        if let Some((a, b)) = stretch_d(s, p.r0, p.c0, t.cos(), t.sin()) {
            hit += 1;
            d1 = d1.min(a);
            d1hi = d1hi.max(a);
            d2 = d2.max(b);
            d2lo = d2lo.min(b);
        }
    }
    if hit == 0 {
        return (f64::NEG_INFINITY, f64::NEG_INFINITY);
    }
    let covers = covers && hit == 3;
    let res = s.res;
    let e3 = (p.z00 - p.z01 - p.z10 + p.z11).abs();
    let g = (p.z01 - p.z00).abs().max((p.z11 - p.z10).abs())
        + (p.z10 - p.z00).abs().max((p.z11 - p.z01).abs())
        + 2.0 * e3;
    let e_pos = (s.e_ue + s.e_ve) * res;
    let pad = d2 * 1e-12 + 1e-9 * res + 2.0 * e_pos;
    let slack = g * w.tan() * (1.0 + REL_B) / res;
    let d_near = d1 - pad;
    let err_obs = if d_near > 0.0 { (g * (e_pos / res) + s.e_ze) / d_near } else { f64::INFINITY };
    let (ub_v, size) = centre_max(p, s, cth, sth, d_near.max(0.0), d2 + pad);
    let ub = ub_v + slack + err_obs + REL_B * (size + ub_v.abs() + slack) + FLOOR;
    let mut lb = f64::NEG_INFINITY;
    if covers {
        // distances every ray of the interval crosses inside the patch
        let (a, b) = (d1hi + pad, d2lo - pad);
        if a < b {
            let (lb_v, size) = centre_max(p, s, cth, sth, a, b);
            lb = lb_v - slack - err_obs - REL_B * (size + lb_v.abs() + slack) - FLOOR;
        }
    }
    (lb, ub)
}

struct Cand {
    r0: i64,
    c0: i64,
    lo_in: f64,
    hi_in: f64,
    ub: f64,
}

/// A candidate's upper bound as an ordering key: NaN (no bound) counts as +inf, so it is never
/// the one dropped and never lost from `over`. NaN's sign is not reliable (x86 makes inf - inf
/// negative, constant folding positive), and `total_cmp` puts a negative NaN below everything.
fn ub_key(ub: f64) -> f64 {
    if ub.is_nan() { f64::INFINITY } else { ub }
}

struct Bins {
    low: Vec<f64>,
    cand: Vec<Vec<Cand>>,
    /// per bin: the largest upper bound of the candidates dropped when the list was
    /// full (the smallest ones go): every dropped patch has H <= this in the bin
    over: Vec<f64>,
    /// per bin: its interval [edge(i), edge(i + 1)] with trigonometry
    iv: Vec<Interval>,
    n: usize,
    scale: f64,
}

impl Bins {
    fn new(n: usize) -> Bins {
        let n = n.next_power_of_two();
        let scale = n as f64 / (2.0 * std::f64::consts::PI);
        let edge = |k: i64| k as f64 / scale - std::f64::consts::PI;
        Bins {
            low: vec![f64::NEG_INFINITY; n],
            cand: (0..n).map(|_| Vec::new()).collect(),
            over: vec![f64::NEG_INFINITY; n],
            iv: (0..n as i64).map(|k| Interval::new(edge(k), edge(k + 1))).collect(),
            n,
            scale,
        }
    }

    fn index(&self, theta: f64) -> i64 {
        ((theta + std::f64::consts::PI) * self.scale).floor() as i64
    }

    /// Insert a ring's patches, in parallel over chunks of bins: each chunk takes the
    /// patches whose span meets it (bins are independent, so no two threads touch the
    /// same bin).
    fn insert_all(&mut self, grid: &Grid, s: &Setup, ang: &Angles, patches: &[(i64, i64, HPatch)]) {
        let chunk = 256usize.min(self.n);
        let n = self.n as i64;
        let nchunks = self.n / chunk;
        // route each patch to the chunks its span meets
        let mut routes: Vec<Vec<usize>> = (0..nchunks).map(|_| Vec::new()).collect();
        for (j, (_, _, hp)) in patches.iter().enumerate() {
            let (a, b) = (self.index(hp.lo), self.index(hp.hi));
            let (ca, cb) = (a.div_euclid(chunk as i64), b.div_euclid(chunk as i64));
            for ch in ca..=cb {
                routes[ch.rem_euclid(nchunks as i64) as usize].push(j);
            }
        }
        let scale = self.scale;
        let edge = |k: i64| k as f64 / scale - std::f64::consts::PI;
        let index = |t: f64| ((t + std::f64::consts::PI) * scale).floor() as i64;
        let table = &self.iv;
        self.low
            .par_chunks_mut(chunk)
            .zip(self.cand.par_chunks_mut(chunk))
            .zip(self.over.par_chunks_mut(chunk))
            .zip(routes.par_iter())
            .enumerate()
            .for_each(|(ch, (((low, cand), over), route))| {
                let base = (ch * chunk) as i64;
                for &j in route {
                    let (r0, c0, hp) = &patches[j];
                    let p = corners(grid, *r0, *c0);
                    let (a, b) = (index(hp.lo), index(hp.hi));
                    let mut angles: Option<[f64; 4]> = None;
                    for k in a..=b {
                        let i = k.rem_euclid(n);
                        if i < base || i >= base + chunk as i64 {
                            continue;
                        }
                        let li = (i - base) as usize;
                        if hp.slope <= low[li] {
                            continue; // the crude whole-patch bound can't beat this bin
                        }
                        let ca = *angles.get_or_insert_with(|| ang.patch(*r0, *c0));
                        // a span wrapping past +-pi has k outside 0..n: its edges are
                        // shifted by 2 pi, so compute them as such (as always)
                        let iv = if k == i { table[i as usize] } else { Interval::new(edge(k), edge(k + 1)) };
                        let (lb, ub) = kept_bounds_above(&p, s, &ca, &iv, hp.lo_in, hp.hi_in, low[li]);
                        if ub <= low[li] {
                            continue;
                        }
                        if lb > low[li] {
                            low[li] = lb;
                            cand[li].retain(|c| !(c.ub <= lb)) // NaN kept;
                        }
                        cand[li].push(Cand { r0: *r0, c0: *c0, lo_in: hp.lo_in, hi_in: hp.hi_in, ub });
                        if cand[li].len() > CAND_CAP {
                            // drop the smallest upper bound, remembering it
                            let (m, _) = cand[li]
                                .iter()
                                .enumerate()
                                .min_by(|a, b| ub_key(a.1.ub).total_cmp(&ub_key(b.1.ub)))
                                .unwrap();
                            let dropped = cand[li].swap_remove(m);
                            over[li] = over[li].max(ub_key(dropped.ub));
                        }
                    }
                }
            });
    }
}

enum Verdict {
    Hidden,
    /// Every inserted patch is certainly below the sightline except these candidates
    /// (possibly none), whose own stretches the walk must check.
    Clear(Vec<(i64, i64)>),
    Unknown,
}

/// The target (slope bounds lo..hi, direction theta +- widen) against the bins.
fn bins_verdict(bins: &Bins, grid: &Grid, s: &Setup, lo: f64, hi: f64, theta: f64, widen: f64) -> Verdict {
    let n = bins.n as i64;
    let (a, b) = (bins.index(theta - widen), bins.index(theta + widen));
    let (mut lmin, mut lmax) = (f64::INFINITY, f64::NEG_INFINITY);
    for k in a..=b {
        let i = k.rem_euclid(n) as usize;
        lmin = lmin.min(bins.low[i]);
        lmax = lmax.max(bins.low[i]).max(bins.over[i]);
    }
    if hi < lmin {
        return Verdict::Hidden;
    }
    // dominated and dropped patches have H <= lmax; candidates are checked at the
    // target's own direction
    let clear = lo > lmax;
    let mut straddle = Vec::new();
    for k in a..=b {
        let i = k.rem_euclid(n) as usize;
        for c in &bins.cand[i] {
            if c.ub < lo {
                continue; // below the target over the whole bin
            }
            let p = corners(grid, c.r0, c.c0);
            let covers = c.lo_in <= theta - widen && c.hi_in >= theta + widen;
            let (lb, ub) = ray_bounds(&p, s, theta, widen, covers);
            if lb > hi {
                return Verdict::Hidden;
            }
            if !(ub < lo) {
                // (NaN counts as straddling)
                straddle.push((c.r0, c.c0));
                if straddle.len() > 8 {
                    return Verdict::Unknown; // the walk will be quicker than more checks
                }
            }
        }
    }
    if clear && straddle.len() <= 8 {
        Verdict::Clear(straddle)
    } else {
        Verdict::Unknown
    }
}

/// The parts of [t_a, t_b] of the sightline to `cell` outside the given patches'
/// stretches (each widened by 1.5 cells along the sightline): sorted, disjoint.
fn skip_intervals(cell: &Cell, s: &Setup, t_a: f64, t_b: f64, holes: &[(i64, i64)]) -> Vec<(f64, f64)> {
    let len = (cell.du * cell.du + cell.dv * cell.dv).sqrt();
    let pad = 1.5 / len;
    let mut cut: Vec<(f64, f64)> = holes
        .iter()
        .filter_map(|&(r0, c0)| {
            let (mut ta, mut tb) = (f64::NEG_INFINITY, f64::INFINITY);
            for (p0, d, e_d, k0) in [(s.ue, cell.du, cell.e_du, c0), (s.ve, cell.dv, cell.e_dv, r0)] {
                // an axis make_cell can leave out of delta (no_crossings) can't place the patch:
                // the other axis alone bounds its stretch
                if d == 0.0 || e_d > 1e-3 * d.abs() {
                    continue;
                }
                let x = (k0 as f64 - p0) / d;
                let y = ((k0 + 1) as f64 - p0) / d;
                ta = ta.max(x.min(y));
                tb = tb.min(x.max(y));
            }
            if ta.is_finite() && tb.is_finite() {
                Some((ta - pad, tb + pad))
            } else {
                Some((t_a, t_b)) // degenerate: don't skip anything
            }
        })
        .collect();
    cut.sort_by(|x, y| x.0.total_cmp(&y.0));
    let mut out = Vec::new();
    let mut from = t_a;
    for (x, y) in cut {
        if x > from {
            out.push((from, x.min(t_b)));
        }
        from = from.max(y);
        if from >= t_b {
            break;
        }
    }
    if from < t_b {
        out.push((from, t_b));
    }
    out.retain(|&(x, y)| y > x);
    out
}

const CULL_BLOCK: usize = 4; // cells per side of a culling block

/// Hidden-block culling: is block (r0, c0) (CULL_BLOCK cells a side) certainly hidden by
/// the bins? The block owns its cells and the patches whose (0, 0) corner is one of them;
/// all of that lies in the square [c0, c0 + kb] x [r0, r0 + kb] (cell-centre coordinates;
/// rows and columns past the raster are its clamped edge), with heights at most the
/// largest of the square's cells. Every point there has slope at most slope_hi of that
/// height over the square's distance range; culled when that is below every bin's lower
/// bound over the square's angular span (bins: patches entirely nearer). A culled block's
/// cells are hidden, and its patches can be left out of the bins: each of their points is
/// below the bins' lower bound, which inserted (nearer, real) terrain attains.
fn block_culled(bins: &Bins, grid: &Grid, s: &Setup, r0: usize, c0: usize) -> bool {
    let kb = CULL_BLOCK;
    let (rows, cols) = (grid.rows, grid.cols);
    let mut hmax = f64::NEG_INFINITY;
    for r in r0..=(r0 + kb).min(rows - 1) {
        for c in c0..=(c0 + kb).min(cols - 1) {
            let v = grid.at(r, c);
            if v.is_nan() {
                return false; // blocks touching no-data stay with the cell-by-cell path
            }
            hmax = hmax.max(v);
        }
    }
    let res = s.res;
    let e_pos = (s.e_ue + s.e_ve) * res;
    let (u0, u1, v0, v1) = (c0 as f64 - s.ue, (c0 + kb) as f64 - s.ue, r0 as f64 - s.ve, (r0 + kb) as f64 - s.ve);
    let dx = if u0 > 0.0 { u0 } else if u1 < 0.0 { -u1 } else { 0.0 };
    let dy = if v0 > 0.0 { v0 } else if v1 < 0.0 { -v1 } else { 0.0 };
    let d_lo = (dx * dx + dy * dy).sqrt() * res * (1.0 - REL) - 2.0 * e_pos;
    if d_lo < 3.0 * res {
        return false;
    }
    let d_hi = far_corner(u0, u1, v0, v1) * res * (1.0 + REL) + 2.0 * e_pos;
    let smax = slope_hi(hmax + s.th.max(0.0), s.ze - s.e_ze, s.drop, d_lo, d_hi);
    // the square's angular span from its corners (it may reach past the vertex table)
    let ca = [v0.atan2(u0), v0.atan2(u1), v1.atan2(u0), v1.atan2(u1)];
    let centre = ca[0];
    let (mut alo, mut ahi) = (0.0f64, 0.0f64);
    for &a in &ca[1..] {
        let mut a = a - centre;
        if a > std::f64::consts::PI {
            a -= 2.0 * std::f64::consts::PI;
        } else if a < -std::f64::consts::PI {
            a += 2.0 * std::f64::consts::PI;
        }
        alo = alo.min(a);
        ahi = ahi.max(a);
    }
    let w = 1e-9 + 8.0 * e_pos / d_lo;
    let (a, b) = (bins.index(centre + alo - w), bins.index(centre + ahi + w));
    let n = bins.n as i64;
    if b - a >= n {
        return false;
    }
    for q in a..=b {
        if smax.partial_cmp(&bins.low[q.rem_euclid(n) as usize]) != Some(std::cmp::Ordering::Less) {
            return false;
        }
    }
    true
}

/// The deferred cells with the horizon filters, in rings of increasing distance.
fn horizon_phase(grid: &Grid, s: &Setup, pyr: &Pyramid, cells: &[(i64, i64)], seen: &mut [bool]) {
    let mut lap = Lap::new();
    let (rows, cols) = (grid.rows, grid.cols);
    let nlev = pyr.shapes.len();
    let res = s.res;
    let n_rings = (((rows * rows + cols * cols) as f64).sqrt() / RING) as usize + 4;
    let last = n_rings - 1;
    let (rows_i, cols_i) = (rows as i64, cols as i64);
    let near = NEAR * res;
    // The cells and patches are handed out lazily, by culling blocks (CULL_BLOCK cells a
    // side): each ring, after its patches are inserted, the blocks whose nearest point
    // lies in it are tested against the bins; a culled block's cells are hidden and its
    // patches never prepared; the others hand their target cells to the rings they lie
    // in and their patches to the rings before which they must be inserted. So only
    // surviving terrain is keyed, sorted and prepared.
    let mut is_target = vec![false; rows * cols];
    for &(r, c) in cells {
        is_target[r as usize * cols + c as usize] = true;
    }
    // a cell's ring and its key within the ring (direction in 2^40 steps per turn: the
    // order within a ring only affects speed, never a result)
    let cell_key = |i: usize| -> (usize, (u64, usize)) {
        let (r, c) = (i / cols, i % cols);
        let (du, dv) = (c as f64 - s.ue, r as f64 - s.ve);
        let d = (du * du + dv * dv).sqrt();
        let ring = ((d / RING).floor() as usize).min(last);
        let q = ((dv.atan2(du) + std::f64::consts::PI) * (TURN as f64 / (2.0 * std::f64::consts::PI))) as u64;
        (ring, (q.min(TURN - 1), i))
    };
    // a patch's insertion ring: the ring before which it lies entirely inside the
    // processed radius (by its farthest point); patches within NEAR stay with the walk
    let patch_ring = |r0: i64, c0: i64| -> Option<usize> {
        if patch_dmin(s, r0, c0) < near {
            return None;
        }
        let far = far_corner(c0 as f64 - s.ue, c0 as f64 + 1.0 - s.ue, r0 as f64 - s.ve, r0 as f64 + 1.0 - s.ve);
        let far = far * res * (1.0 + REL) + 2.0 * (s.e_ue + s.e_ve) * res;
        Some(ring_of(far, res).min(last))
    };
    let mut cbuck: Vec<Vec<(u64, usize)>> = (0..n_rings).map(|_| Vec::new()).collect();
    let mut pbuck: Vec<Vec<(i64, i64)>> = (0..n_rings).map(|_| Vec::new()).collect();
    // patches on the -1 row and column belong to no block
    for c0 in -1..cols_i {
        if let Some(k) = patch_ring(-1, c0) {
            pbuck[k].push((-1, c0));
        }
    }
    for r0 in 0..rows_i {
        if let Some(k) = patch_ring(r0, -1) {
            pbuck[k].push((r0, -1));
        }
    }
    // blocks by ring (of their nearest point, less a hair: no cell of a block can then
    // belong to an earlier ring)
    let kb = CULL_BLOCK;
    let mut blocks: Vec<Vec<(usize, usize)>> = (0..n_rings).map(|_| Vec::new()).collect();
    for r0 in (0..rows).step_by(kb) {
        for c0 in (0..cols).step_by(kb) {
            let (u0, u1, v0, v1) = (c0 as f64 - s.ue, (c0 + kb) as f64 - s.ue, r0 as f64 - s.ve, (r0 + kb) as f64 - s.ve);
            let dx = if u0 > 0.0 { u0 } else if u1 < 0.0 { -u1 } else { 0.0 };
            let dy = if v0 > 0.0 { v0 } else if v1 < 0.0 { -v1 } else { 0.0 };
            let d = (dx * dx + dy * dy).sqrt() - 1e-6;
            blocks[((d.max(0.0) / RING).floor() as usize).min(last)].push((r0, c0));
        }
    }
    let mut bins = Bins::new(SECTORS * rows.max(cols));
    let ang = Angles::new(s, rows, cols);
    lap.lap("h:blocks+angles");
    let (mut t_prep, mut t_ins, mut t_q) = (0.0f64, 0.0f64, 0.0f64);
    let isr = &is_target;
    for ring in 0..n_rings {
        // every patch entirely nearer than the ring's inner edge (less a cell)
        let inserted = ((ring as f64) * RING - 1.0) * res;
        let pring = std::mem::take(&mut pbuck[ring]);
        if !pring.is_empty() {
            let t0 = std::time::Instant::now();
            let prepared: Vec<(i64, i64, HPatch)> = pring
                .par_iter()
                .filter_map(|&(r0, c0)| prepare_patch(grid, s, &ang, r0, c0, patch_dmin(s, r0, c0)).map(|hp| (r0, c0, hp)))
                .collect();
            t_prep += t0.elapsed().as_secs_f64();
            let t0 = std::time::Instant::now();
            bins.insert_all(grid, s, &ang, &prepared);
            t_ins += t0.elapsed().as_secs_f64();
        }
        // this ring's blocks, against the bins so far: culled (nothing to hand out) or
        // handing out their target cells and patches
        type Handed = (Vec<(usize, (u64, usize))>, Vec<(usize, (i64, i64))>);
        let handed: Vec<Handed> = blocks[ring]
            .par_iter()
            .filter(|&&(r0, c0)| !block_culled(&bins, grid, s, r0, c0))
            .map(|&(r0, c0)| {
                let (mut cs, mut ps) = (Vec::new(), Vec::new());
                for r in r0..(r0 + kb).min(rows) {
                    for c in c0..(c0 + kb).min(cols) {
                        let i = r * cols + c;
                        if isr[i] {
                            cs.push(cell_key(i));
                        }
                        if let Some(k) = patch_ring(r as i64, c as i64) {
                            ps.push((k, (r as i64, c as i64)));
                        }
                    }
                }
                (cs, ps)
            })
            .collect();
        for (cs, ps) in handed {
            for (k, key) in cs {
                debug_assert!(k >= ring);
                cbuck[k.max(ring)].push(key);
            }
            for (k, rc) in ps {
                debug_assert!(k > ring);
                pbuck[k].push(rc);
            }
        }
        let mut cring = std::mem::take(&mut cbuck[ring]);
        if cring.is_empty() {
            continue;
        }
        if cring.len() > 4096 {
            cring.par_sort_unstable();
        } else {
            cring.sort_unstable();
        }
        let h = &bins;
        let t0 = std::time::Instant::now();
        let results: Vec<(usize, bool)> = cring
            .par_chunks(64)
            .flat_map_iter(|chunk| {
                let mut failed = vec![-1i64; nlev];
                let mut blocker: Option<(i64, i64)> = None;
                let mut out = Vec::with_capacity(chunk.len());
                for &(_, i) in chunk {
                    let (r, c) = ((i / cols) as i64, (i % cols) as i64);
                    let zt = grid.at(r as usize, c as usize);
                    let cell = make_cell(s, zt, r, c);
                    let idx = r as usize * cols + c as usize;
                    if let Some((br, bc)) = blocker {
                        if reuse_blocks(&cell, grid, br, bc) {
                            out.push((idx, false));
                            continue;
                        }
                    }
                    let mut mid = Vec::new();
                    if let Some((lo, hi, theta, widen, dist)) = target_slope(s, &cell, zt) {
                        match bins_verdict(h, grid, s, lo, hi, theta, widen) {
                            Verdict::Hidden => {
                                out.push((idx, false));
                                continue;
                            }
                            Verdict::Clear(straddle) => {
                                // t_a: beyond it every patch crossed is NEAR cells away;
                                // t_b: up to it every patch crossed lies entirely inside
                                // `inserted` (sqrt 2 cells of patch, plus rounding); the
                                // straddling candidates' own stretches stay with the walk
                                let t_a = (NEAR * res + 2.0 * res) / dist;
                                let t_b = (inserted - 2.0 * res) / dist;
                                if t_b > t_a + 0.01 {
                                    mid = skip_intervals(&cell, s, t_a, t_b, &straddle);
                                }
                            }
                            Verdict::Unknown => {}
                        }
                    }
                    let (st, r0, c0) = walk(&cell, grid, pyr, r, c, &mut failed, &mid, &mut 0);
                    let visible = match st {
                        State::Blocking => {
                            blocker = Some((r0, c0));
                            false
                        }
                        State::Undecided => !blocked_exact(grid, s, pyr, &cell, r, c),
                        _ => true,
                    };
                    out.push((idx, visible));
                }
                out.into_iter()
            })
            .collect();
        t_q += t0.elapsed().as_secs_f64();
        for (k, v) in results {
            seen[k] = v;
        }
    }
    if lap.on {
        eprintln!("phase h:prepare {t_prep:.3}s h:insert {t_ins:.3}s h:queries {t_q:.3}s");
    }
    lap.lap("h:ring-loop");
}

// --- sector-parallel horizon (the default for large rasters) --------------------------
//
// horizon_phase per angular sector, one thread per sector: each sector owns bins over
// its angle range (plus a margin) and runs the rings, culling, hand-out and queries for
// the targets whose direction lies in it, with no synchronisation between rings, so the
// rings can be narrow. Blocks go to every sector their span meets, and each sector culls
// a block over the part of its span inside the sector's range: that covers every
// direction the sector answers for (its own targets, and its own copies of the patches).
// A patch is inserted by every sector it meets, into that sector's bins only; a target is
// asked only of its own sector's bins (a direction error leaving the range -> the full
// walk). A clear target above u_near (every point of the patches left out of the bins
// near the observer is below it) skips from the observer: only its last cells and any
// straddling candidates are walked, without the pyramid.

const SEC_N: usize = 64;
const SEC_SHIFT: f64 = 0.012_345_678_9; // sector ends off the axis directions
const SEC_MARGIN: f64 = 1e-6;
const SEC_RING: f64 = 1.0; // ring width in cells within a sector (a clear target's walked tail is up to a ring longer)

/// Bins over [a, b] (sector coordinates), the same width as horizon mode's.
struct SBins {
    a: f64,
    scale: f64,
    low: Vec<f64>,
    cand: Vec<Vec<Cand>>,
    over: Vec<f64>,
    iv: Vec<Interval>,
}

impl SBins {
    fn new(a: f64, b: f64, scale: f64) -> SBins {
        let n = ((b - a) * scale).ceil() as usize + 1;
        let edge = |k: usize| a + k as f64 / scale;
        SBins {
            a,
            scale,
            low: vec![f64::NEG_INFINITY; n],
            cand: (0..n).map(|_| Vec::new()).collect(),
            over: vec![f64::NEG_INFINITY; n],
            iv: (0..n).map(|k| Interval::new(edge(k), edge(k + 1))).collect(),
        }
    }

    fn index(&self, t: f64) -> i64 {
        ((t - self.a) * self.scale).floor() as i64
    }

    /// Insert patch (r0, c0) whose span (sector coordinates) is hp.
    fn insert(&mut self, grid: &Grid, s: &Setup, ang: &Angles, r0: i64, c0: i64, hp: &HPatch) {
        let n = self.low.len() as i64;
        let (a, b) = (self.index(hp.lo).max(0), self.index(hp.hi).min(n - 1));
        if a > b {
            return;
        }
        let p = corners(grid, r0, c0);
        let mut angles: Option<[f64; 4]> = None;
        let mut poly: Option<PatchPoly> = None;
        for k in a..=b {
            let li = k as usize;
            if hp.slope <= self.low[li] {
                continue;
            }
            let iv = &self.iv[li];
            let covers = hp.lo_in <= iv.ta && hp.hi_in >= iv.tb;
            // a bin the patch covers only in part can't raise `low` (that needs a lower
            // bound over the whole bin): its candidate takes the patch's crude slope
            // bound (hp.slope, rigorous for every point of the patch) instead of the
            // closed form. Almost every such candidate would be kept either way; the
            // looser bound only costs a few more ray_bounds at the targets.
            let (lb, ub) = if covers {
                let ca = *angles.get_or_insert_with(|| ang.patch(r0, c0));
                let q = poly.get_or_insert_with(|| PatchPoly::new(&p, s));
                kept_bounds_pp(&p, q, s, &ca, iv, hp.lo_in, hp.hi_in, self.low[li])
            } else {
                (f64::NEG_INFINITY, hp.slope)
            };
            if ub <= self.low[li] {
                continue;
            }
            if lb > self.low[li] {
                self.low[li] = lb;
                self.cand[li].retain(|c| !(c.ub <= lb)) // NaN kept;
            }
            self.cand[li].push(Cand { r0, c0, lo_in: hp.lo_in, hi_in: hp.hi_in, ub });
            if self.cand[li].len() > CAND_CAP {
                let (m, _) = self.cand[li].iter().enumerate().min_by(|x, y| ub_key(x.1.ub).total_cmp(&ub_key(y.1.ub))).unwrap();
                let dropped = self.cand[li].swap_remove(m);
                self.over[li] = self.over[li].max(ub_key(dropped.ub));
            }
        }
    }

    /// bins_verdict over this sector's bins (theta in sector coordinates).
    #[allow(clippy::too_many_arguments)]
    fn verdict(&self, grid: &Grid, s: &Setup, lo: f64, hi: f64, theta: f64, widen: f64) -> Verdict {
        let n = self.low.len() as i64;
        let (a, b) = (self.index(theta - widen), self.index(theta + widen));
        if a < 0 || b >= n {
            return Verdict::Unknown;
        }
        let (mut lmin, mut lmax) = (f64::INFINITY, f64::NEG_INFINITY);
        for k in a..=b {
            let i = k as usize;
            lmin = lmin.min(self.low[i]);
            lmax = lmax.max(self.low[i]).max(self.over[i]);
        }
        if hi < lmin {
            return Verdict::Hidden;
        }
        let clear = lo > lmax;
        let mut straddle = Vec::new();
        for k in a..=b {
            for c in &self.cand[k as usize] {
                if c.ub < lo {
                    continue;
                }
                let p = corners(grid, c.r0, c.c0);
                let covers = c.lo_in <= theta - widen && c.hi_in >= theta + widen;
                let (lb, ub) = ray_bounds(&p, s, theta, widen, covers);
                if lb > hi {
                    return Verdict::Hidden;
                }
                if !(ub < lo) {
                // (NaN counts as straddling)
                    straddle.push((c.r0, c.c0));
                    if straddle.len() > 8 {
                        return Verdict::Unknown;
                    }
                }
            }
        }
        if clear {
            Verdict::Clear(straddle)
        } else {
            Verdict::Unknown
        }
    }

    /// block_culled against these bins, over the part of the square's span [ta, tb]
    /// (sector coordinates) inside the bins' range: that covers every direction this
    /// sector answers for (its own targets, and its own copies of the patches), so a
    /// block culled here is hidden in those directions; other sectors decide theirs.
    fn culls(&self, smax: f64, ta: f64, tb: f64) -> bool {
        let n = self.low.len() as i64;
        let (a, b) = (self.index(ta).max(0), self.index(tb).min(n - 1));
        if a > b {
            return false;
        }
        for k in a..=b {
            if smax.partial_cmp(&self.low[k as usize]) != Some(std::cmp::Ordering::Less) {
                return false;
            }
        }
        true
    }
}

/// A culling block's slope bound and angular span (atan2 coordinates), or None when it
/// can't be culled (no-data, too near). As in block_culled.
fn block_bound(grid: &Grid, s: &Setup, ang: &Angles, r0: usize, c0: usize) -> Option<(f64, f64, f64)> {
    let kb = CULL_BLOCK;
    let (rows, cols) = (grid.rows, grid.cols);
    let mut hmax = f64::NEG_INFINITY;
    for r in r0..=(r0 + kb).min(rows - 1) {
        for c in c0..=(c0 + kb).min(cols - 1) {
            let v = grid.at(r, c);
            if v.is_nan() {
                return None;
            }
            hmax = hmax.max(v);
        }
    }
    let res = s.res;
    let e_pos = (s.e_ue + s.e_ve) * res;
    let (u0, u1, v0, v1) = (c0 as f64 - s.ue, (c0 + kb) as f64 - s.ue, r0 as f64 - s.ve, (r0 + kb) as f64 - s.ve);
    let dx = if u0 > 0.0 { u0 } else if u1 < 0.0 { -u1 } else { 0.0 };
    let dy = if v0 > 0.0 { v0 } else if v1 < 0.0 { -v1 } else { 0.0 };
    let d_lo = (dx * dx + dy * dy).sqrt() * res * (1.0 - REL) - 2.0 * e_pos;
    if d_lo < 3.0 * res {
        return None;
    }
    let d_hi = far_corner(u0, u1, v0, v1) * res * (1.0 + REL) + 2.0 * e_pos;
    let smax = slope_hi(hmax + s.th.max(0.0), s.ze - s.e_ze, s.drop, d_lo, d_hi);
    let (lo, hi) = square_span_tab(s, ang, r0, c0, kb);
    let w = 1e-9 + 8.0 * e_pos / d_lo;
    Some((smax, lo - w, hi + w))
}

/// Angular span (atan2 coordinates, lo may be below -pi) of the square [c0, c0 + k] x
/// [r0, r0 + k] seen from the observer (not containing it); corner directions from the
/// vertex table where it has them (the same values as atan2 on the spot).
fn square_span_tab(s: &Setup, ang: &Angles, r0: usize, c0: usize, k: usize) -> (f64, f64) {
    let (u0, u1, v0, v1) = (c0 as f64 - s.ue, (c0 + k) as f64 - s.ue, r0 as f64 - s.ve, (r0 + k) as f64 - s.ve);
    let (r0i, c0i, ki) = (r0 as i64, c0 as i64, k as i64);
    let ca = [
        ang.vertex(r0i, c0i).unwrap_or_else(|| v0.atan2(u0)),
        ang.vertex(r0i, c0i + ki).unwrap_or_else(|| v0.atan2(u1)),
        ang.vertex(r0i + ki, c0i).unwrap_or_else(|| v1.atan2(u0)),
        ang.vertex(r0i + ki, c0i + ki).unwrap_or_else(|| v1.atan2(u1)),
    ];
    let centre = ca[0];
    let (mut alo, mut ahi) = (0.0f64, 0.0f64);
    for &a in &ca[1..] {
        let mut a = a - centre;
        if a > std::f64::consts::PI {
            a -= 2.0 * std::f64::consts::PI;
        } else if a < -std::f64::consts::PI {
            a += 2.0 * std::f64::consts::PI;
        }
        alo = alo.min(a);
        ahi = ahi.max(a);
    }
    (centre + alo, centre + ahi)
}


/// VIEWSHED_CHECK: every patch the skipped stretches `mid` cross is covered (in the
/// bins or a culled block), a straddler (walked) or, when the target is above u_near
/// (tail_only), nearer than `near`. Panics otherwise.
#[allow(clippy::too_many_arguments)]
fn check_skips(cell: &Cell, s: &Setup, mid: &[(f64, f64)], straddle: &[(i64, i64)], tail_only: bool, near: f64, (rows, cols): (i64, i64), covered: &[bool], (r, c): (i64, i64)) {
    for &(x, y) in mid {
        let mut ts = vec![x, y];
        for (p0, d) in [(s.ue, cell.du), (s.ve, cell.dv)] {
            if d != 0.0 {
                let (a, b) = ((p0 + x * d).min(p0 + y * d), (p0 + x * d).max(p0 + y * d));
                for k in (a.floor() as i64)..=(b.ceil() as i64) {
                    let t = (k as f64 - p0) / d;
                    if t > x && t < y {
                        ts.push(t);
                    }
                }
            }
        }
        ts.sort_by(f64::total_cmp);
        for w in ts.windows(2) {
            if w[1] <= w[0] {
                continue;
            }
            let m = (w[0] + w[1]) / 2.0;
            let (pr, pc) = ((s.ve + m * cell.dv).floor() as i64, (s.ue + m * cell.du).floor() as i64);
            if pr < -1 || pc < -1 || pr >= rows || pc >= cols {
                continue;
            }
            if patch_dmin(s, pr, pc) < near {
                assert!(tail_only, "VIEWSHED_CHECK: near patch ({pr}, {pc}) skipped for target ({r}, {c}) below u_near");
                continue;
            }
            let covered = covered[((pr + 1) * (cols + 1) + (pc + 1)) as usize];
            assert!(covered || straddle.contains(&(pr, pc)), "VIEWSHED_CHECK: patch ({pr}, {pc}) skipped for target ({r}, {c}) but not in the bins (t {}..{})", w[0], w[1]);
        }
    }
}

// --- near-observer certificate (ported from the rotational sweep, research agent's
// rot mode; validated there with near_blocker_jobs) ----------------------------------
//
// Per angular bin, an upper bound `ub` on the slope of every surface point within the
// near radius (NEAR + 2 cells, the stretch the walk would cover from the observer) on
// any ray of the bin. A target whose slope's lower bound is above it needs no walk near
// the observer. Two parts:
// (b) points closer than delta to the (exact) observer: the surface is continuous, so
//     |B(X) - ground| <= G d / res (G: gradient bound of the patches within delta), and
//     the eye is exactly `eye` above the ground, so sigma <= G/res - eye/d + |drop| d
//     <= G/res - eye/delta + |drop| delta. Needs eye > 0 and data within delta.
// (a) points at delta or more: bin_bounds_with's argument with the distance range
//     clamped below at delta (less the position pad), which keeps its observer-error
//     term finite.

const NEAR_BINS: usize = 1024;

struct NearTable {
    ub: Vec<f64>,
    scale: f64,
    /// the radius below which part (b) bounds the surface, and the position pad (read by tests)
    #[cfg_attr(not(test), allow(dead_code))]
    delta: f64,
    #[cfg_attr(not(test), allow(dead_code))]
    pad: f64,
    /// how far off the float observer sees an exact-sightline point at distance >= delta:
    /// 1.0001 e_pos / (delta - pad) + 1e-15 >= asin(e_pos / (delta - pad)) (+inf if delta <= pad)
    w_near: f64,
}

impl NearTable {
    /// How far either side of theta the lookup reaches for a target direction known to
    /// within widen; +inf when the table can't be used.
    fn halfwidth(&self, widen: f64) -> f64 {
        let w = widen + self.w_near;
        // past one bin the table is too coarse to help (and the arcsine bound is loose)
        if w <= 2.0 * std::f64::consts::PI / self.ub.len() as f64 {
            w
        } else {
            f64::INFINITY
        }
    }

    /// max of the bins' bounds over theta -+ halfwidth(widen)
    fn bound(&self, theta: f64, widen: f64) -> f64 {
        let n = self.ub.len() as i64;
        let w = self.halfwidth(widen);
        if !w.is_finite() {
            return f64::INFINITY;
        }
        let ix = |t: f64| ((t + std::f64::consts::PI) * self.scale).floor() as i64;
        (ix(theta - w)..=ix(theta + w))
            .map(|k| self.ub[k.rem_euclid(n) as usize])
            .fold(f64::NEG_INFINITY, f64::max)
    }
}

/// Gradient bound of a patch polynomial on and around the patch (as bin_bounds_with).
fn grad_bound(p: &Patch) -> f64 {
    let e3 = (p.z00 - p.z01 - p.z10 + p.z11).abs();
    (p.z01 - p.z00).abs().max((p.z11 - p.z10).abs()) + (p.z10 - p.z00).abs().max((p.z11 - p.z01).abs()) + 2.0 * e3
}

/// Upper bound on the slope of every point of patch `p` on a ray of `iv` at (exact)
/// distance >= dclamp; -inf when no such point lies in the wedge. bin_bounds_with's
/// upper bound with the near end of the distance range raised to dclamp - pad.
fn ub_beyond(p: &Patch, s: &Setup, corner_angles: &[f64; 4], iv: &Interval, dclamp: f64) -> f64 {
    let res = s.res;
    let (ta, tb) = (iv.ta, iv.tb);
    let (cth, sth) = iv.cs[2];
    let (mut d1lo, mut d2hi) = (f64::INFINITY, f64::NEG_INFINITY);
    let mut dirs = [(0.0f64, 0.0f64); 16];
    dirs[..3].copy_from_slice(&iv.cs);
    let mut n = 3;
    let pi = std::f64::consts::PI;
    let axes = [-pi, -0.5 * pi, 0.0, 0.5 * pi, pi];
    for &a0 in corner_angles.iter().chain(axes.iter()) {
        for wrap in [-2.0 * pi, 0.0, 2.0 * pi] {
            if ta < a0 + wrap && a0 + wrap < tb && n < dirs.len() {
                let t = a0 + wrap;
                dirs[n] = (t.cos(), t.sin());
                n += 1;
            }
        }
    }
    let mut any = false;
    for &(ct, st) in &dirs[..n] {
        if let Some((d1, d2)) = stretch_d(s, p.r0, p.c0, ct, st) {
            any = true;
            d1lo = d1lo.min(d1);
            d2hi = d2hi.max(d2);
        }
    }
    if !any {
        return f64::NEG_INFINITY;
    }
    let g = grad_bound(p);
    let e_pos = (s.e_ue + s.e_ve) * res;
    let pad = 1e-9 * res + 2.0 * e_pos;
    let slack = g * iv.tan_half * (1.0 + REL_B) / res;
    let d_near = (d1lo * iv.cos_half - pad).max(dclamp - pad);
    let d_far = d2hi / iv.cos_half + pad;
    if d_far < d_near {
        return f64::NEG_INFINITY; // nothing of the patch at dclamp or beyond in the wedge
    }
    if d_near <= 0.0 {
        return f64::INFINITY;
    }
    let err_obs = (g * (e_pos / res) + s.e_ze) / d_near;
    let (ub_v, size) = centre_max(p, s, cth, sth, d_near, d_far);
    ub_v + slack + err_obs + REL_B * (size + ub_v.abs() + slack) + FLOOR
}

fn near_table(grid: &Grid, s: &Setup, eye: f64) -> Option<NearTable> {
    if eye.is_nan() || eye <= 0.0 {
        return None;
    }
    let (rows, cols) = (grid.rows as i64, grid.cols as i64);
    let res = s.res;
    let e_pos = (s.e_ue + s.e_ve) * res;
    let reach = |d: f64| -> Vec<(i64, i64)> {
        let k = (d / res).ceil() as i64 + 2;
        let (cu, cv) = (s.ue.floor() as i64, s.ve.floor() as i64);
        let mut v = Vec::new();
        for r0 in (cv - k).max(-1)..=(cv + k).min(rows - 1) {
            for c0 in (cu - k).max(-1)..=(cu + k).min(cols - 1) {
                if patch_dmin(s, r0, c0) < d + 2.0 * e_pos + 1e-9 * res {
                    v.push((r0, c0));
                }
            }
        }
        v
    };
    // (b): delta from the gradient near the observer (no data within it: no certificate)
    let probe = reach(0.5 * res);
    let mut gmax = 0.0f64;
    for &(r0, c0) in &probe {
        let p = corners(grid, r0, c0);
        if nodata(&p) {
            return None;
        }
        gmax = gmax.max(grad_bound(&p));
    }
    let drop = s.drop.abs();
    let delta = (0.25 * res).min(eye / (gmax / res + drop * res + 20.0));
    for &(r0, c0) in &reach(delta) {
        let p = corners(grid, r0, c0);
        if nodata(&p) {
            return None;
        }
        debug_assert!(grad_bound(&p) <= gmax);
    }
    let m = 1e-9;
    let ub_b = (gmax / res) * (1.0 + m) - (eye / delta) * (1.0 - m) + drop * delta * (1.0 + m) + 1e-300;
    // (a): every patch with data within the near radius, every bin
    let near: Vec<(Patch, [f64; 4])> = reach((NEAR + 2.0) * res + res)
        .into_iter()
        .filter_map(|(r0, c0)| {
            let p = corners(grid, r0, c0);
            if nodata(&p) {
                return None;
            }
            let mut ca = [0.0f64; 4];
            for (i, (a_, b_)) in [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)].into_iter().enumerate() {
                ca[i] = (p.r0 + b_ - s.ve).atan2(p.c0 + a_ - s.ue);
            }
            Some((p, ca))
        })
        .collect();
    let scale = NEAR_BINS as f64 / (2.0 * std::f64::consts::PI);
    let edge = |k: usize| k as f64 / scale - std::f64::consts::PI;
    let ub: Vec<f64> = (0..NEAR_BINS)
        .into_par_iter()
        .map(|k| {
            let iv = Interval::new(edge(k), edge(k + 1));
            near.iter()
                .map(|(p, ca)| ub_beyond(p, s, ca, &iv, delta))
                .fold(ub_b, f64::max)
        })
        .collect();
    let pad = 1e-9 * res + 2.0 * e_pos; // as in ub_beyond
    let w_near = if delta > pad { 1.0001 * e_pos / (delta - pad) + 1e-15 } else { f64::INFINITY };
    Some(NearTable { ub, scale, delta, pad, w_near })
}

/// The sector count: SEC_N, or VIEWSHED_SECN.
fn sector_count(var: Option<&str>) -> usize {
    // culling needs two sectors at least (one sector meets a block in two pieces)
    var.and_then(|v| v.parse().ok()).filter(|&n: &usize| n >= 2).unwrap_or(SEC_N)
}

/// The cells by the sector-parallel horizon (VIEWSHED_MODE=sector). `sparse`: whole
/// directions may have no targets (field-of-view limits), so look for sectors to skip.
fn sector_phase(grid: &Grid, s: &Setup, pyr: &Pyramid, cells: &[(i64, i64)], seen: &mut [bool], eye: f64, sparse: bool) {
    use std::f64::consts::PI;
    let mut lap = Lap::new();
    let (rows, cols) = (grid.rows, grid.cols);
    let (rows_i, cols_i) = (rows as i64, cols as i64);
    let nlev = pyr.shapes.len();
    let res = s.res;
    let rw = SEC_RING;
    let near = NEAR * res;
    let kb = CULL_BLOCK;
    // VIEWSHED_SECN overrides the sector count (conformance runs few sectors so that
    // blocks fit inside them and culling is exercised on small rasters)
    let nsec = sector_count(crate::knob("VIEWSHED_SECN").as_deref());
    let base = -PI + SEC_SHIFT;
    let width = 2.0 * PI / nsec as f64;
    let to_sec = |t: f64| {
        let mut t = t;
        while t < base {
            t += 2.0 * PI;
        }
        while t >= base + 2.0 * PI {
            t -= 2.0 * PI;
        }
        t
    };
    let sec_of = |t: f64| (((to_sec(t) - base) / width).floor() as usize).min(nsec - 1);
    let scale = (SECTORS * rows.max(cols)).next_power_of_two() as f64 / (2.0 * PI);
    // enough rings that no patch's ring is clamped to `last` (a patch reaches at most
    // the diagonal + sqrt(2) cells; clamping would put it in the bins too early)
    let n_rings = ((((rows * rows + cols * cols) as f64).sqrt() + 2.0) / rw) as usize + 4;
    let last = n_rings - 1;
    let mut is_target = vec![false; rows * cols];
    for &(r, c) in cells {
        is_target[r as usize * cols + c as usize] = true;
    }
    let ang = Angles::new(s, rows, cols);
    // sectors a span (atan2 coordinates) meets, with the margin; and whether it lies
    // inside one sector (then that sector's bins cover it)
    let sectors_of = |lo: f64, hi: f64| -> (Vec<usize>, bool) {
        if hi - lo >= 2.0 * PI - 1e-9 {
            return ((0..nsec).collect(), false);
        }
        let l = to_sec(lo);
        let h = l + (hi - lo);
        let a = ((l - SEC_MARGIN - base) / width).floor() as i64;
        let b = ((h + SEC_MARGIN - base) / width).floor() as i64;
        let v: Vec<usize> = (a..=b).map(|k| k.rem_euclid(nsec as i64) as usize).collect();
        let inside = a == b;
        (v, inside)
    };
    // a sector without targets answers for nothing: each sector's bins serve only its own
    let mut wanted = vec![!sparse; nsec];
    if sparse {
        for &(r, c) in cells {
            let th = ang.vertex(r, c).unwrap_or_else(|| (r as f64 - s.ve).atan2(c as f64 - s.ue));
            wanted[sec_of(th)] = true;
        }
    }
    let wanted = &wanted;
    // blocks routed to sectors, by ring (nearest point less a hair)
    type SBlock = (usize, usize, Option<(f64, f64, f64)>);
    let mut sblocks: Vec<Vec<Vec<SBlock>>> = (0..nsec).map(|_| (0..n_rings).map(|_| Vec::new()).collect()).collect();
    type Routed = (usize, usize, usize, Vec<usize>, bool, Option<(f64, f64, f64)>);
    let angr = &ang;
    let routed: Vec<Routed> = (0..rows)
        .into_par_iter()
        .step_by(kb)
        .flat_map_iter(|r0| {
            (0..cols).step_by(kb).map(move |c0| {
                let (u0, u1, v0, v1) = (c0 as f64 - s.ue, (c0 + kb) as f64 - s.ue, r0 as f64 - s.ve, (r0 + kb) as f64 - s.ve);
                let dx = if u0 > 0.0 { u0 } else if u1 < 0.0 { -u1 } else { 0.0 };
                let dy = if v0 > 0.0 { v0 } else if v1 < 0.0 { -v1 } else { 0.0 };
                let d = (dx * dx + dy * dy).sqrt();
                let ring = (((d - 1e-6).max(0.0) / rw).floor() as usize).min(last);
                let (secs, inside) = if dx == 0.0 && dy == 0.0 {
                    ((0..nsec).collect(), false)
                } else {
                    let (lo, hi) = square_span_tab(s, angr, r0, c0, kb);
                    sectors_of(lo - 1e-9, hi + 1e-9)
                };
                (r0, c0, ring, secs, inside, block_bound(grid, s, angr, r0, c0))
            })
        })
        .collect();
    for (r0, c0, ring, secs, _, bb) in routed {
        for k in secs {
            sblocks[k][ring].push((r0, c0, bb));
        }
    }
    // patches on the -1 row and column belong to no block: route by span
    let mut sborder: Vec<Vec<(i64, i64)>> = (0..nsec).map(|_| Vec::new()).collect();
    for (r0, c0) in (-1..cols_i).map(|c| (-1, c)).chain((0..rows_i).map(|r| (r, -1))) {
        if patch_dmin(s, r0, c0) < near {
            continue;
        }
        if let Some(hp) = prepare_patch(grid, s, &ang, r0, c0, patch_dmin(s, r0, c0)) {
            for k in sectors_of(hp.lo, hp.hi).0 {
                sborder[k].push((r0, c0));
            }
        }
    }
    lap.lap("x:route");
    // a patch's insertion ring: the first ring whose inner edge is beyond the patch's
    // farthest point (an upper bound, with the position errors), so every patch in the
    // bins is strictly nearer than every target asked afterwards
    let far_hi = |r0: i64, c0: i64| -> f64 {
        let far = far_corner(c0 as f64 - s.ue, c0 as f64 + 1.0 - s.ue, r0 as f64 - s.ve, r0 as f64 + 1.0 - s.ve);
        far * res * (1.0 + REL) + 2.0 * (s.e_ue + s.e_ve) * res
    };
    let patch_ring = |r0: i64, c0: i64| -> Option<usize> {
        if patch_dmin(s, r0, c0) < near {
            return None;
        }
        let q = (far_hi(r0, c0) / res / rw).floor() as usize + 1;
        debug_assert!(q <= last, "patch ring {q} clamped to {last}");
        Some(q.min(last))
    };
    // VIEWSHED_CHECK (the conformance tests set it): assert the two facts the skips rest
    // on, independently of the margins meant to ensure them: every patch in the bins is
    // strictly nearer than every target asked afterwards, and every patch a skipped
    // stretch crosses is in the bins, in a culled block, walked (a straddler) or, for a
    // target above u_near, nearer than NEAR. (A margin cut by 0.01 cells fails it on
    // most conformance jobs; the outputs themselves differ only on rare grazing cells.)
    let check = crate::knob("VIEWSHED_CHECK").is_some();
    let pidx = |r0: i64, c0: i64| ((r0 + 1) * (cols_i + 1) + (c0 + 1)) as usize;
    // u_near: an upper bound on the slope of every point of the patches left out of the
    // bins (nearer than NEAR): each patch's highest corner over its distance range. A
    // clear target above it is clear of them too, so its walk can skip from the observer.
    let e_pos = (s.e_ue + s.e_ve) * res;
    let u_near = {
        let nn = NEAR as i64 + 2;
        let (oc, or) = (s.ue.floor() as i64, s.ve.floor() as i64);
        let mut u = f64::NEG_INFINITY;
        for pr in or - nn..=or + nn {
            for pc in oc - nn..=oc + nn {
                if pr < -1 || pc < -1 || pr >= rows_i || pc >= cols_i || patch_dmin(s, pr, pc) >= near {
                    continue;
                }
                let p = corners(grid, pr, pc);
                if nodata(&p) {
                    continue;
                }
                let hmax = p.z00.max(p.z01).max(p.z10).max(p.z11);
                let dl = (patch_dmin(s, pr, pc) * (1.0 - REL) - 2.0 * e_pos).max(1e-300);
                let dh = far_corner(pc as f64 - s.ue, pc as f64 + 1.0 - s.ue, pr as f64 - s.ve, pr as f64 + 1.0 - s.ve) * res * (1.0 + REL) + 2.0 * e_pos;
                u = u.max(slope_hi(hmax, s.ze - s.e_ze, s.drop, dl, dh));
            }
        }
        u
    };
    // per direction: a bound on every surface point near the observer (tighter than
    // u_near, which is one bound for all directions); VIEWSHED_NONEAR (tests) turns it off
    let near_tab = if crate::knob("VIEWSHED_NONEAR").is_some() { None } else { near_table(grid, s, eye) };
    let near_tab = &near_tab;
    let isr = &is_target;
    // per sector: decided cells, undecided cells (settled after), CPU seconds, and with
    // VIEWSHED_CHECK the targets left hidden in culled blocks
    type SectorOut = (Vec<(usize, bool)>, Vec<(usize, Vec<(i64, i64)>)>, f64, Vec<usize>);
    let results: Vec<SectorOut> = (0..nsec)
        .into_par_iter()
        .map(|k| {
            let t_sec = std::time::Instant::now();
            if !wanted[k] {
                return (Vec::new(), Vec::new(), 0.0, Vec::new());
            }
            let (a, b) = (base + k as f64 * width - SEC_MARGIN, base + (k + 1) as f64 * width + SEC_MARGIN);
            let mut bins = SBins::new(a, b, scale);
            let mut cbuck: Vec<Vec<(u64, usize)>> = (0..n_rings).map(|_| Vec::new()).collect();
            let mut pbuck: Vec<Vec<(i64, i64)>> = (0..n_rings).map(|_| Vec::new()).collect();
            for &(r0, c0) in &sborder[k] {
                if let Some(q) = patch_ring(r0, c0) {
                    pbuck[q].push((r0, c0));
                }
            }
            let mut failed = vec![-1i64; nlev];
            let mut out = Vec::new();
            let mut undecided = Vec::new();
            let mut culled = Vec::new();
            let mut und_p: Vec<(i64, i64)> = Vec::new();
            let mut covered = if check { vec![false; (rows + 1) * (cols + 1)] } else { Vec::new() };
            let mut max_far = f64::NEG_INFINITY;
            for ring in 0..n_rings {
                // every patch whose farthest point is nearer than the ring's inner edge
                let inserted = (ring as f64) * rw * res;
                for (r0, c0) in std::mem::take(&mut pbuck[ring]) {
                    if check {
                        covered[pidx(r0, c0)] = true;
                        max_far = max_far.max(far_hi(r0, c0));
                    }
                    if let Some(hp) = prepare_patch(grid, s, &ang, r0, c0, patch_dmin(s, r0, c0)) {
                        // the span in this sector's coordinates
                        let sh = to_sec(hp.lo) - hp.lo;
                        let sh = if hp.lo + sh > b { sh - 2.0 * PI } else { sh };
                        for w in [sh, sh + 2.0 * PI, sh - 2.0 * PI] {
                            if hp.hi + w > a && hp.lo + w < b {
                                let h2 = HPatch { lo: hp.lo + w, hi: hp.hi + w, slope: hp.slope, lo_in: hp.lo_in + w, hi_in: hp.hi_in + w };
                                bins.insert(grid, s, &ang, r0, c0, &h2);
                            }
                        }
                    }
                }
                for &(r0, c0, bb) in &sblocks[k][ring] {
                    if let Some((smax, lo, hi)) = bb {
                        // the span in this sector's coordinates (the copy that meets it)
                        let l = to_sec(lo);
                        let l = if l > b { l - 2.0 * PI } else { l };
                        if bins.culls(smax, l, l + (hi - lo)) || bins.culls(smax, l + 2.0 * PI, l + 2.0 * PI + (hi - lo)) {
                            if check {
                                for r in r0..(r0 + kb).min(rows) {
                                    for c in c0..(c0 + kb).min(cols) {
                                        covered[pidx(r as i64, c as i64)] = true;
                                        let i = r * cols + c;
                                        if isr[i] {
                                            let th = ang.vertex(r as i64, c as i64).unwrap_or_else(|| (r as f64 - s.ve).atan2(c as f64 - s.ue));
                                            if sec_of(th) == k {
                                                culled.push(i);
                                            }
                                        }
                                    }
                                }
                            }
                            continue; // culled here: its cells in this sector hidden, patches dropped here
                        }
                    }
                    for r in r0..(r0 + kb).min(rows) {
                        for c in c0..(c0 + kb).min(cols) {
                            let i = r * cols + c;
                            if isr[i] {
                                let (du, dv) = (c as f64 - s.ue, r as f64 - s.ve);
                                let th = ang.vertex(r as i64, c as i64).unwrap_or_else(|| dv.atan2(du));
                                if sec_of(th) == k {
                                    let d = (du * du + dv * dv).sqrt();
                                    let cr = ((d / rw).floor() as usize).min(last).max(ring);
                                    let q = ((to_sec(th) - base) * (TURN as f64 / (2.0 * PI))) as u64;
                                    cbuck[cr].push((q.min(TURN - 1), i));
                                }
                            }
                            if let Some(q) = patch_ring(r as i64, c as i64) {
                                debug_assert!(q > ring);
                                pbuck[q].push((r as i64, c as i64));
                            }
                        }
                    }
                }
                let mut cring = std::mem::take(&mut cbuck[ring]);
                cring.sort_unstable();
                let mut blocker: Option<(i64, i64)> = None;
                for &(_, i) in &cring {
                    let (r, c) = ((i / cols) as i64, (i % cols) as i64);
                    let zt = grid.at(r as usize, c as usize);
                    let cell = make_cell(s, zt, r, c);
                    if let Some((br, bc)) = blocker {
                        if reuse_blocks(&cell, grid, br, bc) {
                            out.push((i, false));
                            continue;
                        }
                    }
                    let mut mid = Vec::new();
                    let mut tail_only = false;
                    let th = ang.vertex(r, c).unwrap_or_else(|| cell.dv.atan2(cell.du));
                    if let Some((lo, hi, theta, widen, dist)) = target_slope_th(s, &cell, zt, th) {
                        if check {
                            assert!(max_far < dist, "VIEWSHED_CHECK: a patch reaching {max_far} is in the bins before target ({r}, {c}) at {dist}");
                        }
                        match bins.verdict(grid, s, lo, hi, to_sec(theta), widen) {
                            Verdict::Hidden => {
                                out.push((i, false));
                                continue;
                            }
                            Verdict::Clear(straddle) => {
                                // above u_near: the near patches can't block it either
                                let clear_near = lo > u_near || near_tab.as_ref().is_some_and(|nt| nt.bound(theta, widen) < lo);
                                let t_a = if clear_near { 0.0 } else { (NEAR * res + 2.0 * res) / dist };
                                // a sightline point at distance x lies in a patch reaching at
                                // most x + sqrt(2) cells; the walk's crossings are off by at
                                // most delta in t (delta * dist <= 0.25 cells: target_slope)
                                let pad = 1.4143 * res + 2.0 * cell.delta * dist + 1e-6 * res;
                                let t_b = (inserted - pad) / dist;
                                if t_b > t_a + 0.01 {
                                    mid = skip_intervals(&cell, s, t_a, t_b, &straddle);
                                    tail_only = t_a == 0.0;
                                    if check {
                                        check_skips(&cell, s, &mid, &straddle, tail_only, near, (rows_i, cols_i), &covered, (r, c));
                                    }
                                }
                            }
                            Verdict::Unknown => {}
                        }
                    }
                    let pyramid = !tail_only;
                    und_p.clear();
                    let (st, r0, c0) = walk_impl(&cell, grid, pyr, r, c, &mut failed, &mid, &mut 0, pyramid, Some(&mut und_p));
                    let visible = match st {
                        State::Blocking => {
                            blocker = Some((r0, c0));
                            false
                        }
                        // settled after the sectors, all together: the undecided cells
                        // cluster in a few sectors (sightlines along the observer's row or
                        // column over flat ground), and one thread would carry them all
                        State::Undecided => {
                            undecided.push((i, std::mem::take(&mut und_p)));
                            continue;
                        }
                        _ => true,
                    };
                    out.push((i, visible));
                }
            }
            (out, undecided, t_sec.elapsed().as_secs_f64(), culled)
        })
        .collect();
    if lap.on {
        let mut ts: Vec<(f64, usize)> = results.iter().enumerate().map(|(k, (_, _, t, _))| (*t, k)).collect();
        let sum: f64 = ts.iter().map(|x| x.0).sum();
        ts.sort_by(|x, y| y.0.total_cmp(&x.0));
        eprintln!("phase x:sector-cpu {sum:.3}s max {:.3}s top {:?}", ts[0].0, ts.iter().take(3).map(|(t, k)| format!("{k}:{t:.3}")).collect::<Vec<_>>());
    }
    if check {
        // Lemma S0: every target is decided, left undecided or culled exactly once, and by
        // its own sector (seen starts false, so a target nobody wrote would read hidden)
        let mut owner = vec![usize::MAX; rows * cols];
        for (k, (v, u, _, cu)) in results.iter().enumerate() {
            for i in v.iter().map(|x| x.0).chain(u.iter().map(|x| x.0)).chain(cu.iter().copied()) {
                assert!(owner[i] == usize::MAX, "VIEWSHED_CHECK: target {i} written by sectors {} and {k}", owner[i]);
                owner[i] = k;
            }
        }
        for (i, &o) in owner.iter().enumerate() {
            if isr[i] {
                let (r, c) = ((i / cols) as i64, (i % cols) as i64);
                let th = ang.vertex(r, c).unwrap_or_else(|| (r as f64 - s.ve).atan2(c as f64 - s.ue));
                assert!(o == sec_of(th), "VIEWSHED_CHECK: target ({r}, {c}) of sector {} written by {o}", sec_of(th));
            } else {
                assert!(o == usize::MAX, "VIEWSHED_CHECK: non-target {i} written by sector {o}");
            }
        }
    }
    let mut undecided = Vec::new();
    for (v, u, _, _) in results {
        for (i, vis) in v {
            seen[i] = vis;
        }
        undecided.extend(u);
    }
    lap.lap("x:sectors");
    let exact: Vec<(usize, bool)> = undecided
        .par_iter()
        .with_max_len(1)
        .map(|(i, ps)| {
            let (r, c) = ((i / cols) as i64, (i % cols) as i64);
            (*i, !blocked_exact_at(grid, s, ps, r, c))
        })
        .collect();
    for (i, vis) in exact {
        seen[i] = vis;
    }
    lap.lap("x:exact");
}

/// The observer: its floats, their errors and the exact values.
fn setup(grid: &Grid, x: f64, y: f64, opts: &Options) -> Result<Setup, Error> {
    if !grid.inside(x, y) {
        return Err(Error::ObserverOutside);
    }
    let t = grid.transform;
    let half = BigRational::new(BigInt::from(1), BigInt::from(2));
    let ue_x = (rat(x) - rat(t[0])) / rat(t[1]) - &half;
    let ve_x = (rat(y) - rat(t[3])) / rat(t[5]) - &half;
    let (ue, ve) = grid.frac(x, y);
    let ground = ground_exact(grid, &ue_x, &ve_x).ok_or(Error::ObserverOnNoData)?;
    Ok(setup_at(grid, ue_x, ve_x, ue, ve, &ground, opts))
}

/// The observer at the exact position (`ue_x`, `ve_x`) in cells, (`ue`, `ve`) in floats.
fn setup_at(grid: &Grid, ue_x: BigRational, ve_x: BigRational, ue: f64, ve: f64, ground: &BigRational, opts: &Options) -> Setup {
    let ze_x = ground + rat(opts.observer_height);
    let ze = ground.to_f64().unwrap() + opts.observer_height;
    Setup {
        ue,
        ve,
        ze,
        e_ue: up(&(rat(ue) - &ue_x).abs()),
        e_ve: up(&(rat(ve) - &ve_x).abs()),
        e_ze: up(&(rat(ze) - &ze_x).abs()),
        th: opts.target_height,
        drop: opts.drop_factor(),
        res: grid.res(),
        ue_x,
        ve_x,
        ze_x,
    }
}

/// The same observer in the coordinates of a window whose first row and column are the
/// grid's `r0`, `c0`. Only the exact position is shifted, by whole cells, so the observer is
/// exactly the same point (a shifted geotransform would be rounded, and could move it); the
/// floats are then the shifted ones with their errors measured again from the exact values.
fn shifted(s: &Setup, r0: usize, c0: usize) -> Setup {
    let ue_x = &s.ue_x - BigRational::from_integer(BigInt::from(c0));
    let ve_x = &s.ve_x - BigRational::from_integer(BigInt::from(r0));
    let (ue, ve) = (s.ue - c0 as f64, s.ve - r0 as f64);
    Setup {
        ue,
        ve,
        ze: s.ze,
        e_ue: up(&(rat(ue) - &ue_x).abs()),
        e_ve: up(&(rat(ve) - &ve_x).abs()),
        e_ze: s.e_ze,
        th: s.th,
        drop: s.drop,
        res: s.res,
        ue_x,
        ve_x,
        ze_x: s.ze_x.clone(),
    }
}

/// Cells of margin around the window `window` proves sufficient. The proof needs none.
const WINDOW_MARGIN: i64 = 1;

/// The window of an observer: every cell within `max` of it, and every cell that is a corner
/// of a patch a sightline to one of them meets.
///
/// With (u, v) the observer's exact position in cells, m = max / res and k = ceil(m), a cell
/// within `max` has |c - u| <= m, and so has every point of its sightline (they lie between u
/// and c). Those points are in patches floor(u - m) ..= floor(u + m), whose corners are
/// columns floor(u - m) ..= floor(u + m) + 1, inside floor(u) - k ..= floor(u) + k + 1. The
/// same for the rows. A corner past the raster's border is read as the border cell, and the
/// window's border is the raster's there, so it is the same cell. `extra` widens the window
/// (the tests also narrow it, to see that they would notice).
fn window(grid: &Grid, s: &Setup, max: Option<f64>, extra: i64) -> Window {
    let whole = Window { r0: 0, c0: 0, rows: grid.rows, cols: grid.cols };
    let Some(max) = max else { return whole };
    // a NaN, infinite or very large distance: the whole raster is always right
    if (max / s.res).partial_cmp(&((grid.rows + grid.cols + 2) as f64)) != Some(std::cmp::Ordering::Less) {
        return whole;
    }
    let k = if max > 0.0 { (rat(max) / rat(s.res)).ceil().to_integer().to_i64().expect("small") } else { 0 };
    let span = |p: &BigRational, n: usize| -> (usize, usize) {
        let p = ifloor(p);
        let clamp = |q: i64| q.clamp(0, n as i64 - 1) as usize;
        let (a, b) = (clamp(p - k - extra), clamp(p + k + 1 + extra));
        (a, b.max(a) - a + 1)
    };
    let (r0, rows) = span(&s.ve_x, grid.rows);
    let (c0, cols) = span(&s.ue_x, grid.cols);
    Window { r0, c0, rows, cols }
}

/// The viewshed on its own window only (the cells within `max_distance`, with a margin).
///
/// The answer for a cell is the exact truth for that cell's sightline, whatever floats and
/// shortcuts led to it; and the truth depends only on the exact observer (position, height),
/// the target, the curvature and the corners of the patches the sightline meets. The window
/// has all of those corners ([`window`]) and exactly the same observer ([`shifted`]), so its
/// answers are the whole raster's. The floats on the way may differ (they are relative to the
/// window's origin); the exact values they bound don't.
pub(crate) fn viewshed_window(grid: &Grid, x: f64, y: f64, opts: &Options) -> Result<(Window, Vec<bool>), Error> {
    viewshed_window_by(grid, x, y, opts, WINDOW_MARGIN)
}

/// [`viewshed_window`] from the exact centre of a cell (as a map position it is rounded, and
/// may land on the no-data side). The ground there is the cell's height, even if no-data all
/// around leaves it no patch of the surface.
pub(crate) fn viewshed_window_cell(grid: &Grid, r: usize, c: usize, opts: &Options) -> Result<(Window, Vec<bool>), Error> {
    let int = |k: usize| BigRational::from_integer(BigInt::from(k));
    let s = setup_at(grid, int(c), int(r), c as f64, r as f64, &rat(grid.at(r, c)), opts);
    window_of(grid, s, opts, WINDOW_MARGIN)
}

fn viewshed_window_by(grid: &Grid, x: f64, y: f64, opts: &Options, extra: i64) -> Result<(Window, Vec<bool>), Error> {
    window_of(grid, setup(grid, x, y, opts)?, opts, extra)
}

fn window_of(grid: &Grid, s: Setup, opts: &Options, extra: i64) -> Result<(Window, Vec<bool>), Error> {
    let win = window(grid, &s, opts.max_distance, extra);
    if (win.rows, win.cols) == (grid.rows, grid.cols) {
        return Ok((win, decide(grid, &s, opts)?));
    }
    let mut z = Vec::with_capacity(win.rows * win.cols);
    for r in win.r0..win.r0 + win.rows {
        let k = r * grid.cols + win.c0;
        z.extend_from_slice(&grid.z[k..k + win.cols]);
    }
    // the transform is the whole raster's: `decide` works in cells and never looks at its origin
    let sub = Grid { z: &z, rows: win.rows, cols: win.cols, transform: grid.transform };
    Ok((win, decide(&sub, &shifted(&s, win.r0, win.c0), opts)?))
}

pub(crate) fn viewshed(grid: &Grid, x: f64, y: f64, opts: &Options) -> Result<Vec<bool>, Error> {
    decide(grid, &setup(grid, x, y, opts)?, opts)
}

fn limits_of(grid: &Grid, s: &Setup, opts: &Options) -> Result<Option<Limits>, Error> {
    Limits::new(grid, opts, || Observer {
        ue: s.ue,
        ve: s.ve,
        e_ue: s.e_ue,
        e_ve: s.e_ve,
        ue_x: s.ue_x.clone(),
        ve_x: s.ve_x.clone(),
        ze: s.ze,
        e_ze: s.e_ze,
        ze_x: Some(s.ze_x.clone()),
        snapped: false,
    })
}

/// The fast mode ([`crate::fast`]): the same observer, errors and targets as [`viewshed`].
pub(crate) fn viewshed_fast(grid: &Grid, x: f64, y: f64, opts: &Options) -> Result<Vec<bool>, Error> {
    let s = setup(grid, x, y, opts)?;
    let limits = limits_of(grid, &s, opts)?;
    let mut target = vec![false; grid.z.len()];
    target.par_chunks_mut(grid.cols).enumerate().for_each(|(r, row)| {
        for (c, t) in row.iter_mut().enumerate() {
            let z = grid.at(r, c);
            *t = !z.is_nan()
                && opts.max_distance.map_or(true, |m| within(&s, r as i64, c as i64, m))
                && limits.as_ref().map_or(true, |l| l.admits(z, r as i64, c as i64));
        }
    });
    let eye = crate::fast::Eye { u: s.ue, v: s.ve, z: s.ze, drop: s.drop, target_height: s.th, max_distance: opts.max_distance };
    Ok(crate::fast::viewshed(grid, &eye, &target))
}

/// Every cell of the grid, for the observer `s` (in the grid's cell coordinates).
fn decide(grid: &Grid, s: &Setup, opts: &Options) -> Result<Vec<bool>, Error> {
    let mut lap = Lap::new();
    let limits = limits_of(grid, s, opts)?;
    lap.lap("observer");
    let (rows, cols) = (grid.rows, grid.cols);
    let mut cells: Vec<(i64, i64)> = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        for c in 0..cols {
            if grid.at(r, c).is_nan() {
                continue;
            }
            if let Some(max) = opts.max_distance {
                if !within(s, r as i64, c as i64, max) {
                    continue;
                }
            }
            // a filtered cell is no target, but its terrain still blocks
            if limits.as_ref().is_some_and(|l| !l.admits(grid.at(r, c), r as i64, c as i64)) {
                continue;
            }
            cells.push((r as i64, c as i64));
        }
    }
    lap.lap("cells");
    let pyr = Pyramid::new(grid);
    let nlev = pyr.shapes.len();
    lap.lap("pyramid");
    // Three exact ways through the cells: row-major chunks (neighbouring sightlines
    // share blockers, cache lines and pyramid blocks) for small rasters; for large ones
    // the sector-parallel horizon (sector_phase); horizon_phase (the same rings, one bin
    // array shared by all threads) stays as a forced mode for the conformance tests.
    let mut seen = vec![false; rows * cols];
    // VIEWSHED_MODE=rows|horizon|sector forces a mode (the conformance tests run each)
    #[derive(PartialEq)]
    enum Mode {
        Rows,
        Horizon,
        Sector,
    }
    let mode = match crate::knob("VIEWSHED_MODE").as_deref() {
        Some("rows") => Mode::Rows,
        Some("horizon") => Mode::Horizon,
        Some("sector") => Mode::Sector,
        _ if cells.len() >= HORIZON_MIN => Mode::Sector,
        _ => Mode::Rows,
    };
    lap.lap("mode");
    // the horizon's sort keys pack a ring (24 bits) above a patch index (40 bits)
    let fits = (rows as u64 + 1) * (cols as u64 + 1) < (1u64 << 40)
        && ((((rows * rows + cols * cols) as f64).sqrt() / RING) as u64 + 4) < (1u64 << 24);
    if mode == Mode::Sector && fits {
        sector_phase(grid, s, &pyr, &cells, &mut seen, opts.observer_height, limits.is_some());
    } else if mode == Mode::Horizon && fits {
        horizon_phase(grid, s, &pyr, &cells, &mut seen);
    } else {
        let decided: Vec<(usize, bool)> = cells
            .par_chunks(512)
            .flat_map_iter(|chunk| {
                let mut failed = vec![-1i64; nlev];
                let mut blocker: Option<(i64, i64)> = None;
                let mut out = Vec::with_capacity(chunk.len());
                for &(r, c) in chunk {
                    let cell = make_cell(s, grid.at(r as usize, c as usize), r, c);
                    let idx = r as usize * cols + c as usize;
                    if let Some((br, bc)) = blocker {
                        if reuse_blocks(&cell, grid, br, bc) {
                            out.push((idx, false));
                            continue;
                        }
                    }
                    let (st, r0, c0) = walk(&cell, grid, &pyr, r, c, &mut failed, &[], &mut 0);
                    out.push((idx, match st {
                        State::Blocking => {
                            blocker = Some((r0, c0));
                            false
                        }
                        State::Undecided => !blocked_exact(grid, s, &pyr, &cell, r, c),
                        _ => true,
                    }));
                }
                out.into_iter()
            })
            .collect();
        for (idx, v) in decided {
            seen[idx] = v;
        }
        lap.lap("rows");
    }
    lines_beside_nodata(grid, s, &mut seen);
    Ok(seen)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The window has to hold every cell the proof asks for: with the proof's window, or any
    /// wider one, the answers are the full grid's; with one a cell narrower they are not.
    /// (Checks that the comparison with the full grid would notice.)
    #[test]
    fn a_window_one_cell_too_small_is_caught() {
        let n = 21;
        let mut differ = [0usize; 4];
        for k in 0..60usize {
            let z: Vec<f64> = (0..n * n).map(|i| ((i * i * 7 + i * (k + 3)) % 11 / 5) as f64).collect();
            let g = Grid::new(&z, n, n, [0.0, 1.0, 0.0, n as f64, 0.0, -1.0]).unwrap();
            // on centres (whole distances put a target on the limit) and off them
            let (dx, dy) = [(0.5, 0.5), (0.5, 0.5), (0.75, 0.5), (0.875, 0.625)][k % 4];
            let (x, y) = ((7 + k % 6) as f64 + dx, (8 + k % 5) as f64 + dy);
            let opts = Options { max_distance: Some([3.0, 5.0, 4.0, 4.5][k / 4 % 4]), curvature: k % 2 == 0, earth_radius: 200.0, ..Options::default() };
            let full = viewshed(&g, x, y, &opts).unwrap();
            for (j, extra) in [1, 0, -1, -2].into_iter().enumerate() {
                let (w, seen) = viewshed_window_by(&g, x, y, &opts, extra).unwrap();
                assert!(w.rows < n && w.cols < n);
                differ[j] += (w.expand(&g, seen) != full) as usize;
            }
        }
        assert_eq!(differ[..2], [0, 0], "the proof's window, and the margin");
        assert!(differ[2] > 10 && differ[3] > 30, "a window 1 or 2 cells too small: {differ:?} of 60 differ");
    }

    /// Lemma A11 (d): the exact sightline to a target near a bin's end can leave the bin by up to
    /// w = 1.0001 e_pos / (3 res) + 1e-15 in direction, so a lower bound a bin keeps must hold on
    /// [ta - w, tb + w]: every ray there has to meet the patch. Far patches seen from an observer
    /// with a large position error (column ~98,000), bins ending near a patch's last direction.
    #[test]
    fn a_kept_lower_bound_holds_past_the_bins_ends() {
        let (rows, cols) = (24usize, 100_000usize);
        let z: Vec<f64> = (0..rows * cols).map(|i| ((i * 7 + i / cols * 3) % 5) as f64 * 0.3).collect();
        let res = 1.0 / 3.0;
        let t = [0.0, res, 0.0, rows as f64 * res, 0.0, -res];
        let g = Grid::new(&z, rows, cols, t).unwrap();
        let (x, y) = (98_000.123_456_7 * res, 12.371 * res);
        let s = setup(&g, x, y, &Options::default()).unwrap();
        let w = 1.0001 * ((s.e_ue + s.e_ve) * s.res) / (3.0 * s.res) + 1e-15;
        assert!(w > 1e-13, "w {w:e}: the observer must carry a sizeable position error");
        let (mut kept, mut bites) = (0, 0);
        for (dr, dc) in [(-5i64, -400i64), (3, -1500), (6, -900), (-9, -3000), (8, 2000), (-2, 700)] {
            let (r0, c0) = (s.ve.floor() as i64 + dr, s.ue.floor() as i64 + dc);
            let p = corners(&g, r0, c0);
            let mut ca = [0.0f64; 4];
            for (i, (a_, b_)) in [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)].into_iter().enumerate() {
                ca[i] = (p.r0 + b_ - s.ve).atan2(p.c0 + a_ - s.ue);
            }
            let (lo, hi) = (ca.iter().cloned().fold(f64::INFINITY, f64::min), ca.iter().cloned().fold(f64::NEG_INFINITY, f64::max));
            let meets = |th: f64| stretch_d(&s, p.r0, p.c0, th.cos(), th.sin()).is_some();
            for k in 0..400 {
                let f = k as f64 * 0.05; // bin ends from the patch's edge to 20 w inside it
                for (ta, tb) in [(hi - f * w - 1e-7, hi - f * w), (lo + f * w, lo + f * w + 1e-7)] {
                    let iv = Interval::new(ta, tb);
                    let (plain, _) = bin_bounds_with(&p, &s, &ca, &iv, lo <= ta && hi >= tb);
                    let outside = !meets(ta - w) || !meets(tb + w);
                    bites += (plain > f64::NEG_INFINITY && outside) as usize;
                    let (lb, ub) = kept_bounds(&p, &s, &ca, &iv, lo, hi);
                    let q = PatchPoly::new(&p, &s);
                    let pp = kept_bounds_pp(&p, &q, &s, &ca, &iv, lo, hi, f64::NEG_INFINITY);
                    assert_eq!((lb.to_bits(), ub.to_bits()), (pp.0.to_bits(), pp.1.to_bits()), "the sector bins keep the same bounds");
                    if lb > f64::NEG_INFINITY {
                        kept += 1;
                        assert!(!outside, "patch ({dr}, {dc}), bin [{ta}, {tb}], w {w:e}: kept lb {lb} but a ray within w misses");
                    }
                }
            }
        }
        assert!(bites > 0, "no case where the bin's own bound would be kept wrongly: the test can't tell");
        assert!(kept > 100, "{kept} lower bounds kept");
    }

    /// The near table bounds the surface within the near radius per direction bin, as seen
    /// from the float observer. A point of the exact sightline at exact distance d >= delta is
    /// seen from there up to asin(e_pos / (delta - pad)) off the sightline's direction, so the
    /// lookup has to reach that much further than the target's own direction error (the
    /// second reader's case: 30 m cells, observer near column 16,000, 1.31e-9 rad > 1e-9).
    /// Wider than one bin, the table gives no bound.
    #[test]
    fn the_near_table_lookup_covers_the_observer_error() {
        let (rows, cols) = (9usize, 32_100usize);
        let res = 30.0;
        let z: Vec<f64> = (0..rows * cols).map(|i| ((i * 7 + i / cols * 3) % 13) as f64 * 0.5).collect();
        let (x0, y0) = (312_345.67, 5_123_456.78);
        let t = [x0, res, 0.0, y0, 0.0, -res];
        let g = Grid::new(&z, rows, cols, t).unwrap();
        let o = Options { observer_height: 1.6, ..Options::default() };
        // an observer near column 32,000 whose position rounds by a large fraction of an ulp
        let (s, nt, dev) = (0..200)
            .find_map(|k| {
                let s = setup(&g, x0 + (32_000.0 + 0.001_37 * k as f64) * res, y0 - 4.432_1 * res, &o).unwrap();
                let nt = near_table(&g, &s, 1.6).expect("a near table");
                let e_pos = (s.e_ue + s.e_ve) * res;
                let dev = (e_pos / (nt.delta - nt.pad)).asin();
                (dev > 1e-9).then_some((s, nt, dev))
            })
            .expect("an observer whose deviation exceeds 1e-9");
        assert!(s.e_ue > 0.0 && nt.delta > nt.pad);
        for widen in [0.0, 1e-9, 3e-9] {
            assert!(nt.halfwidth(widen) >= widen + dev, "widen {widen:e}: reaches {:e}, needs {:e}", nt.halfwidth(widen), widen + dev);
        }
        // wider than one bin: no bound
        let bin = 2.0 * std::f64::consts::PI / NEAR_BINS as f64;
        assert_eq!(nt.bound(0.3, bin), f64::INFINITY);
        assert!(nt.bound(0.3, 0.0) < f64::INFINITY);
    }

    /// The shifted observer is exactly the same point, where a shifted geotransform isn't.
    /// Second review (2026-12-02): +-1e308 beside each other make e3 = inf - inf = NaN, and the
    /// bins' admit tests dropped the patch, showing 1,835 hidden cells (sector mode; the walk
    /// sees 63,687). Outside the model (Terrain refuses it), but the admits must keep NaN.
    #[test]
    fn a_nan_bound_keeps_its_patch() {
        let n = 256;
        let mut z = vec![0.0; n * n];
        z[128 * n + 138] = 1e308;
        z[128 * n + 139] = -1e308;
        let g = Grid::new(&z, n, n, [0.0, 1.0, 0.0, n as f64, 0.0, -1.0]).unwrap();
        let o = Options { observer_height: 1.6, curvature: false, ..Options::default() };
        let seen = viewshed(&g, 128.3 + 0.5, n as f64 - 128.2 - 0.5, &o).unwrap();
        assert_eq!(seen.iter().filter(|&&v| v).count(), 63_687);
    }

    #[test]
    fn fewer_than_two_sectors_is_ignored() {
        assert_eq!(sector_count(None), SEC_N);
        assert_eq!(sector_count(Some("16")), 16);
        assert_eq!(sector_count(Some("2")), 2);
        for v in ["1", "0", "-3", "x"] {
            assert_eq!(sector_count(Some(v)), SEC_N, "{v}");
        }
    }

    #[test]
    fn the_shifted_observer_is_the_same_point() {
        let n = 500;
        let z = vec![0.0; n * n];
        let t = [430_123.37, 0.1, 0.0, 5_412_000.71, 0.0, -0.1];
        let g = Grid::new(&z, n, n, t).unwrap();
        let (x, y) = (430_123.37 + 33.333, 5_412_000.71 - 41.414);
        let s = setup(&g, x, y, &Options::default()).unwrap();
        let (r0, c0) = (350usize, 290usize);
        let w = shifted(&s, r0, c0);
        assert_eq!(&w.ue_x + BigRational::from_integer(BigInt::from(c0)), s.ue_x);
        assert_eq!(&w.ve_x + BigRational::from_integer(BigInt::from(r0)), s.ve_x);
        assert_eq!((w.e_ue, w.e_ve), (s.e_ue, s.e_ve)); // the float subtraction is exact
        let naive = [t[0] + c0 as f64 * t[1], t[1], 0.0, t[3] + r0 as f64 * t[5], 0.0, t[5]];
        let sub = Grid::new(&z[..100 * 100], 100, 100, naive).unwrap();
        let moved = setup(&sub, x, y, &Options::default()).unwrap();
        assert!(moved.ue_x != w.ue_x || moved.ve_x != w.ve_x);
    }
}
