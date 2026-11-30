//! The fast mode: the bilinear surface's question, answered in floats from samples. No bound on
//! its errors. Rays run from the observer to every cell of the window's edge, each keeping its
//! running maximum slope at every grid line; a cell is compared with the two rays beside it, up
//! to the grid line before it, and its last stretch is sampled on its own sightline. Which cells
//! are targets (distance, field of view, no-data) and every error are decided as in the exact mode.

use rayon::prelude::*;

use crate::Grid;

/// Samples per grid step: on the rays' first steps (where one step covers a wide angle), and on
/// the last step before a target.
const NEAR_STEPS: usize = 4;
const NEAR: usize = 8;
const LAST: usize = 4;
/// Targets this close (in cells, the larger axis) are sampled along their whole sightline.
const DIRECT: f64 = 3.0;

pub(crate) struct Eye {
    /// Column and row (cell centres are integers).
    pub(crate) u: f64,
    pub(crate) v: f64,
    pub(crate) z: f64,
    pub(crate) drop: f64,
    pub(crate) target_height: f64,
    pub(crate) max_distance: Option<f64>,
}

/// The surface's height; NaN where it isn't (a corner of the patch has no data, or beyond the edge).
fn height(g: &Grid, u: f64, v: f64) -> f64 {
    let (rows, cols) = (g.rows as f64, g.cols as f64);
    if !(u >= -0.5 && v >= -0.5 && u <= cols - 0.5 && v <= rows - 0.5) {
        return f64::NAN;
    }
    let (c, r) = (u.floor(), v.floor());
    let (a, b) = (u - c, v - r);
    let at = |r: f64, c: f64| g.at(r.clamp(0.0, rows - 1.0) as usize, c.clamp(0.0, cols - 1.0) as usize);
    // on a grid line either side will do: with no data on one, the other's two corners decide
    let mix = |p: f64, q: f64, w: f64| if w == 0.0 { p } else { p * (1.0 - w) + q * w };
    let top = mix(at(r, c), at(r, c + 1.0), a);
    if b == 0.0 { top } else { mix(top, mix(at(r + 1.0, c), at(r + 1.0, c + 1.0), a), b) }
}

/// One of the four fans of rays: running maximum slopes, `n` grid lines for each of `2 half + 1` rays.
struct Fan {
    slopes: Vec<f32>,
    n: usize,
    half: usize,
    /// distance (cells, along the major axis) to the first grid line
    first: f64,
}

/// `out[i]` for every cell with `target[i]`: is it visible?
pub(crate) fn viewshed(g: &Grid, eye: &Eye, target: &[bool]) -> Vec<bool> {
    let res = g.res();
    let (cols, rows) = (g.cols as f64, g.rows as f64);
    let slope = |z: f64, d: f64| (z - eye.z - eye.drop * d * d) / d;
    let reach = eye.max_distance.map_or(f64::INFINITY, |m| m / res + 1.0);
    // fans: 0 right, 1 left (major axis = columns), 2 down, 3 up (rows)
    let fans: Vec<Fan> = [(eye.u, cols, 1.0), (eye.u, cols, -1.0), (eye.v, rows, 1.0), (eye.v, rows, -1.0)]
        .iter()
        .enumerate()
        .map(|(f, &(o, size, s))| {
            let len = (if s > 0.0 { size - 1.0 - o } else { o }).clamp(0.0, reach);
            let first = if s > 0.0 { o.floor() + 1.0 - o } else { o - (o.ceil() - 1.0) };
            let n = len as usize + 2;
            let half = n;
            let mut slopes = vec![f32::NEG_INFINITY; (2 * half + 1) * n];
            slopes.par_chunks_mut(n).enumerate().for_each(|(k, ray)| {
                let q = (k as f64 - half as f64) / half as f64;
                let w = res * (1.0 + q * q).sqrt();
                let mut max = f64::NEG_INFINITY;
                for (i, line) in ray.iter_mut().enumerate() {
                    let step = if i < NEAR_STEPS { NEAR } else { 1 };
                    for j in (0..step).rev() {
                        let d = first + i as f64 - j as f64 / step as f64;
                        if d <= 1e-9 || d > len + 1e-9 {
                            continue;
                        }
                        let (u, v) = if f < 2 { (eye.u + s * d, eye.v + q * d) } else { (eye.u + q * d, eye.v + s * d) };
                        max = max.max(slope(height(g, u, v), d * w)); // (max ignores NaN: no surface)
                    }
                    *line = max as f32;
                }
            });
            Fan { slopes, n, half, first }
        })
        .collect();

    let mut out = vec![false; target.len()];
    out.par_chunks_mut(g.cols).zip(target.par_chunks(g.cols)).enumerate().for_each(|(r, (row, want))| {
        for (c, (o, _)) in row.iter_mut().zip(want).enumerate().filter(|(_, (_, &w))| w) {
            let (du, dv) = (c as f64 - eye.u, r as f64 - eye.v);
            let (au, av) = (du.abs(), dv.abs());
            let major = au.max(av);
            if major == 0.0 {
                *o = true;
                continue;
            }
            let dist = (du * du + dv * dv).sqrt() * res;
            let sl = slope(g.at(r, c) + eye.target_height, dist);
            // is the surface above the sightline a fraction t along it?
            let blocks = |t: f64| slope(height(g, eye.u + t * du, eye.v + t * dv), t * dist) > sl + 1e-9 * sl.abs();
            let f = if au >= av { if du > 0.0 { 0 } else { 1 } } else if dv > 0.0 { 2 } else { 3 };
            let fan = &fans[f];
            let line = (major - fan.first).round() as i64 - 1; // the grid line before the target
            if major <= DIRECT || line < 0 {
                let n = (major * NEAR as f64).ceil() as usize + 1;
                *o = !(1..n).any(|i| blocks(i as f64 / n as f64));
                continue;
            }
            let x = (if f < 2 { dv } else { du } / major + 1.0) * fan.half as f64;
            let a = (x as usize).min(2 * fan.half - 1);
            let w = (x - a as f64) as f32;
            let k = (line as usize).min(fan.n - 1);
            let (m0, m1) = (fan.slopes[a * fan.n + k], fan.slopes[(a + 1) * fan.n + k]);
            // (a ray that met no surface has no slope to interpolate with)
            let m = if m0.is_finite() && m1.is_finite() { m0 + (m1 - m0) * w } else if w < 0.5 { m0 } else { m1 };
            *o = sl as f32 >= m - 1e-6 * m.abs() && !(1..=LAST).any(|i| blocks(1.0 - i as f64 / (LAST as f64 * major)));
        }
    });
    out
}
