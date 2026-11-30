//! Field-of-view limits: which target cells count (`min_distance`, `azimuth`, `elevation`
//! of [`Options`]). They filter targets only and never change what blocks a view.
//!
//! Every predicate is decided exactly for the inputs as given: in floats where a bound on
//! the rounding error allows, in rational arithmetic otherwise (cells on, or within
//! rounding of, a limit).
//!
//! An azimuth is the float direction vector `(sin, cos)`, exact for multiples of 45 degrees
//! (`shadow`'s convention, extended to the diagonals), and a cell lies in a sector by the
//! signs of cross products with the two edge vectors. Whether the sector is wider than a
//! half turn is decided from the same vectors, except that two edges within rounding of
//! each other (or of a full turn) are told apart by their angles.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed, Zero};

use crate::{Error, Grid, Options};

const U: f64 = f64::EPSILON / 2.0;

/// (east, north)
type V2 = (f64, f64);

/// Which directions pass. `right(a, t) > 0` when t is clockwise of a by less than a half turn.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Sector {
    All,
    /// Along either vector (the same one twice for a single direction).
    Rays(V2, V2),
    /// Less than a half turn, edges in.
    Convex(V2, V2),
    /// A half turn clockwise from the vector, edges in.
    Half(V2),
    /// More than a half turn, edges in: everything but the open sector from end to start.
    Reflex(V2, V2),
}

/// One end of the elevation range.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Bound {
    /// No limit at this end.
    Open,
    /// No direction with a horizontal distance reaches it (a low limit of 90, a high one of -90).
    Never,
    /// The tangent of the limit.
    Tan(f64),
}

/// The observer, as the surface model sees it.
pub(crate) struct Observer {
    /// Column and row (cell centres are integers), with bounds on their errors and exact values.
    pub(crate) ue: f64,
    pub(crate) ve: f64,
    pub(crate) e_ue: f64,
    pub(crate) e_ve: f64,
    pub(crate) ue_x: BigRational,
    pub(crate) ve_x: BigRational,
    /// Eye height: float, bound on its error, and exact (None: not finite).
    pub(crate) ze: f64,
    pub(crate) e_ze: f64,
    pub(crate) ze_x: Option<BigRational>,
    /// The r.viewshed model: the observer is on a cell centre, and distances are compared as
    /// that model's `max_distance` does, in floats (so `min_distance` complements it exactly).
    pub(crate) snapped: bool,
}

/// The limits of one call, ready to test cells against.
pub(crate) struct Limits {
    obs: Observer,
    min: f64,
    sector: Sector,
    low: Bound,
    high: Bound,
    /// +1 if columns (rows) grow eastwards (northwards), else -1.
    sx: f64,
    sy: f64,
    res: f64,
    drop: f64,
    th: f64,
}

fn rat(v: f64) -> Option<BigRational> {
    BigRational::from_float(v)
}

fn int(k: i64) -> BigRational {
    BigRational::from_integer(BigInt::from(k))
}

/// The direction vector of an azimuth (degrees clockwise from grid north).
fn direction(azimuth: f64) -> V2 {
    let a = azimuth.rem_euclid(360.0);
    const EIGHTHS: [V2; 8] = [(0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (1.0, -1.0), (0.0, -1.0), (-1.0, -1.0), (-1.0, 0.0), (-1.0, 1.0)];
    if a % 45.0 == 0.0 {
        return EIGHTHS[(a / 45.0) as usize % 8];
    }
    a.to_radians().sin_cos()
}

/// Exact sign of how far t is to the right (clockwise) of a.
fn right_exact(a: V2, t: &(BigRational, BigRational)) -> i8 {
    sign(&(rat(a.1).expect("finite") * &t.0 - rat(a.0).expect("finite") * &t.1))
}

fn sign(q: &BigRational) -> i8 {
    q.is_positive() as i8 - q.is_negative() as i8
}

fn sector(range: Option<(f64, f64)>) -> Result<Sector, Error> {
    let Some((start, end)) = range else { return Ok(Sector::All) };
    let (Some(s), Some(e)) = (rat(start), rat(end)) else { return Err(Error::InvalidAzimuthRange) };
    let turn = int(360);
    let span = e - s;
    if span >= turn {
        return Ok(Sector::All);
    }
    let span = &span - (&span / &turn).floor() * &turn;
    let (a, b) = (direction(start), direction(end));
    if span.is_zero() {
        return Ok(Sector::Rays(a, a));
    }
    let turned = right_exact(a, &(rat(b.0).expect("finite"), rat(b.1).expect("finite")));
    Ok(if span < int(90) && turned <= 0 {
        Sector::Rays(a, b) // edges a few ulp apart: the floats coincide or changed places
    } else if span > int(270) && turned >= 0 {
        Sector::All // likewise a few ulp short of a full turn
    } else if turned > 0 {
        Sector::Convex(a, b)
    } else if turned < 0 {
        Sector::Reflex(a, b)
    } else {
        Sector::Half(a)
    })
}

/// The tangent of an elevation strictly between -90 and 90 degrees, exact at 0 and +-45.
fn tangent(deg: f64) -> f64 {
    if deg == 0.0 || deg.abs() == 45.0 {
        deg / 45.0
    } else {
        deg.to_radians().tan()
    }
}

fn elevations(range: Option<(f64, f64)>) -> Result<(Bound, Bound), Error> {
    let Some((low, high)) = range else { return Ok((Bound::Open, Bound::Open)) };
    if !(low >= -90.0 && low <= high && high <= 90.0) {
        return Err(Error::InvalidElevationRange);
    }
    let bound = |v: f64, open: f64| {
        if v == open {
            Bound::Open
        } else if v == -open {
            Bound::Never
        } else {
            Bound::Tan(tangent(v))
        }
    };
    Ok((bound(low, -90.0), bound(high, 90.0)))
}

/// Are the limits of `opts` valid? (The callers check before doing any work.)
pub(crate) fn validate(opts: &Options) -> Result<(), Error> {
    if opts.max_distance.is_some_and(f64::is_nan) {
        return Err(Error::InvalidMaxDistance);
    }
    if !(opts.min_distance >= 0.0 && opts.min_distance.is_finite()) {
        return Err(Error::InvalidMinDistance);
    }
    sector(opts.azimuth)?;
    elevations(opts.elevation)?;
    Ok(())
}

/// Does `opts` set any limit?
pub(crate) fn any(opts: &Options) -> bool {
    opts.min_distance != 0.0 || opts.azimuth.is_some() || opts.elevation.is_some()
}

impl Limits {
    /// None when nothing is limited. `observer` is only called otherwise.
    pub(crate) fn new(grid: &Grid, opts: &Options, observer: impl FnOnce() -> Observer) -> Result<Option<Limits>, Error> {
        if !any(opts) {
            return Ok(None);
        }
        validate(opts)?;
        let (low, high) = elevations(opts.elevation)?;
        Ok(Some(Limits {
            obs: observer(),
            min: opts.min_distance,
            sector: sector(opts.azimuth)?,
            low,
            high,
            sx: grid.transform[1].signum(),
            sy: grid.transform[5].signum(),
            res: grid.res(),
            drop: opts.drop_factor(),
            th: opts.target_height,
        }))
    }

    /// Does the cell (r, c) of height z pass every limit? Where the distance is 0 there is
    /// no azimuth or elevation: only `min_distance` counts there.
    pub(crate) fn admits(&self, z: f64, r: i64, c: i64) -> bool {
        let o = &self.obs;
        let (du, dv) = (c as f64 - o.ue, r as f64 - o.ve);
        let (e_du, e_dv) = (o.e_ue + U * du.abs(), o.e_ve + U * dv.abs());
        if !self.far_enough(du, dv, r, c) {
            return false;
        }
        if du.abs() <= 2.0 * e_du && dv.abs() <= 2.0 * e_dv && self.offset(r, c) == (BigRational::zero(), BigRational::zero()) {
            return true;
        }
        self.in_sector(du, dv, e_du, e_dv, r, c) && self.in_elevation(z, du, dv, r, c)
    }

    /// The exact offset from the observer, in cells (columns, rows).
    fn offset(&self, r: i64, c: i64) -> (BigRational, BigRational) {
        (int(c) - &self.obs.ue_x, int(r) - &self.obs.ve_x)
    }

    /// The exact squared distance, map units.
    fn dist2(&self, r: i64, c: i64) -> BigRational {
        let (du, dv) = self.offset(r, c);
        let res = rat(self.res).expect("finite");
        (&du * &du + &dv * &dv) * &res * &res
    }

    fn far_enough(&self, du: f64, dv: f64, r: i64, c: i64) -> bool {
        let d = (du * du + dv * dv).sqrt() * self.res;
        if self.obs.snapped {
            return d >= self.min;
        }
        if self.min == 0.0 {
            return true;
        }
        // as bilinear.rs's `within`
        let err = self.res * (self.obs.e_ue + self.obs.e_ve + U * (du.abs() + dv.abs())) + 8.0 * U * d;
        if d > self.min + 2.0 * err {
            return true;
        }
        if d < self.min - 2.0 * err {
            return false;
        }
        let m = rat(self.min).expect("finite");
        self.dist2(r, c) >= &m * &m
    }

    fn in_sector(&self, du: f64, dv: f64, e_du: f64, e_dv: f64, r: i64, c: i64) -> bool {
        if self.sector == Sector::All {
            return true;
        }
        let exact = || {
            let (du, dv) = self.offset(r, c);
            (du * int(self.sx as i64), dv * int(self.sy as i64))
        };
        let (east, north) = (du * self.sx, dv * self.sy);
        // sign of the turn from a to the cell: > 0 clockwise
        let right = |a: V2| -> i8 {
            let (p, q) = (a.1 * east, a.0 * north);
            let v = p - q;
            let err = 8.0 * U * (p.abs() + q.abs()) + 2.0 * (a.1.abs() * e_du + a.0.abs() * e_dv) + f64::MIN_POSITIVE;
            if v > err {
                1
            } else if v < -err {
                -1
            } else {
                right_exact(a, &exact())
            }
        };
        // along a, for a cell already known to be on a's line
        let ahead = |a: V2| {
            let t = exact();
            (rat(a.0).expect("finite") * t.0 + rat(a.1).expect("finite") * t.1).is_positive()
        };
        match self.sector {
            Sector::All => true,
            Sector::Rays(a, b) => (right(a) == 0 && ahead(a)) || (right(b) == 0 && ahead(b)),
            Sector::Convex(a, b) => right(a) >= 0 && right(b) <= 0,
            Sector::Half(a) => right(a) >= 0,
            Sector::Reflex(a, b) => !(right(b) > 0 && right(a) < 0),
        }
    }

    fn in_elevation(&self, z: f64, du: f64, dv: f64, r: i64, c: i64) -> bool {
        (match self.low {
            Bound::Open => true,
            Bound::Never => false,
            Bound::Tan(t) => self.against(t, z, du, dv, r, c) >= 0,
        }) && (match self.high {
            Bound::Open => true,
            Bound::Never => false,
            Bound::Tan(t) => self.against(t, z, du, dv, r, c) <= 0,
        })
    }

    /// The sign of dz - t d, for the height dz of the target point (after the curvature drop)
    /// above the eye, at horizontal distance d: is it above the line of tangent t?
    fn against(&self, t: f64, z: f64, du: f64, dv: f64, r: i64, c: i64) -> i8 {
        let o = &self.obs;
        let d = (du * du + dv * dv).sqrt() * self.res;
        let e_d = self.res * 2.0 * (o.e_ue + o.e_ve + U * (du.abs() + dv.abs())) + 8.0 * U * d;
        let bend = self.drop * d * d;
        let e_bend = self.drop.abs() * (2.0 * d * e_d + e_d * e_d) + 8.0 * U * bend.abs();
        let (v, s) = (z - bend + self.th - o.ze, t * d);
        let err = 8.0 * U * (z.abs() + bend.abs() + self.th.abs() + o.ze.abs() + s.abs()) + e_bend + o.e_ze + t.abs() * e_d;
        let g = v - s;
        if g > 2.0 * err + f64::MIN_POSITIVE {
            return 1;
        }
        if g < -2.0 * err - f64::MIN_POSITIVE {
            return -1;
        }
        let (Some(zx), Some(th), Some(drop), Some(ze)) = (rat(z), rat(self.th), rat(self.drop), o.ze_x.as_ref()) else {
            // an infinite height: above or below every line
            return (g > 0.0) as i8 - (g < 0.0) as i8;
        };
        let d2 = self.dist2(r, c);
        let dz = zx + th - drop * &d2 - ze;
        let t = rat(t).expect("finite");
        sign(&(&dz * dz.abs() - &t * t.abs() * d2))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{cumulative, reverse_viewshed, viewshed, Point, Surface};

    fn az(a: f64, b: f64) -> Sector {
        sector(Some((a, b))).unwrap()
    }

    #[test]
    fn sector_kinds() {
        assert_eq!(sector(None).unwrap(), Sector::All);
        for (a, b) in [(0.0, 360.0), (-180.0, 180.0), (10.0, 400.0)] {
            assert_eq!(az(a, b), Sector::All, "{a} {b}");
        }
        for (a, b) in [(90.0, 90.0), (360.0, 0.0), (30.0, -330.0)] {
            assert!(matches!(az(a, b), Sector::Rays(p, q) if p == q), "{a} {b}");
        }
        assert!(matches!(az(330.0, 30.0), Sector::Convex(..)));
        assert!(matches!(az(30.0, 330.0), Sector::Reflex(..)));
        assert!(matches!(az(0.0, 180.0), Sector::Half(..)));
        assert!(matches!(az(45.0, 225.0), Sector::Half(..)));
        // just below 45 degrees and 45 itself, both ways round
        let below = f64::from_bits(45f64.to_bits() - 1);
        assert!(matches!(az(below, 45.0), Sector::Rays(..) | Sector::Convex(..)));
        assert!(matches!(az(45.0, below), Sector::All | Sector::Reflex(..)));
        assert_eq!(direction(-315.0), (1.0, 1.0));
        assert_eq!(direction(-1e-20), (0.0, 1.0)); // rem_euclid gives 360.0
    }

    #[test]
    fn bad_limits_are_errors() {
        let z = vec![0.0; 81];
        let g = Grid::new(&z, 9, 9, [0.0, 1.0, 0.0, 9.0, 0.0, -1.0]).unwrap();
        let nan = f64::NAN;
        for surface in [Surface::RViewshed, Surface::Bilinear] {
            let base = Options { surface, ..Options::default() };
            let mut bad = Vec::new();
            for m in [-1.0, nan, f64::INFINITY] {
                bad.push((Options { min_distance: m, ..base.clone() }, Error::InvalidMinDistance));
            }
            for a in [(nan, 0.0), (0.0, f64::INFINITY), (f64::NEG_INFINITY, f64::INFINITY)] {
                bad.push((Options { azimuth: Some(a), ..base.clone() }, Error::InvalidAzimuthRange));
            }
            for e in [(10.0, -10.0), (-91.0, 0.0), (0.0, 91.0), (nan, 0.0), (0.0, nan)] {
                bad.push((Options { elevation: Some(e), ..base.clone() }, Error::InvalidElevationRange));
            }
            for (o, want) in bad {
                assert_eq!(viewshed(&g, 4.5, 4.5, &o).unwrap_err(), want);
                assert_eq!(cumulative(&g, &[Point { x: 4.5, y: 4.5, height: 1.0 }], &o).unwrap_err(), want);
            }
        }
    }

    #[test]
    fn reverse_viewshed_refuses_limits() {
        let z = vec![0.0; 81];
        let g = Grid::new(&z, 9, 9, [0.0, 1.0, 0.0, 9.0, 0.0, -1.0]).unwrap();
        for surface in [Surface::RViewshed, Surface::Bilinear] {
            let base = Options { surface, ..Options::default() };
            for o in [
                Options { min_distance: 1.0, ..base.clone() },
                Options { azimuth: Some((0.0, 360.0)), ..base.clone() },
                Options { elevation: Some((-90.0, 90.0)), ..base.clone() },
            ] {
                assert_eq!(reverse_viewshed(&g, 4.5, 4.5, &o).unwrap_err(), Error::LimitsNotSupported);
            }
            assert!(reverse_viewshed(&g, 4.5, 4.5, &base).is_ok());
        }
    }

    #[test]
    fn the_observers_own_cell() {
        let z = vec![0.0; 81];
        let g = Grid::new(&z, 9, 9, [0.0, 1.0, 0.0, 9.0, 0.0, -1.0]).unwrap();
        for surface in [Surface::RViewshed, Surface::Bilinear] {
            let o = Options { surface, azimuth: Some((90.0, 90.0)), elevation: Some((80.0, 90.0)), ..Options::default() };
            let seen = viewshed(&g, 4.5, 4.5, &o).unwrap();
            assert_eq!(seen.iter().filter(|&&v| v).count(), 1);
            assert!(seen[4 * 9 + 4]);
            let o = Options { min_distance: 1e-9, ..o };
            assert!(viewshed(&g, 4.5, 4.5, &o).unwrap().iter().all(|&v| !v));
        }
    }

    #[test]
    fn infinite_heights_have_an_elevation() {
        let mut z = vec![0.0; 81];
        z[4 * 9 + 8] = f64::INFINITY;
        let g = Grid::new(&z, 9, 9, [0.0, 1.0, 0.0, 9.0, 0.0, -1.0]).unwrap();
        let o = Options { elevation: Some((-90.0, 45.0)), ..Options::default() };
        assert!(!viewshed(&g, 4.5, 4.5, &o).unwrap()[4 * 9 + 8]);
    }
}
