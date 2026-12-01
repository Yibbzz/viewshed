//! Exact line of sight on terrain: viewsheds, shadows, horizons, sky view and radio links.
//!
//! [`Terrain`] is a raster of heights and the earth it lies on; everything it answers is exact on
//! the bilinear surface between cell centres, with the observer at its exact point: every float
//! decision certified by rigorous rounding-error bounds, ties settled in exact rational arithmetic.
//!
//! [`rviewshed`] is the other model, the one GRASS `r.viewshed` uses, computed by a radial sweep
//! in O(n log n). The observer is snapped to the centre of its cell, and the eye is that cell's
//! height plus `observer_height`. Every closer cell is reduced to three samples: its centre, and
//! the two corners that bound it as seen from the observer, with corner heights averaged from the
//! four cells meeting there. A target cell (centre + `target_height`) is hidden when a strictly
//! closer cell's gradient, interpolated in angle at the target's direction, is strictly steeper.
//! The result matches GRASS 8.4 cell for cell.
//!
//! No-data cells (NaN) never block a view and are never visible.
//!
//! ```
//! use viewshed::{Observer, Terrain};
//!
//! // 5 x 5 flat raster, 1 m cells, top-left corner at (0, 5)
//! let terrain = Terrain::new(&[10.0; 25], 5, 5, [0.0, 1.0, 0.0, 5.0, 0.0, -1.0]).unwrap();
//! let seen = terrain.viewshed(Observer::at(2.5, 2.5)).run().unwrap();
//! assert!(seen.iter().all(|&v| v));
//! ```

use std::fmt;

mod bilinear;
mod fast;
mod fresnel;
mod horizon;
mod limits;
mod los;
mod multi;
mod shadow;
mod sky;
mod sunpos;
mod sweep;
mod terrain;
mod ztv;

pub use fresnel::{Clearance, SPEED_OF_LIGHT};
pub use shadow::Sun;
pub use sky::{Openness, SkyViewFactor};
pub use sunpos::{sun_position, sun_samples, SunPosition};
pub use terrain::{Earth, Mode, Observer, Progress, Range, Terrain, Viewshed};

pub(crate) use fresnel::fresnel_clearance;
pub(crate) use horizon::{horizon_map, HorizonOptions};
pub(crate) use los::{intervisible, LosOptions, Point};
#[cfg(test)]
pub(crate) use multi::cumulative;
pub(crate) use multi::{cumulative_with_progress, visibility_index_with_progress};
pub(crate) use shadow::{shadow, ShadowOptions};
pub(crate) use sky::{openness, sky_view_factor, OpennessOptions, SkyOptions};
pub(crate) use sunpos::sun_hours;
pub(crate) use ztv::{ztv, ZtvMethod, ZtvOptions, ZtvTarget};

/// What [`Terrain`] is made of, for this repository's own tests and benchmarks: no stability promised.
#[doc(hidden)]
pub mod internal {
    pub use crate::fresnel::{fresnel_clearance, fresnel_stats};
    pub use crate::horizon::{horizon_map, horizon_rise_vec, HorizonOptions};
    pub use crate::los::{intervisible, LosOptions, Point};
    pub use crate::multi::{cumulative, cumulative_with_progress, visibility_index, visibility_index_with_progress};
    pub use crate::shadow::{shadow, shadow_vec, ShadowOptions};
    pub use crate::sky::{openness, sky_view_factor, OpennessOptions, SkyOptions};
    pub use crate::sunpos::{sun_hours, sun_hours_between};
    pub use crate::ztv::{ztv, ZtvMethod, ZtvOptions, ZtvTarget};
    use crate::{Error, Grid, Options};

    pub fn viewshed(grid: &Grid, x: f64, y: f64, opts: &Options) -> Result<Vec<bool>, Error> {
        crate::viewshed(grid, x, y, opts)
    }
    pub fn reverse_viewshed(grid: &Grid, x: f64, y: f64, opts: &Options) -> Result<Vec<bool>, Error> {
        crate::reverse_viewshed(grid, x, y, opts)
    }
}

/// Something went wrong before any visibility was computed.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum Error {
    /// The height array length doesn't equal rows × cols.
    ShapeMismatch { len: usize, rows: usize, cols: usize },
    /// Rotated rasters (non-zero rotation terms) aren't supported.
    Rotated,
    /// Cells must be square and the cell size non-zero.
    NonSquareCells,
    /// The observer is outside the raster.
    ObserverOutside,
    /// There is no height data under the observer.
    ObserverOnNoData,
    /// The area searched is over 1,000,000 cells across (set `max_distance`).
    TooLarge,
    /// The sun's elevation isn't in (0, 90) degrees or its azimuth isn't finite (or, for a
    /// direction vector, it has no horizontal part or points down).
    InvalidSun,
    /// A target height below zero (or NaN).
    InvalidTargetHeight,
    /// Refraction above 1 with curvature on (the earth would bulge upwards): not supported
    /// for shadows.
    UnsupportedRefraction,
    /// A latitude outside [-90, 90], or a non-finite longitude or grid convergence.
    InvalidLocation,
    /// A non-finite time, an end before the start, or a time step that isn't a positive number.
    InvalidTime,
    /// A sun-hours weight that isn't a finite number >= 0.
    InvalidWeight,
    /// A point of pair `pair` is outside the raster (or not finite).
    PointOutside { pair: usize },
    /// There is no height data under a point of pair `pair`.
    PointOnNoData { pair: usize },
    /// A point of pair `pair` has a height below zero (or not finite).
    InvalidPointHeight { pair: usize },
    /// Fresnel clearance: the frequency must be finite and > 0.
    InvalidFrequency,
    /// Fresnel clearance of pair `pair`: both heights must be > 0 (the zone's radius is 0 at an end).
    ZeroPointHeight { pair: usize },
    /// Pair `pair`'s two points coincide.
    CoincidentPoints { pair: usize },
    /// Observer `index` of a list failed (the inner error says why).
    Observer { index: usize, error: Box<Error> },
    /// A visibility-index stride of 0.
    InvalidStride,
    /// A sky view factor or openness with 0 directions.
    InvalidAzimuthCount,
    /// A minimum distance that isn't a finite number >= 0.
    InvalidMinDistance,
    /// An eye or target height that isn't a finite number >= 0.
    InvalidHeight,
    /// A height that is infinite (no-data is NaN).
    InfiniteHeight { row: usize, col: usize },
    /// A refraction and earth radius that don't give a finite curvature drop.
    InvalidCurvature,
    /// The function has no version in this mode.
    ModeUnsupported,
    /// A maximum distance that is NaN.
    InvalidMaxDistance,
    /// An azimuth limit that isn't finite.
    InvalidAzimuthRange,
    /// Elevation limits that aren't -90 <= low <= high <= 90.
    InvalidElevationRange,
    /// `min_distance`, `azimuth` or `elevation` set for a reverse viewshed.
    LimitsNotSupported,
    /// The progress callback asked to stop.
    Cancelled,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::ShapeMismatch { len, rows, cols } => {
                write!(f, "height array has {len} values, expected {rows} x {cols}")
            }
            Error::Rotated => write!(f, "rotated rasters are not supported"),
            Error::NonSquareCells => write!(f, "cells must be square with a non-zero size"),
            Error::ObserverOutside => write!(f, "the observer is outside the raster"),
            Error::ObserverOnNoData => write!(f, "there is no height data under the observer"),
            Error::TooLarge => write!(f, "the area searched is over 1,000,000 cells across; set max_distance"),
            Error::InvalidSun => write!(f, "the sun's elevation must be in (0, 90) degrees and its azimuth finite"),
            Error::InvalidLocation => write!(f, "latitude must be in [-90, 90] degrees and longitude and grid convergence finite"),
            Error::InvalidTime => write!(f, "times must be finite, the end not before the start, and the time step positive"),
            Error::InvalidWeight => write!(f, "weights must be finite and >= 0"),
            Error::InvalidTargetHeight => write!(f, "target_height must be >= 0"),
            Error::UnsupportedRefraction => write!(f, "refraction above 1 (an earth bulging upwards) is not supported for shadows"),
            Error::PointOutside { pair } => write!(f, "pair {pair}: a point is outside the raster"),
            Error::PointOnNoData { pair } => write!(f, "pair {pair}: there is no height data under a point"),
            Error::InvalidPointHeight { pair } => write!(f, "pair {pair}: heights must be finite and >= 0"),
            Error::InvalidFrequency => write!(f, "frequency must be finite and > 0"),
            Error::ZeroPointHeight { pair } => write!(f, "pair {pair}: heights must be > 0 for Fresnel clearance"),
            Error::CoincidentPoints { pair } => write!(f, "pair {pair}: the two points coincide"),
            Error::Observer { index, error } => write!(f, "observer {index}: {error}"),
            Error::InvalidStride => write!(f, "stride must be at least 1"),
            Error::InvalidAzimuthCount => write!(f, "the number of directions must be at least 1"),
            Error::InvalidMinDistance => write!(f, "min_distance must be finite and >= 0"),
            Error::InvalidHeight => write!(f, "heights must be finite and >= 0"),
            Error::InfiniteHeight { row, col } => write!(f, "the height at row {row}, column {col} is infinite (use NaN for no-data)"),
            Error::InvalidCurvature => write!(f, "refraction and earth_radius must give a finite curvature drop"),
            Error::ModeUnsupported => write!(f, "not available in this mode"),
            Error::InvalidMaxDistance => write!(f, "max_distance must not be NaN"),
            Error::InvalidAzimuthRange => write!(f, "azimuth limits must be finite"),
            Error::InvalidElevationRange => write!(f, "elevation limits must satisfy -90 <= low <= high <= 90"),
            Error::LimitsNotSupported => write!(f, "min_distance, azimuth and elevation limits are not supported for reverse viewsheds"),
            Error::Cancelled => write!(f, "cancelled"),
        }
    }
}

impl std::error::Error for Error {}

/// A raster of surface heights in row-major order (first row = top).
#[derive(Debug, Clone, Copy)]
pub struct Grid<'a> {
    z: &'a [f64],
    rows: usize,
    cols: usize,
    /// GDAL-style geotransform: (x of left edge, cell width, 0, y of top edge, 0, -cell height).
    transform: [f64; 6],
}

impl<'a> Grid<'a> {
    pub fn new(z: &'a [f64], rows: usize, cols: usize, transform: [f64; 6]) -> Result<Self, Error> {
        if z.len() != rows * cols {
            return Err(Error::ShapeMismatch { len: z.len(), rows, cols });
        }
        if transform[2] != 0.0 || transform[4] != 0.0 {
            return Err(Error::Rotated);
        }
        let (w, h) = (transform[1].abs(), transform[5].abs());
        if w == 0.0 || (w - h).abs() > 1e-9 * w {
            return Err(Error::NonSquareCells);
        }
        if let Some(i) = z.iter().position(|v| v.is_infinite()) {
            return Err(Error::InfiniteHeight { row: i / cols, col: i % cols });
        }
        Ok(Grid { z, rows, cols, transform })
    }

    fn res(&self) -> f64 {
        self.transform[1].abs()
    }

    fn at(&self, r: usize, c: usize) -> f64 {
        self.z[r * self.cols + c]
    }

    /// Fractional (column, row) of a map position, in cell-centre units.
    fn frac(&self, x: f64, y: f64) -> (f64, f64) {
        (
            (x - self.transform[0]) / self.transform[1] - 0.5,
            (y - self.transform[3]) / self.transform[5] - 0.5,
        )
    }

    fn inside(&self, x: f64, y: f64) -> bool {
        let (fc, fr) = self.frac(x, y);
        fc >= -0.5 && fr >= -0.5 && fc <= self.cols as f64 - 0.5 && fr <= self.rows as f64 - 0.5
    }

    /// Bilinear surface height; NaN outside the raster or next to no-data.
    pub fn height(&self, x: f64, y: f64) -> f64 {
        if !self.inside(x, y) {
            return f64::NAN;
        }
        let (fc, fr) = self.frac(x, y);
        let (c0, r0) = (fc.floor(), fr.floor());
        let (tc, tr) = (fc - c0, fr - r0);
        let clamp = |v: f64, n: usize| (v.max(0.0) as usize).min(n - 1);
        let (ca, cb) = (clamp(c0, self.cols), clamp(c0 + 1.0, self.cols));
        let (ra, rb) = (clamp(r0, self.rows), clamp(r0 + 1.0, self.rows));
        let top = self.at(ra, ca) * (1.0 - tc) + self.at(ra, cb) * tc;
        let bottom = self.at(rb, ca) * (1.0 - tc) + self.at(rb, cb) * tc;
        top * (1.0 - tr) + bottom * tr
    }

    /// Map position of the centre of cell (row, col).
    pub fn centre(&self, r: usize, c: usize) -> (f64, f64) {
        (
            self.transform[0] + (c as f64 + 0.5) * self.transform[1],
            self.transform[3] + (r as f64 + 0.5) * self.transform[5],
        )
    }
}

/// Which terrain model decides visibility.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Surface {
    /// GRASS `r.viewshed`'s model (the default): each closer cell is reduced to
    /// three gradient samples (its centre and the two corners bounding it as seen
    /// from the observer), interpolated in angle. The observer is snapped to the
    /// centre of its cell. Computed by a radial sweep in O(n log n).
    #[default]
    RViewshed,
    /// Bilinear surface between cell centres, observer at its exact point. Exact:
    /// each sightline is split at the patch boundaries, every segment's minimum gap
    /// is certified from rigorous rounding-error bounds, and anything undecided is
    /// settled in exact rational arithmetic. `max_distance` is compared exactly too.
    Bilinear,
}

/// Viewshed settings. Heights and distances are in the raster's units (metres
/// when `curvature` is on).
#[derive(Debug, Clone, PartialEq)]
pub struct Options {
    pub observer_height: f64,
    pub target_height: f64,
    /// Horizontal distance limit; cells beyond it are not visible.
    pub max_distance: Option<f64>,
    /// Cells nearer than this are not visible (0, the default: no limit). Like the two limits
    /// below, it only filters target cells: nearer ground still blocks the view.
    pub min_distance: f64,
    /// Only cells in the sector from `start` clockwise to `end`, degrees clockwise from grid
    /// north, edges included; it may wrap past north, e.g. `(330.0, 30.0)`. `end - start >=
    /// 360` means every direction; otherwise start and end equal modulo 360 mean that one
    /// direction. Exact for the edges' float direction vectors (multiples of 45 degrees are
    /// exact); directions are taken from the observer to the cell centre. The cell whose
    /// centre is the observer has no azimuth and always passes.
    pub azimuth: Option<(f64, f64)>,
    /// Only cells whose target point (surface + `target_height`, after the curvature drop) is
    /// seen from the eye at an angle in `low..=high`, degrees above the horizontal, in
    /// [-90, 90]. A low of -90 or a high of 90 doesn't limit that end. Exact for the limits'
    /// float tangents (0 and ±45 degrees are exact). The cell whose centre is the observer
    /// has no elevation and always passes.
    pub elevation: Option<(f64, f64)>,
    pub surface: Surface,
    /// Lower every point by the earth's curvature as seen from the observer:
    /// `d^2 / (2 R) * (1 - refraction)` at horizontal distance `d`, the usual
    /// surveying correction (as in GRASS `r.viewshed -c -r` and GDAL's `-cc`).
    pub curvature: bool,
    /// Refraction coefficient: light bends with the earth, which raises
    /// distant points by this fraction of the curvature drop. 0.13 is a common
    /// value for visible light; GRASS defaults to 1/7 (0.14286).
    pub refraction: f64,
    /// Earth radius in metres. The default is the IUGG mean radius; GRASS uses
    /// the semi-major axis of its location's ellipsoid.
    pub earth_radius: f64,
}

/// The IUGG mean earth radius, metres.
pub const MEAN_EARTH_RADIUS: f64 = 6_371_008.8;

impl Default for Options {
    fn default() -> Self {
        Options {
            observer_height: 1.6,
            target_height: 0.0,
            max_distance: None,
            min_distance: 0.0,
            azimuth: None,
            elevation: None,
            surface: Surface::default(),
            curvature: true,
            refraction: 0.13,
            earth_radius: MEAN_EARTH_RADIUS,
        }
    }
}

impl Options {
    /// The curvature drop at horizontal distance d is `d * d * drop_factor()`.
    pub(crate) fn drop_factor(&self) -> f64 {
        if self.curvature {
            (1.0 - self.refraction) / (2.0 * self.earth_radius)
        } else {
            0.0
        }
    }
}

/// Visibility of every cell from the observer at map position (x, y).
///
/// Returns one `bool` per cell, row-major, same shape as the grid.
pub(crate) fn viewshed(grid: &Grid, x: f64, y: f64, opts: &Options) -> Result<Vec<bool>, Error> {
    check_options(opts)?;
    match opts.surface {
        Surface::RViewshed => sweep::viewshed(grid, x, y, opts),
        Surface::Bilinear => bilinear::viewshed(grid, x, y, opts),
    }
}

/// The part of a raster one observer's viewshed can be visible in: rows `r0..r0 + rows`,
/// columns `c0..c0 + cols`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Window {
    pub(crate) r0: usize,
    pub(crate) c0: usize,
    pub(crate) rows: usize,
    pub(crate) cols: usize,
}

impl Window {
    /// A window's cells in the whole grid (cells outside the window are not visible).
    pub(crate) fn expand(&self, grid: &Grid, seen: Vec<bool>) -> Vec<bool> {
        if (self.rows, self.cols) == (grid.rows, grid.cols) {
            return seen;
        }
        let mut out = vec![false; grid.rows * grid.cols];
        for (i, row) in seen.chunks_exact(self.cols).enumerate() {
            let k = (self.r0 + i) * grid.cols + self.c0;
            out[k..k + self.cols].copy_from_slice(row);
        }
        out
    }
}

/// [`viewshed`] restricted to the window within `max_distance`: expanding it gives
/// `viewshed`'s answer, for the memory and (nearly) the time of the window alone. Why the
/// answers are identical is argued at each surface's `viewshed_window`.
pub(crate) fn viewshed_window(grid: &Grid, x: f64, y: f64, opts: &Options) -> Result<(Window, Vec<bool>), Error> {
    check_options(opts)?;
    match opts.surface {
        Surface::RViewshed => sweep::viewshed_window(grid, x, y, opts),
        Surface::Bilinear => bilinear::viewshed_window(grid, x, y, opts),
    }
}

/// The r.viewshed model: which cells GRASS `r.viewshed` says `(x, y)` sees, cell for cell.
/// `opts.surface` is ignored. For exact line of sight, use [`Terrain::viewshed`].
pub fn rviewshed(grid: &Grid, x: f64, y: f64, opts: &Options) -> Result<Vec<bool>, Error> {
    viewshed(grid, x, y, &Options { surface: Surface::RViewshed, ..opts.clone() })
}

/// Reverse viewshed: from which cells can the target at map position (x, y) be seen?
///
/// `opts.target_height` is the target's height above the surface at (x, y) (a mast
/// top, a roof); `opts.observer_height` is the eye height above every cell. Cell
/// (r, c) is `true` when an observer standing there sees the target: the same
/// answer as running [`viewshed`] from that cell and reading the target's cell, for
/// every cell, but in one call.
///
/// - [`Surface::Bilinear`]: a sightline is a straight segment, the blocking rule is
///   the same in both directions, and the curvature drop (`d_a * d_b` times a
///   constant below the chord, for distances `d_a`, `d_b` to the two ends) is
///   symmetric too, so this is one exact viewshed from the target with the two
///   heights swapped: O(n log n). The target stays at its exact point; observers
///   stand at cell centres.
/// - [`Surface::RViewshed`]: that model is not symmetric (only cells nearer the
///   observer block), so every cell is an observer looking at the target's cell
///   centre, as [`ztv`] does with [`ZtvMethod::Forward`]: exact for the model, at
///   most one line of sight per cell.
///
/// No-data cells are `false`. Errors as for [`viewshed`], with the target in the
/// observer's place (outside the raster, or no height data under it). The limits
/// `min_distance`, `azimuth` and `elevation` describe an observer's field of view and
/// aren't supported here: setting one is [`Error::LimitsNotSupported`].
pub(crate) fn reverse_viewshed(grid: &Grid, x: f64, y: f64, opts: &Options) -> Result<Vec<bool>, Error> {
    check_options(opts)?;
    if limits::any(opts) {
        return Err(Error::LimitsNotSupported);
    }
    match opts.surface {
        Surface::Bilinear => {
            let swapped = Options {
                observer_height: opts.target_height,
                target_height: opts.observer_height,
                ..opts.clone()
            };
            bilinear::viewshed(grid, x, y, &swapped)
        }
        Surface::RViewshed => {
            let zo = ZtvOptions {
                observer_height: opts.observer_height,
                max_distance: opts.max_distance,
                method: ZtvMethod::Forward,
                curvature: opts.curvature,
                refraction: opts.refraction,
                earth_radius: opts.earth_radius,
            };
            let counts = ztv(grid, &[ZtvTarget { x, y, height: opts.target_height }], &zo)?;
            Ok(counts.into_iter().map(|n| n > 0).collect())
        }
    }
}

fn check_options(opts: &Options) -> Result<(), Error> {
    if opts.max_distance.is_some_and(f64::is_nan) {
        return Err(Error::InvalidMaxDistance);
    }
    // (a negative height has an answer here; the Python functions and Terrain reject it)
    if !(opts.observer_height.is_finite() && opts.target_height.is_finite()) {
        return Err(Error::InvalidHeight);
    }
    check_drop(opts.drop_factor())
}

/// The curvature drop factor has to be a number (checked before anything is computed).
pub(crate) fn check_drop(drop: f64) -> Result<(), Error> {
    if drop.is_finite() { Ok(()) } else { Err(Error::InvalidCurvature) }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GT: [f64; 6] = [0.0, 1.0, 0.0, 41.0, 0.0, -1.0]; // 41 x 41, 1 m cells

    fn flat(h: f64) -> Vec<f64> {
        vec![h; 41 * 41]
    }

    #[test]
    fn nan_options_are_errors() {
        let z = flat(0.0);
        let g = Grid::new(&z, 41, 41, GT).unwrap();
        for surface in [Surface::RViewshed, Surface::Bilinear] {
            let o = Options { max_distance: Some(f64::NAN), surface, ..Options::default() };
            let p = [Point { x: 20.5, y: 20.5, height: 1.0 }];
            assert_eq!(viewshed(&g, 20.5, 20.5, &o), Err(Error::InvalidMaxDistance));
            assert_eq!(reverse_viewshed(&g, 20.5, 20.5, &o), Err(Error::InvalidMaxDistance));
            assert_eq!(cumulative(&g, &p, &o), Err(Error::InvalidMaxDistance));
            let o = Options { refraction: f64::NAN, surface, ..Options::default() };
            assert_eq!(viewshed(&g, 20.5, 20.5, &o), Err(Error::InvalidCurvature));
        }
    }

    #[test]
    fn flat_ground_is_all_visible() {
        let z = flat(50.0);
        let g = Grid::new(&z, 41, 41, GT).unwrap();
        assert!(viewshed(&g, 20.5, 20.5, &Options::default()).unwrap().iter().all(|&v| v));
    }

    #[test]
    fn wall_hides_ground_behind_it() {
        let mut z = flat(0.0);
        for c in 0..41 {
            z[15 * 41 + c] = 5.0; // a 5 m wall along row 15, north of the observer
        }
        let g = Grid::new(&z, 41, 41, GT).unwrap();
        let seen = viewshed(&g, 20.5, 20.5, &Options::default()).unwrap();
        assert!(seen[16 * 41 + 20]); // just in front of the wall (the wall's south side)
        assert!(seen[15 * 41 + 20]); // the wall top
        assert!(!seen[5 * 41 + 20]); // well behind it
        assert!(seen[30 * 41 + 20]); // the other way
    }

    #[test]
    fn taller_observer_sees_over_the_wall() {
        let mut z = flat(0.0);
        for c in 0..41 {
            z[15 * 41 + c] = 5.0;
        }
        let g = Grid::new(&z, 41, 41, GT).unwrap();
        let opts = Options { observer_height: 50.0, ..Options::default() };
        assert!(viewshed(&g, 20.5, 20.5, &opts).unwrap()[5 * 41 + 20]);
    }

    #[test]
    fn max_distance_and_nodata() {
        let mut z = flat(0.0);
        z[0] = f64::NAN;
        let g = Grid::new(&z, 41, 41, GT).unwrap();
        let opts = Options { max_distance: Some(10.0), ..Options::default() };
        let seen = viewshed(&g, 20.5, 20.5, &opts).unwrap();
        assert!(seen[20 * 41 + 25]);
        assert!(!seen[20 * 41 + 35]);
        assert!(!seen[0]);
    }

    #[test]
    fn curvature_sets_the_horizon_on_flat_ground() {
        // horizon at sqrt(h / f) = 10.5 cells, f = (1 - k) / (2 R)
        let z = flat(0.0);
        let g = Grid::new(&z, 41, 41, GT).unwrap();
        let (h, k) = (1.6, 0.13);
        let r = (1.0 - k) * 10.5 * 10.5 / (2.0 * h);
        for surface in [Surface::RViewshed, Surface::Bilinear] {
            let opts = Options { observer_height: h, refraction: k, earth_radius: r, surface, ..Options::default() };
            let seen = viewshed(&g, 20.5, 20.5, &opts).unwrap();
            assert!(seen[20 * 41 + 20 + 9], "{surface:?}: within the horizon");
            assert!(!seen[20 * 41 + 20 + 12], "{surface:?}: beyond the horizon");
            let flat_earth = Options { curvature: false, ..opts };
            assert!(viewshed(&g, 20.5, 20.5, &flat_earth).unwrap().iter().all(|&v| v));
        }
    }

    #[test]
    fn bad_input_is_an_error() {
        let z = flat(0.0);
        assert_eq!(Grid::new(&z, 40, 41, GT).unwrap_err(), Error::ShapeMismatch { len: 1681, rows: 40, cols: 41 });
        assert_eq!(Grid::new(&z, 41, 41, [0.0, 1.0, 0.1, 41.0, 0.0, -1.0]).unwrap_err(), Error::Rotated);
        let g = Grid::new(&z, 41, 41, GT).unwrap();
        assert_eq!(viewshed(&g, 100.0, 0.0, &Options::default()).unwrap_err(), Error::ObserverOutside);
    }

    #[test]
    fn reverse_viewshed_equals_a_viewshed_from_every_cell() {
        // rough terrain with no-data holes; a small earth so curvature matters
        let n = 25;
        let gt = [0.0, 10.0, 0.0, 250.0, 0.0, -10.0];
        let mut z: Vec<f64> = (0..n * n)
            .map(|i| {
                let (r, c) = ((i / n) as f64, (i % n) as f64);
                20.0 * (r * 0.7).sin() * (c * 0.45).cos() + 7.0 * ((r * c) * 0.13).sin()
            })
            .collect();
        for &(r, c) in &[(3, 4), (17, 9), (20, 20), (8, 18)] {
            z[r * n + c] = f64::NAN;
        }
        let g = Grid::new(&z, n, n, gt).unwrap();
        let (tr, tc) = (12, 6);
        let (tx, ty) = (tc as f64 * 10.0 + 5.0, 250.0 - tr as f64 * 10.0 - 5.0);
        for surface in [Surface::Bilinear, Surface::RViewshed] {
            for (curvature, max_distance) in [(false, None), (true, Some(170.0))] {
                let opts = Options {
                    observer_height: 1.6,
                    target_height: 12.0,
                    surface,
                    curvature,
                    earth_radius: 20_000.0,
                    max_distance,
                    ..Options::default()
                };
                let rev = reverse_viewshed(&g, tx, ty, &opts).unwrap();
                let fwd_opts = Options { observer_height: 1.6, target_height: 12.0, ..opts.clone() };
                let (mut seen, mut checked) = (0, 0);
                for r in 0..n {
                    for c in 0..n {
                        let (x, y) = (c as f64 * 10.0 + 5.0, 250.0 - r as f64 * 10.0 - 5.0);
                        let want = match viewshed(&g, x, y, &fwd_opts) {
                            Ok(v) => v[tr * n + tc],
                            Err(Error::ObserverOnNoData) => {
                                // only a no-data cell has no ground under its centre
                                assert!(z[r * n + c].is_nan() && !rev[r * n + c]);
                                continue;
                            }
                            Err(e) => panic!("{e}"),
                        };
                        assert_eq!(rev[r * n + c], want, "{surface:?} curvature {curvature} cell ({r}, {c})");
                        checked += 1;
                        seen += want as usize;
                    }
                }
                assert!(checked > 500 && seen > 50 && seen < checked, "{surface:?}: {seen} of {checked}");
            }
        }
    }
}
