//! [`Terrain`]: a raster and the earth it lies on, and the questions to ask of it. Everything here
//! is on the bilinear surface.

use crate::{
    bilinear, check_options, cumulative_with_progress, fresnel_clearance, horizon_map, intervisible, limits, openness, reverse_viewshed, shadow,
    sky_view_factor, sun_hours, viewshed, visibility_index_with_progress, Clearance, Error, Grid, HorizonOptions, LosOptions, Openness,
    OpennessOptions, Options, Point, ShadowOptions, SkyOptions, SkyViewFactor, Sun, MEAN_EARTH_RADIUS,
};

/// How an answer is found.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Mode {
    /// The answer for the bilinear surface, decided with error bounds and rational arithmetic.
    #[default]
    Exact,
    /// The same question, in floats and from samples: faster, and wrong for some cells (mostly
    /// hidden cells shown, some visible ones missed), with no bound on how many.
    Fast,
}

/// Earth curvature and refraction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Earth {
    pub curvature: bool,
    pub refraction: f64,
    pub radius: f64,
}

impl Default for Earth {
    fn default() -> Self {
        Earth { curvature: true, refraction: 0.13, radius: MEAN_EARTH_RADIUS }
    }
}

/// Someone (or something) looking: a map position and the eye's height above the surface there.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Observer {
    pub x: f64,
    pub y: f64,
    pub height: f64,
}

impl Observer {
    /// At a map position, the eye 1.6 above the surface.
    pub fn at(x: f64, y: f64) -> Self {
        Observer { x, y, height: 1.6 }
    }
    pub fn height(self, height: f64) -> Self {
        Observer { height, ..self }
    }
}

// The limits the exact bounds assume (Terrain::new).
const MAX_SIDE: usize = 100_000;
const MAX_HEIGHT: f64 = 1e7;
/// Nonzero heights smaller than this are refused, so that no product the bounds form underflows.
const MIN_HEIGHT: f64 = 1e-200;

/// Beyond the heights the exact bounds assume: over MAX_HEIGHT, or nonzero below MIN_HEIGHT (NaN passes).
fn out_of_range(h: f64) -> bool {
    h.abs() > MAX_HEIGHT || (h != 0.0 && h.abs() < MIN_HEIGHT)
}
const MIN_RES: f64 = 1e-6;
const MAX_RES: f64 = 1e6;

/// A raster of heights (NaN: no data), checked once and owned.
#[derive(Debug, Clone)]
pub struct Terrain {
    z: Vec<f64>,
    rows: usize,
    cols: usize,
    transform: [f64; 6],
    earth: Earth,
}

impl Terrain {
    /// `heights` row by row (`f64`, or anything that converts to it, such as `f32`), and a GDAL
    /// geotransform. The checks of [`Grid::new`], and the limits the exact bounds assume: sides
    /// of at most 100,000 cells ([`Error::RasterTooLarge`]), heights within ±1e7 and, unless 0, at least 1e-200
    /// in size ([`Error::HeightOutOfRange`]) and a cell size in 1e-6 ..= 1e6
    /// ([`Error::CellSizeOutOfRange`]). Its methods also refuse eye and target heights over 1e7 or nonzero below 1e-200
    /// ([`Error::InvalidHeight`], or [`Error::InvalidPointHeight`] for pairs) and an earth whose
    /// curvature drops more than 1e7 across the raster's diagonal ([`Error::CurvatureOutOfRange`]). Cells are taken as squares of side `|transform[1]|`
    /// (`|transform[5]|` may differ from it by up to 1e-9 of it); the answers are exact for that.
    pub fn new<T: Copy + Into<f64>>(heights: &[T], rows: usize, cols: usize, transform: [f64; 6]) -> Result<Self, Error> {
        let z: Vec<f64> = heights.iter().map(|&v| v.into()).collect();
        Grid::new(&z, rows, cols, transform)?;
        if rows > MAX_SIDE || cols > MAX_SIDE {
            return Err(Error::RasterTooLarge { rows, cols });
        }
        if let Some(i) = z.iter().position(|&v| out_of_range(v)) {
            return Err(Error::HeightOutOfRange { row: i / cols, col: i % cols });
        }
        let res = transform[1].abs();
        if !(MIN_RES..=MAX_RES).contains(&res) {
            return Err(Error::CellSizeOutOfRange);
        }
        Ok(Terrain { z, rows, cols, transform, earth: Earth::default() })
    }

    pub fn with_earth(self, earth: Earth) -> Self {
        Terrain { earth, ..self }
    }

    fn grid(&self) -> Grid<'_> {
        Grid { z: &self.z, rows: self.rows, cols: self.cols, transform: self.transform }
    }

    /// Which cells `from` sees: set options on the result, then [`Viewshed::run`] it.
    pub fn viewshed(&self, from: Observer) -> Viewshed<'_> {
        let opts = Options {
            observer_height: from.height,
            curvature: self.earth.curvature,
            refraction: self.earth.refraction,
            earth_radius: self.earth.radius,
            ..Options::default()
        };
        Viewshed { terrain: self, x: from.x, y: from.y, opts, mode: Mode::Exact }
    }

    /// Per cell, how tall a target can be and stay hidden: the lowest height above the surface at
    /// which any of `watchers` sees it (0: the ground itself is seen; +inf: no watcher within
    /// `max_distance`; NaN: no data). Within `1e-9 res + 1e-12 h`. Exact only, for now.
    pub fn hiding_height(&self, watchers: &[Observer], max_distance: Option<f64>, mode: Mode) -> Result<Vec<f64>, Error> {
        if mode == Mode::Fast {
            return Err(Error::ModeUnsupported);
        }
        let opts = Options {
            max_distance,
            curvature: self.earth.curvature,
            refraction: self.earth.refraction,
            earth_radius: self.earth.radius,
            ..Options::default()
        };
        check_options(&opts)?;
        self.checked(&[])?;
        if let Some(index) = watchers.iter().position(|w| out_of_range(w.height)) {
            return Err(Error::Observer { index, error: Box::new(Error::InvalidHeight) });
        }
        bilinear::hiding::hiding_height(&self.grid(), watchers, &opts)
    }

    /// Do `a` and `b` see each other? Exact only, for now ([`Error::ModeUnsupported`]).
    pub fn line_of_sight(&self, a: Observer, b: Observer, mode: Mode) -> Result<bool, Error> {
        Ok(self.lines_of_sight(&[(a, b)], mode)?[0])
    }

    /// [`Terrain::line_of_sight`] for many pairs, in parallel.
    pub fn lines_of_sight(&self, pairs: &[(Observer, Observer)], mode: Mode) -> Result<Vec<bool>, Error> {
        exact_only(mode)?;
        self.pairs(pairs)?;
        intervisible(&self.grid(), &points(pairs), &self.los())
    }

    /// The worst clearance of each link through its first Fresnel zone, as
    /// [`fresnel_clearance`](crate::fresnel_clearance). Exact only.
    pub fn fresnel_clearance(&self, links: &[(Observer, Observer)], frequency: f64, mode: Mode) -> Result<Vec<Clearance>, Error> {
        exact_only(mode)?;
        self.pairs(links)?;
        fresnel_clearance(&self.grid(), &points(links), frequency, &self.los())
    }

    /// From which cells can an eye `observer_height` above the surface see `target`? Exact only.
    pub fn reverse_viewshed(&self, target: Observer, observer_height: f64, max_distance: Option<f64>, mode: Mode) -> Result<Vec<bool>, Error> {
        exact_only(mode)?;
        self.checked(&[target.height, observer_height])?;
        let opts = Options { observer_height, max_distance, ..self.view(target.height) };
        reverse_viewshed(&self.grid(), target.x, target.y, &opts)
    }

    /// Per cell, how many of `observers` see it. `progress(done, total)` can stop the run by
    /// returning false ([`Error::Cancelled`]). Exact only.
    pub fn cumulative(&self, observers: &[Observer], range: Range, mode: Mode, progress: &Progress) -> Result<Vec<u32>, Error> {
        exact_only(mode)?;
        self.checked(&[range.target_height])?;
        for (index, o) in observers.iter().enumerate() {
            heights(&[o.height]).map_err(|e| Error::Observer { index, error: Box::new(e) })?;
        }
        let obs: Vec<Point> = observers.iter().map(|&o| point(o)).collect();
        cumulative_with_progress(&self.grid(), &obs, &self.ranged(range), progress)
    }

    /// Per cell, how many of `targets` an eye `observer_height` above the surface there sees: the
    /// sum of their reverse viewsheds. Exact only.
    pub fn ztv(&self, targets: &[Observer], observer_height: f64, max_distance: Option<f64>, mode: Mode, progress: &Progress) -> Result<Vec<u32>, Error> {
        // a sightline blocks the same both ways: one viewshed down from each target
        self.cumulative(targets, Range { target_height: observer_height, max_distance, min_distance: 0.0 }, mode, progress)
    }

    /// Per cell, the fraction of the observers on every `stride`-th cell with data that see it
    /// (NaN: no data), and how many observers there are. Exact only.
    pub fn visibility_index(&self, stride: usize, height: f64, range: Range, mode: Mode, progress: &Progress) -> Result<(Vec<f64>, usize), Error> {
        exact_only(mode)?;
        self.checked(&[height, range.target_height])?;
        let opts = Options { observer_height: height, ..self.ranged(range) };
        visibility_index_with_progress(&self.grid(), stride, &opts, progress)
    }

    /// Which cells are lit by `sun`, `target_height` above their surface? Exact only.
    pub fn shadow(&self, sun: Sun, target_height: f64, mode: Mode) -> Result<Vec<bool>, Error> {
        exact_only(mode)?;
        self.checked(&[target_height])?;
        shadow(&self.grid(), sun, &self.lit(target_height))
    }

    /// Per cell, the sum of the weights of the suns that light it (see [`sun_samples`](crate::sun_samples)).
    /// Exact only.
    pub fn sun_hours(&self, suns: &[(Sun, f64)], target_height: f64, mode: Mode) -> Result<Vec<f64>, Error> {
        exact_only(mode)?;
        self.checked(&[target_height])?;
        sun_hours(&self.grid(), suns, &self.lit(target_height))
    }

    /// Per cell, the horizon's elevation in degrees towards an azimuth (clockwise from grid north),
    /// as [`horizon_map`](crate::horizon_map). Exact only.
    pub fn horizon(&self, azimuth_deg: f64, target_height: f64, max_distance: Option<f64>, mode: Mode) -> Result<Vec<f64>, Error> {
        exact_only(mode)?;
        let Earth { curvature, refraction, radius } = self.earth;
        self.checked(&[target_height])?;
        horizon_map(&self.grid(), azimuth_deg, &HorizonOptions { target_height, curvature, refraction, earth_radius: radius, max_distance })
    }

    /// Per cell, the fraction of the sky in view, from exact horizons in `azimuths` directions.
    /// Exact only.
    pub fn sky_view_factor(&self, kind: SkyViewFactor, azimuths: usize, target_height: f64, max_distance: Option<f64>, mode: Mode) -> Result<Vec<f64>, Error> {
        exact_only(mode)?;
        let Earth { curvature, refraction, radius } = self.earth;
        self.checked(&[target_height])?;
        sky_view_factor(&self.grid(), kind, &SkyOptions { azimuths, max_distance, target_height, curvature, refraction, earth_radius: radius })
    }

    /// Per cell, the terrain openness in degrees, always without earth curvature. Exact only.
    pub fn openness(&self, kind: Openness, azimuths: usize, max_distance: Option<f64>, mode: Mode) -> Result<Vec<f64>, Error> {
        exact_only(mode)?;
        openness(&self.grid(), kind, &OpennessOptions { azimuths, max_distance })
    }

    /// The curvature drop across the raster's diagonal, at most MAX_HEIGHT (the exact bounds
    /// assume it); also the heights.
    fn checked(&self, h: &[f64]) -> Result<(), Error> {
        let Earth { curvature, refraction, radius } = self.earth;
        if curvature {
            let res = self.transform[1].abs();
            let d2 = ((self.rows * self.rows + self.cols * self.cols) as f64) * res * res;
            let drop = (1.0 - refraction) / (2.0 * radius);
            // (a drop that isn't finite keeps its own error, InvalidCurvature)
            if drop.is_finite() && !(drop.abs() * d2 <= MAX_HEIGHT) {
                return Err(Error::CurvatureOutOfRange);
            }
        }
        heights(h)
    }

    /// Pair heights out of range; NaN and negative ones keep the functions' own check.
    fn pairs(&self, pairs: &[(Observer, Observer)]) -> Result<(), Error> {
        self.checked(&[])?;
        match pairs.iter().position(|(a, b)| out_of_range(a.height) || out_of_range(b.height)) {
            Some(pair) => Err(Error::InvalidPointHeight { pair }),
            None => Ok(()),
        }
    }

    fn los(&self) -> LosOptions {
        LosOptions { curvature: self.earth.curvature, refraction: self.earth.refraction, earth_radius: self.earth.radius }
    }

    fn lit(&self, target_height: f64) -> ShadowOptions {
        ShadowOptions { target_height, curvature: self.earth.curvature, refraction: self.earth.refraction, earth_radius: self.earth.radius }
    }

    fn view(&self, target_height: f64) -> Options {
        Options {
            target_height,
            curvature: self.earth.curvature,
            refraction: self.earth.refraction,
            earth_radius: self.earth.radius,
            ..Options::default()
        }
    }

    fn ranged(&self, r: Range) -> Options {
        Options { max_distance: r.max_distance, min_distance: r.min_distance, ..self.view(r.target_height) }
    }
}

/// A progress callback: `(done, total)`, false to stop.
pub type Progress<'a> = dyn Fn(usize, usize) -> bool + Sync + 'a;

/// What observers look for: targets this high above every cell, between two distances.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Range {
    pub target_height: f64,
    pub min_distance: f64,
    pub max_distance: Option<f64>,
}

fn exact_only(mode: Mode) -> Result<(), Error> {
    if mode == Mode::Exact { Ok(()) } else { Err(Error::ModeUnsupported) }
}

fn heights(h: &[f64]) -> Result<(), Error> {
    if h.iter().all(|&h| (0.0..=MAX_HEIGHT).contains(&h) && !out_of_range(h)) { Ok(()) } else { Err(Error::InvalidHeight) }
}

fn point(o: Observer) -> Point {
    Point { x: o.x, y: o.y, height: o.height }
}

fn points(pairs: &[(Observer, Observer)]) -> Vec<(Point, Point)> {
    pairs.iter().map(|&(a, b)| (point(a), point(b))).collect()
}

/// A viewshed to compute (see [`Terrain::viewshed`]).
#[derive(Debug, Clone)]
pub struct Viewshed<'a> {
    terrain: &'a Terrain,
    x: f64,
    y: f64,
    opts: Options,
    mode: Mode,
}

impl Viewshed<'_> {
    /// Height above each cell's surface that has to be seen (default 0).
    pub fn target_height(mut self, height: f64) -> Self {
        self.opts.target_height = height;
        self
    }
    /// Cells farther than this are not visible.
    pub fn max_distance(mut self, distance: f64) -> Self {
        self.opts.max_distance = Some(distance);
        self
    }
    /// Cells nearer than this are not visible.
    pub fn min_distance(mut self, distance: f64) -> Self {
        self.opts.min_distance = distance;
        self
    }
    /// Only the sector from `start` clockwise to `end`, degrees from grid north.
    pub fn azimuth(mut self, start: f64, end: f64) -> Self {
        self.opts.azimuth = Some((start, end));
        self
    }
    /// Only targets seen `low` to `high` degrees above the horizontal.
    pub fn elevation(mut self, low: f64, high: f64) -> Self {
        self.opts.elevation = Some((low, high));
        self
    }
    /// [`Mode::Exact`] unless set.
    pub fn mode(mut self, mode: Mode) -> Self {
        self.mode = mode;
        self
    }
    /// Row by row, the terrain's shape.
    pub fn run(self) -> Result<Vec<bool>, Error> {
        let grid = self.terrain.grid();
        self.terrain.checked(&[self.opts.observer_height, self.opts.target_height])?;
        check_options(&self.opts)?;
        limits::validate(&self.opts)?;
        match self.mode {
            Mode::Exact => viewshed(&grid, self.x, self.y, &self.opts),
            Mode::Fast => bilinear::viewshed_fast(&grid, self.x, self.y, &self.opts),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Eye and target heights over 1e7, and an earth whose curvature drops more than 1e7 across
    /// the raster, are past what the exact bounds assume: refused by every method.
    #[test]
    fn eye_target_and_earth_limits_are_enforced() {
        let gt = [0.0, 1.0, 0.0, 8.0, 0.0, -1.0];
        let t = Terrain::new(&[0.0; 64], 8, 8, gt).unwrap();
        let ok = 1e7;
        let at = |h| Observer::at(2.5, 2.5).height(h);
        let far = |h| Observer::at(6.5, 5.5).height(h);
        let none = |_: usize, _: usize| true;
        for big in [1e7 * (1.0 + f64::EPSILON), 1e-300, 5e-324] {
            assert!(t.viewshed(at(ok)).target_height(ok).run().is_ok());
            assert_eq!(t.viewshed(at(big)).run(), Err(Error::InvalidHeight));
            assert_eq!(t.viewshed(at(1.6)).target_height(big).run(), Err(Error::InvalidHeight));
            assert_eq!(t.reverse_viewshed(at(1.6), big, None, Mode::Exact), Err(Error::InvalidHeight));
            assert_eq!(t.cumulative(&[at(1.6), at(big)], Range::default(), Mode::Exact, &none), Err(Error::Observer { index: 1, error: Box::new(Error::InvalidHeight) }));
            assert_eq!(t.visibility_index(1, big, Range::default(), Mode::Exact, &none), Err(Error::InvalidHeight));
            assert_eq!(t.hiding_height(&[at(1.6), at(big)], None, Mode::Exact), Err(Error::Observer { index: 1, error: Box::new(Error::InvalidHeight) }));
            assert!(t.line_of_sight(at(ok), far(ok), Mode::Exact).is_ok());
            assert_eq!(t.lines_of_sight(&[(at(1.0), far(1.0)), (at(1.0), far(big))], Mode::Exact), Err(Error::InvalidPointHeight { pair: 1 }));
            assert_eq!(t.fresnel_clearance(&[(at(big), far(1.0))], 1e9, Mode::Exact).err(), Some(Error::InvalidPointHeight { pair: 0 }));
            assert_eq!(t.shadow(Sun { azimuth_deg: 40.0, elevation_deg: 30.0 }, big, Mode::Exact).err(), Some(Error::InvalidHeight));
            assert_eq!(t.horizon(30.0, big, None, Mode::Exact).err(), Some(Error::InvalidHeight));
        }
        // the curvature drop across the raster's diagonal, (1 - k) d^2 / 2R, at most 1e7
        let d2 = 2.0 * 64.0; // (8 cells)^2 * 2, res 1
        let radius = |r: f64| t.clone().with_earth(Earth { curvature: true, refraction: 0.0, radius: r });
        let edge = d2 / 2.0 / 1e7;
        assert!(radius(edge).viewshed(at(1.6)).run().is_ok());
        let tiny = radius(edge * (1.0 - 4.0 * f64::EPSILON));
        assert_eq!(tiny.viewshed(at(1.6)).run(), Err(Error::CurvatureOutOfRange));
        assert_eq!(tiny.line_of_sight(at(1.0), far(1.0), Mode::Exact), Err(Error::CurvatureOutOfRange));
        assert_eq!(tiny.shadow(Sun { azimuth_deg: 40.0, elevation_deg: 30.0 }, 0.0, Mode::Exact).err(), Some(Error::CurvatureOutOfRange));
        assert_eq!(tiny.horizon(30.0, 0.0, None, Mode::Exact).err(), Some(Error::CurvatureOutOfRange));
        assert_eq!(tiny.hiding_height(&[at(1.6)], None, Mode::Exact).err(), Some(Error::CurvatureOutOfRange));
        let flat = t.clone().with_earth(Earth { curvature: false, refraction: 0.0, radius: 1e-300 });
        assert!(flat.viewshed(at(1.6)).run().is_ok());
    }

    /// The exact bounds assume sides <= 100,000 cells, |height| <= 1e7 and a cell size in
    /// 1e-6 ..= 1e6: accepted at those limits, refused just past them.
    #[test]
    fn the_model_limits_are_enforced() {
        let gt = |res: f64| [0.0, res, 0.0, 0.0, 0.0, -res];
        assert!(Terrain::new(&vec![0.0; 100_000], 1, 100_000, gt(1.0)).is_ok());
        assert!(Terrain::new(&vec![0.0; 100_000], 100_000, 1, gt(1.0)).is_ok());
        assert_eq!(Terrain::new(&vec![0.0; 100_001], 1, 100_001, gt(1.0)).err(), Some(Error::RasterTooLarge { rows: 1, cols: 100_001 }));
        assert_eq!(Terrain::new(&vec![0.0; 100_001], 100_001, 1, gt(1.0)).err(), Some(Error::RasterTooLarge { rows: 100_001, cols: 1 }));
        let mut z = vec![1e7, -1e7, f64::NAN, 0.0];
        assert!(Terrain::new(&z, 2, 2, gt(1.0)).is_ok());
        for ok in [1e-200, -1e-200, -0.0] {
            z[3] = ok;
            assert!(Terrain::new(&z, 2, 2, gt(1.0)).is_ok(), "{ok}");
        }
        for bad in [1e7 * (1.0 + f64::EPSILON), -1.5e7, 1e300, 1e-201, -1e-300, 5e-324, f64::MIN_POSITIVE / 2.0] {
            z[3] = bad;
            assert_eq!(Terrain::new(&z, 2, 2, gt(1.0)).err(), Some(Error::HeightOutOfRange { row: 1, col: 1 }), "{bad}");
        }
        let z = [0.0; 4];
        for res in [1e-6, 1e6, 30.0, 1.0 / 3600.0] {
            assert!(Terrain::new(&z, 2, 2, gt(res)).is_ok(), "{res}");
        }
        for res in [1e-6 * (1.0 - f64::EPSILON), 1e-7, 1e6 * (1.0 + f64::EPSILON), 1e9] {
            assert_eq!(Terrain::new(&z, 2, 2, gt(res)).err(), Some(Error::CellSizeOutOfRange), "{res}");
        }
        // the plain functions keep their own rules
        assert!(Grid::new(&[1e9; 4], 2, 2, gt(1e7)).is_ok());
    }

    #[test]
    fn exact_is_the_default_and_f32_works() {
        let z: Vec<f32> = (0..30 * 40).map(|i| ((i * i * 7) % 11) as f32).collect();
        let t = Terrain::new(&z, 30, 40, [0.0, 2.0, 0.0, 60.0, 0.0, -2.0]).unwrap();
        let wide: Vec<f64> = z.iter().map(|&v| v as f64).collect();
        let g = Grid::new(&wide, 30, 40, [0.0, 2.0, 0.0, 60.0, 0.0, -2.0]).unwrap();
        let o = Options { observer_height: 4.0, ..Options::default() };
        assert_eq!(t.viewshed(Observer::at(33.3, 21.0).height(4.0)).run(), viewshed(&g, 33.3, 21.0, &o));
    }

    #[test]
    fn a_missing_mode_is_an_error() {
        let t = Terrain::new(&[0.0f64; 25], 5, 5, [0.0, 1.0, 0.0, 5.0, 0.0, -1.0]).unwrap();
        let (a, b) = (Observer::at(1.5, 1.5), Observer::at(3.5, 3.5));
        assert_eq!(t.line_of_sight(a, b, Mode::Exact), Ok(true));
        assert_eq!(t.line_of_sight(a, b, Mode::Fast), Err(Error::ModeUnsupported));
    }

    #[test]
    fn bad_heights_are_errors() {
        let t = Terrain::new(&[0.0f64; 25], 5, 5, [0.0, 1.0, 0.0, 5.0, 0.0, -1.0]).unwrap();
        let go: &Progress = &|_, _| true;
        let sun = Sun { azimuth_deg: 90.0, elevation_deg: 10.0 };
        for bad in [-1.0, f64::NAN, f64::INFINITY] {
            let (o, r) = (Observer::at(2.5, 2.5), Range { target_height: bad, ..Range::default() });
            let e = Error::InvalidHeight;
            assert_eq!(t.viewshed(o.height(bad)).run().err(), Some(e.clone()));
            assert_eq!(t.viewshed(o).target_height(bad).run().err(), Some(e.clone()));
            assert_eq!(t.viewshed(o).target_height(bad).mode(Mode::Fast).run().err(), Some(e.clone()));
            assert_eq!(t.reverse_viewshed(o.height(bad), 1.0, None, Mode::Exact).err(), Some(e.clone()));
            assert_eq!(t.reverse_viewshed(o, bad, None, Mode::Exact).err(), Some(e.clone()));
            assert_eq!(t.cumulative(&[o], r, Mode::Exact, go).err(), Some(e.clone()));
            let second = Error::Observer { index: 1, error: Box::new(e.clone()) };
            assert_eq!(t.cumulative(&[o, o.height(bad)], Range::default(), Mode::Exact, go).err(), Some(second.clone()));
            assert_eq!(t.ztv(&[o, o.height(bad)], 1.0, None, Mode::Exact, go).err(), Some(second));
            assert_eq!(t.ztv(&[o], bad, None, Mode::Exact, go).err(), Some(e.clone()));
            assert_eq!(t.visibility_index(2, bad, Range::default(), Mode::Exact, go).err(), Some(e.clone()));
            assert_eq!(t.visibility_index(2, 1.0, r, Mode::Exact, go).err(), Some(e.clone()));
            assert_eq!(t.shadow(sun, bad, Mode::Exact).err(), Some(e.clone()));
            assert_eq!(t.sun_hours(&[(sun, 1.0)], bad, Mode::Exact).err(), Some(e.clone()));
            assert_eq!(t.horizon(90.0, bad, None, Mode::Exact).err(), Some(e.clone()));
            assert_eq!(t.sky_view_factor(SkyViewFactor::VisibleSky, 4, bad, None, Mode::Exact).err(), Some(e));
        }
        assert!(t.hiding_height(&[Observer::at(2.5, 2.5).height(f64::INFINITY)], None, Mode::Exact).is_err());
    }
}
