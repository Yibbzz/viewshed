//! [`Terrain`]: a raster and the earth it lies on, and the questions to ask of it. Everything here
//! is on the bilinear surface.

use crate::{bilinear, check_options, intervisible, limits, viewshed, Error, Grid, LosOptions, Options, Point, Surface, MEAN_EARTH_RADIUS};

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
    /// geotransform. The same checks as [`Grid::new`].
    pub fn new<T: Copy + Into<f64>>(heights: &[T], rows: usize, cols: usize, transform: [f64; 6]) -> Result<Self, Error> {
        let z: Vec<f64> = heights.iter().map(|&v| v.into()).collect();
        Grid::new(&z, rows, cols, transform)?;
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
            surface: Surface::Bilinear,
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
            surface: Surface::Bilinear,
            curvature: self.earth.curvature,
            refraction: self.earth.refraction,
            earth_radius: self.earth.radius,
            ..Options::default()
        };
        check_options(&opts)?;
        bilinear::hiding::hiding_height(&self.grid(), watchers, &opts)
    }

    /// Do `a` and `b` see each other? Exact only, for now ([`Error::ModeUnsupported`]).
    pub fn line_of_sight(&self, a: Observer, b: Observer, mode: Mode) -> Result<bool, Error> {
        if mode == Mode::Fast {
            return Err(Error::ModeUnsupported);
        }
        let opts = LosOptions { curvature: self.earth.curvature, refraction: self.earth.refraction, earth_radius: self.earth.radius };
        let p = |o: Observer| Point { x: o.x, y: o.y, height: o.height };
        Ok(intervisible(&self.grid(), &[(p(a), p(b))], &opts)?[0])
    }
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

    #[test]
    fn exact_is_the_default_and_f32_works() {
        let z: Vec<f32> = (0..30 * 40).map(|i| ((i * i * 7) % 11) as f32).collect();
        let t = Terrain::new(&z, 30, 40, [0.0, 2.0, 0.0, 60.0, 0.0, -2.0]).unwrap();
        let wide: Vec<f64> = z.iter().map(|&v| v as f64).collect();
        let g = Grid::new(&wide, 30, 40, [0.0, 2.0, 0.0, 60.0, 0.0, -2.0]).unwrap();
        let o = Options { observer_height: 4.0, surface: Surface::Bilinear, ..Options::default() };
        assert_eq!(t.viewshed(Observer::at(33.3, 21.0).height(4.0)).run(), viewshed(&g, 33.3, 21.0, &o));
    }

    #[test]
    fn a_missing_mode_is_an_error() {
        let t = Terrain::new(&[0.0f64; 25], 5, 5, [0.0, 1.0, 0.0, 5.0, 0.0, -1.0]).unwrap();
        let (a, b) = (Observer::at(1.5, 1.5), Observer::at(3.5, 3.5));
        assert_eq!(t.line_of_sight(a, b, Mode::Exact), Ok(true));
        assert_eq!(t.line_of_sight(a, b, Mode::Fast), Err(Error::ModeUnsupported));
    }
}
