//! Python bindings for the `viewshed` crate. maturin builds this into the
//! `viewshed._viewshed` extension module; `python/viewshed/__init__.py` is the
//! public API (argument checks and defaults live there).
//!
//! Every call borrows the NumPy array without copying (it must be C-contiguous
//! float64; the Python layer makes sure) and releases the GIL while it computes.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, RecvTimeoutError};
use std::time::Duration;

use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use ::viewshed as vs;
use vs::{Grid, HorizonOptions, LosOptions, Openness, OpennessOptions, Options, Point, ShadowOptions, SkyOptions, SkyViewFactor, Sun, Surface, ZtvMethod, ZtvOptions, ZtvTarget};

fn value_error(e: vs::Error) -> PyErr {
    PyValueError::new_err(e.to_string())
}

fn surface(name: &str) -> PyResult<Surface> {
    match name {
        "rviewshed" => Ok(Surface::RViewshed),
        "bilinear" => Ok(Surface::Bilinear),
        _ => Err(PyValueError::new_err(format!("unknown surface {name:?}: use 'rviewshed' or 'bilinear'"))),
    }
}

pyo3::create_exception!(viewshed, Cancelled, PyRuntimeError, "A progress callback returned False.");

/// How long Ctrl-C can go unnoticed while nothing else wakes the calling thread.
const SIGNAL_POLL: Duration = Duration::from_millis(50);

/// Run `job` (a many-observers computation, given a Rust progress callback) without the GIL,
/// on a thread of its own, while this thread makes the Python calls: `progress(done, total)`
/// and the signal checks (Python runs signal handlers on its main thread only, so Ctrl-C
/// works when that is the caller). Everything Python happens on the calling thread, where
/// an exception can propagate, and no thread of the pool ever waits for the GIL, so there is
/// nothing to deadlock: a callback may call any function of this package, or start threads.
/// If the callback returns False or raises, or a signal handler raises, the job is told to
/// stop and waited for (the observers in flight finish), and that is what is raised. The
/// callback gets the newest count each time, so it can skip values and never delays the job.
fn run_with_progress<T: Send>(
    py: Python<'_>,
    progress: Option<Bound<'_, PyAny>>,
    job: impl FnOnce(&(dyn Fn(usize, usize) -> bool + Sync)) -> Result<T, vs::Error> + Send,
) -> PyResult<T> {
    let progress: Option<Py<PyAny>> = progress.map(Bound::unbind);
    py.detach(move || {
        let stop = AtomicBool::new(false);
        let (tx, rx) = channel();
        std::thread::scope(|s| {
            let stop = &stop;
            let job = s.spawn(move || {
                // tx is dropped with this closure: the receiver below then ends
                job(&move |done, total| {
                    let _ = tx.send((done, total));
                    !stop.load(Ordering::SeqCst)
                })
            });
            let mut raised: Option<PyErr> = None;
            loop {
                let newest = match rx.recv_timeout(SIGNAL_POLL) {
                    Ok(first) => Some(rx.try_iter().last().unwrap_or(first)),
                    Err(RecvTimeoutError::Timeout) => None,
                    Err(RecvTimeoutError::Disconnected) => break,
                };
                if raised.is_some() {
                    continue; // only waiting for the job to stop
                }
                let called = Python::attach(|py| {
                    py.check_signals()?;
                    if let (Some((done, total)), Some(f)) = (newest, &progress) {
                        let answer = f.bind(py).call1((done, total))?;
                        if matches!(answer.extract::<bool>(), Ok(false)) {
                            return Err(Cancelled::new_err("cancelled by the progress callback"));
                        }
                    }
                    Ok(())
                });
                if let Err(e) = called {
                    raised = Some(e);
                    stop.store(true, Ordering::SeqCst);
                }
            }
            let result = job.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic));
            match raised {
                Some(e) => Err(e),
                None => result.map_err(value_error),
            }
        })
    })
}

/// Visible mask (bool, the DEM's shape) from one observer.
#[pyfunction(name = "viewshed")]
#[allow(clippy::too_many_arguments)]
fn viewshed_py<'py>(
    py: Python<'py>,
    dem: PyReadonlyArray2<'py, f64>,
    transform: [f64; 6],
    x: f64,
    y: f64,
    observer_height: f64,
    target_height: f64,
    max_distance: Option<f64>,
    curvature: bool,
    refraction: f64,
    earth_radius: f64,
    surface_name: &str,
    min_distance: f64,
    azimuth: Option<(f64, f64)>,
    elevation: Option<(f64, f64)>,
) -> PyResult<Bound<'py, PyAny>> {
    let opts = Options {
        observer_height,
        target_height,
        max_distance,
        min_distance,
        azimuth,
        elevation,
        surface: surface(surface_name)?,
        curvature,
        refraction,
        earth_radius,
    };
    mask(py, dem, transform, x, y, &opts, vs::viewshed)
}

/// Cells (bool, the DEM's shape) from which the target at (x, y) is visible.
#[pyfunction(name = "reverse_viewshed")]
#[allow(clippy::too_many_arguments)]
fn reverse_viewshed_py<'py>(
    py: Python<'py>,
    dem: PyReadonlyArray2<'py, f64>,
    transform: [f64; 6],
    x: f64,
    y: f64,
    observer_height: f64,
    target_height: f64,
    max_distance: Option<f64>,
    curvature: bool,
    refraction: f64,
    earth_radius: f64,
    surface_name: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let opts = Options {
        observer_height,
        target_height,
        max_distance,
        surface: surface(surface_name)?,
        curvature,
        refraction,
        earth_radius,
        ..Options::default()
    };
    mask(py, dem, transform, x, y, &opts, vs::reverse_viewshed)
}

type MaskFn = fn(&Grid, f64, f64, &Options) -> Result<Vec<bool>, vs::Error>;

fn mask<'py>(
    py: Python<'py>,
    dem: PyReadonlyArray2<'py, f64>,
    transform: [f64; 6],
    x: f64,
    y: f64,
    opts: &Options,
    f: MaskFn,
) -> PyResult<Bound<'py, PyAny>> {
    let (rows, cols) = (dem.shape()[0], dem.shape()[1]);
    let z = dem.as_slice()?;
    let seen = py
        .detach(|| {
            let grid = Grid::new(z, rows, cols, transform)?;
            f(&grid, x, y, opts)
        })
        .map_err(value_error)?;
    Ok(PyArray1::from_vec(py, seen).reshape([rows, cols])?.into_any())
}

/// For every cell, how many targets (x, y, height) are visible (uint32, the DEM's shape).
#[pyfunction(name = "ztv")]
#[allow(clippy::too_many_arguments)]
fn ztv_py<'py>(
    py: Python<'py>,
    dem: PyReadonlyArray2<'py, f64>,
    transform: [f64; 6],
    targets: Vec<(f64, f64, f64)>,
    observer_height: f64,
    max_distance: Option<f64>,
    method: &str,
    curvature: bool,
    refraction: f64,
    earth_radius: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let (rows, cols) = (dem.shape()[0], dem.shape()[1]);
    let z = dem.as_slice()?;
    let method = match method {
        "forward" => ZtvMethod::Forward,
        "reciprocal" => ZtvMethod::Reciprocal,
        _ => return Err(PyValueError::new_err(format!("unknown method {method:?}: use 'forward' or 'reciprocal'"))),
    };
    let targets: Vec<ZtvTarget> = targets.into_iter().map(|(x, y, height)| ZtvTarget { x, y, height }).collect();
    let opts = ZtvOptions { observer_height, max_distance, method, curvature, refraction, earth_radius };
    let counts = py
        .detach(|| {
            let grid = Grid::new(z, rows, cols, transform)?;
            vs::ztv(&grid, &targets, &opts)
        })
        .map_err(value_error)?;
    Ok(PyArray1::from_vec(py, counts).reshape([rows, cols])?.into_any())
}

/// Lit mask (bool, the DEM's shape) for a sun at (azimuth, elevation) degrees.
#[pyfunction(name = "shadow")]
#[allow(clippy::too_many_arguments)]
fn shadow_py<'py>(
    py: Python<'py>,
    dem: PyReadonlyArray2<'py, f64>,
    transform: [f64; 6],
    azimuth: f64,
    elevation: f64,
    target_height: f64,
    curvature: bool,
    refraction: f64,
    earth_radius: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let (rows, cols) = (dem.shape()[0], dem.shape()[1]);
    let z = dem.as_slice()?;
    let sun = Sun { azimuth_deg: azimuth, elevation_deg: elevation };
    let opts = ShadowOptions { target_height, curvature, refraction, earth_radius };
    let lit = py
        .detach(|| {
            let grid = Grid::new(z, rows, cols, transform)?;
            vs::shadow(&grid, sun, &opts)
        })
        .map_err(value_error)?;
    Ok(PyArray1::from_vec(py, lit).reshape([rows, cols])?.into_any())
}

/// Hours of direct sun per cell (float64, the DEM's shape; NaN on no-data) for sun
/// positions (grid azimuth, elevation, weight in hours).
#[pyfunction(name = "sun_hours")]
#[allow(clippy::too_many_arguments)]
fn sun_hours_py<'py>(
    py: Python<'py>,
    dem: PyReadonlyArray2<'py, f64>,
    transform: [f64; 6],
    positions: Vec<(f64, f64, f64)>,
    target_height: f64,
    curvature: bool,
    refraction: f64,
    earth_radius: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let (rows, cols) = (dem.shape()[0], dem.shape()[1]);
    let z = dem.as_slice()?;
    let suns: Vec<(Sun, f64)> =
        positions.into_iter().map(|(a, e, w)| (Sun { azimuth_deg: a, elevation_deg: e }, w)).collect();
    let opts = ShadowOptions { target_height, curvature, refraction, earth_radius };
    let hours = py
        .detach(|| {
            let grid = Grid::new(z, rows, cols, transform)?;
            vs::sun_hours(&grid, &suns, &opts)
        })
        .map_err(value_error)?;
    Ok(PyArray1::from_vec(py, hours).reshape([rows, cols])?.into_any())
}

/// (azimuth from true north, apparent elevation, true elevation) in degrees.
#[pyfunction(name = "sun_position")]
fn sun_position_py(lat: f64, lon: f64, unix_seconds: f64) -> PyResult<(f64, f64, f64)> {
    let p = vs::sun_position(lat, lon, unix_seconds).map_err(value_error)?;
    Ok((p.azimuth_deg, p.elevation_deg, p.elevation_true_deg))
}

/// Midpoint samples between two times: (grid azimuth, apparent elevation, weight in hours),
/// sun-down samples left out.
#[pyfunction(name = "sun_samples")]
fn sun_samples_py(lat: f64, lon: f64, start: f64, end: f64, step: f64, convergence: f64) -> PyResult<Vec<(f64, f64, f64)>> {
    let s = vs::sun_samples(lat, lon, start, end, step, convergence).map_err(value_error)?;
    Ok(s.into_iter().map(|(sun, w)| (sun.azimuth_deg, sun.elevation_deg, w)).collect())
}

type PyPair = ((f64, f64, f64), (f64, f64, f64));

/// Intervisibility (bool per pair) of point pairs ((x, y, h), (x, y, h)), exact.
#[pyfunction(name = "intervisible")]
fn intervisible_py<'py>(
    py: Python<'py>,
    dem: PyReadonlyArray2<'py, f64>,
    transform: [f64; 6],
    pairs: Vec<PyPair>,
    curvature: bool,
    refraction: f64,
    earth_radius: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let (rows, cols) = (dem.shape()[0], dem.shape()[1]);
    let z = dem.as_slice()?;
    let pts: Vec<(Point, Point)> = pairs
        .into_iter()
        .map(|((ax, ay, ah), (bx, by, bh))| (Point { x: ax, y: ay, height: ah }, Point { x: bx, y: by, height: bh }))
        .collect();
    let opts = LosOptions { curvature, refraction, earth_radius };
    let seen = py
        .detach(|| {
            let grid = Grid::new(z, rows, cols, transform)?;
            vs::intervisible(&grid, &pts, &opts)
        })
        .map_err(value_error)?;
    Ok(PyArray1::from_vec(py, seen).into_any())
}

/// Fresnel clearance of point pairs: (worst ratio, t of the worst point) arrays.
#[pyfunction(name = "fresnel_clearance")]
#[allow(clippy::too_many_arguments)]
fn fresnel_clearance_py<'py>(
    py: Python<'py>,
    dem: PyReadonlyArray2<'py, f64>,
    transform: [f64; 6],
    pairs: Vec<PyPair>,
    frequency: f64,
    curvature: bool,
    refraction: f64,
    earth_radius: f64,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let (rows, cols) = (dem.shape()[0], dem.shape()[1]);
    let z = dem.as_slice()?;
    let pts: Vec<(Point, Point)> = pairs
        .into_iter()
        .map(|((ax, ay, ah), (bx, by, bh))| (Point { x: ax, y: ay, height: ah }, Point { x: bx, y: by, height: bh }))
        .collect();
    let opts = LosOptions { curvature, refraction, earth_radius };
    let out = py
        .detach(|| {
            let grid = Grid::new(z, rows, cols, transform)?;
            vs::fresnel_clearance(&grid, &pts, frequency, &opts)
        })
        .map_err(value_error)?;
    let ratio: Vec<f64> = out.iter().map(|c| c.ratio).collect();
    let t: Vec<f64> = out.iter().map(|c| c.t).collect();
    Ok((PyArray1::from_vec(py, ratio).into_any(), PyArray1::from_vec(py, t).into_any()))
}

/// How many of the observers (x, y, eye height) see each cell (uint32, the DEM's shape).
#[pyfunction(name = "cumulative")]
#[allow(clippy::too_many_arguments)]
fn cumulative_py<'py>(
    py: Python<'py>,
    dem: PyReadonlyArray2<'py, f64>,
    transform: [f64; 6],
    observers: Vec<(f64, f64, f64)>,
    target_height: f64,
    max_distance: Option<f64>,
    curvature: bool,
    refraction: f64,
    earth_radius: f64,
    surface_name: &str,
    min_distance: f64,
    progress: Option<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let (rows, cols) = (dem.shape()[0], dem.shape()[1]);
    let z = dem.as_slice()?;
    let obs: Vec<Point> = observers.into_iter().map(|(x, y, height)| Point { x, y, height }).collect();
    let opts = Options { target_height, max_distance, min_distance, surface: surface(surface_name)?, curvature, refraction, earth_radius, ..Options::default() };
    let counts = run_with_progress(py, progress, |report| {
        let grid = Grid::new(z, rows, cols, transform)?;
        vs::cumulative_with_progress(&grid, &obs, &opts, report)
    })?;
    Ok(PyArray1::from_vec(py, counts).reshape([rows, cols])?.into_any())
}

/// Fraction of the every-stride-th-cell observers that see each cell (float64; NaN on no-data),
/// and the number of observers.
#[pyfunction(name = "visibility_index")]
#[allow(clippy::too_many_arguments)]
fn visibility_index_py<'py>(
    py: Python<'py>,
    dem: PyReadonlyArray2<'py, f64>,
    transform: [f64; 6],
    stride: usize,
    observer_height: f64,
    target_height: f64,
    max_distance: Option<f64>,
    curvature: bool,
    refraction: f64,
    earth_radius: f64,
    surface_name: &str,
    min_distance: f64,
    progress: Option<Bound<'py, PyAny>>,
) -> PyResult<(Bound<'py, PyAny>, usize)> {
    let (rows, cols) = (dem.shape()[0], dem.shape()[1]);
    let z = dem.as_slice()?;
    let opts = Options { observer_height, target_height, max_distance, min_distance, surface: surface(surface_name)?, curvature, refraction, earth_radius, ..Options::default() };
    let (frac, k) = run_with_progress(py, progress, |report| {
        let grid = Grid::new(z, rows, cols, transform)?;
        vs::visibility_index_with_progress(&grid, stride, &opts, report)
    })?;
    Ok((PyArray1::from_vec(py, frac).reshape([rows, cols])?.into_any(), k))
}

/// Horizon elevation angle (degrees, the DEM's shape) towards an azimuth: -90 with nothing
/// ahead, NaN on no-data.
#[pyfunction(name = "horizon_map")]
#[allow(clippy::too_many_arguments)]
fn horizon_map_py<'py>(
    py: Python<'py>,
    dem: PyReadonlyArray2<'py, f64>,
    transform: [f64; 6],
    azimuth: f64,
    target_height: f64,
    curvature: bool,
    refraction: f64,
    earth_radius: f64,
    max_distance: Option<f64>,
) -> PyResult<Bound<'py, PyAny>> {
    let (rows, cols) = (dem.shape()[0], dem.shape()[1]);
    let z = dem.as_slice()?;
    let opts = HorizonOptions { target_height, max_distance, curvature, refraction, earth_radius };
    let h = py
        .detach(|| {
            let grid = Grid::new(z, rows, cols, transform)?;
            vs::horizon_map(&grid, azimuth, &opts)
        })
        .map_err(value_error)?;
    Ok(PyArray1::from_vec(py, h).reshape([rows, cols])?.into_any())
}

/// Sky view factor from exact horizons (0..1; NaN on no-data).
#[pyfunction(name = "sky_view_factor")]
#[allow(clippy::too_many_arguments)]
fn sky_view_factor_py<'py>(
    py: Python<'py>,
    dem: PyReadonlyArray2<'py, f64>,
    transform: [f64; 6],
    kind: &str,
    azimuths: usize,
    max_distance: Option<f64>,
    target_height: f64,
    curvature: bool,
    refraction: f64,
    earth_radius: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let kind = match kind {
        "visible_sky" => SkyViewFactor::VisibleSky,
        "isotropic" => SkyViewFactor::Isotropic,
        _ => return Err(PyValueError::new_err(format!("unknown sky view factor {kind:?}: use 'visible_sky' or 'isotropic'"))),
    };
    let (rows, cols) = (dem.shape()[0], dem.shape()[1]);
    let z = dem.as_slice()?;
    let opts = SkyOptions { azimuths, max_distance, target_height, curvature, refraction, earth_radius };
    let out = py
        .detach(|| {
            let grid = Grid::new(z, rows, cols, transform)?;
            vs::sky_view_factor(&grid, kind, &opts)
        })
        .map_err(value_error)?;
    Ok(PyArray1::from_vec(py, out).reshape([rows, cols])?.into_any())
}

/// Positive or negative terrain openness in degrees (NaN on no-data).
#[pyfunction(name = "openness")]
fn openness_py<'py>(
    py: Python<'py>,
    dem: PyReadonlyArray2<'py, f64>,
    transform: [f64; 6],
    kind: &str,
    azimuths: usize,
    max_distance: Option<f64>,
) -> PyResult<Bound<'py, PyAny>> {
    let kind = match kind {
        "positive" => Openness::Positive,
        "negative" => Openness::Negative,
        _ => return Err(PyValueError::new_err(format!("unknown openness {kind:?}: use 'positive' or 'negative'"))),
    };
    let (rows, cols) = (dem.shape()[0], dem.shape()[1]);
    let z = dem.as_slice()?;
    let opts = OpennessOptions { azimuths, max_distance };
    let out = py
        .detach(|| {
            let grid = Grid::new(z, rows, cols, transform)?;
            vs::openness(&grid, kind, &opts)
        })
        .map_err(value_error)?;
    Ok(PyArray1::from_vec(py, out).reshape([rows, cols])?.into_any())
}

/// Terrain (the Python class `viewshed.Terrain` wraps it).
#[pyclass(name = "Terrain", frozen)]
struct PyTerrain(vs::Terrain, usize, usize);

fn mode(name: &str) -> PyResult<vs::Mode> {
    match name {
        "exact" => Ok(vs::Mode::Exact),
        "fast" => Ok(vs::Mode::Fast),
        _ => Err(PyValueError::new_err(format!("mode must be 'exact' or 'fast', got '{name}'"))),
    }
}

#[pymethods]
impl PyTerrain {
    #[new]
    fn new(dem: PyReadonlyArray2<'_, f64>, transform: [f64; 6], curvature: bool, refraction: f64, earth_radius: f64) -> PyResult<Self> {
        let (rows, cols) = (dem.shape()[0], dem.shape()[1]);
        let t = vs::Terrain::new(dem.as_slice()?, rows, cols, transform).map_err(value_error)?;
        Ok(PyTerrain(t.with_earth(vs::Earth { curvature, refraction, radius: earth_radius }), rows, cols))
    }

    #[allow(clippy::too_many_arguments)]
    fn viewshed<'py>(
        &self,
        py: Python<'py>,
        x: f64,
        y: f64,
        height: f64,
        target_height: f64,
        max_distance: Option<f64>,
        min_distance: f64,
        azimuth: Option<(f64, f64)>,
        elevation: Option<(f64, f64)>,
        mode_name: &str,
    ) -> PyResult<Bound<'py, PyAny>> {
        let mut v = self.0.viewshed(vs::Observer { x, y, height }).target_height(target_height).min_distance(min_distance).mode(mode(mode_name)?);
        if let Some(d) = max_distance {
            v = v.max_distance(d);
        }
        if let Some((a, b)) = azimuth {
            v = v.azimuth(a, b);
        }
        if let Some((a, b)) = elevation {
            v = v.elevation(a, b);
        }
        let seen = py.detach(|| v.run()).map_err(value_error)?;
        Ok(PyArray1::from_vec(py, seen).reshape([self.1, self.2])?.into_any())
    }

    fn hiding_height<'py>(&self, py: Python<'py>, watchers: Vec<(f64, f64, f64)>, max_distance: Option<f64>, mode_name: &str) -> PyResult<Bound<'py, PyAny>> {
        let w: Vec<vs::Observer> = watchers.into_iter().map(|(x, y, height)| vs::Observer { x, y, height }).collect();
        let m = mode(mode_name)?;
        let h = py.detach(|| self.0.hiding_height(&w, max_distance, m)).map_err(value_error)?;
        Ok(PyArray1::from_vec(py, h).reshape([self.1, self.2])?.into_any())
    }

    fn lines_of_sight<'py>(&self, py: Python<'py>, pairs: Vec<PyPair>, mode_name: &str) -> PyResult<Bound<'py, PyAny>> {
        let (m, p) = (mode(mode_name)?, observer_pairs(pairs));
        let seen = py.detach(|| self.0.lines_of_sight(&p, m)).map_err(value_error)?;
        Ok(PyArray1::from_vec(py, seen).into_any())
    }

    fn fresnel_clearance<'py>(&self, py: Python<'py>, pairs: Vec<PyPair>, frequency: f64, mode_name: &str) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
        let (m, p) = (mode(mode_name)?, observer_pairs(pairs));
        let out = py.detach(|| self.0.fresnel_clearance(&p, frequency, m)).map_err(value_error)?;
        let ratio: Vec<f64> = out.iter().map(|c| c.ratio).collect();
        let t: Vec<f64> = out.iter().map(|c| c.t).collect();
        Ok((PyArray1::from_vec(py, ratio).into_any(), PyArray1::from_vec(py, t).into_any()))
    }

    fn reverse_viewshed<'py>(&self, py: Python<'py>, target: (f64, f64, f64), observer_height: f64, max_distance: Option<f64>, mode_name: &str) -> PyResult<Bound<'py, PyAny>> {
        let m = mode(mode_name)?;
        let seen = py.detach(|| self.0.reverse_viewshed(observer(target), observer_height, max_distance, m)).map_err(value_error)?;
        self.raster(py, seen)
    }

    #[allow(clippy::too_many_arguments)]
    fn cumulative<'py>(
        &self,
        py: Python<'py>,
        observers: Vec<(f64, f64, f64)>,
        target_height: f64,
        max_distance: Option<f64>,
        min_distance: f64,
        mode_name: &str,
        progress: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let m = mode(mode_name)?;
        let obs: Vec<vs::Observer> = observers.into_iter().map(observer).collect();
        let range = vs::Range { target_height, min_distance, max_distance };
        let counts = run_with_progress(py, progress, |report| self.0.cumulative(&obs, range, m, report))?;
        self.raster(py, counts)
    }

    fn ztv<'py>(
        &self,
        py: Python<'py>,
        targets: Vec<(f64, f64, f64)>,
        observer_height: f64,
        max_distance: Option<f64>,
        mode_name: &str,
        progress: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let m = mode(mode_name)?;
        let targets: Vec<vs::Observer> = targets.into_iter().map(observer).collect();
        let counts = run_with_progress(py, progress, |report| self.0.ztv(&targets, observer_height, max_distance, m, report))?;
        self.raster(py, counts)
    }

    #[allow(clippy::too_many_arguments)]
    fn visibility_index<'py>(
        &self,
        py: Python<'py>,
        stride: usize,
        height: f64,
        target_height: f64,
        max_distance: Option<f64>,
        min_distance: f64,
        mode_name: &str,
        progress: Option<Bound<'py, PyAny>>,
    ) -> PyResult<(Bound<'py, PyAny>, usize)> {
        let m = mode(mode_name)?;
        let range = vs::Range { target_height, min_distance, max_distance };
        let (frac, k) = run_with_progress(py, progress, |report| self.0.visibility_index(stride, height, range, m, report))?;
        Ok((self.raster(py, frac)?, k))
    }

    fn shadow<'py>(&self, py: Python<'py>, azimuth: f64, elevation: f64, target_height: f64, mode_name: &str) -> PyResult<Bound<'py, PyAny>> {
        let m = mode(mode_name)?;
        let sun = Sun { azimuth_deg: azimuth, elevation_deg: elevation };
        let lit = py.detach(|| self.0.shadow(sun, target_height, m)).map_err(value_error)?;
        self.raster(py, lit)
    }

    fn sun_hours<'py>(&self, py: Python<'py>, positions: Vec<(f64, f64, f64)>, target_height: f64, mode_name: &str) -> PyResult<Bound<'py, PyAny>> {
        let m = mode(mode_name)?;
        let suns: Vec<(Sun, f64)> = positions.into_iter().map(|(a, e, w)| (Sun { azimuth_deg: a, elevation_deg: e }, w)).collect();
        let hours = py.detach(|| self.0.sun_hours(&suns, target_height, m)).map_err(value_error)?;
        self.raster(py, hours)
    }

    fn horizon<'py>(&self, py: Python<'py>, azimuth: f64, target_height: f64, max_distance: Option<f64>, mode_name: &str) -> PyResult<Bound<'py, PyAny>> {
        let m = mode(mode_name)?;
        let h = py.detach(|| self.0.horizon(azimuth, target_height, max_distance, m)).map_err(value_error)?;
        self.raster(py, h)
    }

    fn sky_view_factor<'py>(&self, py: Python<'py>, kind: &str, azimuths: usize, target_height: f64, max_distance: Option<f64>, mode_name: &str) -> PyResult<Bound<'py, PyAny>> {
        let m = mode(mode_name)?;
        let kind = match kind {
            "visible_sky" => SkyViewFactor::VisibleSky,
            "isotropic" => SkyViewFactor::Isotropic,
            _ => return Err(PyValueError::new_err(format!("unknown sky view factor {kind:?}: use 'visible_sky' or 'isotropic'"))),
        };
        let f = py.detach(|| self.0.sky_view_factor(kind, azimuths, target_height, max_distance, m)).map_err(value_error)?;
        self.raster(py, f)
    }

    fn openness<'py>(&self, py: Python<'py>, kind: &str, azimuths: usize, max_distance: Option<f64>, mode_name: &str) -> PyResult<Bound<'py, PyAny>> {
        let m = mode(mode_name)?;
        let kind = match kind {
            "positive" => Openness::Positive,
            "negative" => Openness::Negative,
            _ => return Err(PyValueError::new_err(format!("unknown openness {kind:?}: use 'positive' or 'negative'"))),
        };
        let o = py.detach(|| self.0.openness(kind, azimuths, max_distance, m)).map_err(value_error)?;
        self.raster(py, o)
    }
}

impl PyTerrain {
    fn raster<'py, T: numpy::Element>(&self, py: Python<'py>, v: Vec<T>) -> PyResult<Bound<'py, PyAny>> {
        Ok(PyArray1::from_vec(py, v).reshape([self.1, self.2])?.into_any())
    }
}

fn observer((x, y, height): (f64, f64, f64)) -> vs::Observer {
    vs::Observer { x, y, height }
}

fn observer_pairs(pairs: Vec<PyPair>) -> Vec<(vs::Observer, vs::Observer)> {
    pairs.into_iter().map(|(a, b)| (observer(a), observer(b))).collect()
}

#[pymodule]
fn _viewshed(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyTerrain>()?;
    m.add_function(wrap_pyfunction!(viewshed_py, m)?)?;
    m.add_function(wrap_pyfunction!(reverse_viewshed_py, m)?)?;
    m.add_function(wrap_pyfunction!(ztv_py, m)?)?;
    m.add_function(wrap_pyfunction!(cumulative_py, m)?)?;
    m.add_function(wrap_pyfunction!(visibility_index_py, m)?)?;
    m.add_function(wrap_pyfunction!(shadow_py, m)?)?;
    m.add_function(wrap_pyfunction!(horizon_map_py, m)?)?;
    m.add_function(wrap_pyfunction!(sky_view_factor_py, m)?)?;
    m.add_function(wrap_pyfunction!(openness_py, m)?)?;
    m.add_function(wrap_pyfunction!(intervisible_py, m)?)?;
    m.add_function(wrap_pyfunction!(fresnel_clearance_py, m)?)?;
    m.add_function(wrap_pyfunction!(sun_hours_py, m)?)?;
    m.add_function(wrap_pyfunction!(sun_position_py, m)?)?;
    m.add_function(wrap_pyfunction!(sun_samples_py, m)?)?;
    m.add("Cancelled", m.py().get_type::<Cancelled>())?;
    m.add("MEAN_EARTH_RADIUS", vs::MEAN_EARTH_RADIUS)?;
    Ok(())
}
