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
use vs::{Grid, Openness, Options, SkyViewFactor, Sun};

fn value_error(e: vs::Error) -> PyErr {
    PyValueError::new_err(e.to_string())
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
#[pyfunction(name = "rviewshed")]
#[allow(clippy::too_many_arguments)]
fn rviewshed_py<'py>(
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
        curvature,
        refraction,
        earth_radius,
    };
    mask(py, dem, transform, x, y, &opts, vs::rviewshed)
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

/// Viewshed under a bounded DEM error (research use; not public API yet). int8 raster:
/// 1 certainly visible, -1 certainly hidden, 0 uncertain, 2 no data / beyond max_distance.
/// `error`: one value, or one per cell (flattened, rows * cols), each >= 0.
#[pyfunction(name = "_bounded_viewshed")]
#[pyo3(signature = (dem, transform, observer, observer_height, target_height, error, curvature=false, refraction=0.13, earth_radius=vs::MEAN_EARTH_RADIUS, max_distance=None))]
#[allow(clippy::too_many_arguments)]
fn bounded_viewshed_py<'py>(
    py: Python<'py>,
    dem: PyReadonlyArray2<'py, f64>,
    transform: [f64; 6],
    observer: (f64, f64),
    observer_height: f64,
    target_height: f64,
    error: numpy::PyReadonlyArray1<'py, f64>,
    curvature: bool,
    refraction: f64,
    earth_radius: f64,
    max_distance: Option<f64>,
) -> PyResult<Bound<'py, PyAny>> {
    let (rows, cols) = (dem.shape()[0], dem.shape()[1]);
    let z = dem.as_slice()?;
    let e = error.as_slice()?;
    let bad = |m: &str| Err(PyValueError::new_err(m.to_string()));
    if rows < 2 || cols < 2 {
        return bad("the raster must be at least 2 x 2");
    }
    let [x0, res, rx, y0, ry, nres] = transform;
    if rx != 0.0 || ry != 0.0 || !(res > 0.0) || nres != -res {
        return bad("north-up transforms with square cells only: [x0, res, 0, y0, 0, -res]");
    }
    if e.len() != 1 && e.len() != rows * cols {
        return bad("error must have one value or one per cell");
    }
    if e.iter().any(|v| !(v.is_finite() && *v >= 0.0)) {
        return bad("error values must be finite and >= 0");
    }
    if !(observer_height >= 0.0 && target_height >= 0.0) {
        return bad("observer_height and target_height must be >= 0");
    }
    let (co, ro) = ((observer.0 - x0) / res - 0.5, (y0 - observer.1) / res - 0.5);
    if !(co >= 0.0 && ro >= 0.0 && co <= (cols - 1) as f64 && ro <= (rows - 1) as f64) {
        return bad("the observer must lie between the outer cell centres");
    }
    let k = if curvature { (1.0 - refraction) / (2.0 * earth_radius) } else { 0.0 };
    let s = vs::internal::BoundedSetup { z, rows, cols, e, co, ro, h: observer_height, th: target_height, k, res, max_cells: max_distance.map(|m| m / res) };
    {
        let (c0, r0) = ((co.floor() as usize).min(cols - 2), (ro.floor() as usize).min(rows - 2));
        if [(r0, c0), (r0, c0 + 1), (r0 + 1, c0), (r0 + 1, c0 + 1)].iter().any(|&(r, c)| z[r * cols + c].is_nan()) {
            return bad("no data under the observer");
        }
    }
    let out = py.detach(|| vs::internal::bounded_viewshed(&s));
    Ok(PyArray1::from_vec(py, out).reshape([rows, cols])?.into_any())
}

/// Exact line of sight on a TIN (research use; not public API yet).
#[pyclass(name = "_Tin", frozen)]
struct PyTin(vs::internal::Tin);

#[pymethods]
impl PyTin {
    /// points: (n, 3) float64 x, y, z; triangles: (m, 3) int64 indices into points.
    #[new]
    fn new(py: Python<'_>, points: PyReadonlyArray2<'_, f64>, triangles: PyReadonlyArray2<'_, i64>) -> PyResult<Self> {
        if points.shape()[1] != 3 || triangles.shape()[1] != 3 {
            return Err(PyValueError::new_err("points must be (n, 3) and triangles (m, 3)"));
        }
        let p: Vec<[f64; 3]> = points.as_slice()?.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
        let t = triangles.as_slice()?;
        if t.iter().any(|&i| i < 0 || i > u32::MAX as i64) {
            return Err(PyValueError::new_err("triangle indices must be in 0..2^32"));
        }
        let t: Vec<[u32; 3]> = t.chunks_exact(3).map(|c| [c[0] as u32, c[1] as u32, c[2] as u32]).collect();
        let tin = py.detach(|| vs::internal::Tin::new(&p, &t)).map_err(PyValueError::new_err)?;
        Ok(PyTin(tin))
    }

    /// uint8 per target: 0 hidden, 1 visible, 2 outside the triangulation or beyond max_distance.
    #[pyo3(signature = (observer, observer_height, targets, target_height, max_distance=None))]
    fn viewshed<'py>(&self, py: Python<'py>, observer: (f64, f64), observer_height: f64, targets: PyReadonlyArray2<'py, f64>, target_height: f64, max_distance: Option<f64>) -> PyResult<Bound<'py, PyAny>> {
        if targets.shape()[1] != 2 {
            return Err(PyValueError::new_err("targets must be (k, 2)"));
        }
        let t: Vec<[f64; 2]> = targets.as_slice()?.chunks_exact(2).map(|c| [c[0], c[1]]).collect();
        let seen = py.detach(|| self.0.viewshed(observer, observer_height, &t, target_height, max_distance)).map_err(PyValueError::new_err)?;
        Ok(PyArray1::from_vec(py, seen.into_iter().map(|s| s as u8).collect::<Vec<u8>>()).into_any())
    }

    /// True / False, or None if either end is outside the triangulation.
    fn line_of_sight(&self, py: Python<'_>, a: (f64, f64, f64), b: (f64, f64, f64)) -> PyResult<Option<bool>> {
        py.detach(|| self.0.line_of_sight(a, b)).map_err(PyValueError::new_err)
    }

    /// The exact surface height rounded to the nearest float, or None outside.
    fn height(&self, x: f64, y: f64) -> Option<f64> {
        self.0.height_f64(x, y)
    }

    #[getter]
    fn triangle_count(&self) -> usize {
        self.0.triangle_count()
    }
}

#[pymodule]
fn _viewshed(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyTerrain>()?;
    m.add_class::<PyTin>()?;
    m.add_function(wrap_pyfunction!(bounded_viewshed_py, m)?)?;
    m.add_function(wrap_pyfunction!(rviewshed_py, m)?)?;
    m.add_function(wrap_pyfunction!(sun_position_py, m)?)?;
    m.add_function(wrap_pyfunction!(sun_samples_py, m)?)?;
    m.add("Cancelled", m.py().get_type::<Cancelled>())?;
    m.add("MEAN_EARTH_RADIUS", vs::MEAN_EARTH_RADIUS)?;
    m.add("_TEST_KNOBS", vs::internal::TEST_KNOBS)?;
    Ok(())
}
