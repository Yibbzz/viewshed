//! Many observers: cumulative viewsheds and a visibility index.
//!
//! Both are sums of ordinary viewsheds ([`crate::viewshed`]), so they inherit its surface
//! model and its exactness: a count is exactly the number of observers whose viewshed
//! contains the cell. Observers are spread over the cores (each viewshed is parallel too;
//! Rayon balances the two levels).
//!
//! An observer with a `max_distance` costs its own window only (see `viewshed_window`), and
//! the memory is bounded: one array of counts, shared by all threads, and at most one
//! viewshed in flight per thread. The counts are sums of integers, so the result doesn't
//! depend on the number of threads or on the order the observers finish in.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::Mutex;

use crate::{bilinear, limits, viewshed_window, Error, Grid, Options, Point, Surface};

/// A progress callback: (observers done, observers in all) -> whether to go on.
type Progress<'a> = &'a (dyn Fn(usize, usize) -> bool + Sync);

/// For every cell, how many of `observers` see it. Each observer is a map position and
/// its eye height above the surface (`opts.observer_height` is not used); the other
/// settings (`target_height`, `max_distance`, the field-of-view limits, `surface`,
/// curvature) come from `opts` and apply to every observer.
/// Row-major, the grid's shape; no-data cells are 0. A bad observer gives
/// [`Error::Observer`] with its index (the lowest one, if there are several).
///
/// Memory: the counts, and for each thread one viewshed of the window within
/// `max_distance` of an observer (of the whole grid without a `max_distance`).
pub fn cumulative(grid: &Grid, observers: &[Point], opts: &Options) -> Result<Vec<u32>, Error> {
    sum(grid, observers, None, opts, None)
}

/// [`cumulative`] with a progress callback, called as `progress(done, total)` while observers
/// finish; returning `false` cancels: no further observer is started, those in flight (at
/// most one per thread) are finished, and the result is [`Error::Cancelled`].
///
/// Calls never overlap, `done` strictly increases from call to call, and on success the last
/// call is `(total, total)` (none at all without observers). Observers that finish while a
/// call is running are reported together by a later one, so values can be skipped and a
/// slow callback doesn't hold up the other threads. The callback runs on Rayon's worker
/// threads (the last call, possibly, on the caller's).
pub fn cumulative_with_progress(
    grid: &Grid,
    observers: &[Point],
    opts: &Options,
    progress: &(dyn Fn(usize, usize) -> bool + Sync),
) -> Result<Vec<u32>, Error> {
    sum(grid, observers, None, opts, Some(progress))
}

/// Serialises the calls of a progress callback without ever blocking on it (it may itself
/// use Rayon, and then run one of our tasks on its own thread: waiting would deadlock).
struct Reporter<'a> {
    f: Progress<'a>,
    total: usize,
    done: AtomicUsize,
    /// the last value reported; held during a call
    last: Mutex<usize>,
    /// set once the callback has asked to stop (while `last` is still held)
    cancelled: AtomicBool,
}

impl Reporter<'_> {
    /// Report what is done so far, unless a call is running or it has been reported.
    /// `false`: the callback wants to stop.
    fn report(&self) -> bool {
        let Ok(mut last) = self.last.try_lock() else { return true };
        let done = self.done.load(Ordering::SeqCst);
        if done <= *last {
            return true;
        }
        *last = done;
        if self.cancelled.load(Ordering::SeqCst) {
            return false;
        }
        let go_on = (self.f)(done, self.total);
        if !go_on {
            self.cancelled.store(true, Ordering::SeqCst);
        }
        go_on
    }
}

struct StopOnPanic<'a>(&'a AtomicBool);

impl Drop for StopOnPanic<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.store(true, Ordering::SeqCst);
        }
    }
}

fn sum(grid: &Grid, observers: &[Point], cells: Option<&[(usize, usize)]>, opts: &Options, progress: Option<Progress>) -> Result<Vec<u32>, Error> {
    limits::validate(opts)?;
    let total = observers.len();
    let counts: Vec<AtomicU32> = (0..grid.rows * grid.cols).map(|_| AtomicU32::new(0)).collect();
    let reporter = progress.map(|f| Reporter { f, total, done: AtomicUsize::new(0), last: Mutex::new(0), cancelled: AtomicBool::new(false) });
    let next = AtomicUsize::new(0);
    let stop = AtomicBool::new(false);
    let cancelled = AtomicBool::new(false);
    let failed: Mutex<Option<(usize, Error)>> = Mutex::new(None);
    // Observers are handed out in order to one task per thread, rather than by a parallel
    // iterator: a thread waiting inside a viewshed picks up other tasks, and so could start
    // any number of viewsheds; here there are never more in flight than tasks.
    let work = || {
        // a panic in one observer stops the others too
        let _guard = StopOnPanic(&stop);
        while !stop.load(Ordering::SeqCst) && !reporter.as_ref().is_some_and(|r| r.cancelled.load(Ordering::SeqCst)) {
            let i = next.fetch_add(1, Ordering::SeqCst);
            let Some(p) = observers.get(i) else { break };
            let o = Options { observer_height: p.height, ..opts.clone() };
            let seen = match (viewshed_window(grid, p.x, p.y, &o), cells) {
                // a cell's centre, rounded onto the no-data beside it
                (Err(Error::ObserverOnNoData), Some(at)) if o.surface == Surface::Bilinear => {
                    bilinear::viewshed_window_cell(grid, at[i].0, at[i].1, &o)
                }
                (seen, _) => seen,
            };
            match seen {
                Ok((w, seen)) => {
                    for (k, row) in seen.chunks_exact(w.cols).enumerate() {
                        let first = (w.r0 + k) * grid.cols + w.c0;
                        for (n, _) in counts[first..first + w.cols].iter().zip(row).filter(|(_, &v)| v) {
                            n.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
                Err(e) => {
                    // every observer before i has been handed out, and is finished whatever
                    // happens here: the lowest index wins, the same one every time
                    let mut f = failed.lock().unwrap();
                    if f.as_ref().map_or(true, |(j, _)| i < *j) {
                        *f = Some((i, e));
                    }
                    stop.store(true, Ordering::SeqCst);
                    break;
                }
            }
            if let Some(r) = &reporter {
                r.done.fetch_add(1, Ordering::SeqCst);
                if !stop.load(Ordering::SeqCst) && !r.report() {
                    cancelled.store(true, Ordering::SeqCst);
                    stop.store(true, Ordering::SeqCst);
                }
            }
        }
    };
    rayon::scope(|s| {
        for _ in 0..rayon::current_num_threads().min(total) {
            s.spawn(|_| work());
        }
    });
    if let Some((index, e)) = failed.into_inner().unwrap() {
        return Err(Error::Observer { index, error: Box::new(e) });
    }
    // the last observers to finish may have found a call running
    if cancelled.into_inner() || reporter.is_some_and(|r| !r.report()) {
        return Err(Error::Cancelled);
    }
    Ok(counts.into_iter().map(AtomicU32::into_inner).collect())
}

/// Visibility index: every `stride`-th cell with data (rows and columns 0, stride, 2 stride,
/// ...) is an observer at its cell centre, `opts.observer_height` above the surface; for
/// every cell, the fraction of those observers that see it (0 to 1; NaN on no-data). With
/// `stride` 1 every cell is an observer (the "total viewshed"); use `max_distance` and a
/// stride to keep it affordable: the cost is one viewshed per observer. Returns the
/// fractions and the number of observers.
///
/// Memory: as [`cumulative`], plus the list of observers (24 bytes each).
pub fn visibility_index(grid: &Grid, stride: usize, opts: &Options) -> Result<(Vec<f64>, usize), Error> {
    index(grid, stride, opts, None)
}

/// [`visibility_index`] with a progress callback that can cancel, as for
/// [`cumulative_with_progress`].
pub fn visibility_index_with_progress(
    grid: &Grid,
    stride: usize,
    opts: &Options,
    progress: &(dyn Fn(usize, usize) -> bool + Sync),
) -> Result<(Vec<f64>, usize), Error> {
    index(grid, stride, opts, Some(progress))
}

fn index(grid: &Grid, stride: usize, opts: &Options, progress: Option<Progress>) -> Result<(Vec<f64>, usize), Error> {
    if stride == 0 {
        return Err(Error::InvalidStride);
    }
    let t = grid.transform;
    let (mut observers, mut cells) = (Vec::new(), Vec::new());
    for r in (0..grid.rows).step_by(stride) {
        for c in (0..grid.cols).step_by(stride) {
            if grid.at(r, c).is_nan() {
                continue;
            }
            let x = t[0] + (c as f64 + 0.5) * t[1];
            let y = t[3] + (r as f64 + 0.5) * t[5];
            observers.push(Point { x, y, height: opts.observer_height });
            cells.push((r, c));
        }
    }
    let counts = sum(grid, &observers, Some(&cells), opts, progress)?;
    let k = observers.len();
    let frac = counts
        .iter()
        .zip(grid.z.iter())
        .map(|(&n, z)| if z.is_nan() { f64::NAN } else if k == 0 { 0.0 } else { n as f64 / k as f64 })
        .collect();
    Ok((frac, k))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::viewshed;

    fn terrain() -> (Vec<f64>, usize) {
        let n = 25;
        let mut z: Vec<f64> = (0..n * n)
            .map(|i| {
                let (r, c) = ((i / n) as f64, (i % n) as f64);
                (6.0 * (r * 0.5).sin() * (c * 0.35).cos() + 2.0 * ((r + c) * 0.8).sin()).round()
            })
            .collect();
        z[7 * n + 11] = f64::NAN;
        (z, n)
    }

    #[test]
    fn cumulative_is_the_sum_of_viewsheds() {
        let (z, n) = terrain();
        let g = Grid::new(&z, n, n, [0.0, 2.0, 0.0, 50.0, 0.0, -2.0]).unwrap();
        let obs = [
            Point { x: 5.0, y: 45.0, height: 1.6 },
            Point { x: 30.3, y: 20.9, height: 10.0 },
            Point { x: 49.0, y: 1.0, height: 0.0 },
            Point { x: 25.0, y: 25.0, height: 3.0 },
        ];
        for surface in [Surface::RViewshed, Surface::Bilinear] {
            let opts = Options { target_height: 0.5, max_distance: Some(40.0), surface, ..Options::default() };
            let got = cumulative(&g, &obs, &opts).unwrap();
            let mut want = vec![0u32; n * n];
            for p in &obs {
                let o = Options { observer_height: p.height, ..opts.clone() };
                for (w, v) in want.iter_mut().zip(viewshed(&g, p.x, p.y, &o).unwrap()) {
                    *w += v as u32;
                }
            }
            assert_eq!(got, want, "{surface:?}");
            assert!(got.contains(&4) && got.iter().any(|&k| k < 4));
        }
    }

    #[test]
    fn visibility_index_samples_every_stride_th_cell() {
        let (z, n) = terrain();
        let g = Grid::new(&z, n, n, [0.0, 2.0, 0.0, 50.0, 0.0, -2.0]).unwrap();
        let opts = Options { surface: Surface::Bilinear, ..Options::default() };
        let (vi, k) = visibility_index(&g, 4, &opts).unwrap();
        assert_eq!(k, 7 * 7); // rows/cols 0, 4, ..., 24; (7, 11) isn't sampled
        let mut obs = Vec::new();
        for r in (0..n).step_by(4) {
            for c in (0..n).step_by(4) {
                obs.push(Point { x: c as f64 * 2.0 + 1.0, y: 50.0 - r as f64 * 2.0 - 1.0, height: 1.6 });
            }
        }
        let counts = cumulative(&g, &obs, &opts).unwrap();
        for i in 0..n * n {
            if z[i].is_nan() {
                assert!(vi[i].is_nan());
            } else {
                assert_eq!(vi[i], counts[i] as f64 / k as f64);
            }
        }
        assert_eq!(visibility_index(&g, 0, &opts).unwrap_err(), Error::InvalidStride);
    }

    #[test]
    fn a_bad_observer_is_named() {
        let (z, n) = terrain();
        let g = Grid::new(&z, n, n, [0.0, 2.0, 0.0, 50.0, 0.0, -2.0]).unwrap();
        let obs = [Point { x: 5.0, y: 45.0, height: 1.6 }, Point { x: 500.0, y: 45.0, height: 1.6 }];
        let e = cumulative(&g, &obs, &Options::default()).unwrap_err();
        assert_eq!(e, Error::Observer { index: 1, error: Box::new(Error::ObserverOutside) });
        assert_eq!(e.to_string(), "observer 1: the observer is outside the raster");
    }

    /// xorshift, for rasters and observers (any fixed sequence does).
    struct Rng(u64);

    impl Rng {
        fn below(&mut self, n: u64) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 11) % n
        }
        fn pick<T: Copy>(&mut self, v: &[T]) -> T {
            v[self.below(v.len() as u64) as usize]
        }
    }

    /// Heights 0..levels in whole units (ties everywhere), some holes.
    fn raster(rng: &mut Rng, rows: usize, cols: usize) -> Vec<f64> {
        let levels = rng.pick(&[1, 2, 3, 6]);
        let hole = rng.pick(&[0, 0, 12, 5]);
        (0..rows * cols)
            .map(|_| if hole > 0 && rng.below(hole) == 0 { f64::NAN } else { rng.below(levels) as f64 })
            .collect()
    }

    /// One observer's window result, expanded, and its viewshed on the full grid.
    fn window_and_full(g: &Grid, p: &Point, opts: &Options) -> (Result<Vec<bool>, Error>, Result<Vec<bool>, Error>) {
        let o = Options { observer_height: p.height, ..opts.clone() };
        (viewshed_window(g, p.x, p.y, &o).map(|(w, v)| w.expand(g, v)), viewshed(g, p.x, p.y, &o))
    }

    /// Windows equal full grids, observer by observer and summed, over every kind of raster,
    /// observer and distance: tie-heavy heights, holes, origins and cell sizes that don't
    /// round, all four orientations; observers on centres, on edges and corners of cells and
    /// of the raster, and anywhere; distances tiny, on ties, huge, zero, negative.
    #[test]
    fn windows_equal_full_grids() {
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        let (mut seen, mut hidden, mut smaller) = (0usize, 0usize, 0usize);
        for round in 0..220 {
            let (rows, cols) = (1 + rng.below(15) as usize, 1 + rng.below(15) as usize);
            let z = raster(&mut rng, rows, cols);
            let res = rng.pick(&[1.0, 1.0, 0.1, 0.3, 30.0]);
            let (x0, y0) = rng.pick(&[(0.0, 0.0), (430_123.37, 5_412_000.71), (-1e7 / 3.0, 1e6 / 7.0)]);
            let t = [x0, rng.pick(&[res, res, -res]), 0.0, y0, 0.0, rng.pick(&[-res, -res, res])];
            let g = Grid::new(&z, rows, cols, t).unwrap();
            let mut obs = Vec::new();
            for _ in 0..6 {
                // in cells: a centre, a corner or edge (of a cell or of the raster), or anywhere
                let f = |rng: &mut Rng, n: usize| {
                    let i = rng.below(n as u64) as f64;
                    match rng.below(6) {
                        0 | 1 => i + 0.5,
                        2 => i,
                        3 => rng.pick(&[0.0, n as f64]),
                        4 => i + 0.25,
                        _ => i + rng.below(1000) as f64 / 1000.0,
                    }
                };
                let (c, r) = (f(&mut rng, cols), f(&mut rng, rows));
                let height = rng.pick(&[0.0, 1.0, 1.6, 4.0, -1.0]);
                obs.push(Point { x: x0 + c * t[1], y: y0 + r * t[5], height });
            }
            let cells = rng.pick(&[0.0, 0.3, 1.0, 1.5, 2.0, 2.0f64.sqrt(), 3.0, 5.0, 50.0f64.sqrt(), 6.25, 1e5, 1e300, -5.0]);
            for surface in [Surface::RViewshed, Surface::Bilinear] {
                for max_distance in [Some(cells * res), None] {
                    let opts = Options {
                        target_height: rng.pick(&[0.0, 0.0, 1.0, 0.5]),
                        max_distance,
                        surface,
                        curvature: round % 2 == 0,
                        earth_radius: rng.pick(&[20.0, 60.0, 1e4]) * res,
                        refraction: rng.pick(&[0.13, 0.0, 1.5]),
                        ..Options::default()
                    };
                    let mut want = vec![0u32; rows * cols];
                    let mut good = Vec::new();
                    for p in &obs {
                        let (window, full) = window_and_full(&g, p, &opts);
                        assert_eq!(window, full, "round {round} {p:?} {rows}x{cols} {t:?} {opts:?}");
                        let Ok(full) = full else { continue };
                        good.push(*p);
                        for (w, v) in want.iter_mut().zip(full) {
                            *w += v as u32;
                            seen += v as usize;
                            hidden += !v as usize;
                        }
                        let o = Options { observer_height: p.height, ..opts.clone() };
                        let (w, _) = viewshed_window(&g, p.x, p.y, &o).unwrap();
                        smaller += (w.rows * w.cols < rows * cols) as usize;
                    }
                    assert_eq!(cumulative(&g, &good, &opts).unwrap(), want, "round {round} {opts:?}");
                }
            }
        }
        assert!(seen > 10_000 && hidden > 10_000 && smaller > 500, "{seen} {hidden} {smaller}");
    }

    /// Larger windows on larger rasters, where the bilinear surface takes its sector mode
    /// (from 32,768 cells) in the window and on the full grid.
    #[test]
    fn large_windows_equal_full_grids() {
        let n = 330;
        let mut z: Vec<f64> = (0..n * n)
            .map(|i| {
                let (r, c) = ((i / n) as f64, (i % n) as f64);
                (9.0 * (r * 0.05).sin() * (c * 0.035).cos() + 2.0 * ((r + c) * 0.4).sin()).round()
            })
            .collect();
        for k in 0..60 {
            z[(k * 7919) % (n * n)] = f64::NAN;
        }
        let g = Grid::new(&z, n, n, [430_123.37, 0.3, 0.0, 5_412_000.71, 0.0, -0.3]).unwrap();
        let at = |r: f64, c: f64| Point { x: 430_123.37 + c * 0.3, y: 5_412_000.71 - r * 0.3, height: 2.0 };
        for p in [at(170.5, 160.5), at(160.25, 150.8), at(60.0, 290.0)] {
            for surface in [Surface::RViewshed, Surface::Bilinear] {
                let opts = Options { max_distance: Some(105.0 * 0.3), surface, earth_radius: 3e4, ..Options::default() };
                let (window, full) = window_and_full(&g, &p, &opts);
                assert_eq!(window, full, "{surface:?} {p:?}");
                assert!(full.unwrap().iter().filter(|&&v| v).count() > 1000);
            }
        }
    }

    /// 40 observers on the terrain, all good.
    fn forty() -> Vec<Point> {
        (0..40).map(|i| Point { x: 1.0 + (i * 13 % 47) as f64, y: 1.0 + (i * 29 % 47) as f64, height: 2.0 }).collect()
    }

    #[test]
    fn progress_increases_to_the_total_and_changes_nothing() {
        let (z, n) = terrain();
        let g = Grid::new(&z, n, n, [0.0, 2.0, 0.0, 50.0, 0.0, -2.0]).unwrap();
        let opts = Options { max_distance: Some(15.0), surface: Surface::Bilinear, ..Options::default() };
        let obs = forty();
        let calls = Mutex::new(Vec::new());
        let got = cumulative_with_progress(&g, &obs, &opts, &|done, total| {
            // calls never overlap: a try_lock always succeeds
            calls.try_lock().expect("calls overlap").push((done, total));
            true
        })
        .unwrap();
        assert_eq!(got, cumulative(&g, &obs, &opts).unwrap());
        let calls = calls.into_inner().unwrap();
        assert!(calls.windows(2).all(|w| w[0].0 < w[1].0), "{calls:?}");
        assert!(calls.iter().all(|&(d, t)| t == 40 && (1..=40).contains(&d)));
        assert_eq!(calls.last(), Some(&(40, 40)));
        // no observers: no calls
        let got = cumulative_with_progress(&g, &[], &opts, &|_, _| panic!("called")).unwrap();
        assert!(got.iter().all(|&k| k == 0));
        // and the index: the same calls, the same answer
        let last = AtomicUsize::new(0);
        let vi = visibility_index_with_progress(&g, 5, &opts, &|done, total| {
            assert!(last.swap(done, Ordering::SeqCst) < done && total == 25);
            true
        })
        .unwrap();
        assert_eq!(last.into_inner(), 25);
        let plain = visibility_index(&g, 5, &opts).unwrap();
        assert_eq!(vi.1, plain.1);
        assert!(vi.0.iter().zip(&plain.0).all(|(a, b)| a.to_bits() == b.to_bits()));
    }

    #[test]
    fn a_false_cancels_whenever_it_comes() {
        let (z, n) = terrain();
        let g = Grid::new(&z, n, n, [0.0, 2.0, 0.0, 50.0, 0.0, -2.0]).unwrap();
        let opts = Options { max_distance: Some(15.0), ..Options::default() };
        let obs = forty();
        for stop_at in [1, 20, 40] {
            let (calls, refused) = (AtomicUsize::new(0), AtomicBool::new(false));
            let e = cumulative_with_progress(&g, &obs, &opts, &|done, _| {
                assert!(!refused.load(Ordering::SeqCst), "called again after a false");
                calls.fetch_add(1, Ordering::SeqCst);
                let go_on = done < stop_at;
                refused.store(!go_on, Ordering::SeqCst);
                go_on
            })
            .unwrap_err();
            assert_eq!(e, Error::Cancelled);
            assert_eq!(e.to_string(), "cancelled");
            assert!(calls.into_inner() <= stop_at);
        }
        // a cancelled run starts (nearly) nothing more: a bad observer far down the list,
        // beyond what one thread each can have taken, is never reached
        let mut long = Vec::new();
        for _ in 0..500 {
            long.extend(forty());
        }
        long.push(Point { x: 500.0, y: 45.0, height: 1.6 });
        assert_eq!(cumulative_with_progress(&g, &long, &opts, &|_, _| false).unwrap_err(), Error::Cancelled);
        let e = visibility_index_with_progress(&g, 5, &opts, &|_, _| false).unwrap_err();
        assert_eq!(e, Error::Cancelled);
    }

    #[test]
    fn the_callback_may_use_the_pool_itself() {
        let (z, n) = terrain();
        let g = Grid::new(&z, n, n, [0.0, 2.0, 0.0, 50.0, 0.0, -2.0]).unwrap();
        let opts = Options { max_distance: Some(15.0), surface: Surface::Bilinear, ..Options::default() };
        let obs = forty();
        let want = cumulative(&g, &obs, &opts).unwrap();
        // a callback that runs a whole cumulative (its thread may pick up the outer tasks)
        let got = cumulative_with_progress(&g, &obs, &opts, &|_, _| cumulative(&g, &obs[..3], &opts).is_ok()).unwrap();
        assert_eq!(got, want);
        // and the whole thing inside a pool of one thread, or of several
        for threads in [1, 3] {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
            assert_eq!(pool.install(|| cumulative(&g, &obs, &opts).unwrap()), want, "{threads} threads");
        }
    }

    #[test]
    fn the_lowest_bad_observer_is_named_every_time() {
        let (z, n) = terrain();
        let g = Grid::new(&z, n, n, [0.0, 2.0, 0.0, 50.0, 0.0, -2.0]).unwrap();
        let mut obs = forty();
        for i in [17, 18, 19, 30] {
            obs[i].x = 500.0;
        }
        let opts = Options { max_distance: Some(15.0), ..Options::default() };
        for _ in 0..50 {
            let e = cumulative(&g, &obs, &opts).unwrap_err();
            assert_eq!(e, Error::Observer { index: 17, error: Box::new(Error::ObserverOutside) });
        }
    }
}
