//! The memory `cumulative` needs: the counts plus one window per observer in flight (at most
//! one per thread), however many observers there are and however large the raster.
//! Its own test binary, because it counts every allocation, and one test, so that nothing
//! else allocates while it counts.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

use viewshed::internal::{cumulative, viewshed, Point};
use viewshed::{Grid, Options, Surface};

struct Counting;

static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

fn grew(n: usize) {
    let live = LIVE.fetch_add(n, Ordering::SeqCst) + n;
    PEAK.fetch_max(live, Ordering::SeqCst);
}

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        grew(l.size());
        System.alloc(l)
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        grew(l.size());
        System.alloc_zeroed(l)
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        LIVE.fetch_sub(l.size(), Ordering::SeqCst);
        System.dealloc(p, l)
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, new: usize) -> *mut u8 {
        grew(new);
        let q = System.realloc(p, l, new);
        LIVE.fetch_sub(l.size(), Ordering::SeqCst);
        q
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// Peak bytes allocated by `f`, above what was live before it.
fn peak<T>(f: impl FnOnce() -> T) -> (T, usize) {
    let before = LIVE.load(Ordering::SeqCst);
    PEAK.store(before, Ordering::SeqCst);
    let out = f();
    (out, PEAK.load(Ordering::SeqCst) - before)
}

fn terrain(n: usize) -> Vec<f64> {
    (0..n * n)
        .map(|i| {
            let (r, c) = ((i / n) as f64, (i % n) as f64);
            6.0 * (r * 0.11).sin() * (c * 0.07).cos() + ((r * 3.0 + c) * 0.9).sin()
        })
        .collect()
}

#[test]
fn memory_is_the_counts_plus_a_window_per_thread() {
    let threads = rayon::current_num_threads();
    for surface in [Surface::RViewshed, Surface::Bilinear] {
        // many small windows on a large raster
        let n = 900;
        let z = terrain(n);
        let g = Grid::new(&z, n, n, [0.0, 1.0, 0.0, n as f64, 0.0, -1.0]).unwrap();
        let obs: Vec<Point> = (0..40)
            .map(|i| Point { x: 20.0 + (i * 197 % 860) as f64 + 0.3, y: 20.0 + (i * 431 % 860) as f64 + 0.7, height: 1.6 })
            .collect();
        let opts = Options { max_distance: Some(8.0), surface, ..Options::default() };
        let run = || cumulative(&g, &obs, &opts).unwrap();
        run(); // start the pool
        let (counts, bytes) = peak(run);
        let grid_of_counts = 4 * n * n;
        assert!(counts.iter().any(|&k| k > 0));
        // less than a quarter of a bool per cell of the raster for each thread
        assert!(
            bytes < grid_of_counts + n * n / 4 * threads.max(2),
            "{surface:?}: peak {bytes} bytes for counts of {grid_of_counts}, {threads} threads"
        );

        // full-grid viewsheds: at most one per thread at a time, and one array of counts
        let n = 200;
        let z = terrain(n);
        let g = Grid::new(&z, n, n, [0.0, 1.0, 0.0, n as f64, 0.0, -1.0]).unwrap();
        let obs: Vec<Point> = (0..64)
            .map(|i| Point { x: (i * 37 % n) as f64 + 0.5, y: (i * 83 % n) as f64 + 0.5, height: 1.6 })
            .collect();
        let opts = Options { surface, ..Options::default() };
        let one = (0..3).map(|_| peak(|| viewshed(&g, 100.5, 100.5, &opts).unwrap()).1).max().unwrap();
        let (_, bytes) = peak(|| cumulative(&g, &obs, &opts).unwrap());
        assert!(
            bytes < 4 * n * n + threads * 2 * one,
            "{surface:?}: peak {bytes} bytes for 64 observers, {one} for one viewshed, {threads} threads"
        );
    }
}
