# Changelog

All notable changes to `viewshed` (the Rust crate and the Python package, which share a version).

## 0.8.0 (2026-12-09)

### Added
- `certain_viewshed` and `probable_viewshed` (also `viewshed.uncertainty`, with `error_field` and the
  `MIXED_LIDAR` model): visibility under DEM error. `certain_viewshed` is `experimental.bounded_viewshed`
  promoted, with the classes named `CERTAIN_VISIBLE` / `CERTAIN_HIDDEN` / `UNCERTAIN` / `NO_DATA`.
  `probable_viewshed` is a Monte Carlo probability of visibility with the exact viewshed on every
  realisation (white, smooth, survey-fitted mixed, or custom correlated error; per-cell sigma; optional
  clipping, checked against the certain classes).

### Changed
- Documented that certainly hidden is exact, not just sound, when the observer is at a cell centre
  (one error field is the worst case along the whole sight line). Tested against that field on every
  cell of three grids.

## 0.7.0 (2026-12-08)

### Added
- `viewshed.experimental` (interface may change in a minor release):
  - `Tin`: exact line of sight, viewsheds and heights on the surface of a triangulation of points
    (x, y, z), such as lidar ground points. Same visibility rule as the bilinear surface; every
    breakpoint test (edge crossings and vertices on the sight line) is a sign decided in
    outward-rounded interval arithmetic, or in exact rational arithmetic when the interval
    contains zero. Checked against an independent Fraction oracle.
  - `bounded_viewshed`: visibility under a bounded DEM error (one bound or one per cell):
    certainly visible (exact), certainly hidden (sound) and uncertain cells. Equals the exact
    viewshed with no error; checked against random, extreme and worst-case error fields.
  - Rust: `internal::Tin` and `internal::bounded_viewshed` (not stable API).

### Fixed
- The exact viewshed could read a hidden cell as visible when a patch's bound was NaN (non-finite
  intermediate values, e.g. heights near 1e308) and a sector bin held more than 48 candidates:
  the candidate with the smallest bound was dropped by an ordering that puts a negative NaN first,
  and its bound was then lost. Whether the NaN came out negative depended on the build (debug
  builds failed `a_nan_bound_keeps_its_patch`). A NaN bound is now never the one dropped. No
  effect on finite inputs of ordinary size.

### Documentation
- Horizon maps: the tolerance `1e-9 res + 1e-12 |h|` is taken at the returned value `h`.

## 0.6.3 (2026-12-06)

### Fixed
- Every certified error bound (exact viewshed, horizon maps, shadows, line of sight, Fresnel clearance, hiding heights and field-of-view limits) now carries an absolute floor of 1e-300. A floating-point product can underflow when a height meets a tiny geometric factor (a sightline parameter, a position within a cell, an observer offset from a cell line), and no relative bound covers that; anything within the floor goes to the exact fallback. No wrong answer was found; the gap was at the 1e-320 scale.

### Corrected
- 0.6.2's note that refusing heights below 1e-200 means "no bound underflows" was wrong: underflow also comes from heights times tiny geometric factors (above). The height limit stays; the floor is what closes the gap.

## 0.6.2 (2026-12-06)

### Fixed
- `horizon`, `shadow`, `sun_hours`, `sky_view_factor` and `openness` at azimuths that are multiples of 45 degrees: the direction is now the exact diagonal, the same on every platform. It came from `sin` and `cos`, which don't give equal components at 45 degrees and round differently on Windows and Linux; where a ray runs through cell corners (by no-data or the raster's edge), answers differed by platform, by up to 121 degrees of horizon at a few cells. Answers at those azimuths can change at such cells; they match the exact oracle for the diagonal. (The known problem listed for 0.6.0 and 0.5.0.)

### Changed
- The `VIEWSHED_*` environment variables (test settings: the viewshed's mode and sector count, invariant checks, forced fallbacks, timing output) are read only when the crate is built with the new `test-knobs` feature, which this repository's tests use. The published crate and wheels ignore them, so no environment variable changes what the library does.
- `Terrain` also refuses nonzero heights smaller than 1e-200 in size, in the raster (`HeightOutOfRange`) and for eyes and targets (`InvalidHeight`, `InvalidPointHeight`): the exact bounds assume no rounding underflows, which such heights (subnormal ones included) could break. Zero is fine.

### Added
- A conformance check (with `VIEWSHED_CHECK`) that the exact viewshed's sector mode decides every target exactly once, in its own sector, or hides it in a culled block there (Lemma S0 of the proof): a target nobody decided would read hidden.

## 0.6.1 (2026-12-02)

### Fixed
- Exact viewshed: with heights that overflow (such as 1e308 beside -1e308) an error bound came out NaN and the bins dropped the patch, showing hidden cells; NaN bounds now keep it. `Terrain` refuses such heights anyway (below).
- `VIEWSHED_SECN` (a test setting for the sector count) below 2 is ignored: with one sector, culling could hide visible cells.
- Exact viewshed: the table that bounds the terrain next to the observer is looked up over a direction range widened by the observer's position error (it could fall short of it with the observer tens of thousands of cells from the raster's origin). No wrong answer was found.

### Changed
- `Terrain` refuses rasters outside the limits its exact answers assume: sides over 100,000 cells (`RasterTooLarge`), heights beyond ±1e7 (`HeightOutOfRange`) and cell sizes outside 1e-6 ..= 1e6 (`CellSizeOutOfRange`); in Python, `ValueError`. Its methods also refuse eye and target heights over 1e7 (`InvalidHeight`, `InvalidPointHeight` for pairs) and an earth whose curvature drops more than 1e7 across the raster's diagonal (`CurvatureOutOfRange`, for a tiny `earth_radius`). Before, the guarantee lapsed there without saying so. The functions in `viewshed::internal` keep their old checks and are outside the guarantee past these limits.

## 0.6.0 (2026-12-02)

### Added
- `viewshed.Terrain` / `viewshed::Terrain`: a raster and its earth, checked once, with every question as a method: `viewshed`, `reverse_viewshed`, `cumulative`, `visibility_index`, `ztv`, `line_of_sight`, `hiding_height`, `fresnel_clearance`, `shadow`, `sun_hours`, `horizon`, `sky_view_factor` and `openness`. Everything is on the bilinear surface. `viewshed` also has a fast, approximate mode (`mode="fast"`); the default is exact.
- `Terrain.hiding_height`: per cell, how tall a target can be and stay hidden from every watcher.
- `Terrain.ztv` is exact on the bilinear surface: the sum of the targets' reverse viewsheds.

### Fixed
- Exact viewshed: two of its rounding-error bounds were not proved sound and are now widened to what the proofs need (a second-order term of the gap error, and lower bounds at the very ends of direction bins). No wrong answer was found before or after; only cells reported hidden could have been affected.
- An infinite or NaN `observer_height` or `target_height` is an error in every Python function, in every method of `Terrain`, and in the Rust viewshed functions (`viewshed`, `reverse_viewshed`, `cumulative`, `visibility_index`). In 0.5.0 an infinite one panicked on the bilinear surface (0.5.0's note on infinite heights holds for the raster's heights and for points only).

### Breaking
- The functions are gone; ask `Terrain` instead (Python and Rust): `viewshed`, `reverse_viewshed`, `cumulative`, `visibility_index`, `ztv`, `shadow`, `sun_hours`, `sky_view_factor`, `openness` and `fresnel_clearance` are its methods, `horizon_map` is `Terrain.horizon` and `intervisible` is `Terrain.line_of_sight`. Their answers are unchanged, except `ztv`'s (above).
- The r.viewshed model is one function, `rviewshed`, the same answers as `viewshed(surface="rviewshed")` had. `viewshed` had that model as its default; `Terrain.viewshed` is exact on the bilinear surface, so its answers differ. `reverse_viewshed`, `cumulative`, `visibility_index` and `ztv` no longer have that model.
- `observer_height` is `height` in `Terrain.viewshed`, `cumulative` and `visibility_index`.
- Rust: `Error` has new variants, `ModeUnsupported` and `InvalidHeight`; the sampled `line_of_sight`, deprecated since 0.4.0, is gone; `Surface` and `Options::surface` are gone (`rviewshed` is the r.viewshed model, `Terrain` the bilinear surface).

### Documentation
- 0.5.0 said the r.viewshed model matches GRASS 8.4 on every cell. That holds on the conformance suite; on large real rasters a few cells in a million can differ (apparently rounding near ties; which side is right is not established).

### Known problems
- At azimuths that are exact multiples of 45 degrees (other than the four axes), `horizon`, `shadow`, `sun_hours` and the sky functions take the direction from `sin` and `cos`, which round differently on different platforms; where a sightline runs exactly through cell corners (for example at the raster's edge), Windows and Linux can then give different answers. Also in 0.5.0. To be fixed by making those directions exact diagonals.

## 0.5.0 (2026-12-01)

### Added
- **Sky view factor and openness.** `viewshed.sky_view_factor(dem, transform, kind="visible_sky"|"isotropic", azimuths=32, ...)` and `viewshed.openness(dem, transform, kind="positive"|"negative", azimuths=32, ...)` in Python; `viewshed::sky_view_factor` and `viewshed::openness` in Rust. Exact per-direction horizons aggregated over K azimuths (default 32). `horizon_map` now accepts `max_distance` to limit the search radius.
- **Fresnel clearance.** `viewshed.fresnel_clearance(dem, transform, a, b, frequency, ...)` in Python and `viewshed::fresnel_clearance` in Rust compute the worst clearance of a radio link through the first Fresnel zone. Exact on the bilinear surface, certified to within `1e-9 + 1e-12 |ratio|` of the exact rational-arithmetic value.
- **Field-of-view limits.** `viewshed(..., min_distance=, azimuth=(start, end), elevation=(low, high))` limits which cells count as visible; ground outside the limits still blocks. The limits include their ends, are taken at the cell centre and are decided exactly. `cumulative` and `visibility_index` take `min_distance`.
- **Progress and cancelling for many observers.** `viewshed.cumulative` and `viewshed.visibility_index` take `progress=`, called as `progress(done, total)` on the calling thread: `done` increases from call to call and ends at `total` (values can be skipped). Returning `False` stops the run and raises the new `viewshed.Cancelled` (a `RuntimeError`); an exception stops it and propagates; Ctrl-C stops it, with or without a callback. Stopping waits for the observers in flight (at most one per core). In Rust: `cumulative_with_progress` and `visibility_index_with_progress`, and `Error::Cancelled`.
- **Raster files.** `viewshed.io.read_dem` and `viewshed.io.write_raster` read DEMs (no-data, scale and offset, a window by bounds) and write results with rasterio (`pip install viewshed[io]`).
- **Cropped results.** `viewshed(..., crop=True)` returns `(visible, window)`: the part of the result around every cell within `max_distance`, and its row and column slices.

### Fixed
- `intervisible` could be wrong when an end stood beside an enormous wall far from the raster's origin (found at 100 km walls on 1,000,000 columns): the rounding of the end's height was left out of its error bounds.
- A refraction or earth radius that gives no finite curvature drop (NaN, or a radius of 0) is now an error in every function; some panicked.
- `viewshed(surface="bilinear")` could hide a visible cell, or show a hidden one, when the observer was within rounding of a line of cell centres, beside an almost vertical step. The sightline's exact side of the line wasn't known, but two shortcuts relied on the rounded one. Affects releases 0.1.0 to 0.4.0; very unlikely on real terrain.
- Infinite heights are now an error in every function; some panicked on them or ignored them. No-data stays NaN.
- `visibility_index(surface="bilinear")` failed when a cell's centre beside no-data rounded onto the no-data side. Such a cell now looks from its exact centre.
- `viewshed` on the rviewshed model saw only the observer's cell for a `max_distance` of about 1e18 cells or more, infinity included.
- `horizon_map`: heights that cancel in a saddle patch (around 10,000 cell sizes and more) could push the exact fallback past its tolerance.
- Documentation: for horizons and shadows the surface continues one cell beyond the outer cell centres, not half a cell.

### Changed
- Bilinear viewsheds, reverse viewsheds, `intervisible` and everything built on them: a sightline exactly along a line of cell centres, with no data on one side, is now on the surface of the other side, as horizons and shadows already had it. It used to see no surface if the missing side was the one after the line, so the answer depended on how the raster was stored.
- `cumulative` and `visibility_index` with a `max_distance` cost each observer its own window only, in time and memory, instead of the whole raster; without one, memory is bounded by the number of threads (one shared array of counts, at most one viewshed in flight per thread). The results are identical, to the bit, to the sum of whole-raster viewsheds. Of several bad observers the lowest index is always the one reported.
- README: corrected the comparison with GRASS `r.horizon`, which rotates its directions by the grid convergence.

### Breaking (Rust only)
- `Error` has new variants: `InvalidFrequency`, `ZeroPointHeight`, `CoincidentPoints`, `InvalidAzimuthCount`, `InvalidMinDistance`, `InvalidMaxDistance`, `InvalidAzimuthRange`, `InvalidElevationRange`, `LimitsNotSupported`, `Cancelled`, `InfiniteHeight` and `InvalidCurvature`.
- `Options` has new public fields, `min_distance`, `azimuth` and `elevation`.
- `HorizonOptions` has a new public field, `max_distance`. A struct literal that names every field needs it, or `..Default::default()`.

## 0.4.0 (2026-11-24)

### Added
- **Cumulative viewsheds and a visibility index.** `viewshed.cumulative(dem, transform, observers, ...)` (per cell, how many observers see it; per-observer eye heights) and `viewshed.visibility_index(dem, transform, stride, ...)` (per cell, the fraction of observers on every `stride`-th cell that see it) in Python; `viewshed::cumulative` and `viewshed::visibility_index` in Rust. Exactly the sum of one viewshed per observer, either surface, in parallel. `Error::Observer { index, error }` names a bad observer; `Error::InvalidStride`.
- **Horizon maps.** `viewshed.horizon_map(dem, transform, azimuth, target_height=0.0, ...)` in Python, `viewshed::horizon_map(grid, azimuth_deg, &HorizonOptions)` in Rust: the horizon's elevation angle in degrees for every cell, exact to within 1e-9 in the tangent (certified per cell). −90 with only no-data ahead, NaN on no-data, not clamped at 0. Consistent with `shadow`. Checked against a new exact (algebraic) horizon oracle on tie-heavy and random rasters, sliver-prone directions, no-data and curvature. One direction over 1,001 × 1,001 cells: about 1.5 s on mountains and farmland, 3–5 s on flat plains (4 cores).
- **Exact point-to-point line of sight.** `viewshed.intervisible(dem, transform, a, b, ...)` in Python (one pair, or arrays of points, one-to-many broadcast), `viewshed::intervisible(grid, &[(Point, Point)], &LosOptions)` in Rust. Exact on the bilinear surface for endpoints anywhere, with curvature; order-independent; equal to the bilinear viewshed for cell-centre targets. Checked against a new exact oracle (`oracle.line_of_sight`) on tie-heavy rasters with endpoints on cell centres, cell corners and grid lines. About 50 µs per link (2,001 × 2,001, links up to 6 km, 4 cores).
- `Error::PointOutside`, `PointOnNoData` and `InvalidPointHeight`, each naming the pair.

### Deprecated
- `viewshed::line_of_sight` (Rust): it samples the line (4 points per cell, with a tolerance), so it can miss thin blockers. Use `intervisible`.

## 0.3.0 (2026-11-24)

### Added
- **Sun hours.** `viewshed.sun_hours(dem, transform, start, end, step=15 min, lat, lon, crs=None, grid_convergence=None, ...)` and `viewshed.sun_position(lat, lon, time)` in Python; `sun_hours_between`, `sun_hours`, `sun_samples` and `sun_position` in Rust. Hours of direct sun per cell: exact shadow maps summed over midpoint time samples, with the sun's position from the NOAA/Meeus equations (within about 0.02° of NREL SPA). Grid north vs true north via `grid_convergence`, or from the raster's `crs` with pyproj in Python. Times must be timezone-aware. New `Error` variants `InvalidLocation`, `InvalidTime` and `InvalidWeight` (`Error` is `#[non_exhaustive]`, so this isn't breaking).
- **Reverse viewshed.** `viewshed.reverse_viewshed(dem, transform, target, target_height=0.0, observer_height=1.6, ...)` in Python, `viewshed::reverse_viewshed` in Rust. Returns the cells from which a target at (x, y) can be seen: for every cell, the same answer as a viewshed from that cell.
  - `surface="bilinear"`: one exact viewshed from the target with the heights swapped (sightlines, the blocking rule and the curvature drop are symmetric). Checked against the exact oracle run forwards from every cell, on tie-heavy rasters with holes and curvature, with the target on and off a cell centre.
  - `surface="rviewshed"` (default): that model isn't symmetric, so every cell looks at the target in turn, as `ztv` does. Exact for the model, but slower (about 5× an ordinary viewshed at 2,001 × 2,001).

### Changed
- Shadow maps about 2× faster (2,001 × 2,001, 4 cores: 0.6–1.1 s → 0.3–0.5 s), identical output: a cell's first stretch towards the sun is certified lit without walking it wherever the terrain there is no steeper than the sun (a per-patch slope bound), and the per-patch bounds are computed once.

### Fixed
- `surface="bilinear"`: an observer exactly on a cell centre or on a line between cell centres was rejected ("no height data under the observer") when the patch to its lower right had no data, even though a neighbouring patch with data defines the ground there. Any patch containing the point now gives its height (they agree along shared edges). Same fix in the reference oracle (version `bilinear-4`).

## 0.2.0 (2026-11-24)

### Added
- **Exact cast-shadow maps.** `viewshed.shadow(dem, transform, azimuth, elevation, target_height=0.0, curvature=True, refraction=0.13)` in Python, `viewshed::shadow` in Rust. Returns every cell as lit or in shadow for a sun at the given azimuth (degrees clockwise from north) and elevation.
  - Exact on the bilinear surface, the same one as `surface="bilinear"` viewsheds. A cell is in shadow when its ray towards the sun passes strictly below the surface along a stretch of positive length. Rays that leave the raster are lit. No-data cells are `False` and never cast shadow. Earth curvature and refraction work as they do for viewsheds.
  - Exact for the sun direction as computed from the two angles in floating point. Cardinal azimuths are exact.
  - About 1 s for 4 million cells (2,001 × 2,001, 4 cores: 0.6–0.7 s with the sun 15–45° high, 1.1 s at 5°).
  - Approximate tools differ from the exact map on rough terrain: GRASS `r.sunmask` on 1.6–4.9% of cells (and takes minutes); a fast sampled sweep (Corripio 2003, about 50–100× faster) on 0.5–2.5%.
  - New conformance oracle (exact rational arithmetic plus a fast float pass), tested on tie-heavy and random rasters × 16 sun positions.

### Changed
- Exact bilinear viewsheds: in sector mode, the exact pass now decides only the patches the walk left undecided, instead of walking the whole sightline again in floats. Results are bit-identical, and cases that hit the exact fallback run up to 25% faster.
- CI actions updated to Node 24.

### Breaking (Rust only)
- `viewshed::Error` is `#[non_exhaustive]` and has new variants `InvalidSun`, `InvalidTargetHeight` and `UnsupportedRefraction`. A `match` on `Error` needs a `_ =>` arm. Python is unaffected: invalid arguments still raise `ValueError`.

## 0.1.0 (2026-11-24)

First release on PyPI and crates.io.

- `viewshed.viewshed`: single-observer viewsheds on the GRASS `r.viewshed` surface model (matches GRASS 8.4 on every cell, with and without earth curvature and refraction), or `surface="bilinear"` for exact line of sight on the bilinear surface.
- `viewshed.ztv`: wind-farm zones of theoretical visibility (counts of visible targets per cell), `method="forward"` (the definition) or `"reciprocal"` (one viewshed per target).
- Earth curvature and refraction on by default; `observer_height`, `target_height` and `max_distance` options.
- Rust core on all cores; abi3 wheels for Linux (x86_64, aarch64), macOS (Intel, Apple) and Windows, Python 3.9+; no GDAL, GRASS or compiler needed.
- Conformance suite: exact bilinear oracle, independent r.viewshed-model oracle, GRASS comparisons.

[0.6.1]: https://github.com/Yibbzz/viewshed/compare/v0.6.0...v0.6.1
[0.6.0]: https://github.com/Yibbzz/viewshed/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/Yibbzz/viewshed/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/Yibbzz/viewshed/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/Yibbzz/viewshed/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/Yibbzz/viewshed/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/Yibbzz/viewshed/releases/tag/v0.1.0
