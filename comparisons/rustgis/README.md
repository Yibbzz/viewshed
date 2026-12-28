# RustGIS's viewshed against the exact viewshed

RustGIS 0.13.0 (`analysis.viewshed`, run through its Python package) compared with `viewshed` 0.8.0's exact viewshed on the bilinear surface, 28 December 2026. GDAL 3.12.2 (`gdal_viewshed`) and `rviewshed` (this package's model of GRASS `r.viewshed`) are there for context.

Five DEMs, centred 801 × 801 windows, 16 random observers each at cell centres, eye height 1.6 m, targets on the ground, no distance limit, Earth radius 6,371 km with refraction 1/7 in every tool.

Wrong cells as a share of the truly visible area, pooled over the 16 observers (shown = hidden ground marked visible, hidden = visible ground marked hidden):

| Terrain | RustGIS nearest (default) | RustGIS bilinear | GDAL | GRASS model |
|---|---|---|---|---|
| Wellington, 1 m | 7.11 % (2.79 shown, 4.32 hidden) | 2.56 % (all shown) | 5.18 % | 2.35 % |
| Maiden Castle, 1 m | 11.44 % (1.79, 9.65) | 1.83 % (all shown) | 3.33 % | 1.58 % |
| Iowa, 10 m | 10.85 % (2.95, 7.90) | 2.32 % (all shown) | 7.25 % | 2.54 % |
| Kansas, 10 m | 7.11 % (2.53, 4.58) | 2.96 % (all shown) | 4.88 % | 4.80 % |
| Alps, 30 m | 10.65 % (2.25, 8.40) | 1.84 % (all shown) | 4.23 % | 1.87 % |

RustGIS's bilinear mode reads the ground once per cell along the ray's longer axis, so it reads the crossings of one set of grid lines. Reading the other set too (`other_lines.py`) leaves 2.33, 1.70, 2.04, 1.70 and 1.60 % in the order above, all shown. The C copy of RustGIS's bilinear walk used for this gives the same visible-cell count as RustGIS for all 80 observers.

## What this does and doesn't show

- "Wrong" is relative to the bilinear surface. Nearest heights model the ground as blocks, so part of that mode's difference is the choice of surface, not a numerical error.
- One eye height and ground-level targets only. No timings were compared.
- The author of this comparison maintains `viewshed`, the reference used.
- Curvature is not behind the differences: at least 95 % of the wrong cells in each row stay wrong when the curvature term changes by ±2 % (`*_robust` in the results).

## Run it

```sh
pip install rustgis==0.13.0 viewshed==0.8.0 numpy     # Python 3.12 or later; also GDAL's Python bindings and gdal_viewshed
python prepare.py DIR                                 # DIR holds the source DEMs
python compare.py alps                                # and wellington, maiden, iowa, kansas
python summary.py                                     # the table, from results/
gcc -O2 -shared -fPIC other_lines.c -o other_lines.so -lm && python other_lines.py alps
```

The DEMs are public and not included: LINZ Wellington City LiDAR 1 m DEM, tile BQ31_10000_0304 (CC BY 4.0); Environment Agency LiDAR Composite DTM 1 m, Maiden Castle (OGL v3.0); USGS 3DEP 1/3 arc-second, tiles n42w094 and n39w099, warped to 10 m UTM; Copernicus DEM GLO-30, warped to 30 m UTM. They are the DEMs of [doi:10.5281/zenodo.24934732](https://doi.org/10.5281/zenodo.24934732), which describes them.
