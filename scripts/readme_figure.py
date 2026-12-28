"""Draws docs/viewshed-3d.png, the README's figure: what can be seen from Gornergrat.

    pip install viewshed pyvista rasterio pyproj pillow scipy
    python scripts/readme_figure.py [folder for the downloaded terrain]

The colours are the library's own output: orange is Terrain.viewshed (exact), the cast shadows are
Terrain.shadow. Terrain: Copernicus DEM GLO-30, 85 MB from its public bucket. Heights are drawn
1.25 times too tall; the viewshed is worked out on the true ones.
"""
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pyvista as pv
import rasterio
import viewshed
from PIL import Image, ImageDraw, ImageFont
from pyproj import Transformer
from rasterio.merge import merge
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject
from scipy.ndimage import gaussian_filter

OUT = Path(__file__).resolve().parents[1] / "docs" / "viewshed-3d.png"
GORNERGRAT, MATTERHORN = (7.7847, 45.9833), (7.6586, 45.9763)  # lon, lat
RES, TALL, SIZE = 30.0, 1.25, (1800, 900)
SUN = 140.0, 28.0  # azimuth, elevation
BACK, HIDDEN, SEEN = "#0d1117", (88, 98, 116), (255, 150, 60)


def tile(folder, name):
    path = folder / f"{name}.tif"
    if not path.exists():
        url = f"https://copernicus-dem-30m.s3.amazonaws.com/{name}/{name}.tif"
        part = path.with_suffix(".part")
        urllib.request.urlretrieve(url, part)
        part.rename(path)
    return rasterio.open(path)


def top_near(z, r, c, n):
    w = z[r - n:r + n + 1, c - n:c + n + 1]
    a, b = np.unravel_index(w.argmax(), w.shape)
    return r + a - n, c + b - n


def main():
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    tiles = [tile(folder, f"Copernicus_DSM_COG_10_{n}_00_E007_00_DEM") for n in ("N45", "N46")]
    utm = Transformer.from_crs(4326, 32632, always_xy=True)
    ox, oy = utm.transform(*GORNERGRAT)
    x0, y1 = ox - 15500, oy + 9500
    ny, nx = 20000 // 30, 23000 // 30
    source, source_transform = merge(tiles)
    z = np.zeros((ny, nx))
    reproject(source[0], z, src_transform=source_transform, src_crs="EPSG:4326",
              dst_transform=from_origin(x0, y1, RES, RES), dst_crs="EPSG:32632",
              resampling=Resampling.cubic)

    def cell(x, y, n):
        return top_near(z, int((y1 - y) / RES), int((x - x0) / RES), n)

    r, c = cell(ox, oy, 8)
    mr, mc = cell(*utm.transform(*MATTERHORN), 12)
    observer = x0 + (c + 0.5) * RES, y1 - (r + 0.5) * RES
    terrain = viewshed.Terrain(z, (x0, RES, 0.0, y1, 0.0, -RES))
    seen = terrain.viewshed(observer, height=2.0)
    lit = terrain.shadow(azimuth=SUN[0], elevation=SUN[1])
    print(f"observer at {z[r, c]:.0f} m sees {100 * seen.mean():.1f}% of {ny} x {nx} cells; "
          f"Matterhorn {z[mr, mc]:.0f} m, seen: {seen[mr, mc]}")

    # hillshade x exact cast shadow, tinted by the viewshed
    X, Y = np.meshgrid((np.arange(nx) - c) * RES, (r - np.arange(ny)) * RES)
    Z = z * TALL
    south, east = np.gradient(Z, RES)
    up = 1 / np.sqrt(1 + east**2 + south**2)
    az, el = np.radians(SUN)
    sun = (-east * np.sin(az) * np.cos(el) + south * np.cos(az) * np.cos(el) + np.sin(el)) * up
    shade = 0.30 + 0.25 * up + 0.75 * np.clip(sun, 0, 1) * gaussian_filter(lit.astype(float), 0.6)
    mix = gaussian_filter(seen.astype(float), 0.45)[..., None]
    rgb = (np.array(HIDDEN) * shade[..., None] * (1 - mix)
           + np.array(SEEN) * (0.35 + 0.72 * shade[..., None]) * mix)
    rgb = np.clip(rgb, 0, 255).astype("u1")

    p = pv.Plotter(off_screen=True, window_size=[2 * s for s in SIZE])
    p.set_background(BACK)
    ground = pv.StructuredGrid(X, Y, Z)
    ground["rgb"] = np.stack([rgb[..., i].ravel(order="F") for i in range(3)], 1)
    p.add_mesh(ground, scalars="rgb", rgb=True, lighting=False)
    floor = Z.min() - 700
    for side, colour in ((np.s_[0, :], "#1b2330"), (np.s_[-1, :], "#1b2330"),
                         (np.s_[:, 0], "#232d3c"), (np.s_[:, -1], "#232d3c")):
        x, y, h = X[side], Y[side], Z[side]
        wall = pv.StructuredGrid(np.stack([x, x]), np.stack([y, y]), np.stack([h, 0 * h + floor]))
        p.add_mesh(wall, color=colour, lighting=False)
    pins = {"Observer": (0.0, 0.0, Z[r, c]), "Matterhorn": (X[mr, mc], Y[mr, mc], Z[mr, mc])}
    p.camera.position, p.camera.focal_point = (17500, 15500, 19500), (-2600, -100, 700)
    p.camera.up, p.camera.view_angle = (0, 0, 1), 37
    p.enable_anti_aliasing("ssaa")
    image = Image.fromarray(p.screenshot(return_img=True)).resize(SIZE, Image.LANCZOS)
    at = {}
    for name, point in pins.items():
        p.renderer.SetWorldPoint(*point, 1)
        p.renderer.WorldToDisplay()
        dx, dy, _ = p.renderer.GetDisplayPoint()
        at[name] = dx / 2, SIZE[1] - dy / 2
    annotate(image, at)
    OUT.parent.mkdir(exist_ok=True)
    image.quantize(256, dither=Image.Dither.FLOYDSTEINBERG).save(OUT, optimize=True)


def annotate(image, at):
    draw = ImageDraw.Draw(image)
    big, small = (ImageFont.load_default(size) for size in (30, 25))
    for name, note, lift in (("Observer", "Gornergrat, 2 m above the ground", 215),
                             ("Matterhorn", "", 70)):
        x, y = at[name]
        draw.line((x, y, x, y - lift), fill="white", width=3)
        if note:
            draw.ellipse((x - 8, y - 8, x + 8, y + 8), fill="white", outline=BACK, width=2)
        draw.text((x, y - lift - (38 if note else 6)), name, "white", big, anchor="ms",
                  stroke_width=3, stroke_fill=BACK)
        if note:
            draw.text((x, y - lift - 8), note, "white", small, anchor="ms",
                      stroke_width=3, stroke_fill=BACK)
    for i, (colour, label) in enumerate(((SEEN, "Visible from the observer"),
                                         (HIDDEN, "Hidden by terrain"))):
        y = 40 + 42 * i
        draw.rounded_rectangle((40, y, 66, y + 26), 5, fill=colour)
        draw.text((80, y + 13), label, "#e6edf3", small, anchor="lm")


if __name__ == "__main__":
    main()
