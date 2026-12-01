"""Zone of theoretical visibility of a wind farm: how many blade tips and hubs each cell sees.

    python examples/wind_turbine_ztv.py
"""
import numpy as np
import viewshed


def farm_ztv(dem, transform, turbines, hub=90.0, tip=150.0, eye=2.0, max_distance=None):
    """(tips, hubs): per cell, how many of the turbines' tips and hubs an eye there sees."""
    terrain = viewshed.Terrain(dem, transform)

    def count(height):
        return terrain.ztv([(x, y, height) for x, y in turbines],
                           observer_height=eye, max_distance=max_distance)
    return count(tip), count(hub)


def main():
    y, x = np.mgrid[0:200, 0:200]
    dem = 120 * np.sin(x / 17) * np.cos(y / 23)               # hills, 50 m cells
    gt = (0.0, 50.0, 0.0, 10000.0, 0.0, -50.0)
    turbines = [(4025.0, 5025.0), (4525.0, 5225.0), (5025.0, 5425.0)]
    tips, hubs = farm_ztv(dem, gt, turbines)
    for n in range(len(turbines) + 1):
        print(f"{n} tips: {np.mean(tips == n):6.1%} of the area   {n} hubs: {np.mean(hubs == n):6.1%}")
    return tips, hubs


if __name__ == "__main__":
    main()
