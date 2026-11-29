"""What a fixed camera sees: a viewshed limited to its field of view.

    python examples/camera_fov.py
"""
import numpy as np
import viewshed


def camera_view(dem, transform, position, mast, heading, pitch, hfov, vfov, near, far):
    """Cells inside the camera's field of view with a clear line of sight (degrees; heading
    clockwise from grid north, pitch above the horizontal).

    The field of view is the range of azimuths and elevations hfov and vfov wide: the frame of a
    real lens bulges slightly from it away from the centre, most for wide or steep views."""
    return viewshed.viewshed(
        dem, transform, position, observer_height=mast, surface="bilinear",
        min_distance=near, max_distance=far,
        azimuth=(heading - hfov / 2, heading + hfov / 2),
        elevation=(max(pitch - vfov / 2, -90.0), min(pitch + vfov / 2, 90.0)))


def main():
    y, x = np.mgrid[0:200, 0:200]
    dem = 20 * np.sin(x / 17) * np.cos(y / 23)                # rolling hills, 10 m cells
    gt = (0.0, 10.0, 0.0, 2000.0, 0.0, -10.0)
    seen = camera_view(dem, gt, (1000.0, 1000.0), mast=12.0, heading=10.0, pitch=-2.0,
                       hfov=60.0, vfov=34.0, near=20.0, far=800.0)
    print(f"{seen.sum()} cells in view, {seen.sum() * 100 / 1e4:.1f} ha")
    return seen


if __name__ == "__main__":
    main()
