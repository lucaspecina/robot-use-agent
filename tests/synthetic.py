"""Exact masks of simple shapes, by ray casting every pixel (for perception tests)."""

import numpy as np

from robot_use_agent.perception.camera import IMAGE_SHAPE, TABLE_Z


def box_mask(camera, center_xy, size_xyz, yaw_deg=0.0):
    """Mask of an upright box standing on the table: centre (x, y), size (sx, sy, sz), yaw."""
    rows, cols = np.mgrid[0:IMAGE_SHAPE[0], 0:IMAGE_SHAPE[1]]
    d = camera.rays(rows.ravel(), cols.ravel())
    a = np.radians(yaw_deg)
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    centre = np.array([center_xy[0], center_xy[1], TABLE_Z + size_xyz[2] / 2])
    o = (camera.position - centre) @ R       # ray origin and direction in the box frame
    dl = d @ R
    half = np.asarray(size_xyz) / 2
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = (-half - o) / dl
        t2 = (half - o) / dl
    tmin = np.nanmax(np.minimum(t1, t2), axis=1)
    tmax = np.nanmin(np.maximum(t1, t2), axis=1)
    hit = (tmax >= np.maximum(tmin, 0))
    return hit.reshape(IMAGE_SHAPE)
