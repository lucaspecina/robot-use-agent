"""Where an object is in 3D, from its masks in colour cameras (no depth camera).

The problem. A mask in one camera says which pixels show the object, and each
pixel is a known ray (camera.py). Following the rays down to the table gives the
object's "shadow" on the table. But one camera can't tell height: a short object
near the camera and a tall one further away can cast the same shadow, so the
object could sit anywhere along those rays.

The fix: assume the object stands upright on the table (a "prism": every column
from the table up to height h), and try every height h. Each guess predicts a
different silhouette in ANOTHER camera; the guess whose silhouette best matches
that camera's mask (F1 score) is the height. With no second camera, take the
tallest prism that still explains the first mask: right for boxes and cans,
wrong for bowls and tapering things (that's why the knowledge text tells the
model to look again from above with the wrist camera).

This is a lean version of PyRUA-Lean's `measure()` (robodojo_sight.py), which
also handles bowls ("hang" shapes), robot pixels, and per-prompt height memory.
See docs/research/pyrua-lean-perception.md §3.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .camera import TABLE_Z, Camera

LEVEL_M = 0.002            # height step of the sweep
MAX_HEIGHT_M = 0.36        # tallest object considered
MIN_PIXELS = 12
GRID_CELLS = 20000         # cells of the xy search grid (cell size adapts, >= 1 mm)
MIN_CELL_M = 0.001
MAX_RAYS = 1500            # mask pixels sampled for ray marching
SECOND_VIEW_MIN_F1 = 0.55  # another camera counts only if it can match this well
ONE_VIEW_COVER = 0.985     # one view: tallest prism still covering this share of the mask
FOOTPRINT_CELL_M = 0.002   # dedup grid for footprint points (oblique sides over-weight)
LONG_FOOTPRINT = 1.4       # PCA eigenvalue ratio above which the long axis is trusted


@dataclass
class View:
    camera: Camera
    mask: np.ndarray  # bool (H, W)


@dataclass
class Measurement:
    center_xyz: list[float]
    top_z: float
    height_m: float
    length_m: float
    width_m: float
    long_axis_deg: float
    grasp_yaw: float
    views: int                 # 1 = height is a guess; >= 2 = settled by another camera
    match: float | None        # mean F1 with the other cameras (None for one view)
    points: np.ndarray = field(repr=False)  # (N, 3) pseudo-depth points on the object


def _mask_lookup(mask: np.ndarray, rows, cols, outside: bool) -> np.ndarray:
    """mask value at the nearest pixel; `outside` for points off the image or behind."""
    h, w = mask.shape
    r = np.rint(rows)
    c = np.rint(cols)
    ok = np.isfinite(r) & np.isfinite(c) & (r >= 0) & (r < h) & (c >= 0) & (c < w)
    out = np.full(r.shape, outside, dtype=bool)
    out[ok] = mask[r[ok].astype(int), c[ok].astype(int)]
    return out


class _Grid:
    """An xy grid over where the object can be, with 2 mm height levels."""

    def __init__(self, reading: View, max_height: float):
        cam = reading.camera
        rows, cols = np.nonzero(reading.mask)
        shadow, valid = cam.on_plane(rows, cols, TABLE_Z)
        shadow = shadow[valid, :2]
        above = cam.position[2] - TABLE_Z
        top = min(max_height, above - 0.05)
        foot = cam.position[:2]
        # an object up to `top` tall has its footprint between the shadow and the
        # shadow pulled towards the camera's foot point
        pulled = foot + (shadow - foot) * (1 - top / above)
        both = np.vstack([shadow, pulled])
        lo, hi = both.min(0) - 0.006, both.max(0) + 0.006
        area = float(np.prod(hi - lo))
        self.cell = max(MIN_CELL_M, np.sqrt(area / GRID_CELLS))
        self.lo = lo
        self.nx, self.ny = (np.ceil((hi - lo) / self.cell)).astype(int)
        xs = lo[0] + (np.arange(self.nx) + 0.5) * self.cell
        ys = lo[1] + (np.arange(self.ny) + 0.5) * self.cell
        gx, gy = np.meshgrid(xs, ys, indexing="ij")
        self.xy = np.stack([gx.ravel(), gy.ravel()], axis=1)  # (C, 2)
        self.levels = np.arange(int(top / LEVEL_M) + 1)        # (L,)
        self.z = TABLE_Z + self.levels * LEVEL_M
        self.shadow_px = len(rows)

    def points(self) -> np.ndarray:
        """All grid points, (L, C, 3)."""
        L, C = len(self.z), len(self.xy)
        pts = np.empty((L, C, 3))
        pts[..., :2] = self.xy[None]
        pts[..., 2] = self.z[:, None]
        return pts

    def in_view(self, view: View, outside_above_table: bool) -> np.ndarray:
        """inside[l, c]: does grid point (cell c, level l) project into the view's mask?"""
        pts = self.points()
        rows, cols, depth = view.camera.project(pts.reshape(-1, 3))
        rows = np.where(depth > 0.02, rows, np.nan)
        inside = _mask_lookup(view.mask, rows, cols, outside=False).reshape(pts.shape[:2])
        if outside_above_table:  # off-image points above the table are "unknown", not "no"
            off = ~np.isfinite(rows) | (rows < 0) | (rows >= view.mask.shape[0]) | \
                  (cols < 0) | (cols >= view.mask.shape[1])
            off = off.reshape(pts.shape[:2])
            off[0] = False
            inside |= off
        return inside

    def cell_index(self, xy: np.ndarray) -> np.ndarray:
        ij = np.floor((xy - self.lo) / self.cell).astype(int)
        ok = (ij[..., 0] >= 0) & (ij[..., 0] < self.nx) & (ij[..., 1] >= 0) & (ij[..., 1] < self.ny)
        idx = ij[..., 0] * self.ny + ij[..., 1]
        return np.where(ok, idx, -1)


def _rise(inside: np.ndarray) -> np.ndarray:
    """Per cell: how many consecutive levels from the table up stay inside the mask."""
    blocked = ~inside
    first_out = np.where(blocked.any(0), blocked.argmax(0), inside.shape[0])
    return first_out  # prism of level j contains the cell iff rise > j


def _march(grid: _Grid, view: View, rise: np.ndarray, max_rays: int, rng) -> np.ndarray:
    """For a sample of the view's mask pixels: hit[ray, j] = the ray meets prism(j).

    A point at level l in cell c lies inside prism(j) iff l <= j < rise[c]. So each
    step of a ray covers an interval of j; a ray hits prism(j) if any step covers j.
    """
    rows, cols = np.nonzero(view.mask)
    if len(rows) > max_rays:
        pick = rng.choice(len(rows), max_rays, replace=False)
        rows, cols = rows[pick], cols[pick]
    cam = view.camera
    d = cam.rays(rows, cols)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    # march from where the ray enters the top of the volume to where it hits the table
    top_z = grid.z[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        t0 = np.clip((top_z - cam.position[2]) / d[:, 2], 0, None)
        t1 = (TABLE_Z - cam.position[2]) / d[:, 2]
    t1 = np.where(np.isfinite(t1) & (t1 > 0), t1, t0)
    steps = 400
    frac = np.linspace(0, 1, steps)
    t = t0[:, None] + (t1 - t0)[:, None] * frac[None]           # (M, S)
    p = cam.position + d[:, None, :] * t[..., None]             # (M, S, 3)
    level = np.floor((p[..., 2] - TABLE_Z) / LEVEL_M + 1e-9).astype(int)
    cell = grid.cell_index(p[..., :2])
    L = len(grid.levels)
    r = np.where(cell >= 0, rise[np.clip(cell, 0, None)], 0)
    lo = np.clip(level, 0, L)
    hi = np.clip(r, 0, L)
    covers = (cell >= 0) & (level >= 0) & (lo < hi)
    M = len(rows)
    diff = np.zeros((M, L + 1), dtype=np.int32)
    ray_idx = np.broadcast_to(np.arange(M)[:, None], covers.shape)
    np.add.at(diff, (ray_idx[covers], lo[covers]), 1)
    np.add.at(diff, (ray_idx[covers], hi[covers]), -1)
    hit = np.cumsum(diff, axis=1)[:, :L] > 0
    first_step = np.where(covers, np.arange(steps)[None], steps)  # for points (see _points)
    return hit, (p, level, hi, covers, first_step)


def _f1_per_height(grid: _Grid, rise: np.ndarray, other: View, rng) -> np.ndarray:
    """F1 between prism(j) and the other view's mask, for every level j."""
    L = len(grid.levels)
    inside = grid.in_view(other, outside_above_table=False)        # (L, C)
    # precision: sample each column's bottom, middle and top; share that lands on the mask
    precision = np.zeros(L)
    for j in range(L):
        cells = rise > j
        if not cells.any():
            continue
        samples = inside[[0, j // 2, j]][:, cells]
        precision[j] = samples.mean()
    hit, _ = _march(grid, other, rise, MAX_RAYS, rng)
    recall = hit.mean(0) if len(hit) else np.zeros(L)
    with np.errstate(invalid="ignore", divide="ignore"):
        f1 = np.where(precision + recall > 0, 2 * precision * recall / (precision + recall), 0)
    return f1


def _footprint(xy: np.ndarray) -> tuple[np.ndarray, float, float, float]:
    """Rectangle around footprint points: (centre_xy, length, width, long_axis_deg in [-90, 90))."""
    cells = np.unique(np.floor(xy / FOOTPRINT_CELL_M).astype(int), axis=0)
    pts = (cells + 0.5) * FOOTPRINT_CELL_M
    centred = pts - pts.mean(0)
    evals, evecs = np.linalg.eigh(np.cov(centred.T) if len(pts) > 2 else np.eye(2))

    def extents(angle_rad):
        axis = np.array([np.cos(angle_rad), np.sin(angle_rad)])
        perp = np.array([-axis[1], axis[0]])
        a, b = centred @ axis, centred @ perp
        a_lo, a_hi = np.percentile(a, [0.5, 99.5])
        b_lo, b_hi = np.percentile(b, [0.5, 99.5])
        return a_lo, a_hi, b_lo, b_hi, axis, perp

    if evals[0] > 0 and evals[1] / evals[0] >= LONG_FOOTPRINT:
        angle = np.arctan2(evecs[1, 1], evecs[0, 1])
    else:  # nearly square: the minimum-area rectangle decides the heading
        def area(a):
            a_lo, a_hi, b_lo, b_hi, *_ = extents(a)
            return (a_hi - a_lo) * (b_hi - b_lo)
        coarse = np.radians(np.arange(0, 90, 2.0))
        best = coarse[np.argmin([area(a) for a in coarse])]
        fine = best + np.radians(np.arange(-2, 2.01, 0.25))
        angle = fine[np.argmin([area(a) for a in fine])]
    a_lo, a_hi, b_lo, b_hi, axis, perp = extents(angle)
    if (b_hi - b_lo) > (a_hi - a_lo):  # make `axis` the long side
        angle += np.pi / 2
        a_lo, a_hi, b_lo, b_hi, axis, perp = extents(angle)
    centre = pts.mean(0) + axis * (a_lo + a_hi) / 2 + perp * (b_lo + b_hi) / 2
    deg = (np.degrees(angle) + 90) % 180 - 90
    return centre, float(a_hi - a_lo), float(b_hi - b_lo), float(deg)


def measure(reading: View, others: list[View] = (), max_height: float = MAX_HEIGHT_M,
            seed: int = 0) -> Measurement | None:
    """Measure the object the reading view's mask shows. None if it can't be measured."""
    rng = np.random.default_rng(seed)
    if reading.mask.sum() < MIN_PIXELS or reading.camera.position[2] - TABLE_Z < 0.05:
        return None
    grid = _Grid(reading, max_height)
    inside = grid.in_view(reading, outside_above_table=True)
    rise = _rise(inside)

    f1s = []
    for other in others:
        if other.mask.sum() < MIN_PIXELS or other.mask.mean() > 0.3:
            continue  # nothing there, or so big it's the table
        f1 = _f1_per_height(grid, rise, other, rng)
        if f1.max() >= SECOND_VIEW_MIN_F1:
            f1s.append(f1)

    hit0, march0 = _march(grid, reading, rise, MAX_RAYS * 2, rng)
    if f1s:
        score = np.mean(f1s, axis=0)
        j = int(np.argmax(score))
        match = float(score[j])
    else:
        cover = hit0.mean(0)
        ok = np.nonzero(cover >= ONE_VIEW_COVER)[0]
        j = int(ok.max()) if len(ok) else int(np.argmax(cover))
        match = None
    if not (rise > j).any():
        return None

    # pseudo-depth: each reading ray's first step inside prism(j)
    p, level, hi, covers, _ = march0
    inside_j = covers & (level <= j) & (j < hi)
    has = inside_j.any(1)
    first = inside_j.argmax(1)
    points = p[np.arange(len(p)), first][has]
    if len(points) < MIN_PIXELS:
        return None

    top = float(np.percentile(points[:, 2], 97))
    centre, length, width, long_deg = _footprint(points[:, :2])
    grasp_yaw = (long_deg + 90 + 90) % 180 - 90
    return Measurement(
        center_xyz=[float(centre[0]), float(centre[1]), (top + TABLE_Z) / 2],
        top_z=top, height_m=top - TABLE_Z, length_m=length, width_m=width,
        long_axis_deg=long_deg, grasp_yaw=float(grasp_yaw),
        views=1 + len(f1s), match=match, points=points,
    )
