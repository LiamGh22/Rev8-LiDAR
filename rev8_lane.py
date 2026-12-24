#!/usr/bin/env python3
"""
Lane keeping analysis on Ouster Rev8 lidar data.

Question answered for every frame: is the vehicle that carries the lidar
driving inside its lane, drifting towards a lane line, or crossing it?
With YOLO enabled, every detected vehicle is also assigned to a lane.

Key idea: lane paint contains glass beads and sends the laser back much more
strongly than asphalt. In the REFLECTIVITY channel the markings light up,
and the pixel-aligned 3D points tell us exactly where they lie on the road.
No camera, no calibration, works in the dark.

Pipeline per frame:
  1. destagger XYZ, RANGE, REFLECTIVITY (+ RGB for display)
  2. fit the ground plane (RANSAC)
  3. lane paint = ground points with unusually high reflectivity
  4. road direction = rotation that lines the paint points up best
  5. lane lines = peaks of the sideways histogram, refined by polynomial fits
  6. ego lane = nearest line on the left and nearest line on the right
  7. vehicle footprint vs. lane lines -> IN LANE / DRIFTING / CROSSING,
     offset from lane centre, lateral speed, time to line crossing (TLC),
     lane changes
  8. optional: YOLO vehicles assigned to lanes, flagged when on a line
  9. video, annotated images, CSV log, summary and an offset plot

Needs rev8_detect.py in the same folder (reading and YOLO helpers).
"""
import argparse
import csv
import math
import os
import re
import time
from collections import Counter, deque

import cv2
import numpy as np
from ouster.sdk import open_source

from rev8_detect import (COLORS, NAMES, Tracker, XYZLut, destagger_any, detect, draw_label,
                         first_scan, get_sensor_info, measure, merge, tone_map)


# Status colours (BGR). The status is always written as text as well.
STATUS_COLORS = {'IN LANE': (35, 172, 10), 'DRIFTING': (21, 179, 251),
                 'CROSSING': (61, 60, 220), 'NO LANE': (150, 150, 150)}
PAINT_COLOR = (0, 220, 255)        # lane paint that is not part of our lane (yellow)
EGO_LINE_COLOR = (255, 200, 0)     # the two lines of our own lane (cyan)

LEFT_LANE_COLOR = (224, 125, 37)   # lanes to the left (blue)
RIGHT_LANE_COLOR = (172, 127, 238) # lanes to the right (pink)
LANE_ALPHA = 0.35                  # how strongly the road surface is tinted

FORWARD = {'+x': (1.0, 0.0), '-x': (-1.0, 0.0), '+y': (0.0, 1.0), '-y': (0.0, -1.0)}
LANE_NAMES = {0: 'my lane', 1: 'left lane', -1: 'right lane', 2: '2nd left', -2: '2nd right'}


def lane_color(k, status):
    """Own lane shows the status colour, neighbours are blue (left) or pink (right)."""
    if k == 0:
        return STATUS_COLORS[status]
    return LEFT_LANE_COLOR if k > 0 else RIGHT_LANE_COLOR

# Bird's-eye view in road coordinates: u = along the road, v = to the left
BEV_SCALE = 40                     # pixels per metre
BEV_U = (-20.0, 60.0)              # metres behind / ahead of the lidar
BEV_V = 12.0                       # metres to each side


# --------------------------------------------------------------------------- #
# Command line
# --------------------------------------------------------------------------- #
def parse_args():
    p = argparse.ArgumentParser(description='Lane keeping analysis on Ouster Rev8 lidar data')
    p.add_argument('osf', help='recording (.osf)')
    p.add_argument('--frames', type=int, default=0, help='frames to process (0 = all)')
    p.add_argument('--start', type=int, default=0, help='skip the first N frames')
    p.add_argument('--out', default='~/rev8_out/lanes', help='output folder')
    p.add_argument('--forward', default='+x', choices=list(FORWARD),
                   help='sensor axis pointing in the driving direction (swap if left/right look mirrored)')
    p.add_argument('--car-width', type=float, default=1.8, help='own vehicle width (m)')
    p.add_argument('--car-length', type=float, default=4.6, help='own vehicle length (m)')
    p.add_argument('--lane-width', type=float, default=3.5, help='assumed width when only one line is visible')
    p.add_argument('--warn', type=float, default=0.3, help='distance to a line (m) that counts as drifting')
    p.add_argument('--refl-thr', type=float, default=0, help='reflectivity threshold for paint (0 = automatic)')
    p.add_argument('--max-range', type=float, default=35.0, help='ignore road points further away (m)')
    p.add_argument('--no-yolo', action='store_true', help='lanes only, no vehicle detection (faster)')
    p.add_argument('--model', default='yolov8n.pt')
    p.add_argument('--conf', type=float, default=0.30)
    p.add_argument('--imgsz', type=int, default=1024)
    p.add_argument('--tile', type=int, default=1024)
    p.add_argument('--overlap', type=int, default=512)
    p.add_argument('--stretch', type=int, default=2)
    p.add_argument('--no-global', action='store_true')
    p.add_argument('--scale', type=float, default=0.5, help='output video scale')
    p.add_argument('--fps', type=float, default=5.0, help='output video frame rate')
    p.add_argument('--save-every', type=int, default=1, help='save an image every N frames (0 = never)')
    p.add_argument('--show', action='store_true', help='live window (q / Esc to stop)')
    return p.parse_args()


# --------------------------------------------------------------------------- #
# Reading helpers
# --------------------------------------------------------------------------- #
def sensor_period(info, default_hz=10.0):
    """Time between two frames, from the lidar mode (e.g. 4096x5 -> 0.2 s)."""
    try:
        return 1.0 / float(info.format.fps)
    except Exception:
        pass
    for obj in (getattr(getattr(info, 'config', None), 'lidar_mode', None), getattr(info, 'mode', None)):
        m = re.search(r'(\d+)x(\d+)', str(obj))
        if m:
            return 1.0 / float(m.group(2))
    return 1.0 / default_hz


def scan_time(scan):
    """Frame time in seconds from the column timestamps, or None."""
    try:
        ts = np.asarray(scan.timestamp)
        ts = ts[ts > 0]
        return float(np.median(ts)) * 1e-9 if ts.size else None
    except Exception:
        return None


def read_field(scan, names):
    for n in names:
        try:
            return scan.field(n)
        except Exception:
            continue
    raise RuntimeError(f'none of the fields {names} found in the recording')


# --------------------------------------------------------------------------- #
# Road surface and lane paint
# --------------------------------------------------------------------------- #
def fit_ground(xyz, valid, prev, rand):
    """Ground plane n.p + d = 0 by RANSAC, starting from the previous frame."""
    p = xyz[valid]
    hd = np.hypot(p[:, 0], p[:, 1])
    cand = p[(hd > 3) & (hd < 30)]
    if len(cand) < 200:
        return prev
    cand = cand[cand[:, 2] < np.percentile(cand[:, 2], 40)]      # ground is low
    if len(cand) > 6000:
        cand = cand[rand.choice(len(cand), 6000, replace=False)]

    best, best_n = None, -1
    if prev is not None:
        best, best_n = prev, np.count_nonzero(np.abs(cand @ prev[:3] + prev[3]) < 0.12)
    for _ in range(80):
        a, b, c = cand[rand.choice(len(cand), 3, replace=False)]
        n = np.cross(b - a, c - a)
        norm = np.linalg.norm(n)
        if norm < 1e-6:
            continue
        n = n / norm
        if n[2] < 0:
            n = -n
        if n[2] < 0.9:                                           # must be roughly horizontal
            continue
        d = -n @ a
        count = np.count_nonzero(np.abs(cand @ n + d) < 0.12)
        if count > best_n:
            best, best_n = np.append(n, d), count
    if best is None:
        return None

    # Least-squares refinement on the inliers
    inl = cand[np.abs(cand @ best[:3] + best[3]) < 0.12]
    if len(inl) >= 50:
        c0 = inl.mean(axis=0)
        n = np.linalg.svd(inl - c0, full_matrices=False)[2][2]
        n = n if n[2] > 0 else -n
        best = np.append(n, -n @ c0)
    return best


def near_walls(xyz, valid, step=4, reach=0.6, rows=12):
    """
    Pixels on or just in front of vertical structures: barriers, curbs, car sides.

    Works in the range image itself. In one column, a pixel `step` rows higher
    lands far behind on a flat road, but straight above on a wall. A barrier's
    foot is bright concrete at road height and would otherwise look like paint.
    """
    hd = np.hypot(xyz[..., 0], xyz[..., 1])
    z = xyz[..., 2]
    upper, lower = slice(None, -step), slice(step, None)
    dz = z[upper] - z[lower]
    steep = valid[upper] & valid[lower] & (dz > 0.06) & (dz > np.abs(hd[upper] - hd[lower]))
    wall = np.zeros_like(valid)
    wall[upper] |= steep
    wall[lower] |= steep

    # Road pixels whose column has a wall pixel close above them (= the ground at the wall's foot)
    near = wall.copy()
    for k in range(1, rows + 1):
        near[k:] |= wall[:-k] & (np.abs(hd[:-k] - hd[k:]) < reach)
    return near


def find_paint(xyz, valid, refl, plane, args, prev_thr=None):
    """Lane paint = road points that reflect much more than the asphalt around them."""
    height = xyz @ plane[:3] + plane[3]
    hd = np.hypot(xyz[..., 0], xyz[..., 1])
    road = valid & (np.abs(height) < 0.15) & (hd > 2.5) & (hd < args.max_range)
    road &= ~near_walls(xyz, valid)
    g = refl[road]
    if g.size < 500:
        return road, np.zeros_like(road), prev_thr or 0.0
    if args.refl_thr > 0:
        thr = args.refl_thr
    else:
        med = float(np.median(g))
        mad = float(np.median(np.abs(g - med))) * 1.4826 + 1e-3
        thr = max(med + 6 * mad, 2.5 * med)
        if np.mean(g > thr) > 0.08:                              # paint is only a small part of a road
            thr = float(np.percentile(g, 92))
        if prev_thr:                                             # a jumpy threshold makes jumpy lines
            thr = 0.7 * prev_thr + 0.3 * thr
    return road, thin_runs(road & (refl > thr), xyz), thr


def thin_runs(mask, xyz, max_width=0.45):
    """
    Keep only narrow bright stripes. Each row of the range image is one laser
    sweeping across the road, so it crosses a lane line as a short run of
    bright pixels (10-30 cm). Bright dirt, leaves, gravel or a light concrete
    shoulder give long runs and are dropped.
    """
    H, W = mask.shape
    left = np.zeros_like(mask)
    left[:, 1:] = mask[:, :-1]
    right = np.zeros_like(mask)
    right[:, :-1] = mask[:, 1:]
    rs, cs = np.nonzero(mask & ~left)                            # run starts (row-major order)
    re, ce = np.nonzero(mask & ~right)                           # run ends, same order
    width = np.linalg.norm(xyz[re, ce] - xyz[rs, cs], axis=1)
    keep = ((width <= max_width) & (ce > cs)).astype(np.int32)  # single pixels are speckle
    marks = np.zeros((H, W + 1), np.int32)
    np.add.at(marks, (rs, cs), keep)
    np.add.at(marks, (re, ce + 1), -keep)
    thin = (np.cumsum(marks[:, :W], axis=1) > 0).astype(np.uint8)

    # A real line continues into the next laser row: demand a neighbour above or below
    near = cv2.dilate(thin, np.ones((1, 5), np.uint8))
    support = np.zeros_like(thin)
    support[1:] |= near[:-1]
    support[:-1] |= near[1:]
    return (thin & support) > 0


# --------------------------------------------------------------------------- #
# Road direction and lane lines
# --------------------------------------------------------------------------- #
def wrap_half(a):
    """Wrap an axis angle difference to (-90, 90] degrees (in radians)."""
    return (a + math.pi / 2) % math.pi - math.pi / 2


def best_angle(pts, cands, res=0.1, half=15.0):
    """Angle for which the paint points pile up in the sharpest sideways histogram."""
    nb = int(2 * half / res)
    v = -pts[:, :1] * np.sin(cands) + pts[:, 1:2] * np.cos(cands)      # N x K
    idx = np.floor((v + half) / res).astype(np.int64)
    ok = (idx >= 0) & (idx < nb)
    flat = (idx + np.arange(len(cands)) * nb)[ok]
    h = np.bincount(flat, minlength=nb * len(cands)).reshape(len(cands), nb).astype(np.float64)
    return float(cands[np.argmax((h ** 2).sum(axis=1))])


def road_angle(pts, prev):
    """Direction of the road (as an axis, 0..180 deg), smoothed over time."""
    pts = pts[np.hypot(pts[:, 0], pts[:, 1]) < 30]
    if len(pts) < 30:
        return prev
    if prev is None:
        coarse = best_angle(pts, np.radians(np.arange(0, 180, 1.0)))
    else:
        coarse = best_angle(pts, prev + np.radians(np.arange(-8, 8.01, 0.5)))
    fine = best_angle(pts, coarse + np.radians(np.arange(-1, 1.01, 0.1)))
    if prev is None:
        return fine
    return prev + 0.5 * wrap_half(fine - prev)


def road_frame(theta, fwd):
    """Unit vectors along the road (pointing forward) and to the left."""
    r = np.array([math.cos(theta), math.sin(theta)])
    if r @ fwd < 0:
        r = -r
    return r, np.array([-r[1], r[0]])


def fit_poly(u, v):
    """v(u) as a straight line, or a gentle curve when there is enough data."""
    deg = 2 if (np.ptp(u) > 25 and len(u) > 40) else 1
    coef = np.polyfit(u, v, deg)
    if deg == 2 and abs(coef[0]) > 0.01:                         # tighter than ~50 m radius -> distrust
        coef = np.polyfit(u, v, 1)
    return np.concatenate([np.zeros(3 - len(coef)), coef])       # always [c2, c1, c0]


def find_lines(u, v, fit_range=30.0):
    """Lane lines from paint points given in road coordinates."""
    near = np.abs(u) < fit_range
    u, v = u[near], v[near]
    if len(u) < 20:
        return []
    res, half = 0.1, 15.0
    h, edges = np.histogram(v, bins=np.arange(-half, half + res / 2, res))
    h = np.convolve(h, np.array([1, 2, 3, 2, 1]) / 9.0, mode='same')

    peaks, floor = [], max(3.0, 0.15 * h.max())
    for i in np.argsort(h)[::-1]:
        if h[i] < floor:
            break
        c = (edges[i] + edges[i + 1]) / 2
        if all(abs(c - q) >= 2.0 for q in peaks):                # lanes are at least ~2.3 m apart
            peaks.append(c)

    lines = []
    for c in peaks:
        sel = np.abs(v - c) < 0.4
        if sel.sum() < 10:
            continue
        coef = fit_poly(u[sel], v[sel])
        sel = np.abs(v - np.polyval(coef, u)) < 0.25             # refine around the first fit
        if sel.sum() < 10 or np.ptp(u[sel]) < 5:
            continue
        coef = fit_poly(u[sel], v[sel])
        lines.append(dict(coef=coef, v0=float(coef[2]), n=int(sel.sum()),
                          umin=float(u[sel].min()), umax=float(u[sel].max())))
    return sorted(lines, key=lambda l: l['v0'])


def closest_line(lines, v0, gate=0.8):
    best = min(lines, key=lambda l: abs(l['v0'] - v0), default=None)
    return best if best is not None and abs(best['v0'] - v0) < gate else None


def build_lane(L, R, width):
    """Coefficients of both lines; a missing side is placed one lane width away."""
    if L is None and R is None:
        return None, None, False
    shift = np.array([0.0, 0.0, width])
    lc = L['coef'].copy() if L is not None else R['coef'] + shift
    rc = R['coef'].copy() if R is not None else L['coef'] - shift
    return lc, rc, (L is None) != (R is None)


def pick_fresh(lines, w):
    """Own lane from this frame alone: nearest lines on both sides of the car."""
    left = [l for l in lines if 0 < l['v0'] < 1.5 * w]
    right = [l for l in lines if -1.5 * w < l['v0'] < 0]
    L = min(left, key=lambda l: l['v0']) if left else None
    R = max(right, key=lambda l: l['v0']) if right else None
    if L is not None and R is not None and not (2.3 <= L['v0'] - R['v0'] <= 5.0):
        if L['n'] >= R['n']:                                     # implausible width: trust the stronger
            R = None
        else:
            L = None
    # A single line more than one lane away: step it towards the car by whole lane widths
    if L is not None and R is None and L['v0'] > w:
        L = dict(L, coef=L['coef'] - [0, 0, w], v0=L['v0'] - w)
    if R is not None and L is None and R['v0'] < -w:
        R = dict(R, coef=R['coef'] + [0, 0, w], v0=R['v0'] + w)
    return build_lane(L, R, w)


def pick_tracked(lines, state):
    """Own lane by following the two lines of the last frame (they move only centimetres)."""
    w = state.width
    L = closest_line(lines, state.left[2])
    R = closest_line(lines, state.right[2])
    # The car drove over a line: it changes sides and the next line takes its place
    # (0.3 m hysteresis, so a car right on the line does not flip back and forth)
    if L is not None and L['v0'] < -0.3:
        R, L = L, closest_line(lines, L['v0'] + w)
    elif R is not None and R['v0'] > 0.3:
        L, R = R, closest_line(lines, R['v0'] - w)
    return build_lane(L, R, w)                                   # (None, None) -> keep last lane


def pick_ego_lane(lines, state, relock_after=5):
    """
    Own lane. Tracking keeps it stable, but a wrong start would then stick.
    So the lane found in this frame alone is compared every frame: if it is
    built from two real lines and keeps disagreeing with the tracked lane for
    `relock_after` frames, the tracker jumps to it. Returns (left, right,
    estimated, relocked).
    """
    fresh = pick_fresh(lines, state.width)
    if not state.ok:
        return (*fresh, False)
    tracked = pick_tracked(lines, state)
    if fresh[0] is not None and not fresh[2]:
        ref = tracked if tracked[0] is not None else (state.left, state.right)
        differs = abs(fresh[0][2] - ref[0][2]) > 0.8 or abs(fresh[1][2] - ref[1][2]) > 0.8
        state.disagree = state.disagree + 1 if differs else 0
        if state.disagree >= relock_after:
            state.disagree = 0
            state.left = state.right = None                      # no smoothing across a re-lock
            return (*fresh, True)
    else:
        state.disagree = 0
    return (*tracked, False)


class LaneState:
    """Own lane, smoothed over frames and held for a few frames when lost."""

    def __init__(self, width):
        self.left = self.right = None
        self.width = width
        self.estimated = False
        self.missed = 0
        self.span = (0, 0)              # lanes shown: from span[0] (right) to span[1] (left), 0 = own lane
        self.disagree = 0               # frames in which this frame's own lane differs from the tracked one

    @property
    def ok(self):
        return self.left is not None

    def update(self, lc, rc, estimated):
        if lc is None:
            self.missed += 1
            if self.missed > 5:
                self.left = self.right = None
            return
        self.missed = 0
        for side, new in (('left', lc), ('right', rc)):
            old = getattr(self, side)
            if old is not None and abs(old[2] - new[2]) < 0.8:   # same line -> smooth
                new = 0.3 * old + 0.7 * new
            setattr(self, side, new)                              # otherwise a new line (lane change)
        self.estimated = estimated
        if not estimated:
            self.width = 0.8 * self.width + 0.2 * (self.left[2] - self.right[2])

    def update_span(self, lines):
        """Neighbour lanes exist only where real lines bound them (no lanes on the sidewalk)."""
        if not self.ok or not lines:
            return
        vr0, w = self.right[2], self.left[2] - self.right[2]
        if w < 2.0:
            return
        idx = [0, 1]                                              # own right and left line
        for l in lines:
            j = (l['v0'] - vr0) / w
            if abs(j - round(j)) < 0.25:                          # sits where a lane line should be
                idx.append(int(round(j)))
        self.span = (max(min(idx), -3), min(max(idx) - 1, 3))


def lane_index(u, v, state):
    """Lane number of road points: 0 = own lane, +1 = first lane to the left, -1 = to the right."""
    vr = np.polyval(state.right, u)
    w = np.maximum(np.polyval(state.left, u) - vr, 1.0)
    k = np.floor((v - vr) / w).astype(np.int16)
    ok = (k >= state.span[0]) & (k <= state.span[1]) & (np.abs(u) < 40)
    return np.where(ok, k, np.int16(-99))


# --------------------------------------------------------------------------- #
# Own vehicle and other vehicles relative to the lane
# --------------------------------------------------------------------------- #
def ego_gaps(state, psi, args):
    """Smallest distance of the car corners to the left and right line (negative = over the line)."""
    hl, hw = args.car_length / 2, args.car_width / 2
    cx = np.array([hl, hl, -hl, -hl])
    cy = np.array([hw, -hw, -hw, hw])
    cu = cx * math.cos(psi) - cy * math.sin(psi)
    cv = cx * math.sin(psi) + cy * math.cos(psi)
    left_gap = float(np.min(np.polyval(state.left, cu) - cv))
    right_gap = float(np.min(cv - np.polyval(state.right, cu)))
    return left_gap, right_gap, np.stack([cu, cv], axis=1)


def classify(left_gap, right_gap, warn):
    side = 'LEFT' if left_gap < right_gap else 'RIGHT'
    gap = min(left_gap, right_gap)
    if gap < 0:
        return 'CROSSING', side
    if gap < warn:
        return 'DRIFTING', side
    return 'IN LANE', ''


def assign_vehicle(d, state, r, lv):
    """
    Lane of a detected vehicle and whether it sits on a lane line. Vehicles
    outside the lanes bounded by real lines (other side of a barrier, parking,
    another road) get no lane.
    """
    u, v = float(d.center[:2] @ r), float(d.center[:2] @ lv)
    if abs(u) > 60 or abs(v) > 15:
        return None
    out = dict(lane=None, on_line=False, u=u, v=v)
    vl, vr = np.polyval(state.left, u), np.polyval(state.right, u)
    w = vl - vr
    if w < 2.0:
        return out
    k = int(np.floor((v - vr) / w))
    if not state.span[0] <= k <= state.span[1]:
        return out
    half = 0.9 if d.group == 'vehicle' else 0.4
    out['on_line'] = any(abs(v - (vr + j * w)) < half - 0.3 for j in (k, k + 1))
    out['lane'] = LANE_NAMES.get(k, f'lane {k:+d}')
    return out


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #
def bev_px(u, v):
    x = (np.asarray(u, dtype=np.float64) - BEV_U[0]) * BEV_SCALE
    y = (BEV_V - np.asarray(v, dtype=np.float64)) * BEV_SCALE
    return np.stack([x, y], axis=-1).astype(np.int32)


def paint_points(img, u, v, color, dilate=False):
    h, w = img.shape[:2]
    p = bev_px(u, v)
    ok = (p[:, 0] >= 0) & (p[:, 0] < w) & (p[:, 1] >= 0) & (p[:, 1] < h)
    if not dilate:
        img[p[ok, 1], p[ok, 0]] = color
        return
    m = np.zeros((h, w), np.uint8)
    m[p[ok, 1], p[ok, 0]] = 1
    img[cv2.dilate(m, np.ones((3, 3), np.uint8)) > 0] = color


def draw_curve(img, coef, u0, u1, color, thick, dashed=False):
    us = np.linspace(u0, u1, 60)
    pts = bev_px(us, np.polyval(coef, us))
    if not dashed:
        cv2.polylines(img, [pts], False, color, thick, cv2.LINE_AA)
        return
    for k in range(0, len(pts) - 1, 4):
        cv2.polylines(img, [pts[k:k + 3]], False, color, thick, cv2.LINE_AA)


def render_bev(ctx, args):
    W = int((BEV_U[1] - BEV_U[0]) * BEV_SCALE)
    H = int(2 * BEV_V * BEV_SCALE)
    img = np.full((H, W, 3), 18, np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX

    for m in range(int(BEV_U[0]), int(BEV_U[1]) + 1, 10):
        x = int((m - BEV_U[0]) * BEV_SCALE)
        cv2.line(img, (x, 0), (x, H - 1), (40, 40, 40), 1)
        cv2.putText(img, f'{m} m', (x + 4, H - 10), font, 0.6, (110, 110, 110), 1, cv2.LINE_AA)
    for m in range(-int(BEV_V), int(BEV_V) + 1, 5):
        y = int((BEV_V - m) * BEV_SCALE)
        cv2.line(img, (0, y), (W - 1, y), (32, 32, 32), 1)

    if ctx.get('road') is not None:
        paint_points(img, *ctx['road'], (55, 55, 55))
        paint_points(img, *ctx['obstacles'], (110, 110, 110))
    state, status = ctx['state'], ctx['status']
    color = STATUS_COLORS[status]

    if state.ok:
        # Every lane between real lines gets its own colour; own lane shows the status
        us = np.linspace(-15, 50, 40)
        vr, vl = np.polyval(state.right, us), np.polyval(state.left, us)
        overlay = img.copy()
        labels = []
        for k in range(state.span[0], state.span[1] + 1):
            right_edge, left_edge = vr + k * (vl - vr), vr + (k + 1) * (vl - vr)
            poly = np.concatenate([bev_px(us, left_edge), bev_px(us[::-1], right_edge[::-1])])
            cv2.fillPoly(overlay, [poly], lane_color(k, status))
            labels.append((k, (left_edge[-4] + right_edge[-4]) / 2))
        img = cv2.addWeighted(overlay, 0.22, img, 0.78, 0)
        for k, vc in labels:
            x, y = bev_px(us[-4], vc)
            name = LANE_NAMES.get(k, f'lane {k:+d}')
            (tw, th), _ = cv2.getTextSize(name, font, 0.8, 2)
            cv2.putText(img, name, (int(x) - tw // 2, int(y) + th // 2), font, 0.8,
                        (235, 235, 235), 2, cv2.LINE_AA)

    if ctx.get('paint') is not None:
        pu, pv, ego = ctx['paint']
        paint_points(img, pu[~ego], pv[~ego], PAINT_COLOR, dilate=True)
        paint_points(img, pu[ego], pv[ego], EGO_LINE_COLOR, dilate=True)

    for l in ctx['lines']:
        draw_curve(img, l['coef'], l['umin'], l['umax'], (190, 190, 190), 1)
    if state.ok:
        draw_curve(img, state.left, -15, 50, EGO_LINE_COLOR, 3, dashed=state.estimated)
        draw_curve(img, state.right, -15, 50, EGO_LINE_COLOR, 3, dashed=state.estimated)

    # Own vehicle
    if ctx['footprint'] is not None:
        fp = bev_px(ctx['footprint'][:, 0], ctx['footprint'][:, 1])
        overlay = img.copy()
        cv2.fillPoly(overlay, [fp], color)
        img = cv2.addWeighted(overlay, 0.55, img, 0.45, 0)
        cv2.polylines(img, [fp], True, color, 2, cv2.LINE_AA)
    c = bev_px(0, 0)
    tip = bev_px(3.5 * math.cos(ctx['psi']), 3.5 * math.sin(ctx['psi']))
    cv2.arrowedLine(img, tuple(int(t) for t in c), tuple(int(t) for t in tip), (255, 255, 255), 2, cv2.LINE_AA, tipLength=0.3)

    # Other vehicles
    for d, lane in ctx['vehicles']:
        if lane['lane'] is None:                                 # not on our road: grey, no lane
            vc = (130, 130, 130)
        else:
            vc = (60, 60, 230) if lane['on_line'] else COLORS[d.group]
        hl, hw = (2.25, 0.9) if d.group == 'vehicle' else (1.0, 0.4)
        p1 = bev_px(lane['u'] - hl, lane['v'] + hw)
        p2 = bev_px(lane['u'] + hl, lane['v'] - hw)
        cv2.rectangle(img, tuple(int(t) for t in p1), tuple(int(t) for t in p2), vc, 2)
        tid = f"#{d.track['id']} " if d.track is not None else ''
        text = f"{tid}{NAMES[d.cls]}"
        if lane['lane'] is not None:
            text += f" | {lane['lane']}" + (' | ON LINE' if lane['on_line'] else '')
        draw_label(img, text, int(p1[0]), int(p1[1]), vc, scale=0.6)

    cv2.putText(img, "bird's-eye view along the road  |  grid 10 m", (14, 32), font, 0.8, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.putText(img, 'driving direction  ->', (W - 330, 32), font, 0.8, (200, 200, 200), 1, cv2.LINE_AA)
    return img


def render_panel(ctx, history, args, height):
    W = 896
    img = np.full((height, W, 3), 28, np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    status, side = ctx['status'], ctx['side']
    color = STATUS_COLORS[status]

    cv2.putText(img, 'LANE KEEPING', (40, 60), font, 0.9, (170, 170, 170), 2, cv2.LINE_AA)
    cv2.rectangle(img, (40, 85), (W - 40, 185), color, -1)
    cv2.putText(img, f'{status} {side}'.strip(), (64, 155), font, 2.0, (0, 0, 0), 4, cv2.LINE_AA)

    def fmt(x, unit, sign=True):
        return '-' if x is None else (f'{x:+.2f} {unit}' if sign else f'{x:.2f} {unit}')

    state = ctx['state']
    rows = [
        ('offset from centre', fmt(ctx['offset'], 'm') + ('  (left)' if (ctx['offset'] or 0) > 0.05
                                                         else '  (right)' if (ctx['offset'] or 0) < -0.05 else '')),
        ('lane width', fmt(state.width if state.ok else None, 'm', False) + ('  (estimated)' if state.estimated else '')),
        ('heading to lane', f"{math.degrees(ctx['psi']):+.1f} deg" if state.ok else '-'),
        ('gap left / right', '-' if ctx['left_gap'] is None else f"{ctx['left_gap']:.2f} / {ctx['right_gap']:.2f} m"),
        ('lateral speed', fmt(ctx['vlat'] if state.ok else None, 'm/s')),
        ('time to line', '-' if ctx['tlc'] is None else f"{ctx['tlc']:.1f} s"),
        ('lane changes', str(ctx['lane_changes'])),
        ('lines found  |  paint thr', f"{len(ctx['lines'])}  |  {ctx['thr']:.0f}"),
    ]
    for k, (name, value) in enumerate(rows):
        y = 240 + k * 44
        cv2.putText(img, name, (40, y), font, 0.8, (150, 150, 150), 1, cv2.LINE_AA)
        cv2.putText(img, value, (430, y), font, 0.8, (235, 235, 235), 2, cv2.LINE_AA)

    # Offset history: centre line, and where a wheel touches a line
    x0, x1, y0, y1 = 60, W - 40, 620, height - 50
    cv2.rectangle(img, (x0, y0), (x1, y1), (60, 60, 60), 1)
    span = 2.0
    to_y = lambda o: int((y0 + y1) / 2 - o / span * (y1 - y0) / 2)
    cv2.putText(img, 'offset from lane centre, last 200 frames', (x0, y0 - 14), font, 0.6, (150, 150, 150), 1, cv2.LINE_AA)
    cv2.line(img, (x0, to_y(0)), (x1, to_y(0)), (90, 90, 90), 1)
    edge = max(state.width / 2 - args.car_width / 2, 0.1)
    for s in (1, -1):
        y = to_y(s * edge)
        for x in range(x0, x1, 16):
            cv2.line(img, (x, y), (min(x + 8, x1), y), STATUS_COLORS['CROSSING'], 1)
    for lbl, o in (('+2 m left', span * 0.9), ('-2 m right', -span * 0.9)):
        cv2.putText(img, lbl, (x0 + 6, to_y(o) + 5), font, 0.5, (120, 120, 120), 1, cv2.LINE_AA)
    n = history.maxlen
    for k, (o, st) in enumerate(history):
        if o is None:
            continue
        x = int(x0 + (k + n - len(history)) / (n - 1) * (x1 - x0))
        cv2.circle(img, (x, to_y(max(-span, min(span, o)))), 3, STATUS_COLORS[st], -1, cv2.LINE_AA)
    return img


def render_pano(img, lane_px, lane_tags, paint, ego_paint, vehicles, frame_idx, status, side, ms, stretch):
    H, W = img.shape[:2]
    size = (W, H * stretch)
    big = cv2.resize(img, size, interpolation=cv2.INTER_CUBIC)

    # Tint the road surface of every lane (pixel-aligned, so straight from the lane numbers)
    lanes = cv2.resize(lane_px, size, interpolation=cv2.INTER_NEAREST)
    for k in np.unique(lanes[lanes > -99]):
        mask = lanes == k
        big[mask] = ((1 - LANE_ALPHA) * big[mask] + LANE_ALPHA * np.array(lane_color(int(k), status))).astype(np.uint8)

    m = cv2.resize(paint.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
    e = cv2.resize(ego_paint.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
    for mask, col in ((m & ~e, PAINT_COLOR), (e, EGO_LINE_COLOR)):
        big[mask] = (0.3 * big[mask] + 0.7 * np.array(col)).astype(np.uint8)

    for k, row, col in lane_tags:
        draw_label(big, LANE_NAMES.get(k, f'lane {k:+d}'), col, row * stretch, lane_color(k, status), scale=0.6)

    for d, lane in vehicles:
        col = (60, 60, 230) if lane is not None and lane['on_line'] else COLORS[d.group]
        y1, y2 = int(d.y1 * stretch), int(d.y2 * stretch)
        shifts = [0] + ([W] if d.x1 < 0 else []) + ([-W] if d.x2 > W else [])
        for sh in shifts:
            cv2.rectangle(big, (int(d.x1 + sh), y1), (int(d.x2 + sh), y2), col, 2)
        text = NAMES[d.cls]
        if d.dist is not None:
            text += f' {d.dist:.1f} m'
        if lane is not None and lane['lane'] is not None:
            text += f" | {lane['lane']}" + (' | ON LINE' if lane['on_line'] else '')
        draw_label(big, text, min(max(d.x1, 0), W - 1), y1, col)

    text = f'frame {frame_idx}   |   {status} {side}'.rstrip() + f'   |   {ms:.0f} ms'
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
    cv2.rectangle(big, (8, 8), (8 + tw + 20, 8 + th + 18), STATUS_COLORS[status], -1)
    cv2.putText(big, text, (18, 8 + th + 9), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA)
    return big


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def save_plot(rows, warn, path):
    """Offset and line gaps over time, shaded by status. Needs matplotlib."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    if len(rows) < 2:
        return False
    t = np.array([r['time_s'] for r in rows], dtype=float)
    dt = float(np.median(np.diff(t)))
    status = [r['status'] for r in rows]
    changes = [(r['time_s'], r['lane_change']) for r in rows if r['lane_change']]
    shade = {'DRIFTING': '#fbb315', 'CROSSING': '#dc3c3d', 'NO LANE': '#b3b3b3'}

    def series(key):
        # Break the line at lane changes instead of drawing a jump
        tt, yy = [], []
        for r in rows:
            if r['lane_change']:
                tt.append(r['time_s'] - dt / 2)
                yy.append(np.nan)
            tt.append(r['time_s'])
            yy.append(np.nan if r[key] == '' else float(r[key]))
        return np.array(tt), np.array(yy)

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, 6.5), sharex=True)
    for ax in (a1, a2):
        k = 0
        while k < len(rows):                                     # one span per run of equal status
            j = k
            while j + 1 < len(rows) and status[j + 1] == status[k]:
                j += 1
            if status[k] in shade:
                ax.axvspan(t[k] - dt / 2, t[j] + dt / 2, color=shade[status[k]], alpha=0.2, linewidth=0)
            k = j + 1
        for tc, side in changes:
            ax.axvline(tc - dt / 2, color='#666666', linewidth=1, linestyle=':')
        ax.grid(color='#e6e6e6', linewidth=0.8)
        ax.spines[['top', 'right']].set_visible(False)

    a1.plot(*series('offset_m'), color='#257de0', linewidth=2)
    a1.axhline(0, color='#999999', linewidth=1)
    a1.set_ylabel('offset from lane centre (m)\n+ = left')
    for tc, side in changes:
        a1.annotate(f'lane change {side}', (tc - dt / 2, 1.0), xycoords=('data', 'axes fraction'),
                    xytext=(4, -12), textcoords='offset points', fontsize=9, color='#444444')
    handles = [plt.Rectangle((0, 0), 1, 1, color=c, alpha=0.35) for s, c in shade.items() if s in status]
    labels = [s.lower() for s in shade if s in status]
    if handles:
        a1.legend(handles, labels, loc='upper right', frameon=False, fontsize=9)

    a2.plot(*series('left_gap_m'), color='#257de0', linewidth=2, label='gap to left line')
    a2.plot(*series('right_gap_m'), color='#f47230', linewidth=2, label='gap to right line')
    a2.axhline(0, color='#dc3c3d', linewidth=1)
    a2.axhline(warn, color='#999999', linewidth=1, linestyle='--')
    a2.set_ylabel('gap car edge to line (m)')
    a2.set_xlabel('time (s)')
    a2.legend(loc='upper right', frameon=False, fontsize=9)

    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return True


# --------------------------------------------------------------------------- #
# Main loop
# --------------------------------------------------------------------------- #
def main():
    args = parse_args()
    out_dir = os.path.expanduser(args.out)
    frames_dir = os.path.join(out_dir, 'frames')
    os.makedirs(frames_dir if args.save_every > 0 else out_dir, exist_ok=True)

    source = open_source(args.osf)
    info = get_sensor_info(source)
    xyz_lut = XYZLut(info)
    period = sensor_period(info)
    fwd = np.array(FORWARD[args.forward])

    model = None
    if not args.no_yolo:
        from ultralytics import YOLO
        model = YOLO(args.model)
    tracker = Tracker()
    state = LaneState(args.lane_width)
    rand = np.random.default_rng(0)

    plane = theta = paint_thr = None
    prev_offset = prev_t = None
    vlat = 0.0
    lane_changes = []
    history = deque(maxlen=200)
    rows = []
    writer = None
    done = saved = 0
    t_start = time.time()
    video_path = os.path.join(out_dir, 'lanes.mp4')

    try:
        for i, item in enumerate(source):
            if i < args.start:
                continue
            scan = first_scan(item)
            if scan is None:
                continue
            t0 = time.time()
            t_now = scan_time(scan)
            if t_now is None:
                t_now = i * period

            # 1. Tables
            rng = destagger_any(info, scan.field('RANGE'))
            xyz = destagger_any(info, xyz_lut(scan).astype(np.float32))
            refl = destagger_any(info, read_field(scan, ('REFLECTIVITY', 'SIGNAL')).astype(np.float32))
            try:
                img = tone_map(destagger_any(info, scan.field('RGB').astype(np.float32)))
            except Exception:                                    # sensors without colour
                g = cv2.normalize(refl, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
                img = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
            valid = rng > 0

            # 2-5. Road, paint, direction, lines
            plane = fit_ground(xyz, valid, plane, rand)
            road = np.zeros(rng.shape, bool)
            paint = np.zeros(rng.shape, bool)
            ego_paint = np.zeros(rng.shape, bool)
            lane_px = np.full(rng.shape, -99, np.int16)
            lane_tags = []
            thr, lines, pu = 0.0, [], None
            if plane is not None:
                road, paint, thr = find_paint(xyz, valid, refl, plane, args, paint_thr)
                paint_thr = thr
                theta = road_angle(xyz[paint][:, :2], theta)
            r = lv = None
            if plane is not None and theta is not None:
                r, lv = road_frame(theta, fwd)
                pts = xyz[paint][:, :2]
                pu, pv = pts @ r, pts @ lv
                lines = find_lines(pu, pv)

                # 6. Own lane and the lanes next to it
                lc, rc, est, relocked = pick_ego_lane(lines, state)
                state.update(lc, rc, est)
                if relocked:
                    print(f'  -> lane re-locked at frame {i}')
                    prev_offset = None                           # a re-lock is not a lane change
                state.update_span(lines)
                if state.ok:
                    rp = xyz[road][:, :2]
                    ru, rv = rp @ r, rp @ lv
                    k_road = lane_index(ru, rv, state)
                    lane_px[road] = k_road
                    rows_idx, cols_idx = np.nonzero(road)
                    vr_t = {t: np.polyval(state.right, t) for t in (12.0, -10.0)}
                    w_t = {t: np.polyval(state.left, t) - vr_t[t] for t in vr_t}
                    for k in range(state.span[0], state.span[1] + 1):
                        sel = k_road == k
                        if not sel.any():
                            continue
                        for t in (12.0, -10.0):              # one name tag ahead, one behind
                            target_v = vr_t[t] + (k + 0.5) * w_t[t]
                            dist = np.where(sel, np.abs(ru - t) + np.abs(rv - target_v), np.inf)
                            j = int(np.argmin(dist))
                            if dist[j] < 3.0:
                                lane_tags.append((k, int(rows_idx[j]), int(cols_idx[j])))

            # 7. Own vehicle relative to the lane
            status, side = 'NO LANE', ''
            psi, offset, left_gap, right_gap, footprint, tlc = 0.0, None, None, None, None, None
            if r is not None:
                psi = math.atan2(fwd @ lv, fwd @ r)
            if r is not None and state.ok:
                left_gap, right_gap, footprint = ego_gaps(state, psi, args)
                status, side = classify(left_gap, right_gap, args.warn)
                offset = -(state.left[2] + state.right[2]) / 2
                near = ((np.abs(pv - np.polyval(state.left, pu)) < 0.3) |
                        (np.abs(pv - np.polyval(state.right, pu)) < 0.3))
                ego_paint[paint] = near

            change = ''
            if offset is not None and prev_offset is not None and t_now > prev_t:
                jump = offset - prev_offset
                if abs(jump) > 0.5 * state.width:                # the reference lane switched
                    lane_changes.append((i, 'left' if jump < 0 else 'right'))
                    change = lane_changes[-1][1]
                    print(f'  -> lane change to the {lane_changes[-1][1]} at frame {i}')
                    vlat = 0.0
                else:
                    vlat = 0.6 * vlat + 0.4 * jump / (t_now - prev_t)
            if offset is None:
                prev_offset, vlat = None, 0.0
            else:
                prev_offset, prev_t = offset, t_now
                if vlat > 0.05:
                    tlc = max(left_gap, 0.0) / vlat
                elif vlat < -0.05:
                    tlc = max(right_gap, 0.0) / -vlat
                if tlc is not None and (tlc > 10 or status == 'CROSSING'):
                    tlc = None

            # 8. Other vehicles
            vehicles = []
            if model is not None:
                dets = detect(model, img, args, list(NAMES))
                for d in dets:
                    measure(d, xyz, rng)
                dets = merge(dets, rng.shape[1])
                tracker.update(dets)
                for d in dets:
                    lane = None
                    if r is not None and state.ok and d.center is not None and d.group != 'person':
                        lane = assign_vehicle(d, state, r, lv)
                    vehicles.append((d, lane))
            ms = (time.time() - t0) * 1000

            # 9. Render
            history.append((offset, status))
            ctx = dict(state=state, status=status, side=side, psi=psi, offset=offset,
                       left_gap=left_gap, right_gap=right_gap, vlat=vlat, tlc=tlc,
                       lane_changes=len(lane_changes), lines=lines, thr=thr, footprint=footprint,
                       vehicles=[(d, l) for d, l in vehicles if l is not None],
                       road=None, obstacles=None, paint=None)
            if r is not None:
                sub = valid[::2, ::2] & (np.hypot(xyz[::2, ::2, 0], xyz[::2, ::2, 1]) < 70)
                p = xyz[::2, ::2][sub]
                hgt = p @ plane[:3] + plane[3]
                on_road, obst = np.abs(hgt) < 0.15, (hgt > 0.3) & (hgt < 3.0)
                ctx['road'] = (p[on_road, :2] @ r, p[on_road, :2] @ lv)
                ctx['obstacles'] = (p[obst, :2] @ r, p[obst, :2] @ lv)
                ctx['paint'] = (pu, pv, ego_paint[paint])

            pano = render_pano(img, lane_px, lane_tags, paint, ego_paint, vehicles, i, status, side, ms, args.stretch)
            bev = render_bev(ctx, args)
            panel = render_panel(ctx, history, args, bev.shape[0])
            bottom = np.hstack([bev, panel])
            if bottom.shape[1] != pano.shape[1]:
                bottom = cv2.resize(bottom, (pano.shape[1], int(bottom.shape[0] * pano.shape[1] / bottom.shape[1])))
            canvas = np.vstack([pano, bottom])

            if args.save_every > 0 and done % args.save_every == 0:
                cv2.imwrite(os.path.join(frames_dir, f'lane_{i:04d}.jpg'), canvas, [cv2.IMWRITE_JPEG_QUALITY, 92])
                saved += 1

            if args.scale != 1.0:
                canvas = cv2.resize(canvas, None, fx=args.scale, fy=args.scale, interpolation=cv2.INTER_AREA)
            canvas = canvas[:canvas.shape[0] // 2 * 2, :canvas.shape[1] // 2 * 2]
            if writer is None:
                writer = cv2.VideoWriter(video_path, cv2.VideoWriter_fourcc(*'mp4v'),
                                         args.fps, (canvas.shape[1], canvas.shape[0]))
            writer.write(canvas)
            if args.show:
                cv2.imshow('rev8 lanes', cv2.resize(canvas, (1600, int(1600 * canvas.shape[0] / canvas.shape[1]))))
                if cv2.waitKey(1) & 0xFF in (27, ord('q')):
                    break

            f = lambda x, n=3: '' if x is None else round(x, n)
            rows.append(dict(frame=i, time_s=round(t_now, 3), status=status, side=side, offset_m=f(offset),
                             lane_width_m=f(state.width if state.ok else None),
                             heading_deg=f(math.degrees(psi) if state.ok else None, 2),
                             left_gap_m=f(left_gap), right_gap_m=f(right_gap),
                             lateral_speed_mps=f(vlat if offset is not None else None),
                             tlc_s=f(tlc, 2), lines=len(lines), estimated=int(state.estimated),
                             lane_change=change))

            done += 1
            msg = f'frame {i:5d}   {(status + " " + side).strip():15s}  offset {f(offset, 2)!s:>6} m   {ms:6.0f} ms'
            if args.frames:
                eta = (time.time() - t_start) / done * (args.frames - done)
                msg += f'   [{done}/{args.frames}, ~{eta:.0f} s left]'
            print(msg)
            if args.frames and done >= args.frames:
                break

    except KeyboardInterrupt:
        print('\ninterrupted - closing the outputs cleanly')
    finally:
        if writer is not None:
            writer.release()
        if args.show:
            cv2.destroyAllWindows()

    # Log, plot and summary
    csv_path = os.path.join(out_dir, 'lane_log.csv')
    if rows:
        t0_log = rows[0]['time_s']
        for row in rows:
            row['time_s'] = round(row['time_s'] - t0_log, 3)
        with open(csv_path, 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    plot_path = os.path.join(out_dir, 'lane_offset.png')
    plotted = save_plot(rows, args.warn, plot_path)

    counts = Counter(r['status'] for r in rows)
    print(f'\n{done} frames in {time.time() - t_start:.0f} s')
    for s in ('IN LANE', 'DRIFTING', 'CROSSING', 'NO LANE'):
        print(f'  {s:9s} {counts.get(s, 0):5d} frames  ({100 * counts.get(s, 0) / max(done, 1):5.1f} %)')
    print(f'  lane changes: {len(lane_changes)}' +
          (' -> ' + ', '.join(f'{d} @ frame {fr}' for fr, d in lane_changes) if lane_changes else ''))
    print(f'video : {video_path}')
    if rows:
        print(f'log   : {csv_path}')
    if plotted:
        print(f'plot  : {plot_path}')
    if saved:
        print(f'images: {saved} in {frames_dir}')


if __name__ == '__main__':
    main()
