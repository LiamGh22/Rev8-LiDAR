#!/usr/bin/env python3
"""
Object detection on Ouster Rev8 colour lidar data.

YOLO runs on the lidar's native RGB panorama. Because the RGB image and the
point cloud are pixel-aligned, every 2D detection is lifted to 3D without any
camera-lidar calibration.

Pipeline per frame:
  1. read scan, destagger RGB / RANGE / XYZ
  2. tone mapping + grey-world white balance
  3. stretch height x2 so that pixels cover a square angle
  4. sliced inference: overlapping tiles + a tile across the 0/360 seam
     + one global pass for very large / close objects
  5. lidar-aware duplicate removal (IoU, containment and depth)
  6. distance and 3D extent from the points inside each box
  7. simple 3D tracker for stable IDs and smoothed distances
  8. render panorama + bird's-eye view, write a video and annotated images

Outputs (default folder ~/rev8_out):
  detections.mp4          panorama on top, bird's-eye view below
  frames/frame_XXXX.jpg   full-resolution panorama with detections, every frame
"""
import argparse
import os
import time
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np
from ouster.sdk import open_source
from ultralytics import YOLO

try:
    from ouster.sdk.core import destagger, XYZLut
except ImportError:
    from ouster.sdk.client import destagger, XYZLut


# COCO classes we care about and how they are grouped
NAMES = {0: 'person', 1: 'bicycle', 2: 'car', 3: 'motorcycle', 5: 'bus', 7: 'truck'}
GROUP = {0: 'person', 1: 'two_wheeler', 3: 'two_wheeler', 2: 'vehicle', 5: 'vehicle', 7: 'vehicle'}
COLORS = {'person': (0, 215, 255), 'two_wheeler': (255, 170, 0), 'vehicle': (90, 230, 90)}  # BGR

# Max front-to-back depth of an object (m), used to cut away background points
OBJECT_DEPTH = {'person': 1.0, 'two_wheeler': 2.0, 'vehicle': 5.0}
# Max movement between two frames for the tracker (m)
TRACK_GATE = {'person': 2.0, 'two_wheeler': 3.0, 'vehicle': 4.0}

IOU_THRESHOLD = 0.45   # boxes overlapping more than this are duplicates
IOS_THRESHOLD = 0.60   # a box lying mostly inside another box is a duplicate
JPEG_QUALITY = 95


# --------------------------------------------------------------------------- #
# Command line
# --------------------------------------------------------------------------- #
def parse_args():
    p = argparse.ArgumentParser(description='YOLO + 3D on Ouster Rev8 colour lidar')
    p.add_argument('osf', help='recording (.osf)')
    p.add_argument('--frames', type=int, default=0, help='frames to process (0 = all)')
    p.add_argument('--start', type=int, default=0, help='skip the first N frames')
    p.add_argument('--model', default='yolov8n.pt', help='e.g. yolo26s.pt for better accuracy')
    p.add_argument('--conf', type=float, default=0.30, help='minimum confidence')
    p.add_argument('--imgsz', type=int, default=1024, help='inference size for tiles')
    p.add_argument('--tile', type=int, default=1024, help='tile width in pixels')
    p.add_argument('--overlap', type=int, default=512, help='tile overlap in pixels')
    p.add_argument('--stretch', type=int, default=2, help='vertical stretch factor')
    p.add_argument('--no-global', action='store_true', help='skip the full-panorama pass (faster)')
    p.add_argument('--out', default='~/rev8_out', help='output folder')
    p.add_argument('--scale', type=float, default=0.5, help='output video scale')
    p.add_argument('--fps', type=float, default=5.0, help='output video frame rate')
    p.add_argument('--save-every', type=int, default=1,
                   help='save an annotated image every N frames (1 = every frame, 0 = never)')
    p.add_argument('--save-bev', action='store_true',
                   help="saved images also contain the bird's-eye view")
    p.add_argument('--show', action='store_true', help='show a live window (q / Esc to stop)')
    return p.parse_args()


# --------------------------------------------------------------------------- #
# Reading Ouster data (works with old and new SDK versions)
# --------------------------------------------------------------------------- #
def get_sensor_info(source):
    for name in ('sensor_info', 'metadata'):
        v = getattr(source, name, None)
        if v is None:
            continue
        if callable(v):
            v = v()
        if isinstance(v, (list, tuple)):
            v = v[0]
        if v is not None:
            return v
    raise RuntimeError('could not read sensor info from the recording')


def first_scan(item):
    """SDK 2.x yields a FrameSet; older versions yield a LidarScan or a list."""
    if hasattr(item, 'h') and hasattr(item, 'fields'):
        return item
    try:
        for v in item:
            if hasattr(v, 'h'):
                return v
    except TypeError:
        pass
    return None


def destagger_any(info, a):
    """Destagger 2D (H, W) or 3D (H, W, C) arrays."""
    a = np.ascontiguousarray(a)
    if a.ndim == 2:
        return destagger(info, a)
    return np.stack([destagger(info, np.ascontiguousarray(a[..., c])) for c in range(a.shape[2])], axis=2)


def tone_map(rgb):
    """Lidar RGB (float, HDR) -> 8-bit BGR image with grey-world white balance."""
    a = rgb.astype(np.float32)
    valid = a.sum(axis=2) > 0
    if valid.any():
        mean = a[valid].mean(axis=0)
        a *= mean.mean() / np.maximum(mean, 1e-6)
        lo, hi = np.percentile(a[valid], (1, 99.5))
    else:
        lo, hi = 0.0, 1.0
    a = np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1) ** 0.6
    return cv2.cvtColor((a * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)


# --------------------------------------------------------------------------- #
# Detection
# --------------------------------------------------------------------------- #
@dataclass
class Det:
    # Box in original panorama pixels (H x W). x1 < 0 or x2 > W means it crosses the seam.
    x1: float
    y1: float
    x2: float
    y2: float
    score: float
    cls: int
    edge: bool                       # touches a tile border -> probably cut off
    dist: Optional[float] = None     # horizontal distance to the nearest surface (m)
    center: Optional[np.ndarray] = None
    size: Optional[np.ndarray] = None
    track: Optional[dict] = None

    @property
    def group(self):
        return GROUP[self.cls]

    @property
    def area(self):
        return max(self.x2 - self.x1, 0) * max(self.y2 - self.y1, 0)


def tile_starts(width, tile, overlap):
    step = tile - overlap
    starts = list(range(0, width - tile + 1, step))
    if starts[-1] != width - tile:
        starts.append(width - tile)
    return starts


def boxes_of(result):
    b = result.boxes
    return zip(b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy().astype(int))


def detect(model, img, args, classes):
    """Sliced inference over the 360 degree panorama."""
    H, W = img.shape[:2]
    s = args.stretch
    big = cv2.resize(img, (W, H * s), interpolation=cv2.INTER_CUBIC)

    # Extend the panorama to the right so one tile can cross the 0/360 seam
    ext = np.concatenate([big, big[:, :args.tile]], axis=1)
    starts = tile_starts(W, args.tile, args.overlap) + [W - args.tile // 2]
    tiles = [ext[:, x:x + args.tile] for x in starts]

    dets = []
    results = model.predict(tiles, conf=args.conf, imgsz=args.imgsz, classes=classes, verbose=False)
    for x0, r in zip(starts, results):
        for (bx1, by1, bx2, by2), score, c in boxes_of(r):
            edge = bx1 < 3 or bx2 > args.tile - 3
            x1, x2 = bx1 + x0, bx2 + x0
            if (x1 + x2) / 2 >= W:          # came from the seam tile -> wrap back
                x1, x2 = x1 - W, x2 - W
            dets.append(Det(x1, by1 / s, x2, by2 / s, float(score), int(c), edge))

    # One pass over the whole panorama catches objects too large for any tile
    if not args.no_global:
        r = model.predict(big, conf=args.conf, imgsz=W // 2, classes=classes, verbose=False)[0]
        for (bx1, by1, bx2, by2), score, c in boxes_of(r):
            edge = bx1 < 3 or bx2 > W - 3
            dets.append(Det(bx1, by1 / s, bx2, by2 / s, float(score), int(c), edge))
    return dets


# --------------------------------------------------------------------------- #
# 3D measurement from the pixel-aligned point cloud
# --------------------------------------------------------------------------- #
def measure(d, xyz, rng):
    """Fill in distance, 3D centre and size of a detection."""
    H, W = rng.shape
    bw, bh = d.x2 - d.x1, d.y2 - d.y1
    # Inner part of the box only: borders often contain background
    c0, c1 = int(round(d.x1 + 0.2 * bw)), int(round(d.x2 - 0.2 * bw)) + 1
    r0, r1 = max(int(d.y1 + 0.15 * bh), 0), min(int(d.y2 - 0.15 * bh) + 1, H)
    if c1 <= c0 or r1 <= r0:
        return
    cols = np.arange(c0, c1) % W                       # handles boxes across the seam
    r = rng[r0:r1][:, cols]
    p = xyz[r0:r1][:, cols]
    p = p[r > 0]
    if len(p) < 8:
        return

    # Find the nearest dense surface (the object), not the wall behind it
    hd = np.hypot(p[:, 0], p[:, 1])
    hist, edges = np.histogram(hd, bins=np.arange(0, hd.max() + 0.5, 0.25))
    dense = np.nonzero(hist >= max(4, 0.08 * len(hd)))[0]
    front = edges[dense[0]] if len(dense) else np.percentile(hd, 10)
    sel = (hd >= front - 0.25) & (hd <= front + OBJECT_DEPTH[d.group])
    if sel.sum() < 5:
        return

    q = p[sel]
    lo, hi = np.percentile(q, 5, axis=0), np.percentile(q, 95, axis=0)
    d.dist = float(np.percentile(hd[sel], 10))
    d.center = (lo + hi) / 2
    d.size = np.maximum(hi - lo, 0.2)


# --------------------------------------------------------------------------- #
# Lidar-aware duplicate removal
# --------------------------------------------------------------------------- #
def overlap(a, b, W):
    """IoU and intersection-over-smaller-box, aware of the 0/360 seam."""
    bx1, bx2 = b.x1, b.x2
    ca, cb = (a.x1 + a.x2) / 2, (bx1 + bx2) / 2
    if cb - ca > W / 2:
        bx1, bx2 = bx1 - W, bx2 - W
    elif ca - cb > W / 2:
        bx1, bx2 = bx1 + W, bx2 + W
    iw = min(a.x2, bx2) - max(a.x1, bx1)
    ih = min(a.y2, b.y2) - max(a.y1, b.y1)
    if iw <= 0 or ih <= 0:
        return 0.0, 0.0
    inter = iw * ih
    union = a.area + b.area - inter
    return inter / union, inter / max(min(a.area, b.area), 1e-6)


def merge(dets, W):
    # Complete boxes first, then by confidence
    dets.sort(key=lambda d: (not d.edge, d.score), reverse=True)
    kept = []
    for d in dets:
        duplicate = False
        for k in kept:
            if k.group != d.group:
                continue
            iou, ios = overlap(k, d, W)
            if iou < IOU_THRESHOLD and ios < IOS_THRESHOLD:
                continue
            # Same image region but clearly different depth -> two different objects
            if k.dist is not None and d.dist is not None and abs(k.dist - d.dist) > max(1.5, 0.15 * k.dist):
                continue
            duplicate = True
            break
        if not duplicate:
            kept.append(d)
    return kept


# --------------------------------------------------------------------------- #
# Simple 3D tracker (greedy nearest neighbour + constant velocity)
# --------------------------------------------------------------------------- #
class Tracker:
    def __init__(self, max_missed=4, min_hits=2):
        self.tracks = []
        self.next_id = 1
        self.max_missed = max_missed
        self.min_hits = min_hits

    def update(self, dets):
        for t in self.tracks:
            t['missed'] += 1
        cands = [d for d in dets if d.center is not None and d.dist is not None]

        pairs = []
        for i, t in enumerate(self.tracks):
            predicted = t['pos'] + t['vel'] * t['missed']
            for j, d in enumerate(cands):
                if t['group'] != d.group:
                    continue
                gap = float(np.hypot(*(predicted - d.center[:2])))
                if gap < TRACK_GATE[t['group']]:
                    pairs.append((gap, i, j))
        pairs.sort()

        used_t, used_d = set(), set()
        for _, i, j in pairs:
            if i in used_t or j in used_d:
                continue
            used_t.add(i)
            used_d.add(j)
            t, d = self.tracks[i], cands[j]
            step = (d.center[:2] - t['pos']) / max(t['missed'], 1)
            t['vel'] = 0.5 * t['vel'] + 0.5 * step
            t['pos'] = d.center[:2].copy()
            t['dist'] = 0.6 * t['dist'] + 0.4 * d.dist
            t['hits'] += 1
            t['missed'] = 0
            d.track = t

        for j, d in enumerate(cands):
            if j in used_d:
                continue
            t = dict(id=self.next_id, group=d.group, pos=d.center[:2].copy(),
                     vel=np.zeros(2), dist=d.dist, hits=1, missed=0)
            self.next_id += 1
            self.tracks.append(t)
            d.track = t

        self.tracks = [t for t in self.tracks if t['missed'] <= self.max_missed]

    def confirmed(self, t):
        return t is not None and t['hits'] >= self.min_hits


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #
def draw_label(img, text, x, y, color, scale=0.55):
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(text, font, scale, 1)
    x = int(np.clip(x, 0, img.shape[1] - tw - 6))
    top = int(y) - th - 8
    if top < 0:                                     # no room above -> inside the box
        top = int(y) + 2
    cv2.rectangle(img, (x, top), (x + tw + 6, top + th + 8), color, -1)
    cv2.putText(img, text, (x + 3, top + th + 3), font, scale, (0, 0, 0), 1, cv2.LINE_AA)


def label_of(d, tracker):
    tid = f"#{d.track['id']} " if tracker.confirmed(d.track) else ''
    dist = d.track['dist'] if d.track is not None else d.dist
    text = f'{tid}{NAMES[d.cls]}'
    return f'{text} {dist:.1f} m' if dist is not None else text


def render_panorama(big, dets, tracker, stretch, W):
    out = big.copy()
    for d in dets:
        color = COLORS[d.group]
        y1, y2 = int(d.y1 * stretch), int(d.y2 * stretch)
        # A box across the 0/360 seam is drawn on both image borders
        shifts = [0]
        if d.x1 < 0:
            shifts.append(W)
        if d.x2 > W:
            shifts.append(-W)
        for sh in shifts:
            cv2.rectangle(out, (int(d.x1 + sh), y1), (int(d.x2 + sh), y2), color, 2)
        draw_label(out, label_of(d, tracker), min(max(d.x1, 0), W - 1), y1, color)
    return out


def render_bev(xyz, rng, dets, tracker, width, height, half_range=60.0):
    """Bird's-eye view. Lidar x axis to the right, y axis up, 10 m grid."""
    img = np.full((height, width, 3), 18, np.uint8)
    s = width / (2 * half_range)                    # pixels per metre
    cx, cy = width // 2, height // 2

    for m in range(-int(half_range), int(half_range) + 1, 10):
        x = int(cx + m * s)
        cv2.line(img, (x, 0), (x, height - 1), (45, 45, 45), 1)
        cv2.putText(img, f'{m} m', (x + 4, height - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (110, 110, 110), 1)
    half_lat = height / (2 * s)
    for m in range(-int(half_lat) // 10 * 10, int(half_lat) + 1, 10):
        y = int(cy - m * s)
        cv2.line(img, (0, y), (width - 1, y), (45, 45, 45), 1)

    # Point cloud: ground dim grey, obstacles coloured by height
    pts = xyz[::2, ::2].reshape(-1, 3)[rng[::2, ::2].reshape(-1) > 0]
    if len(pts):
        hd = np.hypot(pts[:, 0], pts[:, 1])
        band = (hd > 4) & (hd < 30)
        z_ground = np.percentile(pts[band, 2], 3) if band.sum() > 100 else pts[:, 2].min()
        h = pts[:, 2] - z_ground
        u = (cx + pts[:, 0] * s).astype(int)
        v = (cy - pts[:, 1] * s).astype(int)
        inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
        ground = inside & (h < 0.3)
        obstacle = inside & (h >= 0.3) & (h < 3.0)
        img[v[ground], u[ground]] = (70, 70, 70)
        if obstacle.any():
            shade = np.clip(h[obstacle] / 3.0 * 255, 0, 255).astype(np.uint8).reshape(-1, 1)
            img[v[obstacle], u[obstacle]] = cv2.applyColorMap(shade, cv2.COLORMAP_TURBO).reshape(-1, 3)

    # Objects
    for d in dets:
        if d.center is None:
            continue
        color = COLORS[d.group]
        (x, y), (sx, sy) = d.center[:2], d.size[:2]
        p1 = (int(cx + (x - sx / 2) * s), int(cy - (y + sy / 2) * s))
        p2 = (int(cx + (x + sx / 2) * s), int(cy - (y - sy / 2) * s))
        cv2.rectangle(img, p1, p2, color, 2)
        draw_label(img, label_of(d, tracker), p1[0], p1[1], color, scale=0.5)

    cv2.circle(img, (cx, cy), 7, (255, 255, 255), -1)
    cv2.putText(img, 'lidar', (cx + 10, cy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(img, "bird's-eye view  |  grid 10 m", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 1)
    return img


def draw_hud(img, frame_idx, dets, ms):
    counts = {g: sum(1 for d in dets if d.group == g) for g in COLORS}
    text = (f'frame {frame_idx}   |   persons {counts["person"]}   vehicles {counts["vehicle"]}'
            f'   two-wheelers {counts["two_wheeler"]}   |   {ms:.0f} ms')
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    cv2.rectangle(img, (8, 8), (8 + tw + 16, 8 + th + 16), (0, 0, 0), -1)
    cv2.putText(img, text, (16, 8 + th + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)


# --------------------------------------------------------------------------- #
# Main loop
# --------------------------------------------------------------------------- #
def main():
    args = parse_args()
    out_dir = os.path.expanduser(args.out)
    frames_dir = os.path.join(out_dir, 'frames')
    os.makedirs(out_dir, exist_ok=True)
    if args.save_every > 0:
        os.makedirs(frames_dir, exist_ok=True)

    source = open_source(args.osf)
    info = get_sensor_info(source)
    xyz_lut = XYZLut(info)
    model = YOLO(args.model)
    classes = list(NAMES)
    tracker = Tracker()

    video_path = os.path.join(out_dir, 'detections.mp4')
    writer = None
    done = 0
    saved = 0
    t_start = time.time()

    try:
        for i, item in enumerate(source):
            if i < args.start:
                continue
            scan = first_scan(item)
            if scan is None:
                continue
            t0 = time.time()

            # 1-2. Destagger and prepare the images
            img = tone_map(destagger_any(info, scan.field('RGB').astype(np.float32)))
            rng = destagger_any(info, scan.field('RANGE'))
            xyz = destagger_any(info, xyz_lut(scan).astype(np.float32))
            W = rng.shape[1]

            # 3-6. Detect, measure in 3D, remove duplicates
            dets = detect(model, img, args, classes)
            for d in dets:
                measure(d, xyz, rng)
            dets = merge(dets, W)

            # 7. Track
            tracker.update(dets)
            ms = (time.time() - t0) * 1000

            # 8. Render
            big = cv2.resize(img, (W, img.shape[0] * args.stretch), interpolation=cv2.INTER_CUBIC)
            pano = render_panorama(big, dets, tracker, args.stretch, W)
            draw_hud(pano, i, dets, ms)
            bev = render_bev(xyz, rng, dets, tracker, W, W // 4)
            canvas = np.vstack([pano, bev])

            # Full-resolution annotated image of this frame
            if args.save_every > 0 and done % args.save_every == 0:
                still = canvas if args.save_bev else pano
                cv2.imwrite(os.path.join(frames_dir, f'frame_{i:04d}.jpg'), still,
                            [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
                saved += 1

            # Smaller copy for the video
            if args.scale != 1.0:
                canvas = cv2.resize(canvas, None, fx=args.scale, fy=args.scale, interpolation=cv2.INTER_AREA)
            canvas = canvas[:canvas.shape[0] // 2 * 2, :canvas.shape[1] // 2 * 2]   # even size for video

            if writer is None:
                writer = cv2.VideoWriter(video_path, cv2.VideoWriter_fourcc(*'mp4v'),
                                         args.fps, (canvas.shape[1], canvas.shape[0]))
            writer.write(canvas)

            if args.show:
                preview = cv2.resize(canvas, (1600, int(1600 * canvas.shape[0] / canvas.shape[1])))
                cv2.imshow('rev8 detection', preview)
                if cv2.waitKey(1) & 0xFF in (27, ord('q')):
                    break

            done += 1
            msg = f'frame {i:5d}   {len(dets):3d} objects   {ms:6.0f} ms'
            if args.frames:
                eta = (time.time() - t_start) / done * (args.frames - done)
                msg += f'   [{done}/{args.frames}, ~{eta:.0f} s left]'
            print(msg)
            if args.frames and done >= args.frames:
                break

    except KeyboardInterrupt:
        print('\ninterrupted - closing the video cleanly')
    finally:
        if writer is not None:
            writer.release()
        if args.show:
            cv2.destroyAllWindows()

    print(f'\n{done} frames in {time.time() - t_start:.0f} s')
    print(f'video : {video_path}')
    if saved:
        print(f'images: {saved} in {frames_dir}')


if __name__ == '__main__':
    main()
