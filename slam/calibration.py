"""Camera calibration from a checkerboard recording (Zhang's method via OpenCV)."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from .dataset import Recording


CHARUCO_DEFAULT = {"squares_x": 7, "squares_y": 5, "square_m": 0.0336, "marker_m": 0.025,
                   "dictionary": "DICT_5X5_100"}   # a different dictionary from the room markers (DICT_4X4_50)


def make_charuco(spec=CHARUCO_DEFAULT):
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, spec["dictionary"]))
    return cv2.aruco.CharucoBoard((spec["squares_x"], spec["squares_y"]), spec["square_m"], spec["marker_m"], d)


def calibrate_charuco(rec: Recording, width: int, spec=CHARUCO_DEFAULT, max_views=60, min_corners=8,
                      progress=None) -> dict:
    """ChArUco calibration: works with a partly visible board; every corner is identified by its marker."""
    board = make_charuco(spec)
    det = cv2.aruco.CharucoDetector(board)
    n = len(rec.frames)
    every = max(1, n // (max_views * 3))
    obj_pts, img_pts, used = [], [], []
    size, last = None, None
    for i, t, g in rec.iter_frames(width=width, every=every):
        size = g.shape[::-1]
        if progress:
            progress(i / n, f"searching ChArUco board: frame {i}/{n}, {len(used)} views")
        cc, ci, _, _ = det.detectBoard(g)
        if ci is None or len(ci) < min_corners:
            continue
        op, ip = board.matchImagePoints(cc, ci)
        if op is None or len(op) < min_corners:
            continue
        c = cc.reshape(-1, 2)
        if last is not None and len(last) == len(c) and np.median(np.linalg.norm(c - last, axis=1)) < 0.04 * width:
            continue
        last = c
        obj_pts.append(op.astype(np.float32))
        img_pts.append(ip.astype(np.float32))
        used.append(i)
    if len(used) < 8:
        raise RuntimeError(f"only {len(used)} ChArUco views found (need >= 8); check the dictionary "
                           f"({spec['dictionary']}) and the {spec['squares_x']}x{spec['squares_y']} squares")
    return _solve(rec, width, size, obj_pts, img_pts, used, max_views,
                  {"type": "charuco", **spec})


def calibrate_recording(rec: Recording, width: int, pattern=(9, 6), square_m=0.025, max_views=60,
                        progress=None) -> dict:
    objp = np.zeros((pattern[0] * pattern[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:pattern[0], 0:pattern[1]].T.reshape(-1, 2) * square_m
    n = len(rec.frames)
    every = max(1, n // (max_views * 3))
    obj_pts, img_pts, used = [], [], []
    size = None
    last = None
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
    for i, t, g in rec.iter_frames(width=width, every=every):
        size = g.shape[::-1]
        if progress:
            progress(i / n, f"searching board: frame {i}/{n}, {len(used)} views")
        small = cv2.resize(g, None, fx=0.5, fy=0.5)
        ok, c = cv2.findChessboardCorners(small, pattern, cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_FAST_CHECK)
        if not ok:
            continue
        c = cv2.cornerSubPix(g, c * 2.0, (7, 7), (-1, -1), crit)
        # skip near-duplicate views
        if last is not None and np.median(np.linalg.norm(c - last, axis=2)) < 0.04 * width:
            continue
        last = c
        obj_pts.append(objp)
        img_pts.append(c)
        used.append(i)
    if len(used) < 8:
        raise RuntimeError(f"only {len(used)} checkerboard views found (need >= 8); "
                           f"check the pattern size {pattern} (inner corners)")
    return _solve(rec, width, size, obj_pts, img_pts, used, max_views,
                  {"type": "checkerboard", "inner_corners": list(pattern), "square_m": square_m})


def _solve(rec, width, size, obj_pts, img_pts, used, max_views, board: dict) -> dict:
    if len(used) > max_views:
        sel = np.linspace(0, len(used) - 1, max_views).round().astype(int)
        obj_pts = [obj_pts[k] for k in sel]
        img_pts = [img_pts[k] for k in sel]
        used = [used[k] for k in sel]
    K0 = rec.K_arkit(width)
    flags = cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_K3
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(obj_pts, img_pts, size, K0.copy(), None, flags=flags)
    per_view = []
    for op, ip, rv, tv in zip(obj_pts, img_pts, rvecs, tvecs):
        proj, _ = cv2.projectPoints(op, rv, tv, K, dist)
        per_view.append(float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - ip.reshape(-1, 2)) ** 2, axis=1)))))
    Ka = rec.K_arkit(width)
    return {"width": int(size[0]), "height": int(size[1]), "K": K.tolist(), "dist": dist.ravel().tolist(),
            "rms_px": float(rms), "per_view_rms_px": per_view, "views": used,
            "board": board, "source": rec.name,
            "arkit_K": Ka.tolist(),
            "diff_vs_arkit_pct": {k: round(100 * (K[i, j] - Ka[i, j]) / Ka[i, j], 2)
                                  for k, (i, j) in {"fx": (0, 0), "fy": (1, 1), "cx": (0, 2), "cy": (1, 2)}.items()}}


def save(calib: dict, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(calib, indent=2))


def load(path, width=None):
    """Returns (K, dist) scaled to `width`, or None."""
    p = Path(path)
    if not p.exists():
        return None
    c = json.loads(p.read_text())
    K = np.array(c["K"], float)
    if width and width != c["width"]:
        s = width / c["width"]
        K[:2] *= s
    return K, np.array(c["dist"], float)
