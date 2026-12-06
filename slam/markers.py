"""ArUco detection and camera-to-marker pose (IPPE square), with optional LiDAR depth check."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class MarkerObs:
    t: float
    frame: int
    id: int
    corners: np.ndarray        # (4, 2) pixels at processing resolution
    R_cm: np.ndarray           # rotation marker -> camera
    t_cm: np.ndarray           # marker centre in camera frame (m)
    reproj_px: float
    ambiguous: bool
    size_m: float
    lidar: bool = False        # distance confirmed / corrected with LiDAR depth
    lidar_ratio: float = float("nan")

    @property
    def dist(self):
        return float(np.linalg.norm(self.t_cm))


class MarkerDetector:
    def __init__(self, K, dist, cfg, sizes=None):
        self.K, self.dist, self.cfg = K, dist, cfg
        self.sizes = sizes or {}
        d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, cfg["dictionary"]))
        p = cv2.aruco.DetectorParameters()
        p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.det = cv2.aruco.ArucoDetector(d, p)

    def size_of(self, mid):
        return float(self.sizes.get(int(mid), self.cfg["default_marker_size_m"]))

    def detect(self, gray, t=0.0, frame=0):
        corners, ids, _ = self.det.detectMarkers(gray)
        out = []
        if ids is None:
            return out
        for c, mid in zip(corners, ids.ravel()):
            c = c.reshape(4, 2).astype(np.float64)
            side = np.mean(np.linalg.norm(c - np.roll(c, 1, axis=0), axis=1))
            if side < self.cfg["min_marker_px"]:
                continue
            s = self.size_of(mid)
            h = s / 2
            obj = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], np.float64)
            n, rvecs, tvecs, errs = cv2.solvePnPGeneric(obj, c, self.K, self.dist,
                                                        flags=cv2.SOLVEPNP_IPPE_SQUARE)
            if n == 0:
                continue
            errs = np.asarray(errs).ravel()
            order = np.argsort(errs)
            best = order[0]
            if errs[best] > self.cfg["max_marker_reproj_px"]:
                continue
            amb = n > 1 and errs[order[1]] < self.cfg["ambiguity_ratio"] * max(errs[best], 1e-3)
            R, _ = cv2.Rodrigues(rvecs[best])
            tv = np.asarray(tvecs[best], float).ravel()
            if tv[2] <= 0:
                continue
            out.append(MarkerObs(t, frame, int(mid), c, R, tv, float(errs[best]), bool(amb), s))
        return out


def refine_with_depth(obs: MarkerObs, depth, conf, img_size, cfg):
    """Scale the marker translation so its z matches the LiDAR depth inside the marker square.

    ArUco depth error grows with distance^2; the LiDAR depth error is ~1-2 cm up to ~4 m.
    The correction is applied only when the two agree within 25 % (otherwise the LiDAR
    pixel probably hit something else, e.g. the wall edge).
    """
    if depth is None:
        return obs
    sx = depth.shape[1] / img_size[0]
    sy = depth.shape[0] / img_size[1]
    c = obs.corners.mean(0)
    half = 0.3 * np.abs(obs.corners - c).max(0)
    x0, x1 = int((c[0] - half[0]) * sx), int(np.ceil((c[0] + half[0]) * sx)) + 1
    y0, y1 = int((c[1] - half[1]) * sy), int(np.ceil((c[1] + half[1]) * sy)) + 1
    patch = depth[max(y0, 0):max(y1, 0), max(x0, 0):max(x1, 0)]
    cp = conf[max(y0, 0):max(y1, 0), max(x0, 0):max(x1, 0)]
    v = patch[(cp >= cfg["depth_min_conf"]) & (patch > cfg["depth_min_m"]) & (patch < cfg["depth_max_m"])]
    if v.size < 2:
        return obs
    d = float(np.median(v))
    ratio = d / obs.t_cm[2]
    obs.lidar_ratio = ratio
    if 0.75 < ratio < 1.25:
        obs.t_cm = obs.t_cm * ratio
        obs.lidar = True
    return obs


def draw(img_bgr, obs_list, K, dist):
    for o in obs_list:
        pts = o.corners.astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(img_bgr, [pts], True, (0, 255, 0) if not o.ambiguous else (0, 165, 255), 2)
        rv, _ = cv2.Rodrigues(o.R_cm)
        cv2.drawFrameAxes(img_bgr, K, dist, rv, o.t_cm, o.size_m * 0.6, 2)
        cv2.putText(img_bgr, f"id {o.id}  {o.dist:.2f} m{' L' if o.lidar else ''}",
                    tuple(int(v) for v in o.corners[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    return img_bgr
