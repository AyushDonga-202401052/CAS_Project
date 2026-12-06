"""Front end: one pass over the video producing everything the estimators need.

  * ArUco observations (every `detect_every` frames), distance checked with LiDAR depth
  * VO edges between consecutive keyframes (frames that carry LiDAR depth, every `vo_every` frames):
      - RGB-D VO: features of keyframe k-1 back-projected with LiDAR depth, tracked into keyframe k
        with KLT, relative pose from PnP + RANSAC  -> metric translation
      - monocular VO on the same tracks: essential matrix -> rotation + translation direction only
The result is cached in <run>/results/frontend.pkl and shared by every estimator mode.
"""
from __future__ import annotations

import hashlib
import json
import pickle
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from .markers import MarkerDetector, refine_with_depth


@dataclass
class VOEdge:
    f0: int
    f1: int
    t0: float
    t1: float
    T_01: np.ndarray | None        # metric relative pose (camera k-1 <- camera k), None if failed
    inliers: int
    R_mono: np.ndarray | None       # monocular rotation (camera k-1 <- camera k)
    u_mono: np.ndarray | None       # unit translation direction in camera k-1
    parallax_px: float
    n_tracks: int


@dataclass
class FrontEnd:
    frame_t: np.ndarray
    frame_idx: np.ndarray
    observations: list
    edges: list
    K: np.ndarray
    dist: np.ndarray
    size: tuple
    meta: dict = field(default_factory=dict)

    @property
    def det_per_frame(self):
        cnt = {}
        for o in self.observations:
            cnt[o.frame] = cnt.get(o.frame, 0) + 1
        return np.array([cnt.get(int(f), 0) for f in self.frame_idx])


def _backproject(pts, depth, conf, K, dist, img_size, cfg):
    sx = depth.shape[1] / img_size[0]
    sy = depth.shape[0] / img_size[1]
    u = np.clip((pts[:, 0] * sx).astype(int), 0, depth.shape[1] - 1)
    v = np.clip((pts[:, 1] * sy).astype(int), 0, depth.shape[0] - 1)
    d = depth[v, u]
    ok = (conf[v, u] >= cfg["depth_min_conf"]) & (d > cfg["depth_min_m"]) & (d < cfg["depth_max_m"])
    n = cv2.undistortPoints(pts.reshape(-1, 1, 2).astype(np.float64), K, dist).reshape(-1, 2)
    X = np.column_stack([n * d[:, None], d])
    return X, ok


def _vo_edge(rec, k0, k1, g0, g1, K, dist, size, cfg):
    p0 = cv2.goodFeaturesToTrack(g0, cfg["vo_max_features"], 0.01, 10, blockSize=7)
    e = VOEdge(k0[0], k1[0], k0[1], k1[1], None, 0, None, None, 0.0, 0)
    if p0 is None or len(p0) < 20:
        return e
    lk = dict(winSize=(21, 21), maxLevel=4, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    p1, st, _ = cv2.calcOpticalFlowPyrLK(g0, g1, p0, None, **lk)
    pb, stb, _ = cv2.calcOpticalFlowPyrLK(g1, g0, p1, None, **lk)
    good = (st.ravel() == 1) & (stb.ravel() == 1) & (np.linalg.norm(pb - p0, axis=2).ravel() < 1.0)
    a, b = p0.reshape(-1, 2)[good], p1.reshape(-1, 2)[good]
    e.n_tracks = int(len(a))
    if len(a) < 15:
        return e
    # monocular: essential matrix on undistorted pixels
    an = cv2.undistortPoints(a.reshape(-1, 1, 2), K, dist, P=K).reshape(-1, 2)
    bn = cv2.undistortPoints(b.reshape(-1, 1, 2), K, dist, P=K).reshape(-1, 2)
    E, m = cv2.findEssentialMat(an, bn, K, cv2.RANSAC, 0.999, 1.0)
    if E is not None and E.shape == (3, 3):
        _, R, t, m2 = cv2.recoverPose(E, an, bn, K, mask=m)
        # recoverPose gives x1 = R x0 + t  ->  camera k-1 <- camera k is R^T, direction -R^T t
        e.R_mono = R.T
        e.u_mono = (-R.T @ t).ravel()
        e.parallax_px = float(np.median(np.linalg.norm(bn - an, axis=1)))
    # RGB-D: PnP with LiDAR depth of keyframe k-1
    d0, c0 = rec.depth(k0[0])
    if d0 is None:
        return e
    X, ok = _backproject(a, d0, c0, K, dist, size, cfg)
    if ok.sum() < cfg["vo_min_inliers"]:
        return e
    res = cv2.solvePnPRansac(X[ok], b[ok].astype(np.float64), K, dist, iterationsCount=200,
                             reprojectionError=cfg["vo_pnp_reproj_px"], confidence=0.999,
                             flags=cv2.SOLVEPNP_EPNP)
    okp, rv, tv, inl = res
    if not okp or inl is None or len(inl) < cfg["vo_min_inliers"]:
        return e
    inl = inl.ravel()
    rv, tv = cv2.solvePnPRefineLM(X[ok][inl], b[ok][inl].astype(np.float64), K, dist, rv, tv)
    R, _ = cv2.Rodrigues(rv)
    T_10 = np.eye(4)
    T_10[:3, :3], T_10[:3, 3] = R, tv.ravel()
    e.T_01 = np.linalg.inv(T_10)
    e.inliers = int(len(inl))
    return e


def cache_key(rec, K, dist, cfg, sizes):
    h = hashlib.sha1(json.dumps({"cfg": cfg, "K": np.round(K, 4).tolist(), "dist": np.round(dist, 6).tolist(),
                                 "sizes": sizes, "n": len(rec.frames)}, sort_keys=True).encode())
    return h.hexdigest()[:16]


def run_frontend(rec, K, dist, cfg, sizes=None, progress=None, use_cache=True) -> FrontEnd:
    fc = cfg["frontend"]
    sizes = {int(k): float(v) for k, v in (sizes or {}).items()}
    key = cache_key(rec, K, dist, fc, sizes)
    cache = rec.results_dir() / "frontend.pkl"
    if use_cache and cache.exists():
        try:
            fe = pickle.loads(cache.read_bytes())
            if fe.meta.get("cache_key") == key:
                return fe
        except Exception:
            pass
    say = progress or (lambda f, m: None)
    det = MarkerDetector(K, dist, fc, sizes)
    t_start = time.perf_counter()
    obs, edges = [], []
    frame_t, frame_idx = [], []
    prev_kf = None
    n = len(rec.frames)
    size = None
    t_det = t_vo = 0.0
    for i, t, g in rec.iter_frames(width=fc["proc_width"]):
        size = (g.shape[1], g.shape[0])
        frame_t.append(t)
        frame_idx.append(i)
        if i % fc["detect_every"] == 0:
            a = time.perf_counter()
            found = det.detect(g, t, i)
            if found and fc["use_depth_for_markers"] and rec.has_depth(i):
                dmap, conf = rec.depth(i)
                found = [refine_with_depth(o, dmap, conf, size, fc) for o in found]
            obs.extend(found)
            t_det += time.perf_counter() - a
        if i % fc["vo_every"] == 0 and (rec.has_depth(i) or len(rec.depth_index) == 0):
            a = time.perf_counter()
            if prev_kf is not None:
                edges.append(_vo_edge(rec, prev_kf[:2], (i, t), prev_kf[2], g, K, dist, size, fc))
            prev_kf = (i, t, g)
            t_vo += time.perf_counter() - a
        if i % 30 == 0:
            say(i / n, f"front end: frame {i}/{n}, {len(obs)} marker detections, {len(edges)} VO edges")
    wall = time.perf_counter() - t_start
    meta = {"cache_key": key, "frames": len(frame_t), "image_size": size, "runtime_s": round(wall, 2),
            "fps_processed": round(len(frame_t) / wall, 1) if wall else None,
            "ms_per_frame_aruco": round(1e3 * t_det / max(len(frame_t), 1), 2),
            "ms_per_edge_vo": round(1e3 * t_vo / max(len(edges), 1), 2),
            "vo_edges": len(edges), "vo_edges_metric": int(sum(e.T_01 is not None for e in edges)),
            "detections": len(obs), "detections_lidar": int(sum(o.lidar for o in obs)),
            "detections_ambiguous": int(sum(o.ambiguous for o in obs))}
    fe = FrontEnd(np.array(frame_t), np.array(frame_idx), obs, edges, K, dist, size, meta)
    cache.write_bytes(pickle.dumps(fe))
    return fe
