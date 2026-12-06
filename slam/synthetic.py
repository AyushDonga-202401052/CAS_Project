"""Synthetic recordings for testing the pipeline before real data exists (TEST DATA ONLY).

A textured box room (6 x 5 x 2.8 m) with 8 ArUco markers on three walls (the wall y = 0 has none)
is ray-cast for every frame. The generator writes exactly the iPhone app's format, plus the true
marker / waypoint survey, and marks meta.json with "synthetic": true. Never report its numbers as results.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from .mapio import survey_R
from .se3 import R_ARCAM_CV, R_CAM_IMU, R_ZUP_ARW

ROOM = (6.0, 5.0, 2.8)
TEX_RES = 250            # texels per metre
MARKERS = [  # id, x, y, z, yaw_deg (facing direction)
    (0, 1.5, 5.0, 1.30, 270), (1, 3.0, 5.0, 1.60, 270), (2, 4.5, 5.0, 1.20, 270),
    (3, 6.0, 1.8, 1.40, 180), (4, 6.0, 3.4, 1.65, 180),
    (5, 0.0, 1.3, 1.50, 0), (6, 0.0, 2.5, 1.25, 0), (7, 0.0, 3.7, 1.60, 0),
]
SIZE = 0.17
WAYPOINTS = {"WP0": (1.2, 1.2), "WP1": (4.8, 1.2), "WP2": (4.8, 3.8), "WP3": (1.2, 3.8)}
LOOK = {("WP0", "WP1"): 270, ("WP1", "WP2"): 0, ("WP2", "WP3"): 90, ("WP3", "WP0"): 180,
        ("WP1", "WP0"): 270, ("WP2", "WP1"): 0, ("WP3", "WP2"): 90, ("WP0", "WP3"): 180}


def _noise_texture(w, h, rng):
    t = np.zeros((h, w), np.float32)
    for scale, amp in ((64, 50), (16, 35), (4, 25), (1, 10)):
        small = rng.random((max(2, h // scale), max(2, w // scale))).astype(np.float32)
        t += amp * cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    for _ in range(int(w * h / 4000)):  # posters / dark patches give corners for KLT
        x, y = rng.integers(0, w), rng.integers(0, h)
        a, b = rng.integers(8, 60), rng.integers(8, 60)
        cv2.rectangle(t, (int(x), int(y)), (int(x + a), int(y + b)), float(rng.uniform(0, 160)), -1)
    t = cv2.GaussianBlur(t, (3, 3), 0)
    t = 50 + 150 * (t - t.min()) / (np.ptp(t) + 1e-6)
    return t.astype(np.uint8)


def build_textures(seed=0):
    W, D, H = ROOM
    r = TEX_RES
    rng = np.random.default_rng(seed)
    tex = [_noise_texture(int(D * r), int(H * r), rng), _noise_texture(int(D * r), int(H * r), rng),
           _noise_texture(int(W * r), int(H * r), rng), _noise_texture(int(W * r), int(H * r), rng),
           _noise_texture(int(W * r), int(D * r), rng), _noise_texture(int(W * r), int(D * r), rng)]
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    s = int(SIZE * r)
    for mid, x, y, z, yaw in MARKERS:
        face, u = {0: (0, y * r), 180: (1, (D - y) * r), 90: (2, (W - x) * r), 270: (3, x * r)}[yaw]
        v = (H - z) * r
        img = cv2.aruco.generateImageMarker(d, mid, s, borderBits=1)
        q = int(s * 0.25)
        u0, v0 = int(round(u - s / 2)), int(round(v - s / 2))
        tex[face][v0 - q:v0 + s + q, u0 - q:u0 + s + q] = 255
        tex[face][v0:v0 + s, u0:u0 + s] = img
    return tex


def render(T_wc, K, size, tex):
    W, D, H = ROOM
    r = TEX_RES
    w, h = size
    u, v = np.meshgrid(np.arange(w, dtype=np.float32) + 0.5, np.arange(h, dtype=np.float32) + 0.5)
    dc = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1)
    dw = dc @ T_wc[:3, :3].T.astype(np.float32)
    o = T_wc[:3, 3].astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        tx = np.where(dw[..., 0] > 0, (W - o[0]) / dw[..., 0], -o[0] / dw[..., 0])
        ty = np.where(dw[..., 1] > 0, (D - o[1]) / dw[..., 1], -o[1] / dw[..., 1])
        tz = np.where(dw[..., 2] > 0, (H - o[2]) / dw[..., 2], -o[2] / dw[..., 2])
    T = np.stack([tx, ty, tz], -1)
    T[~np.isfinite(T) | (T <= 0)] = np.inf
    axis = np.argmin(T, -1)
    t = np.take_along_axis(T, axis[..., None], -1)[..., 0]
    P = o + dw * t[..., None]
    face = np.where(axis == 0, np.where(dw[..., 0] > 0, 1, 0),
                    np.where(axis == 1, np.where(dw[..., 1] > 0, 3, 2), np.where(dw[..., 2] > 0, 5, 4)))
    U = np.select([face == 0, face == 1, face == 2, face == 3], [P[..., 1], D - P[..., 1], W - P[..., 0], P[..., 0]],
                  P[..., 0]) * r
    V = np.where(face <= 3, H - P[..., 2], P[..., 1]) * r
    img = np.zeros((h, w), np.uint8)
    for f in range(6):
        m = face == f
        if not m.any():
            continue
        mx = np.where(m, U, -10).astype(np.float32)
        my = np.where(m, V, -10).astype(np.float32)
        part = cv2.remap(tex[f], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        img[m] = part[m]
    return img, t.astype(np.float32)


def _ease(x):
    return 0.5 - 0.5 * np.cos(np.pi * np.clip(x, 0, 1))


def make_path(route, speed=0.6, turn_s=1.6, start_still=3.0, end_still=2.0, still_wp=1.0, rate=1000):
    """Dense (t, position, yaw) plus waypoint press times. route: list of waypoint names."""
    segs = []   # (duration, p0, p1, yaw0, yaw1, moving)
    p = np.array(WAYPOINTS[route[0]])
    yaw = LOOK.get((route[-2], route[-1]), 180) if route[0] == route[-1] else LOOK[(route[0], route[1])]
    presses = []
    tcur = 0.0
    segs.append((start_still, p, p, yaw, yaw, False))
    presses.append((start_still * 0.6, route[0]))
    tcur += start_still
    for a, b in zip(route[:-1], route[1:]):
        y1 = LOOK[(a, b)]
        dy = (y1 - yaw + 180) % 360 - 180
        segs.append((turn_s, p, p, yaw, yaw + dy, False))
        tcur += turn_s
        yaw = yaw + dy
        q = np.array(WAYPOINTS[b])
        dur = np.linalg.norm(q - p) / speed
        segs.append((dur, p, q, yaw, yaw, True))
        tcur += dur
        p = q
        segs.append((still_wp, p, p, yaw, yaw, False))
        presses.append((tcur + still_wp * 0.5, b))
        tcur += still_wp
    if route[0] == route[-1]:
        y1 = LOOK.get((route[0], route[1]), yaw)
        y1 = yaw + ((LOOK[(route[-2], route[-1])] - yaw + 180) % 360 - 180)
    segs.append((end_still, p, p, yaw, yaw, False))
    total = sum(s[0] for s in segs)
    t = np.arange(0, total, 1.0 / rate)
    pos = np.zeros((len(t), 3))
    yw = np.zeros(len(t))
    mv = np.zeros(len(t))
    t0 = 0.0
    for dur, p0, p1, y0, y1, moving in segs:
        m = (t >= t0) & (t < t0 + dur)
        e = _ease((t[m] - t0) / dur)
        pos[m, :2] = p0 + (p1 - p0) * e[:, None]
        yw[m] = y0 + (y1 - y0) * e
        mv[m] = 1.0 if moving else 0.0
        t0 += dur
    mv = np.convolve(mv, np.ones(300) / 300, mode="same")    # smooth walking envelope
    pos[:, 2] = 1.40 + 0.015 * mv * np.sin(2 * np.pi * 1.8 * t)
    yaw_rad = np.deg2rad(yw) + np.deg2rad(8) * mv * np.sin(2 * np.pi * 0.3 * t)
    pitch = np.deg2rad(-4 + 2 * np.sin(2 * np.pi * 0.2 * t))
    roll = np.deg2rad(1.5 * mv * np.sin(2 * np.pi * 0.9 * t))
    return t, pos, yaw_rad, pitch, roll, presses


def cam_rotations(yaw, pitch, roll):
    f = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), np.sin(pitch)], -1)
    up = np.array([0, 0, 1.0])
    x = np.cross(f, up)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    y = np.cross(f, x)
    R = np.stack([x, y, f], -1)
    Rr = Rotation.from_rotvec(np.outer(roll, [0, 0, 1])).as_matrix()
    return R @ Rr


def generate(out, route, seed=0, fps=30, size=(960, 720), f=700.0, imu_rate=100, depth_every=3, progress=print):
    out = Path(out)
    (out / "depth").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed + 1)
    tex = build_textures(0)          # same room for every run
    t, pos, yaw, pitch, roll, presses = make_path(route)
    R_wc = cam_rotations(yaw, pitch, roll)
    K = np.array([[f, 0, size[0] / 2], [0, f, size[1] / 2], [0, 0, 1]])
    T0 = 5000.0                      # "system uptime" at the first sample
    dense_dt = t[1] - t[0]
    # IMU
    R_wi = R_wc @ R_CAM_IMU
    vel = np.gradient(pos, dense_dt, axis=0)
    acc = np.gradient(vel, dense_dt, axis=0)
    k = np.arange(0, len(t) - 2, int(round(1 / (imu_rate * dense_dt))))
    k = k[k > 0]
    rel = Rotation.from_matrix(np.einsum("nji,njk->nik", R_wi[k - 1], R_wi[k + 1]))
    w_body = rel.as_rotvec() / (2 * dense_dt)
    f_body = np.einsum("nji,nj->ni", R_wi[k], acc[k] + np.array([0, 0, 9.81]))
    bg, ba = np.array([0.004, -0.003, 0.002]), np.array([0.04, -0.03, 0.05])
    w_meas = w_body + bg + rng.normal(0, 0.003, w_body.shape)
    f_meas = f_body + ba + rng.normal(0, 0.05, f_body.shape)
    imu = pd.DataFrame({"t": T0 + t[k], "ax": f_meas[:, 0], "ay": f_meas[:, 1], "az": f_meas[:, 2],
                        "gx": w_meas[:, 0], "gy": w_meas[:, 1], "gz": w_meas[:, 2]})
    imu.to_csv(out / "imu.csv", index=False, float_format="%.6f")
    # frames
    fk = np.arange(0, len(t), int(round(1 / (fps * dense_dt))))
    vw = cv2.VideoWriter(str(out / "video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    rows, drows = [], []
    for n, kk in enumerate(fk):
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R_wc[kk], pos[kk]
        img, depth = render(T, K, size, tex)
        img = np.clip(img.astype(np.float32) + rng.normal(0, 2.0, img.shape), 0, 255).astype(np.uint8)
        vw.write(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))
        R_ar = R_ZUP_ARW.T @ R_wc[kk] @ R_ARCAM_CV
        p_ar = R_ZUP_ARW.T @ (pos[kk] + rng.normal(0, 0.005, 3))
        q = Rotation.from_matrix(R_ar).as_quat()
        rows.append((n, T0 + t[kk], f, f, size[0] / 2, size[1] / 2, *p_ar, *q, 2))
        if n % depth_every == 0:
            d = cv2.resize(depth, (256, 192), interpolation=cv2.INTER_NEAREST)
            d = d + rng.normal(0, 0.01, d.shape)
            cv2.imwrite(str(out / "depth" / f"{n:06d}.png"), np.clip(d * 1000, 0, 65535).astype(np.uint16))
            cv2.imwrite(str(out / "depth" / f"{n:06d}_conf.png"), np.full((192, 256), 2, np.uint8))
            drows.append((n, T0 + t[kk], f"depth/{n:06d}.png", f"depth/{n:06d}_conf.png"))
        if n % 100 == 0:
            progress(f"rendered {n}/{len(fk)} frames")
    vw.release()
    pd.DataFrame(rows, columns=["frame", "t", "fx", "fy", "cx", "cy", "ar_tx", "ar_ty", "ar_tz", "ar_qx", "ar_qy",
                                "ar_qz", "ar_qw", "tracking"]).to_csv(out / "frames.csv", index=False, float_format="%.6f")
    pd.DataFrame(drows, columns=["frame", "t", "file", "conf_file"]).to_csv(out / "depth.csv", index=False)
    pd.DataFrame({"t": [T0 + a for a, _ in presses], "name": [b for _, b in presses]}).to_csv(out / "waypoints.csv",
                                                                                            index=False)
    pd.DataFrame([{"id": m[0], "x": m[1], "y": m[2], "z": m[3], "yaw_deg": m[4], "size_m": SIZE, "wall": "",
                   "notes": ""} for m in MARKERS]).to_csv(out / "room_survey.csv", index=False)
    pd.DataFrame([{"name": k_, "x": v[0], "y": v[1]} for k_, v in WAYPOINTS.items()]).to_csv(
        out / "room_waypoints.csv", index=False)
    gt = pd.DataFrame({"t": t[fk], "x": pos[fk, 0], "y": pos[fk, 1], "z": pos[fk, 2]})
    gt.to_csv(out / "ground_truth.csv", index=False, float_format="%.5f")
    (out / "meta.json").write_text(json.dumps({"device": "SYNTHETIC renderer", "width": size[0], "height": size[1],
                                               "fps": fps, "video": "video.mp4", "synthetic": True,
                                               "route": route}, indent=1))
    (out / "manifest.json").write_text(json.dumps({"experiment": "SYNTHETIC", "notes": "test data only"}, indent=1))
    return out
