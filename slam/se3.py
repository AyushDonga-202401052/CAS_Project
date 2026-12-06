"""Rotations and rigid transforms.

Convention: T_A_B maps coordinates of frame B into frame A (p_A = T_A_B p_B).
Frames: W world (z up), C camera (OpenCV: x right, y down, z forward),
I = IMU / device frame (iOS: x right, y top of phone, z out of the screen),
M marker (centre, x right, y up, z out of the printed face).
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

# Back camera of an iPhone, image in sensor (landscape-right) orientation:
#   x_cam = -y_dev, y_cam = -x_dev, z_cam = -z_dev
R_CAM_IMU = np.array([[0.0, -1.0, 0.0],
                      [-1.0, 0.0, 0.0],
                      [0.0, 0.0, -1.0]])

# ARKit world (y up) -> our world (z up), and ARKit camera (x right, y up, z back) -> OpenCV camera
R_ZUP_ARW = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])
R_ARCAM_CV = np.diag([1.0, -1.0, -1.0])


def hat(v):
    x, y, z = v
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0.0]])


def exp_so3(w):
    return Rotation.from_rotvec(w).as_matrix()


def log_so3(R):
    return Rotation.from_matrix(R).as_rotvec()


def make_T(R, t):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def inv_T(T):
    R, t = T[:3, :3], T[:3, 3]
    return make_T(R.T, -R.T @ t)


def yaw_of(R):
    """Heading of the camera optical axis (z) in the world xy plane, radians."""
    f = R[:, 2]
    return float(np.arctan2(f[1], f[0]))


def interp_poses(t_src, T_src, t_query):
    """Linear position / slerp rotation interpolation; queries outside the range are clamped."""
    t_src = np.asarray(t_src)
    tq = np.clip(np.asarray(t_query), t_src[0], t_src[-1])
    p = np.stack([np.interp(tq, t_src, T_src[:, i, 3]) for i in range(3)], axis=1)
    sl = Slerp(t_src, Rotation.from_matrix(T_src[:, :3, :3]))
    R = sl(tq).as_matrix()
    out = np.tile(np.eye(4), (len(tq), 1, 1))
    out[:, :3, :3] = R
    out[:, :3, 3] = p
    return out


def poses_from_df(df):
    R = Rotation.from_quat(df[["qx", "qy", "qz", "qw"]].to_numpy()).as_matrix()
    T = np.tile(np.eye(4), (len(df), 1, 1))
    T[:, :3, :3] = R
    T[:, :3, 3] = df[["x", "y", "z"]].to_numpy()
    return T


def umeyama(src, dst, with_scale=False):
    """Find s, R, t minimising |dst - (s R src + t)|^2. src, dst: (N, 3)."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    U, S, Vt = np.linalg.svd(xd.T @ xs / len(src))
    D = np.eye(3)
    if np.linalg.det(U @ Vt) < 0:
        D[2, 2] = -1
    R = U @ D @ Vt
    s = (S * np.diag(D)).sum() / (xs ** 2).sum(1).mean() if with_scale else 1.0
    return s, R, mu_d - s * R @ mu_s


def align_yaw(src, dst):
    """4-DoF alignment (rotation about z + translation): both frames are gravity aligned."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    a, b = src[:, :2] - mu_s[:2], dst[:, :2] - mu_d[:2]
    th = np.arctan2((a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum(), (a * b).sum())
    c, s = np.cos(th), np.sin(th)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    return 1.0, R, mu_d - R @ mu_s
