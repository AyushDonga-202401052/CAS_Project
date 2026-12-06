"""Error-state EKF: IMU propagation, LiDAR-scaled VO displacements, ArUco landmark updates.

Nominal state                         error state (dimension 18 + 3N)
  p   position of the IMU in W          dp   0:3
  v   velocity in W                     dv   3:6
  R   rotation W <- I                   dth  6:9     (R_true = R Exp(dth), body frame)
  ba  accelerometer bias                dba  9:12
  bg  gyroscope bias                    dbg  12:15
  c   clone of p at the last VO keyframe  dc 15:18  (stochastic cloning for relative measurements)
  m_j marker centres in W               dm_j 18+3j : 21+3j

Propagation (per IMU sample, f = specific force, w = angular rate, g = (0, 0, -9.81)):
  a = R (f - ba) + g,   p += v dt + a dt^2 / 2,   v += a dt,   R = R Exp((w - bg) dt)

Measurements
  VO        z = R_WC(k-1) t_{k-1,k}          h = p - c                    (metric, from LiDAR PnP)
  marker    z = t_cm (marker in camera)      h = R_CI R^T (m_j - p)       landmark j in the state
  marker    z = R_WM R_CM^T R_CI (rotation)  r = Log(R^T z)               after the marker's orientation is known
  new marker: m_j = p + R R_IC t_cm, appended with its full cross-covariance (EKF-SLAM initialisation)
  relocalisation: markers come from a saved map (fixed, small sigma) instead of the state.
Every update is chi-square gated (Mahalanobis distance of the innovation).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.spatial.transform import Rotation

from .se3 import R_CAM_IMU, exp_so3, hat, log_so3

R_CI = R_CAM_IMU          # camera <- imu
R_IC = R_CAM_IMU.T        # imu <- camera


@dataclass
class EKFResult:
    mode: str
    t: np.ndarray                       # frame times (absolute)
    T_wc: np.ndarray                    # (N, 4, 4) camera poses
    valid: np.ndarray                   # False before initialisation (relocalisation mode)
    sigma_p: np.ndarray                 # (N, 3) position standard deviation
    markers: dict                       # id -> {"p", "R", "sigma", "nobs"}
    stats: dict = field(default_factory=dict)
    events: list = field(default_factory=list)   # loop-closure / revisit events


def _rot_mean(Rs):
    M = np.sum(Rs, axis=0)
    U, _, Vt = np.linalg.svd(M)
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    return U @ D @ Vt


class ESKF:
    def __init__(self, cfg):
        self.ic, self.ec = cfg["imu"], cfg["ekf"]
        self.g = np.array([0, 0, -self.ic["gravity"]])
        self.p = np.zeros(3)
        self.v = np.zeros(3)
        self.R = np.eye(3)
        self.ba = np.zeros(3)
        self.bg = np.zeros(3)
        self.c = np.zeros(3)
        self.c_R = np.eye(3)
        self.c_frame = None
        self.P = np.zeros((18, 18))
        self.mid = {}          # marker id -> slot index
        self.m = []            # marker positions
        self.m_Rs = []         # orientation samples per marker
        self.m_R = []          # averaged orientation or None
        self.m_nobs = []
        self.m_last_t = []
        self.stats = {"imu_steps": 0, "vo_used": 0, "vo_rejected": 0, "marker_used": 0, "marker_rejected": 0,
                      "marker_rot_used": 0, "marker_rot_rejected": 0, "markers_initialised": 0, "nis": []}

    # ---------------- helpers ----------------
    @property
    def n(self):
        return self.P.shape[0]

    def cam_pose(self):
        T = np.eye(4)
        T[:3, :3] = self.R @ R_IC
        T[:3, 3] = self.p
        return T

    def init(self, R0, p0=None, v_sigma=0.01, th_sigma=(0.02, 0.02, 1e-4), p_sigma=1e-3, bg=None):
        self.R = R0
        if p0 is not None:
            self.p = p0.copy()
        if bg is not None:
            self.bg = bg
        self.c = self.p.copy()
        self.c_R = self.R.copy()
        d = np.r_[[p_sigma] * 3, [v_sigma] * 3, th_sigma, [0.15] * 3, [0.01] * 3, [p_sigma] * 3]
        self.P = np.diag(d ** 2)
        self.P[15:18, 0:3] = self.P[0:3, 15:18] = self.P[0:3, 0:3]

    # ---------------- propagation ----------------
    def propagate(self, f, w, dt):
        if dt <= 0:
            return
        fu = f - self.ba
        wu = w - self.bg
        a = self.R @ fu + self.g
        Phi = np.eye(15)
        Phi[0:3, 3:6] = np.eye(3) * dt
        Phi[3:6, 6:9] = -self.R @ hat(fu) * dt
        Phi[3:6, 9:12] = -self.R * dt
        Phi[6:9, 6:9] = exp_so3(-wu * dt)
        Phi[6:9, 12:15] = -np.eye(3) * dt
        Q = np.zeros((15, 15))
        Q[3:6, 3:6] = np.eye(3) * (self.ic["sigma_acc"] * dt) ** 2
        Q[6:9, 6:9] = np.eye(3) * (self.ic["sigma_gyro"] * dt) ** 2
        Q[9:12, 9:12] = np.eye(3) * self.ic["sigma_ba_rw"] ** 2 * dt
        Q[12:15, 12:15] = np.eye(3) * self.ic["sigma_bg_rw"] ** 2 * dt
        self.p = self.p + self.v * dt + 0.5 * a * dt * dt
        self.v = self.v + a * dt
        self.R = self.R @ exp_so3(wu * dt)
        P = self.P
        P[:15, :15] = Phi @ P[:15, :15] @ Phi.T + Q
        P[:15, 15:] = Phi @ P[:15, 15:]
        P[15:, :15] = P[:15, 15:].T
        self.stats["imu_steps"] += 1

    # ---------------- update ----------------
    def update(self, r, H, Rm, gate=None):
        S = H @ self.P @ H.T + Rm
        try:
            Si = np.linalg.inv(S)
        except np.linalg.LinAlgError:
            return False, np.inf
        nis = float(r @ Si @ r)
        if gate is not None and nis > gate:
            return False, nis
        K = self.P @ H.T @ Si
        dx = K @ r
        IKH = np.eye(self.n) - K @ H
        self.P = IKH @ self.P @ IKH.T + K @ Rm @ K.T
        self.P = 0.5 * (self.P + self.P.T)
        self.p += dx[0:3]
        self.v += dx[3:6]
        self.R = self.R @ exp_so3(dx[6:9])
        self.ba += dx[9:12]
        self.bg += dx[12:15]
        self.c += dx[15:18]
        for j in range(len(self.m)):
            self.m[j] = self.m[j] + dx[18 + 3 * j:21 + 3 * j]
        return True, nis

    def reset_clone(self, frame):
        self.c = self.p.copy()
        self.c_R = self.R.copy()
        self.c_frame = frame
        P = self.P
        P[15:18, :] = P[0:3, :]
        P[:, 15:18] = P[:, 0:3]
        P[15:18, 15:18] = P[0:3, 0:3]

    def vo_update(self, T_01):
        t = T_01[:3, 3]
        z = self.c_R @ R_IC @ t
        H = np.zeros((3, self.n))
        H[:, 0:3] = np.eye(3)
        H[:, 15:18] = -np.eye(3)
        s = self.ec["sigma_vo_pos"] + self.ec["sigma_vo_pos_rel"] * np.linalg.norm(t)
        ok, nis = self.update(z - (self.p - self.c), H, np.eye(3) * s * s, self.ec["gate_chi2_3"])
        self.stats["vo_used" if ok else "vo_rejected"] += 1
        return ok

    def _marker_noise(self, o):
        d = max(o.dist, 0.1)
        e = o.t_cm / d
        sl = max(self.ec["sigma_marker_lat_per_m"] * d, self.ec["sigma_marker_min"])
        sd = self.ec["sigma_marker_depth_lidar"] if o.lidar else self.ec["sigma_marker_depth_per_m2"] * d * d
        sd = max(sd, self.ec["sigma_marker_min"])
        return sl * sl * np.eye(3) + (sd * sd - sl * sl) * np.outer(e, e)

    def add_marker(self, o):
        w = R_IC @ o.t_cm
        m = self.p + self.R @ w
        n = self.n
        J = np.zeros((3, n))
        J[:, 0:3] = np.eye(3)
        J[:, 6:9] = -self.R @ hat(w)
        G = self.R @ R_IC
        Pmm = J @ self.P @ J.T + G @ self._marker_noise(o) @ G.T
        Pmx = J @ self.P
        P = np.zeros((n + 3, n + 3))
        P[:n, :n] = self.P
        P[n:, :n] = Pmx
        P[:n, n:] = Pmx.T
        P[n:, n:] = Pmm
        self.P = P
        self.mid[o.id] = len(self.m)
        self.m.append(m)
        self.m_Rs.append([self.R @ R_IC @ o.R_cm] if not o.ambiguous else [])
        self.m_R.append(None)
        self.m_nobs.append(1)
        self.m_last_t.append(o.t)
        self.stats["markers_initialised"] += 1

    def marker_update(self, o, fixed=None):
        """fixed: (p_WM, R_WM) from a saved map -> marker not in the state."""
        if fixed is not None:
            m, R_wm, j = fixed[0], fixed[1], None
        else:
            j = self.mid[o.id]
            m, R_wm = self.m[j], self.m_R[j]
        u = self.R.T @ (m - self.p)
        h = R_CI @ u
        H = np.zeros((3, self.n))
        H[:, 0:3] = -R_CI @ self.R.T
        H[:, 6:9] = R_CI @ hat(u)
        Rm = self._marker_noise(o)
        if j is not None:
            H[:, 18 + 3 * j:21 + 3 * j] = R_CI @ self.R.T
        else:
            Rm = Rm + np.eye(3) * self.ec["fixed_map_sigma"] ** 2
        ok, nis = self.update(o.t_cm - h, H, Rm, self.ec["gate_chi2_3"])
        self.stats["marker_used" if ok else "marker_rejected"] += 1
        self.stats["nis"].append(nis)
        if ok and j is not None:
            self.m_nobs[j] += 1
            self.m_last_t[j] = o.t
            if not o.ambiguous and len(self.m_Rs[j]) < 30 and self.m_R[j] is None:
                self.m_Rs[j].append(self.R @ R_IC @ o.R_cm)
                if len(self.m_Rs[j]) >= self.ec["marker_rot_min_obs"]:
                    self.m_R[j] = _rot_mean(np.array(self.m_Rs[j]))
        # orientation measurement
        if ok and self.ec["use_marker_rotation"] and R_wm is not None and not o.ambiguous:
            R_meas = R_wm @ o.R_cm.T @ R_CI
            r = log_so3(self.R.T @ R_meas)
            H = np.zeros((3, self.n))
            H[:, 6:9] = np.eye(3)
            s = self.ec["sigma_marker_rot"] * (1 + 0.3 * o.dist)
            ok2, _ = self.update(r, H, np.eye(3) * s * s, self.ec["gate_chi2_3"])
            self.stats["marker_rot_used" if ok2 else "marker_rot_rejected"] += 1
        return ok


def initial_rotation(f_mean):
    """World <- IMU rotation: world z along measured gravity-up, camera forward along world +x."""
    z = f_mean / np.linalg.norm(f_mean)
    fwd = R_IC[:, 2]
    x = fwd - (fwd @ z) * z
    if np.linalg.norm(x) < 0.2:
        x = R_IC[:, 1] - (R_IC[:, 1] @ z) * z
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.vstack([x, y, z])


def run_ekf(fe, imu, cfg, mode="slam", use_vo=True, use_markers=True, fixed_map=None) -> EKFResult:
    """fe: FrontEnd, imu: DataFrame (t, ax..gz). fixed_map: {id: (p, R)} for relocalisation."""
    ic = cfg["imu"]
    ti = imu["t"].to_numpy()
    F = imu[["ax", "ay", "az"]].to_numpy()
    W = imu[["gx", "gy", "gz"]].to_numpy()
    ft = fe.frame_t
    obs_by_frame = {}
    for o in fe.observations:
        obs_by_frame.setdefault(o.frame, []).append(o)
    edge_by_f1 = {e.f1: e for e in fe.edges} if use_vo else {}
    kf_frames = {e.f0 for e in fe.edges} | set(edge_by_f1) if use_vo else set()

    k = ESKF(cfg)
    t_start = ft[0]
    win = (ti >= t_start - 0.2) & (ti <= t_start + ic["still_window_s"])
    if win.sum() < 10:
        win = slice(0, 50)
    f_mean = F[win].mean(0)
    g_std = W[win].std(0).max()
    bg0 = W[win].mean(0) if g_std < 0.03 else np.zeros(3)
    started = fixed_map is None
    if started:
        k.init(initial_rotation(f_mean), bg=bg0)
    reloc_t = None

    N = len(ft)
    T_out = np.tile(np.eye(4), (N, 1, 1))
    sig = np.full((N, 3), np.nan)
    valid = np.zeros(N, bool)
    events = []
    j = int(np.searchsorted(ti, t_start))
    t_cur = t_start
    for n_i, (fidx, tf) in enumerate(zip(fe.frame_idx, ft)):
        if started:
            # integrate IMU from t_cur to tf
            while j < len(ti) and ti[j] <= tf:
                if ti[j] > t_cur:
                    s = max(j - 1, 0)
                    k.propagate(F[s], W[s], ti[j] - t_cur)
                    t_cur = ti[j]
                j += 1
            if tf > t_cur:
                s = max(j - 1, 0)
                k.propagate(F[s], W[s], tf - t_cur)
                t_cur = tf
        else:
            while j < len(ti) and ti[j] <= tf:
                j += 1
        obs = obs_by_frame.get(int(fidx), []) if use_markers or fixed_map is not None else []
        if not started:
            known = [o for o in obs if o.id in fixed_map and not o.ambiguous]
            if known:
                o = min(known, key=lambda q: q.dist)
                p_wm, R_wm = fixed_map[o.id]
                R_wc = R_wm @ o.R_cm.T
                p0 = p_wm - R_wc @ o.t_cm
                k.init(R_wc @ R_CI, p0=p0, v_sigma=0.5, th_sigma=(0.05, 0.05, 0.05), p_sigma=0.1, bg=bg0)
                started, t_cur, reloc_t = True, tf, tf
            else:
                continue
        if use_vo and int(fidx) in kf_frames:
            e = edge_by_f1.get(int(fidx))
            if e is not None and e.T_01 is not None and k.c_frame == e.f0:
                k.vo_update(e.T_01)
            k.reset_clone(int(fidx))
        for o in sorted(obs, key=lambda q: q.dist):
            if fixed_map is not None and o.id in fixed_map:
                k.marker_update(o, fixed=fixed_map[o.id])
            elif use_markers:
                if o.id in k.mid:
                    jj = k.mid[o.id]
                    gap = o.t - k.m_last_t[jj]
                    if gap > cfg["ekf"]["revisit_gap_s"]:
                        pred = k.p + k.R @ R_IC @ o.t_cm
                        events.append({"t": float(o.t - t_start), "id": o.id, "gap_s": round(float(gap), 2),
                                       "discrepancy_m": float(np.linalg.norm(pred - k.m[jj]))})
                    k.marker_update(o)
                else:
                    k.add_marker(o)
        T_out[n_i] = k.cam_pose()
        sig[n_i] = np.sqrt(np.clip(np.diag(k.P)[0:3], 0, None))
        valid[n_i] = True

    markers = {}
    for mid, jj in k.mid.items():
        Pm = k.P[18 + 3 * jj:21 + 3 * jj, 18 + 3 * jj:21 + 3 * jj]
        Rm = k.m_R[jj] if k.m_R[jj] is not None else (_rot_mean(np.array(k.m_Rs[jj])) if k.m_Rs[jj] else None)
        markers[int(mid)] = {"p": k.m[jj].tolist(), "R": Rm.tolist() if Rm is not None else None,
                             "sigma": np.sqrt(np.clip(np.diag(Pm), 0, None)).tolist(), "nobs": int(k.m_nobs[jj])}
    st = dict(k.stats)
    nis = np.array(st.pop("nis"))
    st["nis_mean"] = float(nis[np.isfinite(nis)].mean()) if len(nis) else None
    st["gyro_bias_final"] = k.bg.tolist()
    st["accel_bias_final"] = k.ba.tolist()
    st["relocalised_at_s"] = None if reloc_t is None else float(reloc_t - t_start)
    return EKFResult(mode, ft, T_out, valid, sig, markers, st, events)
