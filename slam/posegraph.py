"""Batch pose-graph optimisation (loop closure / smoothing) over keyframe poses and marker poses.

    min  sum_k |r_odo(X_k, X_k+1)|^2 + sum_k |r_tilt(X_k)|^2 + sum_(k,i) rho(|r_marker(X_k, L_i, z_ki)|^2)

  X_k = T_W_Ck            keyframe camera poses (rotation vector + position)
  L_i = T_W_Mi            marker poses (rotation vector + position)
  r_odo                   relative motion from the marker-free VIO run (IMU + LiDAR VO): no double counting
  r_tilt                  roll / pitch from the VIO (gravity is observable, heading is not)
  r_marker                rotation and anisotropic translation residual of every marker detection
  rho                     Huber loss; first pose fixed (gauge)
Solved with scipy least_squares (trust-region, sparse finite-difference Jacobian).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation


def _whiten(t_meas, cfg_e, lidar):
    d = max(np.linalg.norm(t_meas), 0.1)
    e = t_meas / d
    sl = max(cfg_e["sigma_marker_lat_per_m"] * d, cfg_e["sigma_marker_min"])
    sd = cfg_e["sigma_marker_depth_lidar"] if lidar else cfg_e["sigma_marker_depth_per_m2"] * d * d
    sd = max(sd, cfg_e["sigma_marker_min"])
    C = sl * sl * np.eye(3) + (sd * sd - sl * sl) * np.outer(e, e)
    return np.linalg.cholesky(np.linalg.inv(C)).T


def optimise(node_t, T_init, T_odo, observations, marker_init, cfg, progress=None):
    """node_t: (K,) times, T_init: (K,4,4) initial camera poses (EKF-SLAM),
    T_odo: (K,4,4) camera poses of the marker-free VIO at the same times (only relative motion is used),
    observations: list of (node index, MarkerObs), marker_init: {id: T_W_M}."""
    pc, ec = cfg["posegraph"], cfg["ekf"]
    K = len(node_t)
    mids = sorted(marker_init)
    mslot = {m: i for i, m in enumerate(mids)}
    obs = [(kk, o) for kk, o in observations if o.id in mslot]
    nM = len(mids)

    def pack(T):
        return np.hstack([Rotation.from_matrix(T[:, :3, :3]).as_rotvec(), T[:, :3, 3]]).ravel()

    Tm0 = np.array([marker_init[m] for m in mids]) if nM else np.zeros((0, 4, 4))
    x0 = np.hstack([pack(T_init), pack(Tm0) if nM else []])

    # odometry measurements
    Ri = T_odo[:-1, :3, :3]
    Rj = T_odo[1:, :3, :3]
    dR = np.einsum("nji,njk->nik", Ri, Rj)
    dp = np.einsum("nji,nj->ni", Ri, T_odo[1:, :3, 3] - T_odo[:-1, :3, 3])
    s_pos = pc["sigma_odo_pos"] + pc["sigma_odo_pos_rel"] * np.linalg.norm(dp, axis=1)
    dR_inv = Rotation.from_matrix(dR).inv()
    up_odo = T_odo[:, 2, :3]          # world z expressed in camera frame = row 2 of R_wc
    # marker measurements
    ok_idx = np.array([kk for kk, _ in obs], int)
    om = np.array([mslot[o.id] for _, o in obs], int)
    t_meas = np.array([o.t_cm for _, o in obs]).reshape(-1, 3)
    Rz_inv = Rotation.from_matrix(np.array([o.R_cm for _, o in obs]).reshape(-1, 3, 3)).inv() if obs else None
    Wt = np.array([_whiten(o.t_cm, ec, o.lidar) for _, o in obs]).reshape(-1, 3, 3)
    s_rot = np.array([(1.0 if o.ambiguous else ec["sigma_marker_rot"] * (1 + 0.3 * o.dist)) for _, o in obs])
    T00 = T_init[0]

    def unpack(x):
        X = x[:6 * K].reshape(K, 6)
        L = x[6 * K:].reshape(nM, 6)
        return X, L

    def residuals(x):
        X, L = unpack(x)
        RX = Rotation.from_rotvec(X[:, :3])
        R = RX.as_matrix()
        p = X[:, 3:]
        out = []
        # gauge
        out.append(Rotation.from_matrix(T00[:3, :3].T @ R[0]).as_rotvec() / 1e-3)
        out.append((p[0] - T00[:3, 3]) / 1e-3)
        # odometry
        rel = RX[:-1].inv() * RX[1:]
        out.append(((dR_inv * rel).as_rotvec() / pc["sigma_odo_rot"]).ravel())
        dpe = np.einsum("nji,nj->ni", R[:-1], p[1:] - p[:-1])
        out.append(((dpe - dp) / s_pos[:, None]).ravel())
        # tilt
        out.append(((R[:, 2, :] - up_odo) / pc["sigma_tilt"]).ravel())
        if len(obs):
            RL = Rotation.from_rotvec(L[:, :3])
            pL = L[:, 3:]
            Rc = RX[ok_idx]
            # T_C_M = T_W_C^-1 T_W_M
            Rcm = Rc.inv() * RL[om]
            tcm = Rc.inv().apply(pL[om] - p[ok_idx])
            out.append(((Rz_inv * Rcm).as_rotvec() / s_rot[:, None]).ravel())
            out.append(np.einsum("nij,nj->ni", Wt, tcm - t_meas).ravel())
        return np.concatenate(out)

    # sparsity
    n_res = 6 + 3 * (K - 1) + 3 * (K - 1) + 3 * K + 3 * len(obs) + 3 * len(obs)
    S = lil_matrix((n_res, len(x0)), dtype=np.int8)
    r = 0
    S[r:r + 6, 0:6] = 1
    r += 6
    for blk in range(2):
        for kk in range(K - 1):
            S[r + 3 * kk:r + 3 * kk + 3, 6 * kk:6 * kk + 12] = 1
        r += 3 * (K - 1)
    for kk in range(K):
        S[r + 3 * kk:r + 3 * kk + 3, 6 * kk:6 * kk + 3] = 1
    r += 3 * K
    for blk in range(2):
        for q, (kk, mi) in enumerate(zip(ok_idx, om)):
            S[r + 3 * q:r + 3 * q + 3, 6 * kk:6 * kk + 6] = 1
            S[r + 3 * q:r + 3 * q + 3, 6 * K + 6 * mi:6 * K + 6 * mi + 6] = 1
        r += 3 * len(obs)
    if progress:
        progress(0.1, f"pose graph: {K} poses, {nM} markers, {len(obs)} marker factors")
    r0 = residuals(x0)
    sol = least_squares(residuals, x0, jac_sparsity=S, method="trf", loss="huber", f_scale=pc["huber"],
                        x_scale="jac", max_nfev=pc["max_nfev"], verbose=0)
    X, L = unpack(sol.x)
    T = np.tile(np.eye(4), (K, 1, 1))
    T[:, :3, :3] = Rotation.from_rotvec(X[:, :3]).as_matrix()
    T[:, :3, 3] = X[:, 3:]
    markers = {}
    for m, i in mslot.items():
        TM = np.eye(4)
        TM[:3, :3] = Rotation.from_rotvec(L[i, :3]).as_matrix()
        TM[:3, 3] = L[i, 3:]
        markers[m] = TM
    summary = {"poses": K, "markers": nM, "marker_factors": len(obs), "cost_initial": float(0.5 * r0 @ r0),
               "cost_final": float(sol.cost), "nfev": int(sol.nfev), "status": int(sol.status)}
    return T, markers, summary
