"""Metrics for every estimator mode of one run.

Reference trajectory: ARKit (iPhone VIO + LiDAR), used only as a reference, never inside our estimator.
Independent ground truth: tape-measured marker positions (marker_survey.csv) and floor crosses
(waypoint_survey.csv + the app's waypoint button times).

Alignment policy (stated in every metrics row):
  metric modes      4-DoF (yaw + translation; both frames are gravity aligned) on the whole trajectory
  vo_mono           Sim(3) (scale is unobservable for a single camera)
  drift metrics     4-DoF alignment on the FIRST pose only, so accumulated drift is not hidden
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import mapio
from .se3 import align_yaw, interp_poses, umeyama, yaw_of

METRIC_MODES = ("imu_only", "vo_lidar", "vio", "slam", "slam_pg", "reloc")


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def marker_points(traj_t, traj_T, observations, t0):
    """World position of every marker detection under a given trajectory: T_W_C(t) t_cm."""
    rows = []
    for o in observations:
        tt = o.t - t0
        if tt < traj_t[0] or tt > traj_t[-1]:
            continue
        rows.append((o.id, tt, o))
    if not rows:
        return pd.DataFrame(columns=["id", "t", "x", "y", "z"])
    T = interp_poses(traj_t, traj_T, np.array([r[1] for r in rows]))
    P = np.einsum("nij,nj->ni", T[:, :3, :3], np.array([r[2].t_cm for r in rows])) + T[:, :3, 3]
    return pd.DataFrame({"id": [r[0] for r in rows], "t": [r[1] for r in rows],
                         "x": P[:, 0], "y": P[:, 1], "z": P[:, 2]})


def revisit_discrepancy(mp: pd.DataFrame, gap_s: float):
    """Per marker: distance between its position estimated on the first visit and on each later visit."""
    out = []
    for mid, g in mp.groupby("id"):
        g = g.sort_values("t")
        visit = np.cumsum(np.r_[0, np.diff(g.t.to_numpy()) > gap_s])
        if visit.max() == 0:
            continue
        P = g[["x", "y", "z"]].to_numpy()
        first = P[visit == 0].mean(0)
        for v in range(1, visit.max() + 1):
            out.append({"id": int(mid), "visit": int(v), "t": float(g.t.to_numpy()[visit == v][0]),
                        "discrepancy_m": float(np.linalg.norm(P[visit == v].mean(0) - first))})
    return out


def evaluate_mode(mode, t, T, ref_t, ref_T, observations, t0, cfg, survey_map=None, wp=None, wp_survey=None,
                  map_markers=None):
    m = {"mode": mode}
    Tref = interp_poses(ref_t, ref_T, t)
    pe, pr = T[:, :3, 3], Tref[:, :3, 3]
    if mode == "vo_mono":
        s, R, tr = umeyama(pe, pr, with_scale=True)
        m["alignment"] = "Sim(3) whole trajectory"
        m["sim3_scale"] = round(float(s), 3)
    else:
        s, R, tr = align_yaw(pe, pr)
        m["alignment"] = "4-DoF whole trajectory"
    pa = s * pe @ R.T + tr
    err = np.linalg.norm(pa - pr, axis=1)
    m["ate_rmse_m"] = float(np.sqrt(np.mean(err ** 2)))
    m["ate_mean_m"] = float(err.mean())
    m["ate_max_m"] = float(err.max())
    yaw_e = np.array([yaw_of(R @ Te[:3, :3]) for Te in T])
    yaw_r = np.array([yaw_of(Tr[:3, :3]) for Tr in Tref])
    m["heading_err_mean_deg"] = float(np.rad2deg(np.abs(_wrap(yaw_e - yaw_r))).mean())
    # drift: align on the first pose only
    dyaw = yaw_of(Tref[0][:3, :3]) - yaw_of(T[0][:3, :3])
    c, sn = np.cos(dyaw), np.sin(dyaw)
    R0 = np.array([[c, -sn, 0], [sn, c, 0], [0, 0, 1.0]])
    p0 = (pe - pe[0]) @ R0.T * (s if mode == "vo_mono" else 1.0) + pr[0]
    # path length on the reference sampled every 0.5 s (per-frame noise would inflate it)
    ts = np.arange(t[0], t[-1], 0.5)
    prs = interp_poses(ref_t, ref_T, ts)[:, :3, 3] if len(ts) > 1 else pr
    path = float(np.sum(np.linalg.norm(np.diff(prs, axis=0), axis=1)))
    m["path_length_m"] = path
    m["endpoint_drift_m"] = float(np.linalg.norm(p0[-1] - pr[-1]))
    m["drift_pct_of_path"] = float(100 * m["endpoint_drift_m"] / path) if path > 0.5 else None
    if np.linalg.norm(pr[-1] - pr[0]) < 1.0 and path > 3:
        # start-to-end displacement of the estimate, rotated into the reference frame, vs the reference's
        m["loop_closure_residual_m"] = float(np.linalg.norm(s * R @ (pe[-1] - pe[0]) - (pr[-1] - pr[0])))
    m["_err_t"] = t.tolist()
    m["_err"] = err.tolist()
    m["_aligned_xyz"] = pa.tolist()
    # marker map quality and revisit consistency
    mp = marker_points(t, T, observations, t0)
    if mode == "vo_mono":
        mp[["x", "y", "z"]] *= s
    rv = revisit_discrepancy(mp, cfg["ekf"]["revisit_gap_s"])
    if rv:
        d = np.array([r["discrepancy_m"] for r in rv])
        m["revisit_discrepancy_mean_m"] = float(d.mean())
        m["revisit_discrepancy_max_m"] = float(d.max())
        m["revisits"] = len(rv)
    est_map = map_markers or {int(i): {"p": g[["x", "y", "z"]].mean().tolist()} for i, g in mp.groupby("id")}
    if survey_map:
        al = mapio.align_to(est_map, survey_map)
        if al is not None:
            Ra, ta, ids, rms = al
            m["marker_err_rms_m"] = rms
            m["markers_compared"] = len(ids)
            if wp is not None and wp_survey is not None and len(wp):
                pts = []
                for _, w in wp.iterrows():
                    tt = w.t - t0
                    row = wp_survey[wp_survey.name == w["name"]]
                    if row.empty or tt < t[0] or tt > t[-1]:
                        continue
                    p = interp_poses(t, T, [tt])[0][:3, 3] * (s if mode == "vo_mono" else 1)
                    pr_ = Ra @ p + ta
                    pts.append(float(np.hypot(pr_[0] - row.x.iloc[0], pr_[1] - row.y.iloc[0])))
                if pts:
                    m["waypoint_err_rms_m"] = float(np.sqrt(np.mean(np.square(pts))))
                    m["waypoints_compared"] = len(pts)
    return m


def evaluate_run(rec, fe, results: dict, cfg, survey=None, wp_survey=None):
    """results: mode -> {"t", "T", "markers"}. Writes results/metrics.json and metrics_table.csv."""
    ref_t, ref_T, ok = rec.arkit_poses()
    ref_t, ref_T = ref_t[ok] - rec.t0, ref_T[ok]
    survey_map = mapio.from_survey(survey) if survey is not None else None
    rows = []
    full = {}
    for mode, item in results.items():
        t, T = item["t"], item["T"]
        sel = (t >= ref_t[0]) & (t <= ref_t[-1])
        if sel.sum() < 5:
            continue
        m = evaluate_mode(mode, t[sel], T[sel], ref_t, ref_T, fe.observations, rec.t0, cfg, survey_map,
                          rec.waypoints, wp_survey, item.get("markers"))
        m["runtime_s"] = item.get("runtime_s")
        full[mode] = m
        rows.append({k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items() if not k.startswith("_")})
    det = fe.det_per_frame
    summary = {"run": rec.name, "synthetic": rec.synthetic,
               "frames": int(len(fe.frame_t)), "detection_rate": float((det > 0).mean()),
               "longest_no_marker_s": _longest_gap(fe.frame_t, det),
               "frontend": {k: v for k, v in fe.meta.items() if k != "cache_key"},
               "reference": "ARKit (reference only)", "survey": survey is not None}
    out = rec.results_dir()
    (out / "metrics.json").write_text(json.dumps({"summary": summary, "modes": full}, indent=1))
    table = pd.DataFrame(rows)
    table.insert(0, "run", rec.name)
    table.to_csv(out / "metrics_table.csv", index=False)
    return summary, table


def _longest_gap(t, det):
    best = cur = 0.0
    for i in range(1, len(t)):
        if det[i] == 0:
            cur += t[i] - t[i - 1]
            best = max(best, cur)
        else:
            cur = 0.0
    return round(float(best), 2)
