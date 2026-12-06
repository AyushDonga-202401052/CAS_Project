"""One command from a recording to trajectories, marker maps and metrics.

    python -m slam.pipeline data/runs/E3_loop
    python -m slam.pipeline data/runs/E4_repeat --map data/runs/E3_loop/results/slam_pg/markers_room.json

Modes (all share the same cached front end):
  arkit     ARKit trajectory                                   reference only
  imu_only  IMU dead reckoning                                 baseline (shows inertial drift)
  vo_mono   monocular VO, constant-speed scale                 baseline (scale unobservable)
  vo_lidar  RGB-D VO (LiDAR depth + PnP)                       baseline
  vio       EKF: IMU + LiDAR VO, no markers                    required baseline (no marker correction)
  slam      EKF: IMU + VO + ArUco landmarks                    our method
  slam_pg   slam + pose-graph optimisation (loop closure)      our method, smoothed
  reloc     EKF with a saved marker map (fixed anchors)        relocalisation (only with --map)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from . import calibration, mapio
from .config import load_config
from .dataset import DATA, Recording, load_survey, load_waypoint_survey
from .ekf import R_IC, initial_rotation, run_ekf
from .evaluate import evaluate_run
from .frontend import run_frontend
from .posegraph import optimise

ALL_MODES = ("arkit", "imu_only", "vo_mono", "vo_lidar", "vio", "slam", "slam_pg", "reloc")


def write_traj(path, t, T):
    q = Rotation.from_matrix(T[:, :3, :3]).as_quat()
    pd.DataFrame({"t": t, "x": T[:, 0, 3], "y": T[:, 1, 3], "z": T[:, 2, 3], "qx": q[:, 0], "qy": q[:, 1],
                  "qz": q[:, 2], "qw": q[:, 3]}).to_csv(path, index=False, float_format="%.6f")


def get_camera(rec, width):
    """Our checkerboard calibration if available (data/calibration/camera.json), else ARKit intrinsics."""
    path = rec.manifest.get("calibration") or (DATA / "calibration" / "camera.json")
    p = Path(path)
    if not p.is_absolute():
        p = (rec.folder / p) if (rec.folder / p).exists() else Path(path)
    c = None if rec.synthetic else calibration.load(p, width)
    if c is not None:
        return c[0], c[1], f"checkerboard calibration ({p})"
    return rec.K_arkit(width), np.zeros(5), "ARKit intrinsics"


def chain(edges, f2i, n, T0, mode, nominal_speed):
    """Integrate VO edges into keyframe poses."""
    T = T0.copy()
    ts, Ts = [], []
    for e in edges:
        if not ts:
            ts.append(e.t0)
            Ts.append(T.copy())
        D = np.eye(4)
        if mode == "lidar" and e.T_01 is not None:
            D = e.T_01
        elif mode == "lidar" and e.R_mono is not None:
            D[:3, :3] = e.R_mono
        elif mode == "mono" and e.R_mono is not None:
            D[:3, :3] = e.R_mono
            if e.parallax_px > 1.5:
                D[:3, 3] = e.u_mono * nominal_speed * (e.t1 - e.t0)
        T = T @ D
        ts.append(e.t1)
        Ts.append(T.copy())
    return np.array(ts), np.array(Ts)


def run(run_dir, modes=ALL_MODES, cfg=None, map_path=None, progress=None, use_cache=True):
    cfg = cfg or load_config()
    say = progress or (lambda f, m: print(f"[{f * 100:5.1f}%] {m}", flush=True))
    rec = Recording(run_dir)
    fc = cfg["frontend"]
    K, dist, cam_src = get_camera(rec, fc["proc_width"])
    room = rec.folder if (rec.synthetic and (rec.folder / "room_survey.csv").exists()) else None
    survey = load_survey(room / "room_survey.csv") if room else load_survey()
    wp_survey = load_waypoint_survey(room / "room_waypoints.csv") if room else load_waypoint_survey()
    sizes = {int(r.id): float(r.size_m) for _, r in survey.iterrows()} if survey is not None else {}
    say(0.0, f"camera: {cam_src}")
    fe = run_frontend(rec, K, dist, cfg, sizes, progress=lambda f, m: say(0.6 * f, m), use_cache=use_cache)
    say(0.6, f"front end done: {fe.meta}")
    t0 = rec.t0
    res = {}
    timings = {}
    out_root = rec.results_dir()

    def save_mode(mode, t_abs, T, markers=None, extra=None, rt=None):
        d = rec.results_dir(mode)
        write_traj(d / "trajectory.csv", t_abs - t0, T)
        if markers is not None:
            mapio.save(markers, d / "markers.json", frame=f"{mode}:{rec.name}")
        if extra is not None:
            (d / "diagnostics.json").write_text(json.dumps(extra, indent=1, default=float))
        res[mode] = {"t": t_abs - t0, "T": T, "markers": markers, "runtime_s": rt}

    # reference
    if "arkit" in modes:
        t, T, ok = rec.arkit_poses()
        save_mode("arkit", t[ok], T[ok])
    imu = rec.imu
    ti = imu["t"].to_numpy()
    win = (ti >= t0 - 0.2) & (ti <= t0 + cfg["imu"]["still_window_s"])
    R0 = initial_rotation(imu[["ax", "ay", "az"]].to_numpy()[win].mean(0)) if win.sum() > 5 else np.eye(3)
    Tc0 = np.eye(4)
    Tc0[:3, :3] = R0 @ R_IC

    def ekf_mode(mode, frac, **kw):
        a = time.perf_counter()
        r = run_ekf(fe, imu, cfg, mode, **kw)
        rt = time.perf_counter() - a
        v = r.valid
        diag = {"stats": r.stats, "loop_events": r.events,
                "sigma_p_final": r.sigma_p[v][-1].tolist() if v.any() else None}
        pd.DataFrame({"t": r.t[v] - t0, "sx": r.sigma_p[v, 0], "sy": r.sigma_p[v, 1], "sz": r.sigma_p[v, 2]}
                     ).to_csv(rec.results_dir(mode) / "sigma.csv", index=False, float_format="%.4f")
        save_mode(mode, r.t[v], r.T_wc[v], r.markers if r.markers else None, diag, rt)
        say(frac, f"{mode}: {r.stats.get('marker_used', 0)} marker updates, {len(r.markers)} markers, "
                  f"{len(r.events)} revisits, {rt:.1f} s")
        return r

    if "imu_only" in modes:
        ekf_mode("imu_only", 0.62, use_vo=False, use_markers=False)
    f2i = {int(f): i for i, f in enumerate(fe.frame_idx)}
    for mode, name in (("mono", "vo_mono"), ("lidar", "vo_lidar")):
        if name in modes and fe.edges:
            a = time.perf_counter()
            ts, Ts = chain(fe.edges, f2i, len(fe.frame_t), Tc0, mode, fc["mono_nominal_speed"])
            save_mode(name, ts, Ts, rt=time.perf_counter() - a)
    r_vio = ekf_mode("vio", 0.7, use_vo=True, use_markers=False) if ("vio" in modes or "slam_pg" in modes) else None
    r_slam = ekf_mode("slam", 0.8, use_vo=True, use_markers=True) if ("slam" in modes or "slam_pg" in modes) else None

    if "slam_pg" in modes and r_slam is not None and r_vio is not None and fe.edges:
        a = time.perf_counter()
        kf = sorted({e.f0 for e in fe.edges} | {e.f1 for e in fe.edges})[::cfg["posegraph"]["node_every"]]
        f2i_all = {int(f): i for i, f in enumerate(fe.frame_idx)}
        idx = np.array([f2i_all[f] for f in kf])
        node_of_frame = {f: n for n, f in enumerate(kf)}
        observations = [(node_of_frame[o.frame], o) for o in fe.observations if o.frame in node_of_frame]
        minit = {}
        for mid, mk in r_slam.markers.items():
            if mk["R"] is not None:
                TM = np.eye(4)
                TM[:3, :3] = np.array(mk["R"])
                TM[:3, 3] = mk["p"]
                minit[mid] = TM
        T_pg, mk_pg, summ = optimise(fe.frame_t[idx], r_slam.T_wc[idx], r_vio.T_wc[idx], observations, minit, cfg,
                                     progress=lambda f, m: say(0.85, m))
        markers = {m: {"p": TM[:3, 3].tolist(), "R": TM[:3, :3].tolist(), "sigma": None,
                       "nobs": r_slam.markers[m]["nobs"]} for m, TM in mk_pg.items()}
        save_mode("slam_pg", fe.frame_t[idx], T_pg, markers, {"posegraph": summ}, time.perf_counter() - a)
        say(0.9, f"slam_pg: {summ}")

    if "reloc" in modes and map_path:
        mm = mapio.load(map_path)
        fixed = mapio.fixed_poses(mm)
        r = ekf_mode("reloc", 0.92, use_vo=True, use_markers=True, fixed_map=fixed)
        res["reloc"]["map_source"] = str(map_path)

    # room frame: align the best marker map to the survey, save it for relocalisation in later runs
    if survey is not None:
        survey_map = mapio.from_survey(survey)
        for mode in ("slam_pg", "slam"):
            if mode in res and res[mode]["markers"]:
                al = mapio.align_to(res[mode]["markers"], survey_map)
                if al is None:
                    continue
                Ra, ta, ids, rms = al
                mapio.save(mapio.transform(res[mode]["markers"], Ra, ta), rec.results_dir(mode) / "markers_room.json",
                           frame="room", note=f"{mode} map of {rec.name} aligned to survey, rms {rms:.3f} m")
                (rec.results_dir(mode) / "room_alignment.json").write_text(
                    json.dumps({"R": Ra.tolist(), "t": ta.tolist(), "markers": ids, "rms_m": rms}, indent=1))

    say(0.95, "evaluating")
    summary, table = evaluate_run(rec, fe, res, cfg, survey, wp_survey)
    say(1.0, "done")
    return {"recording": rec, "frontend": fe, "results": res, "summary": summary, "table": table}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--modes", nargs="+", default=list(ALL_MODES))
    ap.add_argument("--map", help="marker map JSON for relocalisation (reloc mode)")
    ap.add_argument("--config", help="JSON overriding slam/config.py values")
    ap.add_argument("--no-cache", action="store_true")
    a = ap.parse_args(argv)
    out = run(a.run_dir, a.modes, load_config(a.config), a.map, use_cache=not a.no_cache)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(out["table"].drop(columns=["run"]).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
