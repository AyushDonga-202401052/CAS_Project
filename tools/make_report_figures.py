"""Figures and tables for the report / GitHub README from the processed real experiments.

    .venv/bin/python tools/make_report_figures.py

For every experiment in RUNS it writes docs/results/<experiment>/:
    top_view.png         trajectories of every method aligned to the ARKit reference + marker map
    trajectory_3d.html   interactive 3D view (open in a browser)
    error_vs_time.png    position error vs ARKit, marker-free intervals shaded
    ekf_sigma.png        EKF position uncertainty: VIO (no markers) vs EKF-SLAM
    metrics.csv          every metric of every method
and docs/results/summary.csv, summary_ate.png, summary_drift.png, calibration/.
ARKit is only the reference for evaluation; it is never an input to our estimators.
"""
from __future__ import annotations

import json
import pickle
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from slam import mapio  # noqa: E402
from slam.se3 import align_yaw, interp_poses, poses_from_df, umeyama  # noqa: E402

DATA = ROOT / "data"
OUT = ROOT / "docs" / "results"
RUNS = {
    "E1_simple": "E1_simple_20261206_144311",
    "E2_markerloss": "E2_markerloss_20261206_145650",
    "E3_loop": "E3_loop_20261206_151154",
    "E4_repeat": "E4_repeat_20261206_152043",
    "E5_difficult": "E5_difficult_20261206_153300",
}
TITLE = {
    "E1_simple": "E1 simple path",
    "E2_markerloss": "E2 marker-loss path",
    "E3_loop": "E3 closed loop (2 laps)",
    "E4_repeat": "E4 repeat run, relocalised in the E3 map",
    "E5_difficult": "E5 difficult condition (fast motion)",
}
COLORS = {"arkit": "#111111", "imu_only": "#bbbbbb", "vo_mono": "#e69f00", "vo_lidar": "#56b4e9", "vio": "#009e73",
          "slam": "#d55e00", "slam_pg": "#cc0066", "reloc": "#0072b2"}
LABEL = {"arkit": "ARKit (reference)", "imu_only": "IMU only", "vo_mono": "Mono VO", "vo_lidar": "LiDAR VO",
         "vio": "VIO (EKF, no markers)", "slam": "EKF-SLAM + ArUco", "slam_pg": "SLAM + pose graph",
         "reloc": "Relocalisation (saved E3 map)"}
PLOT_MODES = ("arkit", "vo_mono", "vo_lidar", "vio", "slam", "slam_pg", "reloc")


def marker_free_intervals(res: Path):
    """[(t_start, t_end)] of stretches without any marker detection (from the cached front end)."""
    pk = res / "frontend.pkl"
    if not pk.exists():
        return []
    fe = pickle.loads(pk.read_bytes())
    fe = fe["fe"] if isinstance(fe, dict) else fe
    t = np.asarray(fe.frame_t) - fe.frame_t[0]
    det = np.asarray(fe.det_per_frame) > 0
    out, start = [], None
    for ti, d in zip(t, det):
        if not d and start is None:
            start = ti
        elif d and start is not None:
            if ti - start > 1.5:
                out.append((start, ti))
            start = None
    if start is not None and t[-1] - start > 1.5:
        out.append((start, t[-1]))
    return out


def aligned(res: Path, mode: str, ref):
    df = pd.read_csv(res / mode / "trajectory.csv")
    P = df[["x", "y", "z"]].to_numpy()
    s, R, t = 1.0, np.eye(3), np.zeros(3)
    if mode != "arkit":
        Pr = interp_poses(ref.t.to_numpy(), poses_from_df(ref), df.t.to_numpy())[:, :3, 3]
        s, R, t = umeyama(P, Pr, True) if mode == "vo_mono" else align_yaw(P, Pr)
    return df.t.to_numpy(), s * P @ R.T + t, (s, R, t)


def shade(ax, gaps):
    for k, (a, b) in enumerate(gaps):
        ax.axvspan(a, b, color="#999999", alpha=0.25, lw=0, label="no marker visible" if k == 0 else None)


def experiment(exp: str, run: str):
    res = DATA / "runs" / run / "results"
    out = OUT / exp
    out.mkdir(parents=True, exist_ok=True)
    M = json.loads((res / "metrics.json").read_text())
    ref = pd.read_csv(res / "arkit" / "trajectory.csv")
    modes = [m for m in PLOT_MODES if (res / m / "trajectory.csv").exists()]
    gaps = marker_free_intervals(res)

    fig, ax = plt.subplots(figsize=(7.5, 7))
    f3 = go.Figure()
    for m in modes:
        t, A, (s, R, tt) = aligned(res, m, ref)
        lw = 2.6 if m in ("slam", "slam_pg", "reloc") else 1.6
        ax.plot(A[:, 0], A[:, 1], color=COLORS[m], lw=lw, ls=":" if m == "arkit" else "-", label=LABEL[m])
        f3.add_trace(go.Scatter3d(x=A[:, 0], y=A[:, 1], z=A[:, 2], mode="lines", name=LABEL[m],
                                  line=dict(color=COLORS[m], width=5 if m.startswith("slam") else 3)))
        mk = res / m / "markers.json"
        if m in ("slam", "slam_pg") and mk.exists():
            mm = mapio.load(mk)
            Q = np.array([v["p"] for v in mm.values()]) * s @ R.T + tt
            if m == "slam_pg":
                ax.scatter(Q[:, 0], Q[:, 1], marker="s", s=70, color=COLORS[m], zorder=5, label="ArUco map (pose graph)")
                for k, q in zip(mm, Q):
                    ax.annotate(f"ID {k}", q[:2], xytext=(5, 5), textcoords="offset points", fontsize=9)
            f3.add_trace(go.Scatter3d(x=Q[:, 0], y=Q[:, 1], z=Q[:, 2], mode="markers+text",
                                      text=[str(k) for k in mm], name=f"markers ({LABEL[m]})",
                                      marker=dict(symbol="square", size=6, color=COLORS[m])))
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title(f"{TITLE[exp]}: top view (aligned to ARKit)")
    ax.legend(fontsize=8, loc="best")
    fig.savefig(out / "top_view.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    f3.update_layout(title=f"{TITLE[exp]}: 3D trajectories and ArUco map", template="plotly_dark",
                     scene=dict(aspectmode="data", xaxis_title="x (m)", yaxis_title="y (m)", zaxis_title="z (m)"),
                     height=750)
    f3.write_html(out / "trajectory_3d.html", include_plotlyjs="cdn")

    fig, ax = plt.subplots(figsize=(9, 3.6))
    shade(ax, gaps)
    for m in ("vo_lidar", "vio", "slam", "slam_pg", "reloc"):
        if m in M["modes"]:
            ax.plot(M["modes"][m]["_err_t"], M["modes"][m]["_err"], color=COLORS[m], lw=1.5, label=LABEL[m])
    ax.set_ylim(0, min(1.0, ax.get_ylim()[1]))
    ax.set_xlabel("t (s)")
    ax.set_ylabel("position error vs ARKit (m)")
    ax.set_title(f"{TITLE[exp]}: error over time")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, ncol=3)
    fig.savefig(out / "error_vs_time.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 3.4))
    shade(ax, gaps)
    for m in ("vio", "slam", "reloc"):
        f = res / m / "sigma.csv"
        if f.exists():
            s_ = pd.read_csv(f)
            ax.plot(s_.t, np.sqrt(s_.sx ** 2 + s_.sy ** 2 + s_.sz ** 2), color=COLORS[m], lw=1.6, label=LABEL[m])
    ax.set_yscale("log")
    ax.set_xlabel("t (s)")
    ax.set_ylabel("EKF position σ (m)")
    ax.set_title(f"{TITLE[exp]}: EKF uncertainty (markers shrink it, marker loss grows it)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    fig.savefig(out / "ekf_sigma.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    tab = pd.read_csv(res / "metrics_table.csv")
    tab.insert(1, "experiment", exp)
    tab.to_csv(out / "metrics.csv", index=False)
    stats = json.loads((res / "slam" / "diagnostics.json").read_text())["stats"]
    meta = json.loads((DATA / "runs" / run / "meta.json").read_text())
    return tab, {"experiment": exp, "run": run, "frames": meta["frames"], "dropped_frames": meta["dropped_frames"],
                 "imu_samples": meta["imu_samples"], "depth_maps": meta["depth_maps"],
                 "detection_rate": round(M["summary"]["detection_rate"], 3),
                 "longest_no_marker_s": M["summary"]["longest_no_marker_s"],
                 "marker_updates": stats["marker_used"], "marker_rejected": stats["marker_rejected"],
                 "markers": stats["markers_initialised"]}


def summary_plots(all_tab: pd.DataFrame):
    exps = list(RUNS)
    for col, fname, ylab in (("ate_rmse_m", "summary_ate.png", "ATE RMSE vs ARKit (m)"),
                             ("endpoint_drift_m", "summary_drift.png", "endpoint drift (m)")):
        fig, ax = plt.subplots(figsize=(9, 4))
        ms = ["vo_lidar", "vio", "slam", "slam_pg", "reloc"]
        w = 0.16
        for k, m in enumerate(ms):
            v = [all_tab[(all_tab.experiment == e) & (all_tab["mode"] == m)][col] for e in exps]
            v = [x.iloc[0] if len(x) else np.nan for x in v]
            ax.bar(np.arange(len(exps)) + (k - 2) * w, v, w, color=COLORS[m], label=LABEL[m])
        ax.set_xticks(range(len(exps)), exps)
        ax.set_yscale("log")
        ax.set_ylabel(ylab + " (log)")
        ax.grid(alpha=0.3, axis="y", which="both")
        ax.legend(fontsize=8, ncol=3)
        fig.savefig(OUT / fname, dpi=130, bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    tabs, info = [], []
    for exp, run in RUNS.items():
        t, i = experiment(exp, run)
        tabs.append(t)
        info.append(i)
        print("done", exp)
    all_tab = pd.concat(tabs, ignore_index=True)
    all_tab.to_csv(OUT / "summary.csv", index=False)
    pd.DataFrame(info).to_csv(OUT / "recordings.csv", index=False)
    summary_plots(all_tab)
    cal = OUT / "calibration"
    cal.mkdir(exist_ok=True)
    for f in ("camera.json", "calib_check.png"):
        if (DATA / "calibration" / f).exists():
            shutil.copy(DATA / "calibration" / f, cal / f)
    print(pd.DataFrame(info).to_string(index=False))
