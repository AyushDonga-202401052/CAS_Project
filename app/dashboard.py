"""IE415 VI-SLAM dashboard:  streamlit run app/dashboard.py"""
from __future__ import annotations

import json
import shutil
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from slam import calibration, mapio  # noqa: E402
from slam.config import load_config  # noqa: E402
from slam.dataset import DATA, Recording, list_runs, load_survey, recording_report  # noqa: E402
from slam.markers import MarkerDetector, draw, refine_with_depth  # noqa: E402
from slam.pipeline import ALL_MODES, get_camera, run as run_pipeline  # noqa: E402
from slam.se3 import align_yaw, interp_poses, poses_from_df, umeyama  # noqa: E402

st.set_page_config(page_title="IE415 VI-SLAM", layout="wide")
COLORS = {"arkit": "#111111", "imu_only": "#bbbbbb", "vo_mono": "#e69f00", "vo_lidar": "#56b4e9", "vio": "#009e73",
          "slam": "#d55e00", "slam_pg": "#cc0066", "reloc": "#0072b2"}
LABEL = {"arkit": "ARKit (reference)", "imu_only": "IMU only", "vo_mono": "Mono VO", "vo_lidar": "LiDAR VO",
         "vio": "VIO (EKF, no markers)", "slam": "EKF-SLAM + ArUco", "slam_pg": "SLAM + pose graph",
         "reloc": "Relocalisation (saved map)"}

st.title("Visual–Inertial SLAM with ArUco landmark anchors")
st.caption("IE415 · Team 7 · iPhone (camera + IMU + LiDAR) → Mac (Python EKF / pose graph)")

import socket  # noqa: E402
import subprocess  # noqa: E402
import urllib.request  # noqa: E402


def _server_up():
    try:
        with urllib.request.urlopen("http://127.0.0.1:8502/ping", timeout=0.5) as r:
            return r.status == 200
    except Exception:
        return False


def _local_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


@st.cache_resource
def _server_holder():
    return {"proc": None}


def _ensure_server():
    """Keep the phone upload server alive: (re)start it whenever it is not answering."""
    if _server_up():
        return
    h = _server_holder()
    p = h["proc"]
    if p is not None and p.poll() is None:
        return                      # still starting
    log = open(DATA / "upload_server.log", "a")
    h["proc"] = subprocess.Popen([sys.executable, str(ROOT / "tools" / "upload_server.py")], stdout=log,
                                 stderr=log, cwd=str(ROOT), start_new_session=True)


_ensure_server()


@st.fragment(run_every=3)
def phone_panel():
    _ensure_server()
    up = _server_up()
    st.markdown(f"**📱 iPhone link:** {'🟢 waiting for uploads' if up else '🔴 server starting…'}")
    st.caption(f"The app finds this Mac automatically (same Wi-Fi). Manual address: `{_local_ip()}:8502`")
    try:
        jobs = json.loads((DATA / "inbox" / "jobs.json").read_text())
    except (OSError, ValueError):
        jobs = {}
    for name, j in list(jobs.items())[-5:][::-1]:
        st.caption(f"`{name}` — {j.get('status')} ({j.get('updated', '')})")
    known = st.session_state.setdefault("known_runs", len(list_runs()))
    if len(list_runs()) != known:
        st.session_state["known_runs"] = len(list_runs())
        st.rerun()


runs = list_runs()
cfg = load_config()
with st.sidebar:
    phone_panel()
    st.divider()
    st.header("Recording")
    names = [r.name for r in runs]
    sel = st.selectbox("Run", names, index=0 if names else None)
    try:
        rec = Recording(DATA / "runs" / sel) if sel else None
    except Exception as e:  # a broken / partial recording must not take the whole dashboard down
        st.error(f"cannot open {sel}: {e}")
        rec = None
    if rec is not None:
        st.write(f"**{rec.manifest.get('experiment', '')}**  {'· SYNTHETIC (test data)' if rec.synthetic else ''}")
        st.write(rec.meta.get("device", ""))
        if rec.manifest.get("notes"):
            st.write("notes:", rec.manifest["notes"])
    st.divider()
    st.write("Survey:", "found" if load_survey() is not None else "missing (data/room/marker_survey.csv)")
    st.write("Calibration:", "found" if (DATA / "calibration" / "camera.json").exists() else "missing (ARKit intrinsics used)")

tabs = st.tabs(["1 · Import", "2 · Sensors & markers", "3 · Calibration", "4 · Process", "5 · Results", "6 · All runs"])

# ---------------------------------------------------------------- import
with tabs[0]:
    st.subheader("Import a recording from the iPhone (AirDrop zip or folder)")
    st.write("AirDropped files land in **~/Downloads**. Recordings found there:")
    dl = Path.home() / "Downloads"

    def _is_rec(p):
        try:
            if p.suffix == ".zip":
                return p.stat().st_size > 1e5
            return p.is_dir() and (p / "frames.csv").exists()
        except OSError:
            return False

    def _mtime(p):
        try:
            return p.stat().st_mtime
        except OSError:
            return 0

    try:
        cands = sorted([p for p in dl.glob("*") if _is_rec(p)], key=_mtime, reverse=True)[:30]
    except OSError:
        cands = []
    pick = st.selectbox("From Downloads", [str(p) for p in cands]) if cands else None
    manual = st.text_input("…or a path to a zip / folder")
    src = Path(manual) if manual else (Path(pick) if pick else None)
    if st.button("Import", disabled=src is None):
        dest_root = DATA / "runs"
        try:
            if src.suffix == ".zip":
                with zipfile.ZipFile(src) as z:
                    top = {n.split("/")[0] for n in z.namelist() if n.strip("/")}
                    name = top.pop() if len(top) == 1 else src.stem
                    tmp = dest_root / "_import_tmp"
                    shutil.rmtree(tmp, ignore_errors=True)
                    z.extractall(tmp)
                    inner = tmp / name if (tmp / name / "frames.csv").exists() else tmp
                    shutil.move(str(inner), str(dest_root / name))
                    shutil.rmtree(tmp, ignore_errors=True)
            else:
                name = src.name
                shutil.copytree(src, dest_root / name)
            st.success(f"imported → data/runs/{name}. Select it in the sidebar.")
        except Exception as e:
            st.error(f"import failed: {e}")

# ---------------------------------------------------------------- sensors
with tabs[1]:
    if rec is None:
        st.info("no recording")
    else:
        rep = recording_report(rec)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Camera", f"{rep['frames'].get('rate_hz')} Hz", f"{rep['frames']['samples']} frames")
        c2.metric("IMU", f"{rep['imu'].get('rate_hz')} Hz", f"jitter {rep['imu'].get('dt_std_ms')} ms")
        c3.metric("LiDAR depth", f"{rep['depth'].get('rate_hz', 0)} Hz", f"{rep['depth']['samples']} maps")
        c4.metric("Camera–IMU offset", f"{rep['sync'].get('offset_ms')} ms", f"corr {rep['sync'].get('correlation')}")
        st.caption("Offset is measured by correlating ARKit camera angular speed with gyro angular speed. "
                   "Both use the iOS system clock, so it should be ≈ 0 ms.")
        with st.expander("stream statistics"):
            st.json({k: v for k, v in rep.items() if k != "sync"})
        if rep["sync"].get("lags_ms"):
            f = go.Figure(go.Scatter(x=rep["sync"]["lags_ms"], y=rep["sync"]["scores"]))
            f.update_layout(height=250, xaxis_title="offset (ms)", yaxis_title="correlation", margin=dict(t=10))
            st.plotly_chart(f, use_container_width=True)
        imu = rec.imu
        f = go.Figure()
        for c in ["gx", "gy", "gz"]:
            f.add_trace(go.Scatter(x=imu.t - rec.t0, y=imu[c], name=c, line=dict(width=1)))
        f.update_layout(height=250, xaxis_title="t (s)", yaxis_title="gyro (rad/s)", margin=dict(t=10))
        st.plotly_chart(f, use_container_width=True)
        st.subheader("Marker detection on a frame")
        n = len(rec.frames)
        fi = st.slider("frame", 0, n - 1, min(n - 1, n // 3))
        K, dist, src = get_camera(rec, cfg["frontend"]["proc_width"])
        cap = cv2.VideoCapture(str(rec.folder / rec.meta.get("video", "video.mp4")))
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, img = cap.read()
        cap.release()
        if ok:
            w = cfg["frontend"]["proc_width"]
            img = cv2.resize(img, (w, round(img.shape[0] * w / img.shape[1])))
            sizes = {}
            sv = load_survey()
            if sv is not None:
                sizes = {int(r.id): float(r.size_m) for _, r in sv.iterrows()}
            det = MarkerDetector(K, dist, cfg["frontend"], sizes)
            obs = det.detect(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 0, fi)
            d, conf = rec.depth(fi)
            if d is not None:
                obs = [refine_with_depth(o, d, conf, (img.shape[1], img.shape[0]), cfg["frontend"]) for o in obs]
            c1, c2 = st.columns([3, 2])
            c1.image(cv2.cvtColor(draw(img, obs, K, dist), cv2.COLOR_BGR2RGB), caption=f"{len(obs)} markers · {src}")
            if d is not None:
                c2.image(np.clip(d / 5.0, 0, 1), caption="LiDAR depth (0–5 m)", clamp=True)
            if obs:
                c2.dataframe(pd.DataFrame([{"id": o.id, "dist_m": round(o.dist, 3), "reproj_px": round(o.reproj_px, 2),
                                            "LiDAR": o.lidar, "lidar/aruco": round(o.lidar_ratio, 3),
                                            "ambiguous": o.ambiguous} for o in obs]))

# ---------------------------------------------------------------- calibration
with tabs[2]:
    st.subheader("Camera calibration (checkerboard)")
    st.write("Record the checkerboard with the app (experiment `calib`), import it, select it in the sidebar.")
    kind = st.radio("Board", ["ChArUco (7×5, DICT_5X5_100)", "Plain checkerboard"], horizontal=True)
    c1, c2, c3 = st.columns(3)
    if kind.startswith("ChArUco"):
        sq = c1.number_input("square size (mm, measured)", 5.0, 100.0, 33.6)
        mk = c2.number_input("marker size (mm, measured)", 3.0, 100.0, 25.0)
        c3.caption("Friends' board: measured 38.43 / 28.55 mm. Our print (print/charuco_A4.pdf): 35 / 26 mm. "
                   "Always measure with a ruler.")
    else:
        cols = c1.number_input("inner corners (columns)", 3, 20, 9)
        rows = c2.number_input("inner corners (rows)", 3, 20, 6)
        sq = c3.number_input("square size (mm, measured)", 5.0, 100.0, 25.0)
    if st.button("Calibrate selected run", disabled=rec is None):
        bar = st.progress(0.0)
        prog = lambda f, m: bar.progress(min(f, 1.0), m)  # noqa: E731
        try:
            if kind.startswith("ChArUco"):
                spec = {**calibration.CHARUCO_DEFAULT, "square_m": sq / 1000, "marker_m": mk / 1000}
                c = calibration.calibrate_charuco(rec, cfg["frontend"]["proc_width"], spec, progress=prog)
            else:
                c = calibration.calibrate_recording(rec, cfg["frontend"]["proc_width"], (int(cols), int(rows)),
                                                    sq / 1000, progress=prog)
            calibration.save(c, DATA / "calibration" / "camera.json")
            st.success(f"RMS reprojection error {c['rms_px']:.3f} px over {len(c['views'])} views → data/calibration/camera.json")
        except Exception as e:
            st.error(str(e))
    p = DATA / "calibration" / "camera.json"
    if p.exists():
        c = json.loads(p.read_text())
        st.write(f"Current calibration: **{c['rms_px']:.3f} px RMS**, {len(c['views'])} views, from `{c['source']}`")
        st.write("Difference from ARKit's own intrinsics (%):", c.get("diff_vs_arkit_pct"))
        st.json({"K": c["K"], "dist": c["dist"]}, expanded=False)

# ---------------------------------------------------------------- process
with tabs[3]:
    if rec is None:
        st.info("no recording")
    else:
        modes = st.multiselect("Modes", ALL_MODES, default=[m for m in ALL_MODES if m != "reloc"],
                               format_func=lambda m: LABEL[m])
        maps = sorted(DATA.glob("runs/*/results/*/markers_room.json")) + sorted(DATA.glob("runs/*/results/slam*/markers.json"))
        opts = ["(survey)"] + [str(m.relative_to(DATA)) for m in maps if rec.name not in str(m)]
        mp = st.selectbox("Map for relocalisation (reloc mode)", opts)
        fresh = st.checkbox("recompute front end (ignore cache)")
        if st.button("Run pipeline", type="primary"):
            map_path = None
            if "reloc" in modes:
                if mp == "(survey)":
                    sv = load_survey()
                    if sv is None:
                        st.error("no survey: fill data/room/marker_survey.csv or pick a saved map")
                        st.stop()
                    map_path = rec.results_dir() / "survey_map.json"
                    mapio.save(mapio.from_survey(sv), map_path, frame="room", note="survey")
                else:
                    map_path = DATA / mp
            bar = st.progress(0.0)
            log = st.empty()
            out = run_pipeline(rec.folder, modes, cfg, map_path, use_cache=not fresh,
                               progress=lambda f, m: (bar.progress(min(max(f, 0.0), 1.0)), log.write(m)))
            st.success("done — see Results")
            st.dataframe(out["table"].drop(columns=["run"]))

# ---------------------------------------------------------------- results
with tabs[4]:
    mfile = rec.results_dir() / "metrics.json" if rec else None
    if rec is None or not mfile.exists():
        st.info("process the run first")
    else:
        M = json.loads(mfile.read_text())
        summ = M["summary"]
        modes = [m for m in ALL_MODES if (rec.results_dir(m) / "trajectory.csv").exists()]
        show = st.multiselect("Show", modes, default=[m for m in modes if m not in ("imu_only",)],
                              format_func=lambda m: LABEL[m])
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Marker detection rate", f"{100 * summ['detection_rate']:.0f} %")
        c2.metric("Longest marker-free gap", f"{summ['longest_no_marker_s']} s")
        c3.metric("Front end", f"{summ['frontend'].get('fps_processed')} fps")
        c4.metric("LiDAR-checked detections", f"{summ['frontend'].get('detections_lidar')}/{summ['frontend'].get('detections')}")
        ref = pd.read_csv(rec.results_dir("arkit") / "trajectory.csv") if "arkit" in modes else None
        ref_T = poses_from_df(ref) if ref is not None else None
        fig = go.Figure()
        fig3 = go.Figure()
        for m in show:
            df = pd.read_csv(rec.results_dir(m) / "trajectory.csv")
            P = df[["x", "y", "z"]].to_numpy()
            s, R, t = 1.0, np.eye(3), np.zeros(3)
            if ref is not None and m != "arkit":
                Pr = interp_poses(ref.t.to_numpy(), ref_T, df.t.to_numpy())[:, :3, 3]
                s, R, t = umeyama(P, Pr, True) if m == "vo_mono" else align_yaw(P, Pr)
            A = s * P @ R.T + t
            fig.add_trace(go.Scatter(x=A[:, 0], y=A[:, 1], name=LABEL[m], mode="lines",
                                     line=dict(color=COLORS[m], width=3 if m.startswith("slam") else 2,
                                               dash="dot" if m == "arkit" else None)))
            fig3.add_trace(go.Scatter3d(x=A[:, 0], y=A[:, 1], z=A[:, 2], name=LABEL[m], mode="lines",
                                        line=dict(color=COLORS[m], width=4)))
            mk = rec.results_dir(m) / "markers.json"
            mm = mapio.load(mk) if mk.exists() and m in ("slam", "slam_pg", "reloc") else {}
            if mm:
                Q = np.array([v["p"] for v in mm.values()]) * s @ R.T + t
                fig.add_trace(go.Scatter(x=Q[:, 0], y=Q[:, 1], mode="markers+text", text=[str(k) for k in mm],
                                         textposition="top center", name=f"markers ({LABEL[m]})",
                                         marker=dict(symbol="square", size=11, color=COLORS[m])))
                fig3.add_trace(go.Scatter3d(x=Q[:, 0], y=Q[:, 1], z=Q[:, 2], mode="markers+text",
                                            text=[str(k) for k in mm], name=f"markers ({LABEL[m]})",
                                            marker=dict(symbol="square", size=5, color=COLORS[m])))
        fig.update_layout(height=600, xaxis_title="x (m)", yaxis_title="y (m)", yaxis_scaleanchor="x",
                          title="Top view (aligned to the ARKit reference frame)")
        fig3.update_layout(height=600, scene=dict(aspectmode="data"))
        c1, c2 = st.columns(2)
        c1.plotly_chart(fig, use_container_width=True)
        c2.plotly_chart(fig3, use_container_width=True)
        fe_ = go.Figure()
        for m in show:
            if m in M["modes"] and m != "arkit":
                fe_.add_trace(go.Scatter(x=M["modes"][m]["_err_t"], y=M["modes"][m]["_err"], name=LABEL[m],
                                         line=dict(color=COLORS[m])))
        fe_.update_layout(height=320, xaxis_title="t (s)", yaxis_title="position error vs ARKit (m)",
                          title="Error over time")
        st.plotly_chart(fe_, use_container_width=True)
        sg = rec.results_dir("slam") / "sigma.csv"
        if sg.exists():
            s_ = pd.read_csv(sg)
            f2 = go.Figure([go.Scatter(x=s_.t, y=np.sqrt(s_.sx ** 2 + s_.sy ** 2 + s_.sz ** 2), name="EKF-SLAM σ")])
            sv = rec.results_dir("vio") / "sigma.csv"
            if sv.exists():
                v_ = pd.read_csv(sv)
                f2.add_trace(go.Scatter(x=v_.t, y=np.sqrt(v_.sx ** 2 + v_.sy ** 2 + v_.sz ** 2), name="VIO σ"))
            f2.update_layout(height=280, xaxis_title="t (s)", yaxis_title="position σ (m)",
                             title="EKF position uncertainty (markers shrink it, marker loss grows it)")
            st.plotly_chart(f2, use_container_width=True)
        st.subheader("Metrics")
        tab = pd.read_csv(rec.results_dir() / "metrics_table.csv")
        st.dataframe(tab.drop(columns=["run"]), use_container_width=True)
        dg = rec.results_dir("slam") / "diagnostics.json"
        if dg.exists():
            d = json.loads(dg.read_text())
            with st.expander("EKF-SLAM diagnostics and loop-closure (revisit) events"):
                st.json(d["stats"])
                if d["loop_events"]:
                    st.dataframe(pd.DataFrame(d["loop_events"]))

# ---------------------------------------------------------------- all runs
with tabs[5]:
    tabs_ = [pd.read_csv(r / "results" / "metrics_table.csv") for r in runs if (r / "results" / "metrics_table.csv").exists()]
    if tabs_:
        allm = pd.concat(tabs_, ignore_index=True)
        st.dataframe(allm, use_container_width=True)
        st.download_button("Download CSV", allm.to_csv(index=False), "results_summary.csv")
        piv = allm.pivot_table(index="run", columns="mode", values="ate_rmse_m")
        st.bar_chart(piv)
    else:
        st.info("no processed runs yet")
