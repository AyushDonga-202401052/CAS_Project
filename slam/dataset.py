"""Recording format (written by the iPhone app and by the synthetic generator).

<run>/
  meta.json      {"device", "width", "height", "fps", "video": "video.mp4", "synthetic": bool, ...}
  video.mp4      frame i of the video  <->  row i of frames.csv
  frames.csv     frame, t, fx, fy, cx, cy, ar_tx, ar_ty, ar_tz, ar_qx, ar_qy, ar_qz, ar_qw, tracking
                 t: seconds on the iOS system clock (same clock as the IMU)
                 fx..cy: ARKit intrinsics at width x height; ar_*: ARKit camera pose (reference only)
  imu.csv        t, ax, ay, az, gx, gy, gz   device frame, specific force m/s^2 (+g up at rest), rad/s
  depth.csv      frame, t, file, conf_file   LiDAR depth: 16-bit PNG in millimetres, 8-bit confidence 0..2
  depth/         the PNGs
  waypoints.csv  t, name                     button presses while standing on a floor cross
  manifest.json  optional: {"experiment": "E3", "notes": "...", "relocalization_map": "..."}
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from .se3 import R_ARCAM_CV, R_ZUP_ARW

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


@dataclass
class Recording:
    folder: Path

    def __post_init__(self):
        self.folder = Path(self.folder)
        self.meta = json.loads((self.folder / "meta.json").read_text())
        mf = self.folder / "manifest.json"
        self.manifest = json.loads(mf.read_text()) if mf.exists() else {}
        self.frames = pd.read_csv(self.folder / "frames.csv")
        self.imu = pd.read_csv(self.folder / "imu.csv").sort_values("t").drop_duplicates("t").reset_index(drop=True)
        dp = self.folder / "depth.csv"
        self.depth_index = pd.read_csv(dp) if dp.exists() else pd.DataFrame(columns=["frame", "t", "file", "conf_file"])
        wp = self.folder / "waypoints.csv"
        self.waypoints = pd.read_csv(wp) if wp.exists() else pd.DataFrame(columns=["t", "name"])
        self.t0 = float(self.frames["t"].iloc[0])
        self._depth_by_frame = {int(f): i for i, f in enumerate(self.depth_index["frame"])}

    @property
    def name(self):
        return self.folder.name

    @property
    def synthetic(self):
        return bool(self.meta.get("synthetic"))

    @property
    def size(self):
        return int(self.meta["width"]), int(self.meta["height"])

    def save_manifest(self):
        (self.folder / "manifest.json").write_text(json.dumps(self.manifest, indent=2))

    # ---------------- camera ----------------
    def K_arkit(self, width=None):
        r = self.frames.iloc[len(self.frames) // 2]
        s = (width / self.size[0]) if width else 1.0
        return np.array([[r.fx * s, 0, r.cx * s], [0, r.fy * s, r.cy * s], [0, 0, 1.0]])

    def iter_frames(self, width=None, every=1, gray=True):
        """Yield (frame index, t, image) resized to `width`."""
        cap = cv2.VideoCapture(str(self.folder / self.meta.get("video", "video.mp4")))
        if not cap.isOpened():
            raise RuntimeError(f"cannot open video in {self.folder}")
        n = len(self.frames)
        i = 0
        while i < n:
            ok = cap.grab()
            if not ok:
                break
            if i % every == 0:
                ok, img = cap.retrieve()
                if not ok:
                    break
                if width and img.shape[1] != width:
                    h = round(img.shape[0] * width / img.shape[1])
                    img = cv2.resize(img, (width, h), interpolation=cv2.INTER_AREA)
                if gray:
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                yield i, float(self.frames["t"].iloc[i]), img
            i += 1
        cap.release()

    def has_depth(self, frame):
        return int(frame) in self._depth_by_frame

    def depth(self, frame):
        """(depth in metres float32, confidence uint8) for a frame, or (None, None)."""
        j = self._depth_by_frame.get(int(frame))
        if j is None:
            return None, None
        r = self.depth_index.iloc[j]
        conf = None
        if str(r.file).endswith(".bin"):           # iPhone app: raw little-endian uint16 mm + uint8 confidence
            w, h = int(r.width), int(r.height)
            try:
                d = np.fromfile(self.folder / r.file, dtype="<u2").reshape(h, w)
                conf = np.fromfile(self.folder / r.conf_file, dtype=np.uint8).reshape(h, w)
            except (OSError, ValueError):
                return None, None
        else:
            d = cv2.imread(str(self.folder / r.file), cv2.IMREAD_UNCHANGED)
            if d is None:
                return None, None
            if isinstance(r.get("conf_file", None), str):
                conf = cv2.imread(str(self.folder / r.conf_file), cv2.IMREAD_UNCHANGED)
        d = d.astype(np.float32) / 1000.0
        if conf is None:
            conf = np.full(d.shape, 2, np.uint8)
        return d, conf

    # ---------------- reference ----------------
    def arkit_poses(self):
        """ARKit camera poses as T_W_C (OpenCV camera, z-up world), plus the tracking-state mask."""
        f = self.frames
        R_ar = Rotation.from_quat(f[["ar_qx", "ar_qy", "ar_qz", "ar_qw"]].to_numpy()).as_matrix()
        p_ar = f[["ar_tx", "ar_ty", "ar_tz"]].to_numpy()
        T = np.tile(np.eye(4), (len(f), 1, 1))
        T[:, :3, :3] = R_ZUP_ARW @ R_ar @ R_ARCAM_CV
        T[:, :3, 3] = p_ar @ R_ZUP_ARW.T
        ok = f["tracking"].to_numpy() >= 2 if "tracking" in f else np.ones(len(f), bool)
        return f["t"].to_numpy(), T, ok

    # ---------------- results ----------------
    def results_dir(self, mode=None):
        d = self.folder / "results" / (mode or "")
        d.mkdir(parents=True, exist_ok=True)
        return d


def stream_stats(t: np.ndarray) -> dict:
    t = np.asarray(t, float)
    if len(t) < 2:
        return {"samples": int(len(t))}
    dt = np.diff(t)
    dur = t[-1] - t[0]
    return {"samples": int(len(t)), "duration_s": round(float(dur), 2),
            "rate_hz": round(float((len(t) - 1) / dur), 2) if dur > 0 else None,
            "dt_median_ms": round(float(np.median(dt) * 1e3), 3), "dt_std_ms": round(float(dt.std() * 1e3), 3),
            "max_gap_ms": round(float(dt.max() * 1e3), 1), "non_increasing": int((dt <= 0).sum())}


def recording_report(rec: Recording) -> dict:
    """Stream statistics and the camera-IMU sync check used in the dashboard and the report."""
    out = {"frames": stream_stats(rec.frames["t"]), "imu": stream_stats(rec.imu["t"]),
           "depth": stream_stats(rec.depth_index["t"]) if len(rec.depth_index) else {"samples": 0},
           "waypoints": int(len(rec.waypoints)),
           "overlap_s": round(float(min(rec.frames.t.iloc[-1], rec.imu.t.iloc[-1]) -
                                    max(rec.frames.t.iloc[0], rec.imu.t.iloc[0])), 2)}
    out["sync"] = sync_check(rec)
    return out


def sync_check(rec: Recording) -> dict:
    """Camera-IMU time offset from rotation rates: ARKit camera angular speed vs gyro angular speed.

    Both clocks are the iOS system clock, so the expected offset is ~0 ms; the check verifies it.
    Convention: t_imu = t_cam + offset.
    """
    t, T, ok = rec.arkit_poses()
    if len(t) < 20 or not ok.any():
        return {"offset_ms": None, "note": "no ARKit tracking"}
    R = T[:, :3, :3]
    dR = np.einsum("nji,njk->nik", R[:-1], R[1:])
    w_cam = np.linalg.norm(Rotation.from_matrix(dR).as_rotvec(), axis=1) / np.diff(t)
    tc = 0.5 * (t[1:] + t[:-1])
    g = np.linalg.norm(rec.imu[["gx", "gy", "gz"]].to_numpy(), axis=1)
    ti = rec.imu["t"].to_numpy()
    lags = np.arange(-0.2, 0.2001, 0.002)
    a = (w_cam - w_cam.mean()) / (w_cam.std() + 1e-9)
    scores = []
    for L in lags:
        b = np.interp(tc + L, ti, g)
        b = (b - b.mean()) / (b.std() + 1e-9)
        scores.append(float((a * b).mean()))
    k = int(np.argmax(scores))
    return {"offset_ms": round(float(lags[k] * 1e3), 1), "correlation": round(scores[k], 3),
            "lags_ms": (lags * 1e3).round(1).tolist(), "scores": [round(s, 4) for s in scores]}


def run_problem(folder) -> str | None:
    """Why a recording folder cannot be used, or None if it looks complete."""
    f = Path(folder)
    for name in ("meta.json", "frames.csv", "imu.csv"):
        if not (f / name).exists():
            return f"missing {name}"
    try:
        nf = sum(1 for _ in open(f / "frames.csv")) - 1
        ni = sum(1 for _ in open(f / "imu.csv")) - 1
    except OSError as e:
        return str(e)
    if nf < 30:
        return f"only {nf} camera frames"
    if ni < 100:
        return f"only {ni} IMU samples"
    return None


def list_runs(data=DATA, include_bad=False):
    runs = Path(data) / "runs"
    if not runs.exists():
        return []
    out = sorted(p for p in runs.glob("*") if (p / "meta.json").exists())
    return out if include_bad else [p for p in out if run_problem(p) is None]


def load_survey(path=DATA / "room" / "marker_survey.csv"):
    p = Path(path)
    if not p.exists():
        return None
    df = pd.read_csv(p).dropna(subset=["x", "y", "z", "yaw_deg"])
    return df if len(df) else None


def load_waypoint_survey(path=DATA / "room" / "waypoint_survey.csv"):
    p = Path(path)
    if not p.exists():
        return None
    df = pd.read_csv(p).dropna(subset=["x", "y"])
    return df if len(df) else None
