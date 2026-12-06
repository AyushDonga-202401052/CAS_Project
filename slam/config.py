"""Every tunable number in one place (units: metres, seconds, radians, pixels)."""
from __future__ import annotations

import copy
import json
from pathlib import Path

DEFAULT = {
    "frontend": {
        "proc_width": 960,            # frames are resized to this width before processing
        "detect_every": 1,            # run ArUco on every n-th frame
        "dictionary": "DICT_4X4_50",
        "default_marker_size_m": 0.1635,  # measured black square (printed at 96 %)
        "min_marker_px": 20,          # smaller detections are rejected
        "max_marker_reproj_px": 2.5,
        "ambiguity_ratio": 1.5,       # IPPE: err(2nd)/err(best) below this -> ambiguous orientation
        "use_depth_for_markers": True,
        "vo_every": 3,                # VO keyframe every n frames (only frames with LiDAR depth are used)
        "vo_max_features": 500,
        "vo_min_inliers": 25,
        "vo_pnp_reproj_px": 2.0,
        "depth_min_m": 0.25,
        "depth_max_m": 5.0,
        "depth_min_conf": 1,          # ARKit confidence 0 low, 1 medium, 2 high
        "mono_nominal_speed": 0.6,    # m/s, only for the monocular baseline (scale unobservable)
    },
    "imu": {
        "still_window_s": 1.0,        # initial stationary window for gravity + gyro bias
        "sigma_acc": 0.08,            # m/s^2   white noise (per sample)
        "sigma_gyro": 0.004,          # rad/s
        "sigma_ba_rw": 0.002,         # m/s^2/sqrt(s)   bias random walk
        "sigma_bg_rw": 0.0002,        # rad/s/sqrt(s)
        "gravity": 9.81,
    },
    "ekf": {
        "sigma_vo_pos": 0.02,         # m   base noise of a VO displacement
        "sigma_vo_pos_rel": 0.08,     # fraction of the displacement
        "sigma_marker_lat_per_m": 0.006,
        "sigma_marker_depth_per_m2": 0.012,
        "sigma_marker_depth_lidar": 0.03,  # depth sigma when LiDAR confirmed the marker distance
        "sigma_marker_min": 0.01,
        "sigma_marker_rot": 0.06,     # rad
        "use_marker_rotation": True,
        "marker_rot_min_obs": 3,      # marker orientation used only after this many observations
        "gate_chi2_3": 16.27,         # chi-square(3 dof, 0.999)
        "revisit_gap_s": 5.0,         # re-observation after this gap counts as loop closure
        "fixed_map_sigma": 0.02,      # m  marker position sigma in relocalisation mode
    },
    "posegraph": {
        "node_every": 2,              # use every n-th VO keyframe as a graph node
        "sigma_odo_rot": 0.01,
        "sigma_odo_pos": 0.03,
        "sigma_odo_pos_rel": 0.10,
        "sigma_tilt": 0.02,
        "huber": 1.5,
        "max_nfev": 40,
    },
}


def load_config(path=None) -> dict:
    cfg = copy.deepcopy(DEFAULT)
    if path:
        user = json.loads(Path(path).read_text())
        for sec, vals in user.items():
            cfg.setdefault(sec, {}).update(vals)
    return cfg
