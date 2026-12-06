"""Marker maps: save / load JSON, survey CSV -> marker poses, map-to-room alignment."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .se3 import umeyama


def save(markers: dict, path, frame: str, note: str = ""):
    """markers: id -> {"p": [3], "R": 3x3 or None, "sigma": [3], "nobs": int, "size": float}"""
    out = {"frame": frame, "note": note,
           "markers": {str(k): {kk: (np.asarray(vv).tolist() if vv is not None and kk in ("p", "R", "sigma") else vv)
                                for kk, vv in v.items()} for k, v in markers.items()}}
    Path(path).write_text(json.dumps(out, indent=2))


def load(path) -> dict:
    d = json.loads(Path(path).read_text())
    return {int(k): v for k, v in d["markers"].items()}


def fixed_poses(markers: dict) -> dict:
    """id -> (p, R) for markers with a known orientation."""
    return {k: (np.array(v["p"]), np.array(v["R"])) for k, v in markers.items() if v.get("R") is not None}


def survey_R(yaw_deg):
    """Marker on a vertical wall facing direction yaw: z = facing direction, y = world up, x = y cross z."""
    a = np.deg2rad(yaw_deg)
    z = np.array([np.cos(a), np.sin(a), 0.0])
    y = np.array([0, 0, 1.0])
    x = np.cross(y, z)
    return np.column_stack([x, y, z])


def from_survey(df) -> dict:
    return {int(r.id): {"p": [float(r.x), float(r.y), float(r.z)], "R": survey_R(float(r.yaw_deg)).tolist(),
                        "sigma": [0.01] * 3, "nobs": 0, "size": float(r.size_m)} for _, r in df.iterrows()}


def align_to(markers: dict, reference: dict, min_common=3):
    """Rigid transform room <- map using common marker centres. Returns (R, t, common ids, rms) or None."""
    ids = sorted(set(markers) & set(reference))
    if len(ids) < min_common:
        return None
    a = np.array([markers[i]["p"] for i in ids])
    b = np.array([reference[i]["p"] for i in ids])
    _, R, t = umeyama(a, b)
    rms = float(np.sqrt(np.mean(np.sum((a @ R.T + t - b) ** 2, axis=1))))
    return R, t, ids, rms


def transform(markers: dict, R, t) -> dict:
    out = {}
    for k, v in markers.items():
        w = dict(v)
        w["p"] = (R @ np.array(v["p"]) + t).tolist()
        if v.get("R") is not None:
            w["R"] = (R @ np.array(v["R"])).tolist()
        out[k] = w
    return out
