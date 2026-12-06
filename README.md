# Visual–Inertial SLAM with Fiducial Landmark Anchors

**IE415 Control of Autonomous Systems: course project, Team 5**
**Ayush Donga** ([@AyushDonga-202401052](https://github.com/AyushDonga-202401052)) · **Kirtan Chaudhari** ([@kirtan-S111](https://github.com/kirtan-S111))

**Architecture C, phone–laptop hybrid.** An iPhone 16 Pro app that we wrote records camera video, IMU, LiDAR depth and ARKit's pose, all on one clock. It sends each recording over Wi-Fi to a Mac. On the Mac, our own Python estimators run: an error-state EKF with ArUco markers as SLAM landmarks, pose-graph loop closure, and relocalisation in a saved map. A Streamlit dashboard shows the results.

ARKit's trajectory is used **only as the evaluation reference**. It is never an input to our estimators.

📹 **Demo and experiment videos (phone recordings):** [Google Drive folder](https://drive.google.com/drive/folders/1fMvKTWXkon6pkL9QZjkr9Kdq8NSG8RBa?usp=sharing)

---

## Results at a glance (real experiments, 6 Dec 2026)

Eight ArUco markers (DICT_4X4_50, black square 163.5 mm) are placed on the two long walls of a ~3 × 4.5 m hostel room. The door wall and the window wall have no markers.

| Experiment | Path | **VIO** (EKF, no markers) | **EKF-SLAM + ArUco** | **SLAM + pose graph** | Relocalisation |
|---|---|---|---|---|---|
| E1 simple path | 12.1 m | 16.9 cm | **3.8 cm** | 9.0 cm | – |
| E2 marker loss (12.3 s blind) | 11.4 m | 21.1 cm | 11.9 cm | **11.9 cm** | – |
| E3 closed loop, 2 laps | 18.8 m | 24.1 cm | 8.7 cm | **7.1 cm** | – |
| E4 repeat run in the E3 map | 10.7 m | 16.9 cm | 6.0 cm | 5.1 cm | **5.1 cm** |
| E5 fast motion | 9.6 m | 14.9 cm | 14.8 cm | **11.4 cm** | – |

*Translational ATE RMSE against ARKit after 4-DoF alignment (x, y, z, yaw).*

| Experiment | Endpoint drift: VIO → SLAM + PG | Revisit discrepancy (max): VIO → SLAM + PG |
|---|---|---|
| E1 | 36.7 cm → **0.5 cm** | 33.9 cm → **0.4 cm** |
| E2 | 22.6 cm → **2.7 cm** | 18.5 cm → **0.7 cm** |
| E3 | 50.3 cm → **3.3 cm** | 51.1 cm → **0.6 cm** |
| E4 | 35.0 cm → **1.7 cm** | 45.4 cm → **0.2 cm** |
| E5 | 29.8 cm → **7.6 cm** | 38.2 cm → **0.2 cm** |

**Baselines** (same front end): IMU-only dead reckoning drifts by 33–240 m. Monocular VO gets 1.1–1.3 m after Sim(3) alignment (its scale is unobservable). LiDAR RGB-D VO gets 0.9–1.9 m.

**E4 relocalisation:**
- The pose was recovered at **t = 0 s**, from the first marker seen, in the map saved from E3.
- The E4 map built independently agrees with the E3 map to **1.9 cm RMS** over all 8 markers.
- Relocalised trajectory vs the E4 SLAM trajectory mapped into the E3 frame: **3.9 cm RMS**.

**Camera calibration:**
- ChArUco 7 × 5 board, 60 views: **0.205 px RMS** reprojection error.
- fx, fy within 1 % of ARKit's factory intrinsics.

![ATE per experiment](docs/results/summary_ate.png)
![Endpoint drift per experiment](docs/results/summary_drift.png)

### Main observations
1. **The markers remove VIO drift.** Over every run, endpoint drift drops from 22–50 cm (VIO) to 0.5–3 cm (SLAM + pose graph). Revisiting a marker gives the same position to within millimetres.
2. **Marker loss (E2):**
   - While no marker is visible, the EKF position σ grows. In the 12 s blind segment it rises from ≈1 cm to ≈40 cm.
   - The error grows with it.
   - As soon as the first marker (ID 7) is seen again, σ collapses back to ≈1 cm. This is the loop closure, and it is visible in `ekf_sigma.png`.
3. **The pose graph helps on long loops and in hard conditions.**
   - E3: 8.7 → 7.1 cm.
   - E5: 14.8 → 11.4 cm, with endpoint drift 36 → 7.6 cm.
   - On the short E1 path it smooths slightly too much (3.8 → 9.0 cm ATE), although its endpoint drift is lower. We report this as is.
4. **Fast motion (E5)** blurs the markers. The χ² gate rejected 82 of 501 marker measurements. Plain EKF-SLAM then does no better than VIO, but the pose graph still closes the loop.
5. **Relocalisation (E4):** with the E3 map held fixed, the EKF localises in the room frame from the first frame. Its accuracy equals the full SLAM run.

---

## Experiments in detail
Each folder in [`docs/results/`](docs/results) contains:
- `top_view.png`
- `error_vs_time.png`: marker-free intervals shaded grey
- `ekf_sigma.png`
- `metrics.csv`: every metric for every method
- `trajectory_3d.html`: interactive 3D view. Download it and open it in a browser, or use the *3D* links below.

### E1: simple path
Out along the poster wall (IDs 7 → 4), back along the hanger wall (IDs 0 → 3), ending at the start.
[3D view](https://htmlpreview.github.io/?https://github.com/AyushDonga-202401052/CAS_Project/blob/main/docs/results/E1_simple/trajectory_3d.html)

| Top view | Error over time / EKF σ |
|---|---|
| ![](docs/results/E1_simple/top_view.png) | ![](docs/results/E1_simple/error_vs_time.png) ![](docs/results/E1_simple/ekf_sigma.png) |

### E2: marker-loss path
Same route, but at the door end the camera looks at the door wall, which has no markers, for **12.3 s** while walking.
[3D view](https://htmlpreview.github.io/?https://github.com/AyushDonga-202401052/CAS_Project/blob/main/docs/results/E2_markerloss/trajectory_3d.html)

| Top view | Error over time / EKF σ |
|---|---|
| ![](docs/results/E2_markerloss/top_view.png) | ![](docs/results/E2_markerloss/error_vs_time.png) ![](docs/results/E2_markerloss/ekf_sigma.png) |

### E3: closed loop (2 laps)
Route WP0 → WP3 → WP2 → WP1 → WP0, twice. Every marker is re-observed on the second lap.
[3D view](https://htmlpreview.github.io/?https://github.com/AyushDonga-202401052/CAS_Project/blob/main/docs/results/E3_loop/trajectory_3d.html)

| Top view | Error over time / EKF σ |
|---|---|
| ![](docs/results/E3_loop/top_view.png) | ![](docs/results/E3_loop/error_vs_time.png) ![](docs/results/E3_loop/ekf_sigma.png) |

### E4: repeat run, relocalisation in the E3 map
The run starts at a different place (WP2, facing ID 0) and goes in the opposite direction. The `reloc` mode loads the E3 pose-graph marker map as fixed anchors. Numbers are in [`relocalisation.json`](docs/results/E4_repeat/relocalisation.json).
[3D view](https://htmlpreview.github.io/?https://github.com/AyushDonga-202401052/CAS_Project/blob/main/docs/results/E4_repeat/trajectory_3d.html)

| Top view | Error over time / EKF σ |
|---|---|
| ![](docs/results/E4_repeat/top_view.png) | ![](docs/results/E4_repeat/error_vs_time.png) ![](docs/results/E4_repeat/ekf_sigma.png) |

### E5: difficult condition (fast motion)
One lap in 24 s, with quick turns between the markers.
[3D view](https://htmlpreview.github.io/?https://github.com/AyushDonga-202401052/CAS_Project/blob/main/docs/results/E5_difficult/trajectory_3d.html)

| Top view | Error over time / EKF σ |
|---|---|
| ![](docs/results/E5_difficult/top_view.png) | ![](docs/results/E5_difficult/error_vs_time.png) ![](docs/results/E5_difficult/ekf_sigma.png) |

### Recordings ([`docs/results/recordings.csv`](docs/results/recordings.csv))
| Run | Frames (30 fps) | Dropped | IMU samples (100 Hz) | LiDAR maps (10 Hz) | Frames with a marker | Longest marker-free gap | Marker updates (rejected) |
|---|---|---|---|---|---|---|---|
| E1 | 3159 | 0 | 10524 | 1053 | 87 % | 3.3 s | 2742 (0) |
| E2 | 2815 | 0 | 9382 | 939 | 71 % | **12.3 s** | 1986 (0) |
| E3 | 3148 | 0 | 10488 | 1050 | 78 % | 4.3 s | 2448 (1) |
| E4 | 2090 | 0 | 6965 | 697 | 78 % | 3.5 s | 1629 (0) |
| E5 | 734 | 0 | 2447 | 245 | 69 % | 1.6 s | 419 (82) |

Camera and IMU timestamps both come from the iOS system uptime clock. Our sync check correlates gyro magnitude with ARKit angular speed and finds a 0.0 ms offset (correlation 0.996).

### Camera calibration ([`docs/results/calibration/`](docs/results/calibration))
ChArUco board: 7 × 5 squares, DICT_5X5_100, square 33.6 mm, marker 25 mm, as measured on the print.

| | Ours (Zhang, OpenCV) | ARKit factory value | Difference |
|---|---|---|---|
| fx / fy (px, 960 × 720) | 676.0 / 674.5 | – | +0.99 % / +0.77 % |
| cx / cy (px) | 471.5 / 354.1 | – | −2.06 % / −1.88 % |
| RMS reprojection | **0.205 px** (60 views, worst view 0.48 px) | | |

![calibration check](docs/results/calibration/calib_check.png)

---

## System
```
iPhone 16 Pro app (ios/)                  Mac (slam/, app/, tools/)
 camera 1920×1440 @30 ─┐                   front end   ArUco + IPPE pose, LiDAR distance check,
 IMU 100 Hz ───────────┤  Wi-Fi upload                 RGB-D VO (KLT + LiDAR + PnP RANSAC)
 LiDAR depth ~10 Hz ───┼──(Bonjour, ────►  ESKF        IMU propagation, VO displacement (clone),
 ARKit pose (ref) ─────┘   zip, HTTP)                  ArUco landmarks (pos + orientation), χ² gating
 waypoint buttons WP0-3                    pose graph  odometry + tilt + marker factors (Huber, sparse LSQ)
                                           reloc       EKF with a saved marker map as fixed anchors
                                           evaluation  ATE, drift, loop residual, revisits, map consistency
                                           dashboard   Streamlit: import, sensors, calibration, process, results
```

### Estimator modes (all share one front end, so differences come only from the estimator)
| Mode | What it is | Role |
|---|---|---|
| `imu_only` | IMU dead reckoning | baseline: inertial drift |
| `vo_mono` | monocular VO (essential matrix), constant-speed scale | baseline: scale is unobservable |
| `vo_lidar` | RGB-D VO: LiDAR back-projection + PnP RANSAC | baseline |
| `vio` | ESKF: IMU + LiDAR-VO displacement (stochastic clone) | **required baseline without markers** |
| `slam` | `vio` + ArUco markers as EKF landmarks (position + orientation) | our method |
| `slam_pg` | pose graph over keyframes + markers | loop closure / smoothing |
| `reloc` | ESKF with a saved marker map as fixed anchors | relocalisation (E4) |
| `arkit` | ARKit trajectory | reference only |

### What is ours and what is reused
| Component | Status |
|---|---|
| iPhone recorder app (ARKit capture, CoreMotion 100 Hz, AVAssetWriter H.264, LiDAR export, Bonjour + auto-upload) | ours (`ios/`) |
| Upload server (FastAPI + zeroconf) that imports and processes each recording automatically | ours (`tools/upload_server.py`) |
| ArUco detection, IPPE-square PnP, KLT, essential matrix, PnP RANSAC, `calibrateCamera`, ChArUco detector | OpenCV, reused |
| LiDAR check / correction of marker distance, pose-ambiguity check | ours (`slam/markers.py`) |
| Camera–IMU sync check (gyro vs ARKit angular speed) | ours (`slam/dataset.py`) |
| RGB-D VO edge construction, keyframing | ours (`slam/frontend.py`) |
| Error-state EKF: propagation, clone-based VO update, landmark initialisation with cross-covariance, marker orientation update, χ² gating, relocalisation | ours (`slam/ekf.py`) |
| Pose-graph residuals, anisotropic marker noise, sparse Jacobian structure | ours (`slam/posegraph.py`); solver: SciPy `least_squares` |
| Metrics, alignment policy, revisit discrepancy, map consistency | ours (`slam/evaluate.py`) |
| Synthetic textured-room renderer + IMU simulator (code test only) | ours (`slam/synthetic.py`) |
| Dashboard and report figures | ours (`app/dashboard.py`, `tools/make_report_figures.py`), Streamlit + Plotly + Matplotlib |

### Conventions
- `T_A_B` maps frame B into frame A.
- Frames: W world (z up, gravity aligned), C camera (OpenCV), I IMU/device (iOS), M marker (z out of the face).
- Units: metres, seconds, radians.
- Back-camera–IMU rotation: `x_c = −y_i, y_c = −x_i, z_c = −z_i`.
- Evaluation alignment:
  - 4-DoF (x, y, z, yaw) for metric methods, since gravity makes roll and pitch observable
  - Sim(3) for monocular VO
  - first-pose alignment for endpoint drift

---

## Repository layout
```
ios/                  iPhone app (SwiftUI, ARKit, CoreMotion); project.yml for xcodegen
slam/                 estimators: dataset, calibration, markers, frontend, ekf, posegraph, evaluate, pipeline
app/dashboard.py      Streamlit dashboard
tools/                upload server, print files, report figures, synthetic data
print/                markers (IDs 0–9) and calibration boards as PDF / 300-dpi PNG
data/runs/<run>/      recordings (CSV + metadata) and results/<mode>/ (trajectory, markers, sigma, diagnostics)
data/calibration/     camera.json from the ChArUco recording
docs/results/         figures and tables used in this README
templates/            room survey CSV templates and recording checklist
```
Each recording contains:
- `meta.json`, `manifest.json`
- `frames.csv`: time, intrinsics, ARKit pose, tracking state
- `imu.csv`: specific force and angular rate
- `depth.csv`
- `waypoints.csv`
- `video.mp4` and the LiDAR `depth/` maps, which are too large for Git (≈200–350 MB per run). The phone videos are in the Drive folder above.

## Reproduce
```bash
# Mac, Python 3.12
uv venv -p 3.12 .venv
uv pip install -p .venv/bin/python numpy scipy opencv-contrib-python-headless streamlit plotly pandas \
    matplotlib pillow reportlab fastapi uvicorn zeroconf
.venv/bin/streamlit run app/dashboard.py          # also starts the Wi-Fi upload server on port 8502

# one run from the command line (needs video.mp4 + depth/ of that run)
.venv/bin/python -m slam.pipeline data/runs/E3_loop_20261206_151154
.venv/bin/python -m slam.pipeline data/runs/E4_repeat_20261206_152043 \
    --map data/runs/E3_loop_20261206_151154/results/slam_pg/markers.json
.venv/bin/python tools/make_report_figures.py     # regenerates docs/results/
```
**iPhone app:**
1. `cd ios && xcodegen generate && open VIRecorder.xcodeproj`
2. In Xcode, select your Team under Signing, then Run on the phone.
3. With the phone and Mac on the same Wi-Fi, the app shows **Mac: connected ✓**.
4. After **Stop**, the recording uploads itself and is processed on the Mac.

**Print:** `print/png/*.png` at **100 % / Actual size** on A4. Check the 100 mm line on each page.

## Known limitations
- **No surveyed ground truth yet.** All errors are computed against ARKit, which itself has centimetre-level error. Marker positions taped on the walls (`data/room/marker_survey.csv`) would add marker-map and waypoint errors; the code for these (`evaluate.py`) is ready.
- The phone was held ~20 cm in front of the body at the floor crosses. In E4 we walked the other way, so the waypoint *button positions* are not comparable between runs. For E4 we therefore report map consistency and relocalisation agreement instead.
- LiDAR RGB-D VO alone is poor on these runs (texture-less walls, motion blur). It is used only as a displacement measurement inside the EKF, where the IMU and χ² gating reject its outliers.
- IMU–camera lever arm (~1 cm) is ignored. Marker orientation is a fixed measurement once averaged, not an EKF state.
- On short paths the pose graph can over-smooth (E1).
- The monocular baseline uses a constant-speed scale, to illustrate scale ambiguity honestly.
- `tools/make_synthetic.py` renders a synthetic room used only to test the code. Its numbers are never reported.
