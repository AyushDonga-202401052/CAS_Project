# Room setup and recording checklist

## 1. Print
- `print/aruco_markers_A4.pdf` (10 pages, IDs 0–9) and `print/checkerboard_A4.pdf`.
- Print at **100 % / Actual size**. Check that the 100 mm line at the bottom of each page really is 100 mm.
- Measure one printed black square with a ruler. Put that value (in metres, e.g. 0.170) in `size_m`.
- Glue every sheet on flat cardboard. A bent marker gives a wrong pose.

## 2. Room frame (the "room coordinates")
- Pick one floor corner as the **origin**.
- **x axis** runs along one wall, **y axis** along the other wall, **z** points up. Write down which wall is which.
- All measurements in metres.

## 3. Place the markers (8 is enough, use IDs 0–7)
- Spread them over 3 walls. **Leave one wall without markers** (needed for the marker-loss experiment).
- Height 1.0–1.8 m, at least 1 m apart. Put some at different heights.
- For each marker fill one row of `data/room/marker_survey.csv` (copy it from `templates/`):
  - `x, y, z` = position of the marker **centre** in room coordinates
  - `yaw_deg` = the direction the marker **faces** (into the room), measured from +x towards +y:
    marker on the wall `y = 0` faces +y → 90; on wall `x = 0` faces +x → 0;
    on the far wall `y = D` faces −y → 270 (or −90); on wall `x = W` faces −x → 180.
  - `wall` = a free label, e.g. `y0`, `x0`.

## 4. Waypoints (floor ground truth)
- Mark 4 crosses on the floor with tape, forming a rectangle about 1 m in from the walls.
- Measure each cross and fill `data/room/waypoint_survey.csv` (`WP0` … `WP3`).
- While recording, **stand on the cross for 2 s and press the "Waypoint" button** in the app.

## 5. Calibration recording (once)
- Lock the app to the same settings as the experiments.
- Hold the checkerboard still and move the phone slowly for about 40 s: near, far, tilted left/right/up/down,
  board in every corner of the image. Name the recording `calib`.

## 6. Experiments (phone held in front of the chest, back camera facing forward / slightly sideways towards the walls)
Before every run: **stand still for 3 s** at WP0 after pressing Start (the IMU needs it for gravity and bias).
At the end: stand still for 2 s, then press Stop.

| Name | What to do |
|---|---|
| `E1_simple` | WP0 → WP1 → WP2 → WP3 (an open L or U), slow walk |
| `E2_markerloss` | Walk along the wall with no markers, looking at it for at least 5 s so no marker is visible |
| `E3_loop` | WP0 → WP1 → WP2 → WP3 → WP0, two full loops, re-observing the first markers at the end |
| `E4_repeat` | A new recording on another day/time in the same room (different start corner). Processed with the map from E3 |
| `E5_difficult` | One of: lights dimmed, fast walking, oblique views, or half the markers covered. Write which in the notes |

## 7. After each run
- AirDrop the recording folder (or its zip) to the Mac, then import it in the dashboard (**Data** tab).
- Write down in `notes`: lighting, speed, anything unusual.
