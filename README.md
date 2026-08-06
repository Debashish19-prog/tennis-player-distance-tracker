# Tennis Player Tracking & Distance Estimation

A computer-vision pipeline that detects, tracks, and identifies two tennis
players in broadcast video footage, then estimates the real-world distance
each player travels using court-calibrated homography.

## What It Does

- Detects people in each frame with **YOLOv8n**
- Automatically finds the court boundary from its color and computes a
  **homography** to map pixel coordinates to real-world court coordinates
- Tracks up to two players across frames, surviving brief occlusions/misses
- Assigns each track a player identity (`"Sharapova"` / `"Wozniacki"`) using
  court side and a clothing-brightness heuristic
- Accumulates each player's **distance traveled in meters**
- Renders bounding boxes, labels, and running distance totals in a live
  preview window

## Requirements

- Python 3.8+
- [opencv-python](https://pypi.org/project/opencv-python/)
- [numpy](https://pypi.org/project/numpy/)
- [ultralytics](https://pypi.org/project/ultralytics/) (YOLOv8)
- A `yolov8n.pt` weights file (downloaded automatically by `ultralytics` on
  first run if not already present)

## Installation

```bash
pip install opencv-python numpy ultralytics
```

## Usage

1. Place the input video in the working directory as `tennis_video_assignment.mp4`
   (or edit the hardcoded path in the script).
2. Run the script:

```bash
python tennis_tracking.py
```

3. A window titled **"Tennis Tracking"** opens showing live detections.
   Press **`q`** or **`Esc`** to stop early. Progress is printed to the
   console every 100 frames.

> **Note:** The script currently only displays results live via
> `cv.imshow`; it does not write an output video file. Add a
> `cv.VideoWriter` if you need to save the annotated footage.

## How It Works

### 1. Frame Validity Check
Each frame is screened before processing to reject unreliable shots
(replays, close-ups, crowd cuts, motion blur):
- Grayscale variance (on a downsampled 160×90 image) must be below `2200`
- Blue court-color pixel ratio must be ≤ `0.70`
- Green surrounding-area pixel ratio must be ≥ `0.30`

If a frame fails this check, all trackers have their accumulated distance
**reset to zero** and their miss counter incremented (see
[Limitations](#known-limitations--caveats)).

### 2. Court Detection & Homography
- The blue court-color mask is cleaned with morphological open/close
- The largest contour is approximated to a quadrilateral by sweeping the
  `approxPolyDP` epsilon until exactly 4 corners are found
- Corners are ordered (top-left, top-right, bottom-right, bottom-left) and
  sanity-checked (minimum side length, max/min side ratio)
- `cv.findHomography` maps these 4 court corners to a fixed top-down
  rectangle representing a real tennis court (10.97 m × 23.77 m) at a fixed
  pixel-per-meter scale
- If the newly computed homography differs drastically from the previous
  one (likely a bad detection), currently-missing tracks are dropped to
  avoid corrupting their position history

### 3. Player Detection
- YOLOv8n runs restricted to the `person` class (`conf=0.15`, `imgsz=960`)
- Detections with low torso brightness (< 100, mean V-channel in HSV) are
  discarded as likely false positives/shadows
- Each detection's foot point (bottom-center of the box, nudged down
  slightly) is projected into court coordinates via the homography and
  kept only if it falls within a padded court boundary (1 m sideways,
  7 m beyond the baselines)

### 4. Tracking
- Each `Track` keeps a smoothed bounding box (heavy exponential smoothing
  while continuously detected; snaps directly to the detection when
  re-acquired after a miss) and a rolling window of the last 30 court
  positions
- New detections are matched to existing tracks by a cost combining
  centroid distance and bounding-box height difference; unmatched tracks
  are marked as "missed" and dropped after 15 consecutive misses
  (`MAX_MISSING`)
- When fewer than two tracks are active, new ones are spawned — using
  court half (relative to the net) and clothing brightness to decide which
  player identity to assign

### 5. Player Identification
- `get_b()` computes average brightness in the central torso region of a
  bounding box (trimmed 15% off each side, top 80% of the box height)
- Once both active tracks have enough samples, the brighter track is
  labeled `"Wozniacki"` and the dimmer one `"Sharapova"` (a heuristic tuned
  to this specific footage's uniform colors); if a swap is detected,
  labels **and** accumulated distances are swapped together so distance
  totals stay attached to the correct physical player
- Last-known brightness per player is cached so that if both trackers are
  lost and later reacquired simultaneously, identities can be reassigned
  by minimizing total brightness mismatch rather than guessing

### 6. Distance Calculation
- On each successful update, the track's median court position (over the
  last 30 samples) is compared to its previous median
- The resulting step is only added to the running total if it falls
  between `0.35 m` and `4.0 m` — small steps are treated as jitter, large
  steps as detection errors/teleports, and both are ignored

## Key Parameters

| Parameter | Value | Purpose |
|---|---|---|
| `PPM` | 50 | Pixels per meter in the rectified top-down court image |
| `COURT_W_M`, `COURT_L_M` | 10.97, 23.77 | Real-world court width/length (m), doubles court |
| `ASSOC_THRESH` | 150 | Max cost (px) for matching a detection to an existing track |
| `MAX_MISSING` | 15 | Frames a track may go undetected before being dropped |
| `margin` (sideways / behind baseline) | 1 m / 7 m | Extra area outside court lines still counted as valid player position |
| YOLO `conf` / `imgsz` | 0.15 / 960 | Detection confidence threshold / inference resolution |
| Brightness filter | 100 | Minimum average torso brightness (V channel) for a detection to count as a player |
| Step distance filter | 0.35 m – 4.0 m | Range of per-update movement counted toward total distance |

## Known Limitations & Caveats

- **Court color is hardcoded.** Detection relies on a specific blue/green
  HSV range and won't generalize to other surfaces (clay, grass, indoor
  courts) without retuning `lower_blue`/`upper_blue`/`lower_green`/`upper_green`.
- **Distance resets on invalid frames.** Whenever a frame fails the
  validity check, *every* track's accumulated distance is set back to
  `0.0`, not just paused. On footage with frequent replays, cutaways, or
  blur, this can significantly undercount true total distance rather than
  just skipping the noisy frame.
- **Identity assignment is heuristic and video-specific.** Labeling by
  clothing brightness and court side assumes one player wears
  consistently lighter clothing and that players don't cross the net
  line's y-coordinate unexpectedly; it will misidentify players in other
  footage.
- **Hardcoded input path.** The video filename
  (`tennis_video_assignment.mp4`) is set at the top of the script.
- **No output file is saved.** Results are only shown in a live window.
- **Homography is recomputed every valid frame** rather than cached and
  refined, so it can be noisy frame-to-frame; the jump-detection check
  only mitigates this partially.