# image-doctor 🩺

**A classical computer-vision-based real-time object detection, tracking, and feature-matching demo**

> Assignment: AI/SW Advanced — Computer Vision
> Constraint: YOLO / SSD / R-CNN / dnn / MediaPipe are not allowed

---

## Project Structure

```
image-doctor/
├── main.py              # Entry point: video I/O, background subtraction, display loop
├── tracker.py           # Tracker class — greedy nearest-neighbor ID management
├── feature_matcher.py   # FeatureMatcher class — ORB/SIFT single-target matching
├── requirements.txt     # Pinned dependencies
├── report.md            # Limitation analysis report
└── README.md            # This file
```

### Role of Each File

| File | Responsibility |
|---|---|
| `main.py` | CLI arguments, `cv2.VideoCapture`, MOG2 background subtraction, morphology, detection, on-screen overlay, keyboard controls, saving statistics CSV |
| `tracker.py` | Only the `Tracker` class — ID lifecycle, greedy matching, trajectory storage, ID-swap/failure counters |
| `feature_matcher.py` | Only the `FeatureMatcher` class — ORB/SIFT descriptor extraction, Lowe ratio test, `detected` flag |
| `report.md` | Quantitative performance tables, failure-condition analysis, conclusions on classical CV vs deep learning |

---

## Quick Start

```bash
# 1. Create a virtual environment
python3 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3a. Run with webcam (default)
python main.py

# 3b. Run with a video file
python main.py --source path/to/video.mp4

# 3c. Specify a feature-matching target
python main.py --source path/to/video.mp4 --target path/to/target.jpg

# 3d. Use the SIFT algorithm
python main.py --algo SIFT --target path/to/target.jpg
```

### Keyboard Controls

| Key | Action |
|---|---|
| `q` | Quit |
| `s` | Save a snapshot (`snapshot_NNNN.png`) |
| `p` | Pause / Resume |

---

## CLI Options

| Option | Default | Description |
|---|---|---|
| `--source` | `0` | Webcam index or video file path |
| `--target` | None | Reference image path for feature matching |
| `--lr` | `0.005` | MOG2 learning rate (0–1) |
| `--algo` | `ORB` | Feature-point algorithm: `ORB` or `SIFT` |
| `--save` | `stats.csv` | CSV path to save session statistics |

---

## How It Works

### 1. Background Subtraction — MOG2

```
Frame → MOG2.apply(lr) → fg_mask (0/127/255)
           ↓
  threshold(>200) → binary mask (shadow removal)
           ↓
  MORPH_OPEN  → removes noise pixels
           ↓
  MORPH_CLOSE → fills holes inside objects
```

Differences by `learning_rate`:

| learning_rate | Response to slow change | Response to fast change | Lighting-change misdetection |
|---|---|---|---|
| 0.001 (very slow) | Shadow afterimages occur | All changes recognized as foreground | Low |
| 0.005 (default) | Balanced adaptation | Mostly handled correctly | Medium |
| 0.05 (fast) | Adapts quickly | Even stationary objects absorbed into background | High |

### 2. Object Detection

`findContours` → area filter (`MIN_CONTOUR_AREA = 800 px²`) → returns a list of `(x, y, w, h)`.

### 3. Tracking (`tracker.py`)

```
Detection results → compute center points
          → build distance matrix [existing objects × new detections]
          → greedy nearest-neighbor assignment (threshold: 100 px)
          → update ID position & trajectory
          → delete ID if max_disappeared exceeded
          → unmatched detections → assign new ID
```

**Known limitation**: Since judgments are made using position alone, with no appearance information, when two objects cross, their IDs can be swapped.

### 4. Feature Matching (`feature_matcher.py`)

```
Reference image → extract ORB/SIFT keypoints + descriptors (once, at initialization)
Every frame      → extract ORB/SIFT keypoints + descriptors
              → knnMatch(k=2) → Lowe ratio test (θ=0.75)
              → n_good >= min_matches → TARGET DETECTED
```

---

## Constraint Compliance Check

- ✅ No use of YOLO / SSD / R-CNN
- ✅ No use of the `cv2.dnn` module
- ✅ No use of MediaPipe
- ✅ The `Tracker` class is separated into its own `tracker.py`
- ✅ Quantitative performance measurement results included in `report.md`
- ✅ Measured ID-swap count and failure rate by condition

---

## Runtime Environment

- Python 3.8 or later (3.10+ recommended)
- `opencv-contrib-python >= 4.5` (includes SIFT)
- `numpy`

> SIFT has been included in `opencv-contrib-python` since its patent expired in 2020.
> If you only use ORB, the default `opencv-python` is sufficient.

---

## Report

See [`report.md`](report.md) for the limitation analysis report.

Contents include:
1. Tracking performance measurements (ID-swap/failure-rate table)
2. Feature-matching performance (by rotation/occlusion condition)
3. Background-modeling learning-rate trade-offs
4. The essential limitations of distance-based tracking
5. Limitations of hand-crafted features
6. Why deep learning is needed (based on hands-on experience)
