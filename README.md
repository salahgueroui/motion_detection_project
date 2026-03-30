# Motion Detection Project (Python + OpenCV)

A real-time motion detection application with both a GUI and CLI interface, built with Python, OpenCV, and Tkinter.

## Features

- Real-time motion detection from webcam or video file
- **GUI v2** — dark-themed desktop app with live preview, controls panel, and stats dashboard
- **GUI v1** — lightweight Tkinter interface
- **CLI** — headless mode with full argument control
- Configurable Region of Interest (ROI)
- Annotated video recording output
- Automatic snapshots on motion events
- CSV event log (start time, end time, duration, motion area)
- Adjustable sensitivity parameters (threshold, blur, min area, etc.)
- Background subtraction (MOG2) + frame-diff dual mode

## Project Structure

```
motion_detection_project/
├── app_gui_pro_v2.py     # GUI v2 — full-featured dark UI (recommended)
├── app_gui.py            # GUI v1 — lightweight interface
├── main.py               # CLI entry point
├── requirements.txt      # Python dependencies
├── sample_videos/        # Test video files
│   └── video.mp4
└── outputs/              # Generated files (auto-created)
    ├── motion_annotated_*.mp4
    ├── motion_events.csv
    └── snapshots/
```

## Important Note

> **All dependencies listed in `requirements.txt` must be installed before running the project.**
>
> Run the following command to install them all at once:
>
> ```bash
> pip install -r requirements.txt
> ```
>
> This installs OpenCV, Pillow, and NumPy — everything the project needs to run.

## Installation

### Requirements

- Python 3.9+
- Windows / Linux / macOS

### Setup

```bash
# Create virtual environment (recommended)
python -m venv .venv

# Activate — Windows CMD
.venv\Scripts\activate

# Activate — Windows PowerShell
.venv\Scripts\Activate.ps1

# Activate — Linux / macOS
source .venv/bin/activate

# Install all dependencies
pip install -r requirements.txt
```

## Running

### GUI v2 (recommended)

```bash
.venv\Scripts\python.exe app_gui_pro_v2.py
```

Features a live video canvas, sidebar controls for all parameters, real-time stats (FPS, motion boxes, area, event count), session timer, and output directory picker.

### GUI v1

```bash
.venv\Scripts\python.exe app_gui.py
```

### CLI

```bash
# Webcam
python main.py --source 0

# Video file
python main.py --source sample_videos/video.mp4

# With video recording + snapshots + mask overlay
python main.py --source sample_videos/video.mp4 --save-video --save-snapshots --show-mask
```

Press `q` to quit the CLI.

## CLI Parameters

| Parameter | Default | Description |
|---|---|---|
| `--source` | `0` | Webcam index or path to video file |
| `--min-area` | `1200` | Minimum contour area to count as motion |
| `--threshold` | `25` | Binary threshold for frame diff |
| `--blur-kernel` | `21` | Gaussian blur kernel size (must be odd) |
| `--dilate-iter` | `2` | Dilation iterations for mask cleanup |
| `--erode-iter` | `1` | Erosion iterations for mask cleanup |
| `--min-motion-frames` | `3` | Consecutive frames required to trigger START |
| `--max-no-motion-frames` | `10` | Frames without motion required to trigger END |
| `--snapshot-cooldown` | `2.0` | Minimum seconds between snapshots |
| `--roi` | — | Region of interest: `"x,y,w,h"` |
| `--save-video` | off | Save annotated output video |
| `--save-snapshots` | off | Save JPEG snapshots on motion events |
| `--show-mask` | off | Display binary mask instead of camera feed |

### ROI Example

```bash
python main.py --source 0 --roi "100,80,500,300"
```

## Output Files

All files are saved in `outputs/`:

| File | Description |
|---|---|
| `motion_events.csv` | Always generated — event log with timestamps and stats |
| `motion_annotated_*.mp4` | Annotated video (requires `--save-video`) |
| `snapshots/*.jpg` | Motion snapshots (requires `--save-snapshots`) |

### CSV Columns

`event_type`, `start_time`, `end_time`, `duration_sec`, `max_boxes`, `max_motion_area`

## Tuning Tips

| Issue | Fix |
|---|---|
| Too many false positives | Increase `--min-area` (e.g. 2000) or `--threshold` (e.g. 35) |
| Motion not detected | Decrease `--min-area` (e.g. 600) or `--threshold` (e.g. 18) |
| Flickering alerts | Increase `--min-motion-frames` and `--max-no-motion-frames` |
| Window not appearing | Check OpenCV install and webcam access |

## Dependencies

| Package | Version | Purpose |
|---|---|---|
| `opencv-python` | 4.13.0.92 | Video capture, image processing, motion detection |
| `pillow` | 12.1.1 | Frame rendering in Tkinter GUI |
| `numpy` | 2.4.4 | Array operations (used internally by OpenCV) |
