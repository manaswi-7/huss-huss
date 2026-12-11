# HUSS HUSS Detector

Real-time webcam hand-and-arm tracking and dab-gesture detector for Windows 10/11. It combines MediaPipe Pose Landmarker (body joints and arm movement) with MediaPipe Hand Landmarker (21 landmarks per detected hand).

## Requirements

- Python 3.10 or 3.11 (64-bit recommended)
- A webcam
- Internet connection on first run (downloads the official MediaPipe Pose Landmarker Lite model)
- Optional: `HUSSHUSS.MP3` in this folder for the sound effect

## Install (PowerShell / VS Code terminal)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, run:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## Run

Place the optional sound file at the repository root with the exact name `HUSSHUSS.MP3`, then:

```powershell
python dab_tracking.py
```

Press **Q** to exit. Both model files (`pose_landmarker_lite.task` and `hand_landmarker.task`) are downloaded automatically beside the script the first time it runs.

## Notes

This implementation uses the current MediaPipe Tasks Pose Landmarker VIDEO API. It tracks wrists using the pose wrist landmarks and estimates hand-area boxes from the wrist, elbow, and shoulder positions. It does not use MediaPipe's legacy `mp.solutions` API.

The original reference video was not attached to the request, so exact pixel-for-pixel matching of its layout and exact gesture thresholds cannot be verified. Dab recognition uses measurable pose geometry (wrist-to-face proximity, elbow bend, and opposite-arm extension); horizontal wrist velocity is measured from consecutive webcam frames. Tune thresholds only if you can compare against the reference footage.
