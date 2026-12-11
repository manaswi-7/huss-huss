# HUSS HUSS Detector

Real-time webcam hand-and-arm tracking and dab-gesture detector for Windows 10/11. It combines MediaPipe Pose Landmarker (body joints and arm movement) with MediaPipe Hand Landmarker (21 landmarks per detected hand).

## Requirements

- Python 3.10 or 3.11 (64-bit recommended)
- A webcam
- Internet connection on first run (downloads the official MediaPipe Pose and Hand Landmarker models)
- Optional: `HUSSHUSS.MP3` in this folder for the sound effect

## Install (PowerShell)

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

Tracking combines the MediaPipe Tasks Pose Landmarker VIDEO API with the Hand Landmarker VIDEO API. Pose landmarks track shoulders, elbows, and wrists for arm geometry and dab recognition. The Hand Landmarker detects up to two hands and returns 21 landmarks per hand; a box is drawn around each detected hand. If a hand is briefly lost, the pose-based arm box remains visible as a fallback. The app does not use MediaPipe's legacy `mp.solutions` API.

The original reference video was not attached to the request, so exact pixel-for-pixel matching and gesture thresholds cannot be verified. Dab recognition currently uses pose geometry (wrist-to-face proximity, elbow bend, and opposite-arm extension); horizontal wrist velocity is measured from consecutive webcam frames. This is a geometry-based detector, not a trained dab classifier.
