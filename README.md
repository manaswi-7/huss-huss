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

Press **Q** to exit. Both model files (`pose_landmarker_lite.task` and `hand_landmarker.task`) are downloaded automatically beside the script the first time it runs. If `dab_classifier.joblib` exists, the app loads it and uses the trained sequence classifier for full-dab detection; otherwise it uses the built-in pose-geometry fallback.

## Notes

Tracking combines the MediaPipe Tasks Pose Landmarker VIDEO API with the Hand Landmarker VIDEO API. Pose landmarks track shoulders, elbows, and wrists for arm geometry and dab recognition. The Hand Landmarker detects up to two hands and returns 21 landmarks per hand; a box is drawn around each detected hand. If a hand is briefly lost, the pose-based arm box remains visible as a fallback. The app does not use MediaPipe's legacy `mp.solutions` API.

The original reference video was not attached to the request, so exact pixel-for-pixel matching and gesture thresholds cannot be verified. Dab recognition currently uses pose geometry (wrist-to-face proximity, elbow bend, and opposite-arm extension); horizontal wrist velocity is measured from consecutive webcam frames. This is a geometry-based detector, not a trained dab classifier.

## Train a dab gesture classifier

The repository includes a labelled webcam data collector and a training script. The classifier learns from your recorded examples; it is not pre-trained on fabricated or synthetic labels.

1. Install dependencies with `python -m pip install -r requirements.txt`.
2. Run `python collect_training_data.py`.
3. Face the webcam and press **D** to record a dab example, or **N** to record a normal / non-dab example. Each key records a 30-frame clip. Perform the target movement during those frames. Press **Q** to stop and save.
4. Collect varied examples: different dab directions, distances from the camera, speeds, clothing, lighting, and ordinary arm movements. Aim for at least 50–100 clips in each class; the trainer requires at least 10 per class and 20 total.
5. Run `python train_model.py`. It makes a stratified hold-out test split, prints accuracy, a confusion matrix and per-class metrics, then saves `dab_classifier.joblib`.
6. Run `python dab_tracking.py` again. The trained model is loaded automatically when that file is present.

The collected `training_data.npz` and trained `dab_classifier.joblib` are local generated files and should not be committed to the repository. The model's test score depends on the quality and variety of your own recordings; a high score on a small dataset does not guarantee performance for other people or camera setups.
