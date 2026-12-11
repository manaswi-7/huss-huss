"""Record labelled dab / non-dab pose sequences from a webcam.

Press D, then perform/hold a dab for the capture window.
Press N, then perform ordinary non-dab movement for the capture window.
Each key records one 30-frame sequence. Press Q to quit.
"""
from pathlib import Path
import time
import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

ROOT = Path(__file__).resolve().parent
POSE_MODEL = ROOT / "pose_landmarker_lite.task"
POSE_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
DATA_FILE = ROOT / "training_data.npz"
FRAMES_PER_CLIP = 30


def ensure_model():
    if not POSE_MODEL.exists() or POSE_MODEL.stat().st_size < 100_000:
        print("Downloading Pose Landmarker model...")
        tmp = POSE_MODEL.with_suffix(".download")
        import urllib.request
        urllib.request.urlretrieve(POSE_URL, tmp)
        tmp.replace(POSE_MODEL)


def extract_features(landmarks):
    """Shoulder-normalized x/y/z and visibility for all 33 pose landmarks."""
    if not landmarks or len(landmarks) < 33:
        return None
    pts = np.array([[p.x, p.y, p.z, getattr(p, "visibility", 1.0)] for p in landmarks], dtype=np.float32)
    center = (pts[11, :3] + pts[12, :3]) / 2.0
    scale = max(float(np.linalg.norm(pts[11, :2] - pts[12, :2])), 0.04)
    pts[:, 0] = (pts[:, 0] - center[0]) / scale
    pts[:, 1] = (pts[:, 1] - center[1]) / scale
    pts[:, 2] = (pts[:, 2] - center[2]) / scale
    pts[:, 3] = np.clip(pts[:, 3], 0.0, 1.0)
    return pts.reshape(-1)


def main():
    ensure_model()
    opts = vision.PoseLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(POSE_MODEL)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
    )
    detector = vision.PoseLandmarker.create_from_options(opts)
    camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not camera.isOpened():
        camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        detector.close()
        raise RuntimeError("Could not open webcam.")
    clips, labels = [], []
    if DATA_FILE.exists():
        old = np.load(DATA_FILE)
        clips = list(old["X"])
        labels = list(old["y"])
    recording_label = None
    current = []
    last_ts = 0
    print("D = record DAB, N = record NOT-DAB, Q = quit.")
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts = max(int(time.perf_counter() * 1000), last_ts + 1)
            last_ts = ts
            result = detector.detect_for_video(image, ts)
            feat = extract_features(result.pose_landmarks[0]) if result.pose_landmarks else None
            if recording_label is not None:
                if feat is not None:
                    current.append(feat)
                cv2.putText(frame, f"RECORDING {'DAB' if recording_label else 'NOT-DAB'} {len(current)}/{FRAMES_PER_CLIP}", (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                if len(current) >= FRAMES_PER_CLIP:
                    clips.append(np.asarray(current[:FRAMES_PER_CLIP], dtype=np.float32))
                    labels.append(recording_label)
                    print(f"Saved clip: {'DAB' if recording_label else 'NOT-DAB'} | total={len(labels)}")
                    recording_label, current = None, []
            else:
                cv2.putText(frame, f"Dataset clips: {len(labels)} | D: DAB  N: NOT-DAB  Q: QUIT", (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
            cv2.imshow("HUSS HUSS - Training Data Collector", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q")):
                break
            if recording_label is None and key in (ord("d"), ord("D"), ord("n"), ord("N")):
                recording_label = 1 if key in (ord("d"), ord("D")) else 0
                current = []
    finally:
        if clips:
            np.savez_compressed(DATA_FILE, X=np.asarray(clips, dtype=np.float32), y=np.asarray(labels, dtype=np.int64))
            print(f"Dataset saved: {DATA_FILE} ({len(labels)} clips)")
        camera.release()
        cv2.destroyAllWindows()
        detector.close()


if __name__ == "__main__":
    main()
