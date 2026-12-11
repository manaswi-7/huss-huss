"""
HUSS HUSS Detector
Windows 10/11 webcam pose tracker using the MediaPipe Tasks Pose Landmarker API.

The detector uses pose landmarks (shoulders, elbows, wrists, and face landmarks)
to estimate arm position, wrist speed, cross-body motion, and dab poses.
"""

from __future__ import annotations

import math
import os
import sys
import time
import urllib.request
from collections import deque
from pathlib import Path
from typing import Optional

import cv2
import joblib
import mediapipe as mp
import numpy as np
import pygame
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "pose_landmarker_lite.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
)
HAND_MODEL_PATH = APP_DIR / "hand_landmarker.task"
HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
SOUND_PATH = APP_DIR / "HUSSHUSS.MP3"
CLASSIFIER_PATH = APP_DIR / "dab_classifier.joblib"
SEQUENCE_LENGTH = 30

# MediaPipe Pose landmark indices.
NOSE = 0
LEFT_EYE = 2
RIGHT_EYE = 5
LEFT_SHOULDER, RIGHT_SHOULDER = 11, 12
LEFT_ELBOW, RIGHT_ELBOW = 13, 14
LEFT_WRIST, RIGHT_WRIST = 15, 16
LEFT_HIP, RIGHT_HIP = 23, 24

GREEN = (70, 255, 110)
PURPLE = (190, 105, 255)
WHITE = (235, 242, 245)
MUTED = (145, 160, 170)
DARK = (8, 13, 18)
ORANGE = (255, 177, 70)
RED = (255, 90, 90)


def download_model() -> None:
    """Download the official MediaPipe Pose Landmarker Lite task model once."""
    if MODEL_PATH.exists() and MODEL_PATH.stat().st_size > 100_000:
        return
    print("Downloading MediaPipe Pose Landmarker model...")
    temporary = MODEL_PATH.with_suffix(".download")
    try:
        urllib.request.urlretrieve(MODEL_URL, temporary)
        if temporary.stat().st_size < 100_000:
            raise RuntimeError("Downloaded model is unexpectedly small.")
        temporary.replace(MODEL_PATH)
        print(f"Model saved to: {MODEL_PATH}")
    except Exception:
        if temporary.exists():
            temporary.unlink(missing_ok=True)
        raise RuntimeError(
            "Could not download the Pose Landmarker model. "
            "Check your internet connection and run the program again."
        )


def download_hand_model() -> None:
    """Download the official MediaPipe Hand Landmarker model once."""
    if HAND_MODEL_PATH.exists() and HAND_MODEL_PATH.stat().st_size > 100_000:
        return
    print("Downloading MediaPipe Hand Landmarker model...")
    temporary = HAND_MODEL_PATH.with_suffix(".download")
    try:
        urllib.request.urlretrieve(HAND_MODEL_URL, temporary)
        if temporary.stat().st_size < 100_000:
            raise RuntimeError("Downloaded hand model is unexpectedly small.")
        temporary.replace(HAND_MODEL_PATH)
        print(f"Hand model saved to: {HAND_MODEL_PATH}")
    except Exception:
        if temporary.exists():
            temporary.unlink(missing_ok=True)
        raise RuntimeError(
            "Could not download the Hand Landmarker model. "
            "Check your internet connection and run the program again."
        )


def point(landmarks, index: int, width: int, height: int) -> Optional[np.ndarray]:
    """Return a visible landmark as an (x, y) pixel coordinate."""
    if index >= len(landmarks):
        return None
    lm = landmarks[index]
    if getattr(lm, "visibility", 1.0) < 0.35:
        return None
    return np.array([lm.x * width, lm.y * height], dtype=np.float32)


def distance(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> float:
    if a is None or b is None:
        return float("inf")
    return float(np.linalg.norm(a - b))


def angle_degrees(a: np.ndarray, vertex: np.ndarray, c: np.ndarray) -> float:
    """Angle ABC in degrees."""
    ba = a - vertex
    bc = c - vertex
    denominator = float(np.linalg.norm(ba) * np.linalg.norm(bc))
    if denominator < 1e-6:
        return 180.0
    cosine = float(np.clip(np.dot(ba, bc) / denominator, -1.0, 1.0))
    return math.degrees(math.acos(cosine))


def draw_panel(frame, x, y, w, h, alpha=0.72):
    overlay = frame.copy()
    cv2.rectangle(overlay, (x, y), (x + w, y + h), DARK, -1)
    cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0, frame)


def put_text(frame, text, xy, scale=0.55, color=WHITE, thickness=1):
    cv2.putText(
        frame, str(text), xy, cv2.FONT_HERSHEY_DUPLEX, scale,
        color, thickness, cv2.LINE_AA
    )


def pose_sequence_features(landmarks):
    """Match the normalized 33-landmark feature layout used by the collector."""
    if not landmarks or len(landmarks) < 33:
        return None
    pts = np.array(
        [[p.x, p.y, p.z, getattr(p, "visibility", 1.0)] for p in landmarks],
        dtype=np.float32,
    )
    center = (pts[11, :3] + pts[12, :3]) / 2.0
    scale = max(float(np.linalg.norm(pts[11, :2] - pts[12, :2])), 0.04)
    pts[:, 0] = (pts[:, 0] - center[0]) / scale
    pts[:, 1] = (pts[:, 1] - center[1]) / scale
    pts[:, 2] = (pts[:, 2] - center[2]) / scale
    pts[:, 3] = np.clip(pts[:, 3], 0.0, 1.0)
    return pts.reshape(-1)


def draw_hand_box(frame, hand_landmarks, width, height, label, color):
    """Draw a tight tracking rectangle around all 21 landmarks of a detected hand."""
    coords = np.array(
        [[lm.x * width, lm.y * height] for lm in hand_landmarks],
        dtype=np.float32,
    )
    x1, y1 = np.floor(coords.min(axis=0) - 12).astype(int)
    x2, y2 = np.ceil(coords.max(axis=0) + 12).astype(int)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(width - 1, x2), min(height - 1, y2)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
    wrist = tuple(coords[0].astype(int))
    cv2.circle(frame, wrist, 5, color, -1, cv2.LINE_AA)
    put_text(frame, label, (x1, max(20, y1 - 9)), 0.48, color, 1)


def draw_tracking_box(frame, wrist, elbow, shoulder, label, color):
    """Draw a compact arm/wrist tracking box from real pose landmarks."""
    if wrist is None:
        return
    points = [wrist]
    if elbow is not None:
        points.append(elbow)
    if shoulder is not None:
        points.append(shoulder)
    cloud = np.array(points, dtype=np.int32)
    if len(points) == 1:
        x, y = cloud[0]
        x1, y1, x2, y2 = x - 35, y - 35, x + 35, y + 35
    else:
        x1, y1 = cloud.min(axis=0)
        x2, y2 = cloud.max(axis=0)
        pad = 26
        x1, y1, x2, y2 = x1 - pad, y1 - pad, x2 + pad, y2 + pad
    height, width = frame.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(width - 1, x2), min(height - 1, y2)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
    cv2.circle(frame, tuple(wrist.astype(int)), 6, color, -1, cv2.LINE_AA)
    cv2.circle(frame, tuple(wrist.astype(int)), 10, color, 1, cv2.LINE_AA)
    put_text(frame, label, (x1, max(20, y1 - 9)), 0.48, color, 1)


class HUSSHUSSDetector:
    def __init__(self):
        download_model()
        download_hand_model()
        options = vision.PoseLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(MODEL_PATH)),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.55,
            min_pose_presence_confidence=0.55,
            min_tracking_confidence=0.50,
        )
        self.landmarker = vision.PoseLandmarker.create_from_options(options)

        hand_options = vision.HandLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(HAND_MODEL_PATH)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.50,
            min_hand_presence_confidence=0.50,
            min_tracking_confidence=0.50,
        )
        self.hand_landmarker = vision.HandLandmarker.create_from_options(hand_options)

        self.classifier = None
        self.classifier_sequence = deque(maxlen=SEQUENCE_LENGTH)
        self.classifier_scores = deque(maxlen=5)
        self.trained_dab = False
        if CLASSIFIER_PATH.exists():
            try:
                self.classifier = joblib.load(CLASSIFIER_PATH)
                print("Loaded trained dab classifier.")
            except Exception as exc:
                print(f"Could not load trained classifier; using pose fallback: {exc}")

        self.sound_ready = False
        try:
            pygame.mixer.init()
            if SOUND_PATH.exists():
                self.sound = pygame.mixer.Sound(str(SOUND_PATH))
                self.sound_ready = True
            else:
                self.sound = None
                print("HUSSHUSS.MP3 not found; sound playback is disabled.")
        except pygame.error as exc:
            self.sound = None
            print(f"Audio unavailable: {exc}")

        self.last_timestamp_ms = 0
        self.previous_wrists = {"Left": None, "Right": None}
        self.wrist_speeds = {"Left": 0.0, "Right": 0.0}
        self.speed_history = {"Left": deque(maxlen=8), "Right": deque(maxlen=8)}
        self.dabs = 0
        self.halves = 0
        self.best_shoulders_per_second = 0.0
        self.session_start = time.perf_counter()
        self.last_gesture_time = 0.0
        self.last_feedback = "WAITING FOR POSE"
        self.last_direction = "--"
        self.last_speed = 0.0
        self.huss_until = 0.0
        self.half_latched = False
        self.dab_latched = False
        self.dab_times = deque(maxlen=30)
        self.last_frame_time = time.perf_counter()

    def play_sound(self):
        if self.sound_ready:
            try:
                self.sound.play()
            except pygame.error:
                pass

    def get_pose_points(self, landmarks, width, height):
        ids = {
            "nose": NOSE,
            "left_eye": LEFT_EYE,
            "right_eye": RIGHT_EYE,
            "left_shoulder": LEFT_SHOULDER,
            "right_shoulder": RIGHT_SHOULDER,
            "left_elbow": LEFT_ELBOW,
            "right_elbow": RIGHT_ELBOW,
            "left_wrist": LEFT_WRIST,
            "right_wrist": RIGHT_WRIST,
            "left_hip": LEFT_HIP,
            "right_hip": RIGHT_HIP,
        }
        return {
            name: point(landmarks, idx, width, height)
            for name, idx in ids.items()
        }

    def detect_gestures(self, p, now):
        """Classify full dab poses and cross-body half-dab poses."""
        ls, rs = p["left_shoulder"], p["right_shoulder"]
        le, re = p["left_elbow"], p["right_elbow"]
        lw, rw = p["left_wrist"], p["right_wrist"]
        nose = p["nose"]
        if any(v is None for v in (ls, rs, le, re, lw, rw, nose)):
            self.dab_latched = False
            self.half_latched = False
            return

        shoulder_width = max(distance(ls, rs), 1.0)
        # A dab arm bends and brings its wrist across the face toward the
        # opposite shoulder. The other arm extends diagonally across the torso.
        left_elbow_angle = angle_degrees(ls, le, lw)
        right_elbow_angle = angle_degrees(rs, re, rw)

        left_wrist_near_face = (
            distance(lw, nose) < shoulder_width * 0.95
            and lw[0] > nose[0] - shoulder_width * 0.35
            and lw[1] < (ls[1] + rs[1]) * 0.5 + shoulder_width * 0.18
        )
        right_wrist_near_face = (
            distance(rw, nose) < shoulder_width * 0.95
            and rw[0] < nose[0] + shoulder_width * 0.35
            and rw[1] < (ls[1] + rs[1]) * 0.5 + shoulder_width * 0.18
        )

        left_arm_bent = left_elbow_angle < 125
        right_arm_bent = right_elbow_angle < 125
        left_other_extended = right_elbow_angle > 105
        right_other_extended = left_elbow_angle > 105

        left_dab = left_wrist_near_face and left_arm_bent and left_other_extended
        right_dab = right_wrist_near_face and right_arm_bent and right_other_extended
        full_dab = self.trained_dab if self.classifier is not None else (left_dab or right_dab)

        # Half-dab: a single wrist crosses the body below shoulder height.
        torso_mid_x = float((ls[0] + rs[0]) * 0.5)
        left_cross = (
            abs(float(lw[0]) - torso_mid_x) < shoulder_width * 0.18
            and lw[1] > min(ls[1], rs[1]) - shoulder_width * 0.15
            and left_elbow_angle < 145
        )
        right_cross = (
            abs(float(rw[0]) - torso_mid_x) < shoulder_width * 0.18
            and rw[1] > min(ls[1], rs[1]) - shoulder_width * 0.15
            and right_elbow_angle < 145
        )
        half_dab = (left_cross or right_cross) and not full_dab

        if full_dab and not self.dab_latched and now - self.last_gesture_time > 0.55:
            self.dabs += 1
            self.last_gesture_time = now
            self.huss_until = now + 1.15
            self.last_feedback = "LEFT DAB" if left_dab else "RIGHT DAB"
            self.last_direction = "LEFT" if left_dab else "RIGHT"
            self.play_sound()
            self.dab_times.append(now)
            self.dab_latched = True
        elif not full_dab:
            self.dab_latched = False

        if half_dab and not self.half_latched and now - self.last_gesture_time > 0.20:
            self.halves += 1
            self.last_feedback = "HALF DAB"
            self.half_latched = True
        elif not half_dab:
            self.half_latched = False

        elapsed = max(now - self.session_start, 1.0)
        current_rate = len(self.dab_times) / min(elapsed, 10.0)
        self.best_shoulders_per_second = max(
            self.best_shoulders_per_second, current_rate
        )

    def update_wrist_speeds(self, p, now):
        for side, key in (("Left", "left_wrist"), ("Right", "right_wrist")):
            current = p[key]
            previous = self.previous_wrists[side]
            if current is not None and previous is not None:
                old_point, old_time = previous
                dt = max(now - old_time, 1e-3)
                raw_speed = float(np.linalg.norm(current - old_point)) / dt
                self.speed_history[side].append(raw_speed)
                self.wrist_speeds[side] = float(np.mean(self.speed_history[side]))
                if raw_speed > self.last_speed:
                    self.last_speed = raw_speed
                    self.last_direction = "RIGHT" if current[0] > old_point[0] else "LEFT"
                    if raw_speed > 220:
                        self.last_feedback = f"{self.last_direction} SWIPE"
            if current is not None:
                self.previous_wrists[side] = (current.copy(), now)
            else:
                self.previous_wrists[side] = None
                self.wrist_speeds[side] = 0.0

    def draw_hud(self, frame, now, fps):
        h, w = frame.shape[:2]
        # Header / live counters.
        draw_panel(frame, 18, 16, 335, 112)
        put_text(frame, "HUSS HUSS / MOTION DETECTOR", (32, 42), 0.52, GREEN, 1)
        put_text(frame, f"DABS   {self.dabs:03d}", (32, 76), 0.72, WHITE, 2)
        put_text(frame, f"HALF   {self.halves:03d}", (185, 76), 0.62, PURPLE, 2)
        put_text(
            frame, f"BEST SHOULDERS/S  {self.best_shoulders_per_second:.2f}",
            (32, 108), 0.43, MUTED, 1
        )

        # Wrist speed meter.
        draw_panel(frame, 18, h - 112, 330, 88)
        speed = max(self.wrist_speeds.values())
        put_text(frame, f"WRIST SPEED  {speed:.0f} px/s", (32, h - 82), 0.48, WHITE)
        bar_x, bar_y, bar_w, bar_h = 32, h - 66, 285, 11
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (48, 58, 65), -1)
        ratio = min(speed / 900.0, 1.0)
        bar_color = GREEN if ratio < 0.55 else ORANGE if ratio < 0.82 else RED
        cv2.rectangle(
            frame, (bar_x, bar_y),
            (bar_x + int(bar_w * ratio), bar_y + bar_h), bar_color, -1
        )
        put_text(frame, "READY", (bar_x, h - 31), 0.42, GREEN)
        put_text(frame, "Q TO EXIT", (bar_x + 215, h - 31), 0.42, MUTED)

        # Gesture direction and instantaneous wrist speed.
        draw_panel(frame, w - 270, 16, 252, 84)
        put_text(frame, "GESTURE FEEDBACK", (w - 254, 41), 0.42, MUTED)
        put_text(frame, self.last_feedback[:25], (w - 254, 68), 0.55, GREEN)
        put_text(
            frame, f"{self.last_direction}  /  {self.last_speed:.0f}px/s",
            (w - 254, 88), 0.39, WHITE
        )
        put_text(frame, f"{fps:.0f} FPS", (w - 82, h - 24), 0.38, MUTED)

        if now < self.huss_until:
            remaining = self.huss_until - now
            pulse = 0.72 + 0.28 * math.sin(now * 18)
            scale = 2.5 + 0.18 * pulse
            label = "HUSS"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, scale, 5)
            x, y = (w - tw) // 2, h // 2
            glow = frame.copy()
            cv2.putText(glow, label, (x, y), cv2.FONT_HERSHEY_DUPLEX, scale,
                        (20, 120, 35), 18, cv2.LINE_AA)
            cv2.addWeighted(glow, 0.55, frame, 0.45, 0, frame)
            cv2.putText(frame, label, (x, y), cv2.FONT_HERSHEY_DUPLEX, scale,
                        GREEN, 5, cv2.LINE_AA)

    def run(self):
        camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not camera.isOpened():
            camera.release()
            camera = cv2.VideoCapture(0)
        if not camera.isOpened():
            raise RuntimeError("Could not open webcam. Check Windows camera permissions.")

        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        camera.set(cv2.CAP_PROP_FPS, 30)
        window_name = "HUSS HUSS Detector"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, 1280, 720)

        try:
            while True:
                ok, frame = camera.read()
                if not ok:
                    print("Webcam frame could not be read.")
                    break

                frame = cv2.flip(frame, 1)
                height, width = frame.shape[:2]
                now = time.perf_counter()
                dt = max(now - self.last_frame_time, 1e-3)
                fps = 1.0 / dt
                self.last_frame_time = now

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                timestamp_ms = int(time.perf_counter() * 1000)
                timestamp_ms = max(timestamp_ms, self.last_timestamp_ms + 1)
                self.last_timestamp_ms = timestamp_ms
                result = self.landmarker.detect_for_video(mp_image, timestamp_ms)
                hand_result = self.hand_landmarker.detect_for_video(mp_image, timestamp_ms)

                self.last_speed = 0.0
                tracked_hands = set()
                if hand_result.hand_landmarks:
                    for hand_index, hand in enumerate(hand_result.hand_landmarks):
                        side = "Right"
                        if hand_index < len(hand_result.handedness):
                            categories = hand_result.handedness[hand_index]
                            if categories:
                                side = categories[0].category_name.title()
                        color = GREEN if side == "Left" else PURPLE
                        draw_hand_box(frame, hand, width, height, side, color)
                        tracked_hands.add(side)

                if result.pose_landmarks:
                    landmarks = result.pose_landmarks[0]
                    p = self.get_pose_points(landmarks, width, height)
                    self.update_wrist_speeds(p, now)
                    if self.classifier is not None:
                        features = pose_sequence_features(landmarks)
                        if features is not None:
                            self.classifier_sequence.append(features)
                        if len(self.classifier_sequence) == SEQUENCE_LENGTH:
                            sample = np.asarray(self.classifier_sequence, dtype=np.float32).reshape(1, -1)
                            probabilities = self.classifier.predict_proba(sample)[0]
                            classes = list(self.classifier.classes_)
                            dab_probability = float(probabilities[classes.index(1)]) if 1 in classes else 0.0
                            self.classifier_scores.append(dab_probability)
                            self.trained_dab = float(np.mean(self.classifier_scores)) >= 0.75
                        else:
                            self.trained_dab = False
                    self.detect_gestures(p, now)

                    # If the hand model temporarily loses a hand, retain a
                    # visible wrist/arm tracking box from the pose landmarks.
                    if "Left" not in tracked_hands:
                        draw_tracking_box(
                            frame, p["left_wrist"], p["left_elbow"],
                            p["left_shoulder"], "Left", GREEN
                        )
                    if "Right" not in tracked_hands:
                        draw_tracking_box(
                            frame, p["right_wrist"], p["right_elbow"],
                            p["right_shoulder"], "Right", PURPLE
                        )

                    # Arm skeleton lines make the tracked wrist-to-shoulder
                    # relationship visible without obscuring the camera feed.
                    for shoulder, elbow, wrist, color in (
                        ("left_shoulder", "left_elbow", "left_wrist", GREEN),
                        ("right_shoulder", "right_elbow", "right_wrist", PURPLE),
                    ):
                        a, b, c = p[shoulder], p[elbow], p[wrist]
                        if a is not None and b is not None and c is not None:
                            cv2.line(frame, tuple(a.astype(int)), tuple(b.astype(int)), color, 2)
                            cv2.line(frame, tuple(b.astype(int)), tuple(c.astype(int)), color, 2)
                    self.last_speed = max(self.wrist_speeds.values())
                else:
                    self.last_feedback = "WAITING FOR POSE"
                    self.previous_wrists = {"Left": None, "Right": None}
                    self.classifier_sequence.clear()
                    self.classifier_scores.clear()
                    self.trained_dab = False

                self.draw_hud(frame, now, fps)
                cv2.imshow(window_name, frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q") or key == ord("Q"):
                    break
        finally:
            camera.release()
            cv2.destroyAllWindows()
            self.landmarker.close()
            self.hand_landmarker.close()
            if pygame.mixer.get_init():
                pygame.mixer.quit()


def main():
    try:
        HUSSHUSSDetector().run()
    except KeyboardInterrupt:
        print("\nStopped.")
    except Exception as exc:
        print(f"\nHUSS HUSS Detector error: {exc}", file=sys.stderr)
        raise


if __name__ == "__main__":
    main()
