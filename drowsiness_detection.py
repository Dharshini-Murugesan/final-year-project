"""
drowsiness_detection.py
Driver Drowsiness Detection using MediaPipe FaceMesh + EAR detection.
Optimized for close-range webcam and varied lighting conditions.
"""

import cv2
import numpy as np
import time
import threading
import os

try:
    import mediapipe as mp
    MEDIAPIPE_AVAILABLE = True
except ImportError:
    MEDIAPIPE_AVAILABLE = False
    print("[WARN] MediaPipe not found. Run: pip install mediapipe==0.10.9")

try:
    import tensorflow as tf
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False
    print("[INFO] Using EAR-based detection (no CNN model found).")

LEFT_EYE_IDX  = [362, 385, 387, 263, 373, 380]
RIGHT_EYE_IDX = [33,  160, 158, 133, 153, 144]

EAR_THRESHOLD  = 0.22
CLOSED_FRAMES  = 15
MODEL_PATH     = "eye_state_model.h5"
EYE_IMG_SIZE   = (24, 24)


class DrowsinessDetector:
    def __init__(self):
        self.closed_counter = 0
        self.status         = "Initializing"
        self.alarm_on       = False
        self._alarm_thread  = None

        try:
            from twilio_alert import TwilioAlert
            self.twilio = TwilioAlert()
        except Exception:
            self.twilio = None

        if MEDIAPIPE_AVAILABLE:
            self.mp_face   = mp.solutions.face_mesh
            self.face_mesh = self.mp_face.FaceMesh(
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.3,
                min_tracking_confidence=0.3,
            )
            print("[INFO] MediaPipe FaceMesh loaded.")
        else:
            self.face_mesh = None

        self.cnn_model = None
        if TF_AVAILABLE and os.path.exists(MODEL_PATH):
            try:
                self.cnn_model = tf.keras.models.load_model(MODEL_PATH)
                print(f"[INFO] CNN model loaded from {MODEL_PATH}")
            except Exception as e:
                print(f"[WARN] Could not load CNN model: {e}")

    def process(self, frame):
        if self.face_mesh is None:
            return frame, "MediaPipe Missing"

        frame = cv2.flip(frame, 1)

        lab   = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l     = clahe.apply(l)
        frame = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)

        rgb     = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb)

        if not results.multi_face_landmarks:
            self._reset_counter()
            self.status = "No Face"
            cv2.putText(frame, "No Face — move closer & look straight",
                        (10, frame.shape[0] - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 165, 255), 2)
            return frame, self.status

        landmarks = results.multi_face_landmarks[0].landmark
        h, w      = frame.shape[:2]

        left_pts  = self._get_eye_points(landmarks, LEFT_EYE_IDX,  w, h)
        right_pts = self._get_eye_points(landmarks, RIGHT_EYE_IDX, w, h)

        left_ear  = self._eye_aspect_ratio(left_pts)
        right_ear = self._eye_aspect_ratio(right_pts)
        ear       = (left_ear + right_ear) / 2.0

        self._draw_eye_contour(frame, left_pts,  (0, 255, 255))
        self._draw_eye_contour(frame, right_pts, (0, 255, 255))

        eye_closed = ear < EAR_THRESHOLD

        if eye_closed:
            self.closed_counter += 1
        else:
            self._reset_counter()
            self.status = "Alert"

        if self.closed_counter >= CLOSED_FRAMES:
            self.status = "DROWSY"
            self._trigger_alarm()
        elif self.closed_counter >= 7:
            self.status = "Drowsy Warning"

        self._annotate_status(frame, ear)
        return frame, self.status

    def _get_eye_points(self, landmarks, indices, w, h):
        return np.array([
            (int(landmarks[i].x * w), int(landmarks[i].y * h))
            for i in indices
        ], dtype=np.int32)

    def _eye_aspect_ratio(self, pts):
        A = np.linalg.norm(pts[1].astype(float) - pts[5].astype(float))
        B = np.linalg.norm(pts[2].astype(float) - pts[4].astype(float))
        C = np.linalg.norm(pts[0].astype(float) - pts[3].astype(float))
        return (A + B) / (2.0 * C + 1e-6)

    def _draw_eye_contour(self, frame, pts, color):
        hull = cv2.convexHull(pts)
        cv2.drawContours(frame, [hull], -1, color, 1)

    def _trigger_alarm(self):
        if not self.alarm_on:
            self.alarm_on = True
            if self.twilio:
                self.twilio.trigger()
            self._alarm_thread = threading.Thread(
                target=self._play_alarm, daemon=True
            )
            self._alarm_thread.start()

    def _play_alarm(self):
        try:
            import winsound
            for _ in range(4):
                if not self.alarm_on:
                    break
                winsound.Beep(1000, 500)
                time.sleep(0.3)
        except ImportError:
            for _ in range(4):
                print("\a", end="", flush=True)
                time.sleep(0.5)
        self.alarm_on = False

    def _annotate_status(self, frame, ear):
        h, w = frame.shape[:2]
        ear_color = (0, 255, 0) if ear >= EAR_THRESHOLD else (0, 0, 255)
        cv2.putText(frame, f"EAR: {ear:.2f}", (10, h - 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, ear_color, 2)
        pct   = min(self.closed_counter / CLOSED_FRAMES, 1.0)
        bar_w = int(pct * 180)
        color = (0, 0, 255) if pct > 0.8 else (0, 200, 255) if pct > 0.4 else (0, 255, 0)
        cv2.rectangle(frame, (10, h - 30), (190, h - 15), (50, 50, 50), -1)
        if bar_w > 0:
            cv2.rectangle(frame, (10, h - 30), (10 + bar_w, h - 15), color, -1)
        cv2.putText(frame, "Drowsy Meter", (10, h - 33),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)

    def _reset_counter(self):
        self.closed_counter = 0
        self.alarm_on       = False

    def cleanup(self):
        self.alarm_on = False