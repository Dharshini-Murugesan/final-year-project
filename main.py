"""
Smart Driver Monitoring System
main.py - Entry point that combines lane detection and drowsiness detection
"""

import cv2
import numpy as np
import time
import threading
from lane_detection import LaneDetector
from drowsiness_detection import DrowsinessDetector


def main():
    print("=" * 60)
    print("   Smart Driver Monitoring System")
    print("   Press 'q' to quit")
    print("=" * 60)

    # Initialize webcam
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    if not cap.isOpened():
        print("[ERROR] Could not open webcam.")
        return

    # Initialize detectors
    lane_detector = LaneDetector()
    drowsiness_detector = DrowsinessDetector()

    fps_start = time.time()
    fps_counter = 0
    fps = 0

    print("[INFO] System started. Monitoring driver...")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Failed to grab frame.")
            break

        # FPS calculation
        fps_counter += 1
        if time.time() - fps_start >= 1.0:
            fps = fps_counter
            fps_counter = 0
            fps_start = time.time()

        # ── Lane Detection ──
        lane_frame, lane_status = lane_detector.process(frame.copy())

        # ── Drowsiness Detection ──
        result_frame, drowsy_status = drowsiness_detector.process(lane_frame)

        # ── HUD Overlay ──
        draw_hud(result_frame, fps, lane_status, drowsy_status)

        cv2.imshow("Smart Driver Monitoring System", result_frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("[INFO] User exited.")
            break

    cap.release()
    cv2.destroyAllWindows()
    drowsiness_detector.cleanup()
    print("[INFO] System stopped.")


def draw_hud(frame, fps, lane_status, drowsy_status):
    h, w = frame.shape[:2]

    # Semi-transparent top bar
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 50), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

    # FPS
    cv2.putText(frame, f"FPS: {fps}", (10, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    # Lane status
    lane_color = (0, 255, 0) if lane_status == "Lane Detected" else (0, 165, 255)
    cv2.putText(frame, f"Lane: {lane_status}", (w // 2 - 80, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, lane_color, 2)

    # Drowsiness status
    if drowsy_status == "DROWSY":
        # Flashing red alert border
        t = int(time.time() * 4) % 2
        if t == 0:
            cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 0, 255), 6)
        alert_overlay = frame.copy()
        cv2.rectangle(alert_overlay, (0, h - 70), (w, h), (0, 0, 200), -1)
        cv2.addWeighted(alert_overlay, 0.6, frame, 0.4, 0, frame)
        cv2.putText(frame, "⚠ DROWSINESS ALERT! WAKE UP!", (w // 2 - 210, h - 25),
                    cv2.FONT_HERSHEY_DUPLEX, 0.9, (255, 255, 255), 2)
    else:
        status_color = (0, 255, 0) if drowsy_status == "Alert" else (0, 200, 255)
        cv2.putText(frame, f"Driver: {drowsy_status}", (w - 200, 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)


if __name__ == "__main__":
    main()
