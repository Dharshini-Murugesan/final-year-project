"""
test_mp.py
MediaPipe face detection test script.
Run with: py -3.10 test_mp.py
"""

import cv2
import mediapipe as mp

print("=" * 50)
print("MediaPipe version:", mp.__version__)
print("=" * 50)

mp_face = mp.solutions.face_mesh
face_mesh = mp_face.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.3,
    min_tracking_confidence=0.3,
)

cap = cv2.VideoCapture(0)
print("Camera opened:", cap.isOpened())
print("Look straight at the camera...")
print("Press Q to quit")
print("=" * 50)

while True:
    ret, frame = cap.read()
    if not ret:
        print("[ERROR] Cannot read from webcam.")
        break

    rgb     = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    if results.multi_face_landmarks:
        count = len(results.multi_face_landmarks[0].landmark)
        print(f"FACE DETECTED - landmarks: {count}")
        cv2.putText(frame, "FACE DETECTED", (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(frame, f"Landmarks: {count}", (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    else:
        print("No face found — move closer & look straight")
        cv2.putText(frame, "NO FACE DETECTED", (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        cv2.putText(frame, "Move closer & look straight", (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)

    cv2.imshow("MediaPipe Test", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("Test finished.")
