# -*- coding: utf-8 -*-
"""
Created on Sun Mar 22 22:38:15 2026

@author: Sangale
"""

import cv2
import mediapipe as mp
import numpy as np

# Initialize mediapipe face mesh
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh()


# -------------------- INITIALIZATION --------------------

mp_face_mesh = mp.solutions.face_mesh

# refine_landmarks=True → REQUIRED for iris detection
face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True)

cap = cv2.VideoCapture("Face_Video.mp4")

# -------------------- LANDMARK INDICES --------------------

# Eye corners
RIGHT_EYE_INNER = 133
RIGHT_EYE_OUTER = 33

LEFT_EYE_INNER = 263
LEFT_EYE_OUTER = 362

# Iris points (4 points per eye)
LEFT_IRIS = [474, 475, 476, 477]
RIGHT_IRIS = [469, 470, 471, 472]

# -------------------- GAZE VARIABLES --------------------

gaze_counter = 0
GAZE_THRESHOLD_FRAMES = 60  # ~2 sec (assuming ~30 FPS)

# -------------------- FUNCTION: GET IRIS CENTER --------------------

def get_iris_center(landmarks, iris_indices, w, h):
    points = []

    # Convert normalized coords → pixel coords
    for i in iris_indices:
        x = int(landmarks[i].x * w)
        y = int(landmarks[i].y * h)
        points.append((x, y))

    points = np.array(points)

    # Average of 4 points → center of iris
    center = np.mean(points, axis=0)

    return int(center[0]), int(center[1])

# -------------------- MAIN LOOP --------------------

while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape

    # Convert to RGB for MediaPipe
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Get landmarks
    results = face_mesh.process(rgb)

    state = "Alert"

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:

            # ---------------- LEFT EYE ----------------
            lx_inner = int(face_landmarks.landmark[LEFT_EYE_INNER].x * w)
            lx_outer = int(face_landmarks.landmark[LEFT_EYE_OUTER].x * w)

            lx_iris, ly_iris = get_iris_center(
                face_landmarks.landmark, LEFT_IRIS, w, h
            )

            # ---------------- RIGHT EYE ----------------
            rx_inner = int(face_landmarks.landmark[RIGHT_EYE_INNER].x * w)
            rx_outer = int(face_landmarks.landmark[RIGHT_EYE_OUTER].x * w)

            rx_iris, ry_iris = get_iris_center(
                face_landmarks.landmark, RIGHT_IRIS, w, h
            )

            # ---------------- DRAW IRIS ----------------
            cv2.circle(frame, (lx_iris, ly_iris), 3, (255, 0, 0), -1)
            cv2.circle(frame, (rx_iris, ry_iris), 3, (255, 0, 0), -1)

            # ---------------- GAZE RATIO ----------------
            # Normalize iris position between inner & outer eye corners
            left_ratio = (lx_iris - lx_inner) / (lx_outer - lx_inner + 1e-6)
            #right_ratio = (rx_inner - rx_iris ) / (rx_outer - rx_inner + 1e-6)

            gaze_ratio = left_ratio

            # ---------------- GAZE DIRECTION ----------------
            if gaze_ratio < 0.1:
                gaze_state = "Looking Right"
            elif gaze_ratio > 0.9:
                gaze_state = "Looking Left"
            else:
                gaze_state = "Center"

            # ---------------- DISTRACTION LOGIC ----------------
            if gaze_state != "Center":
                gaze_counter += 1
            else:
                gaze_counter = 0

            if gaze_counter > GAZE_THRESHOLD_FRAMES:
                state = "Distracted (Gaze)"
            else:
                state = "Focused"

            # ---------------- DISPLAY ----------------
            cv2.putText(frame, f"Gaze: {gaze_state}", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
            
            cv2.putText(frame, f"Gaze_Ratio: {gaze_ratio}", (20, 120),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

            cv2.putText(frame, f"State: {state}", (20, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)

    # Show output
    cv2.imshow("Iris Tracking", frame)

    # Exit on ESC
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()