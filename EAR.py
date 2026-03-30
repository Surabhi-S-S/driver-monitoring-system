# -*- coding: utf-8 -*-
"""
Created on Sun Mar 22 01:55:00 2026

@author: Sangale
"""


import cv2
import mediapipe as mp
import numpy as np

# Initialize MediaPipe Face Mesh
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh()

# Eye landmark indices
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

# EAR function
def calculate_EAR(eye_points, landmarks, w, h):
    points = []

    for i in eye_points:
        x = int(landmarks[i].x * w)
        y = int(landmarks[i].y * h)
        points.append((x, y))

    points = np.array(points)

    A = np.linalg.norm(points[1] - points[5])
    B = np.linalg.norm(points[2] - points[4])
    C = np.linalg.norm(points[0] - points[3])

    EAR = (A + B) / (2.0 * C)
    return EAR


# Video
cap = cv2.VideoCapture("Face_Video.mp4")

frame_counter = 0
EAR_THRESHOLD = 0.2
CLOSED_FRAMES = 5

while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    # If face detected
    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:

            # Calculate EAR
            left_EAR = calculate_EAR(LEFT_EYE, face_landmarks.landmark, w, h)
            right_EAR = calculate_EAR(RIGHT_EYE, face_landmarks.landmark, w, h)
            EAR = (left_EAR + right_EAR) / 2.0

            # EAR logic
            if EAR < EAR_THRESHOLD:
                frame_counter += 1
            else:
                frame_counter = 0

            # Color decision
            if frame_counter >= CLOSED_FRAMES:
                color = (0, 0, 255)  # Red
            else:
                color = (0, 255, 0)  # Green

            # Display EAR
            cv2.putText(frame, f"EAR: {EAR:.2f}", (30, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

    cv2.imshow("EAR Only", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()