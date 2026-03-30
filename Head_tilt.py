# -*- coding: utf-8 -*-
"""
Created on Sun Mar 22 02:25:43 2026

@author: Sangale
"""

import cv2
import mediapipe as mp
import numpy as np

# Initialize mediapipe face mesh
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh()

# Landmark indices for eyes (outer corners)
LEFT_EYE_POINT = 33
RIGHT_EYE_POINT = 263

# Open video
cap = cv2.VideoCapture("Face_Video.mp4")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Get frame size
    h, w, _ = frame.shape

    # Convert to RGB (mediapipe needs RGB)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Process frame to get landmarks
    results = face_mesh.process(rgb)

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:

            # Get left eye coordinates
            left_eye = face_landmarks.landmark[LEFT_EYE_POINT]
            left_x = int(left_eye.x * w)
            left_y = int(left_eye.y * h)

            # Get right eye coordinates
            right_eye = face_landmarks.landmark[RIGHT_EYE_POINT]
            right_x = int(right_eye.x * w)
            right_y = int(right_eye.y * h)

            # Draw points on eyes (for visualization)
            cv2.circle(frame, (left_x, left_y), 5, (0,255,0), -1)
            cv2.circle(frame, (right_x, right_y), 5, (0,255,0), -1)

            # Calculate difference in vertical position (Y difference)
            # If head is straight → both eyes at same height → difference ~ 0
            # If tilted → difference increases
            delta_y = left_y - right_y

            # Calculate angle using arctangent
            # This gives tilt angle in degrees
            delta_x = left_x - right_x
            angle = np.degrees(np.arctan2(delta_y, delta_x))

            # Display angle
            cv2.putText(frame, f"Tilt Angle: {angle:.2f}", (30,50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255), 2)

            # Decision logic (simple threshold)
            if 100 < angle < 170:
                state = "Head Tilted Left"
            elif -165 < angle < -180:
                state = "Head Tilted Right"
            else:
                state = "Head Straight"

            # Display state
            cv2.putText(frame, state, (30,100),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)

    # Show output
    cv2.imshow("Head Tilt Detection", frame)

    # Press ESC to exit
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()