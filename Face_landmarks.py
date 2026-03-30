# -*- coding: utf-8 -*-
"""
Created on Sun Mar 22 01:33:11 2026

@author: Sangale
"""

import cv2  # OpenCV for video processing
import mediapipe as mp  # MediaPipe for advanced face tracking

# Load MediaPipe Face Mesh module (gives 468 facial landmarks)
mp_face_mesh = mp.solutions.face_mesh

# Initialize the face mesh model
# This model detects face and gives detailed landmark points
face_mesh = mp_face_mesh.FaceMesh()

# Open the video file
cap = cv2.VideoCapture("Face_Video.mp4")

# Loop through video frames
while True:
    # Read one frame
    ret, frame = cap.read()
    
    # Stop if video ends or frame not read
    if not ret:
        break

    # Convert frame from BGR (OpenCV format) → RGB (MediaPipe needs RGB)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Process the frame to detect face landmarks
    results = face_mesh.process(rgb)

    # Check if any face is detected
    if results.multi_face_landmarks:
        
        # Loop through each detected face (usually 1 for DMS)
        for face_landmarks in results.multi_face_landmarks:
            
            # Loop through all 468 landmark points of the face
            for lm in face_landmarks.landmark:
                
                # Get frame height and width
                h, w, _ = frame.shape
                
                # Convert normalized coordinates (0–1) → pixel coordinates
                x, y = int(lm.x * w), int(lm.y * h)
                
                # Draw a small green dot at each landmark point
                cv2.circle(frame, (x, y), 1, (0, 255, 0), -1)

    # Show the frame with landmarks drawn
    cv2.imshow("Landmarks", frame)

    # Wait 1 ms and check for ESC key press (27)
    if cv2.waitKey(1) & 0xFF == 27:
        break

# Release video and close windows
cap.release()
cv2.destroyAllWindows()