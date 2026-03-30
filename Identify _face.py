# -*- coding: utf-8 -*-
"""
Created on Sun Mar 22 01:08:55 2026

@author: Sangale
"""

import cv2  # Import OpenCV library

# Load pre-trained Haar Cascade model for face detection
# This XML file contains data for detecting frontal faces
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

# Open the video file
cap = cv2.VideoCapture("Face_Video.mp4")

# Loop through video frame-by-frame
while True:
    # Read one frame from video
    ret, frame = cap.read()
    
    # If frame not read properly (end of video or error), stop
    if not ret:
        break
    
    # Convert frame to grayscale
    # Face detection works faster and better on grayscale images
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # Detect faces in the frame
    # 1.3 = scale factor (how much image size is reduced each step)
    # 5 = minimum neighbors (higher = fewer false detections)
    
    #faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    faces = face_cascade.detectMultiScale(
    gray,
    scaleFactor=1.3,
    minNeighbors=5,
    minSize=(50, 50),   # ignore tiny faces
)

    # Loop through all detected faces
    for (x, y, w, h) in faces:
        # Draw rectangle around face
        # (x, y) = top-left corner
        # (x+w, y+h) = bottom-right corner
        # (255,0,0) = blue color in BGR
        # 2 = thickness of rectangle
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)

    # Show the output frame with detected faces
    cv2.imshow("Face Detection", frame)

    # Wait 1 ms and check if ESC key (27) is pressed
    if cv2.waitKey(1) & 0xFF == 27:
        break  # Exit loop if ESC pressed

# Release video capture (free memory/resources)
cap.release()

# Close all OpenCV windows
cv2.destroyAllWindows()