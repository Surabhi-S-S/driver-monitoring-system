# -*- coding: utf-8 -*-
"""
Created on Sun Mar 22 00:52:35 2026

@author: Sangale
"""

import cv2  # Import OpenCV library for video/image processing

# Create a VideoCapture object to read the video file
cap = cv2.VideoCapture("Face_Video.mp4")

if not cap.isOpened():
    print("Error: Cannot open video")
    exit()

# Run an infinite loop to read frames continuously
while True:
    # Read one frame from the video
    ret, frame = cap.read()
    
    # ret = True if frame is read correctly
    # ret = False if video ends or file not opened
    if not ret:
        break  # Exit loop if no frame is returned
    
    # Display the current frame in a window named "Video"
    cv2.imshow("Video", frame)
    
    # Wait for 1 millisecond for a key press
    # 27 is ASCII value of ESC key
    if cv2.waitKey(1) & 0xFF == 27:
        break  # Exit loop if ESC is pressed

# Release the video capture object (free memory/resources)
cap.release()

# Close all OpenCV windows
cv2.destroyAllWindows()