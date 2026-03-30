------------------------------------------------------------------

Driver Monitoring System (DMS) using Computer Vision

------------------------------------------------------------------

Surabhi Santosh Sangale

712595022

B16 - COEP-ARAI

Dt. 23.03.2026

------------------------------------------------------------------

This project implements a Driver Monitoring System (DMS) using 
video-based analysis to detect driver alertness, drowsiness, and 
distraction in real time.

The system processes a video feed of the driver’s face and extracts 
key behavioral features such as eye blinks and head movements to 
classify the driver state.

------------------------------------------------------------------

Method ----------------------------------------------------------

The system is developed using Python with OpenCV and MediaPipe 
for face detection and landmark extraction.

The complete pipeline consists of:

1. Video Input  
   A recorded face video is used as input for processing.

2. Face Detection  
   The system detects the driver’s face in each frame.

3. Landmark Detection  
   Facial landmarks are extracted using MediaPipe Face Mesh.

4. Feature Extraction  
   The following features are computed:
   • Eye Aspect Ratio (EAR) for blink detection  
   • Blink count and blink rate (5-second window)  
   • Head tilt angle using eye coordinates  

5. Decision Logic  
   The driver state is classified based on thresholds:
   • High blink rate → Drowsy  
   • Eyes closed for longer duration → Sleep  
   • Large head tilt → Distracted  
   • Otherwise → Alert  

6. Output  
   The system displays:
   • EAR value  
   • Blink count  
   • Blink rate  
   • Head tilt angle  
   • Driver state (Alert / Drowsy / Distracted / Sleep)  

------------------------------------------------------------------

Testing & Validation --------------------------------------------

A structured validation video (1 min 30 sec) was created to test 
different driver conditions, including:

• Normal driving (baseline)  
• Slow and fast blinking  
• Prolonged eye closure  
• Gradual and sudden head tilts  
• Looking away (distraction)  
• Face occlusion (mask test)  
• Multiple faces in frame  

This ensures evaluation of both system accuracy and robustness.

Videos for testing and validation are available at:
https://drive.google.com/drive/folders/1f8WAf4-g5QTnYp9irZ8tzfuBt1cxGWIz?usp=sharing

------------------------------------------------------------------

Repository Contents ---------------------------------------------

• Main DMS implementation code  
• Individual modules:
  - Face detection  
  - EAR (blink detection)  
  - Head tilt detection  
• Supporting scripts and experiments  

------------------------------------------------------------------

Tools Used ------------------------------------------------------

• Python  
• OpenCV  
• MediaPipe  
• NumPy  

------------------------------------------------------------------

Notes -----------------------------------------------------------

• Threshold values are tuned based on the test video  
• System performance depends on lighting and camera quality  
• Further improvements can include yawning detection, gaze tracking, 
  and machine learning-based classification  

------------------------------------------------------------------