# -*- coding: utf-8 -*-
"""
Created on Sun Mar 22 14:04:56 2026

@author: Sangale
"""

"""
COMPLETE DMS
"""

import cv2              # OpenCV for video processing
import mediapipe as mp # MediaPipe for face landmarks
import numpy as np     # For math operations
import time            # For time-based calculations

# -------------------- GROUND TRUTH FUNCTION --------------------
# Returns actual state based on time (in seconds)

def get_ground_truth(t):

    if 0 <= t < 13:
        return "Alert"
    elif 13 <= t < 25:
        return "Alert"
    elif 25 <= t < 40:
        return "Distracted"
    elif 40 <= t < 53:
        return "Distracted"
    elif 53 <= t < 65:
        return "Distracted"
    elif 65 <= t < 70:
        return "Alert"
    elif 70 <= t < 75:
        return "Distracted"
    elif 75 <= t < 77:
        return "Alert"
    elif 77 <= t < 88:
        return "Distracted"
    elif 88 <= t < 90:
        return "Ignore"   # skip this part
    elif 90 <= t < 100:
        return "Alert"
    elif 100 <= t < 112:
        return "Distracted"
    else:
        return "Ignore"

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

# -------------------- INITIALIZATION --------------------

# Load MediaPipe Face Mesh (gives 468 facial landmarks)
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True)  # needed for iris

# Eye landmark indices (6 points per eye for EAR calculation)
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

# Single points for head tilt (outer eye corners)
LEFT_EYE_POINT = 33
RIGHT_EYE_POINT = 263

# -------------------- IRIS (GAZE) SETUP --------------------

# Eye corners for gaze
RIGHT_EYE_INNER = 133
RIGHT_EYE_OUTER = 33

LEFT_EYE_INNER = 263
LEFT_EYE_OUTER = 362

# Iris points (4 per eye)
LEFT_IRIS = [474, 475, 476, 477]
RIGHT_IRIS = [469, 470, 471, 472]

# Gaze tracking
gaze_counter = 0
GAZE_THRESHOLD_FRAMES = 60  # ~2 sec

# -------------------- THRESHOLDS --------------------

EAR_THRESHOLD = 0.25
CLOSED_FRAMES = 2
Tilt_THRESHOLD = 45
Eye_closed_THRESHOLD = 30

# -------------------- COUNTERS --------------------

blink_count = 0
frame_counter = 0
tilt_counter = 0
eye_closed_counter = 0
TP = 0   # Correct distracted detection - True Positive
TN = 0   # Correct alert detection - True Negative
FP = 0   # False alarm - False Postive
FN = 0   # Missed distraction - False Negative
frame_id = 0   # Track frame number

# -------------------- BLINK RATE WINDOW --------------------

window_start_time = time.time()
window_blink_count = 0
blink_rate_5s = 0

# -------------------- FAST BLINK DETECTION --------------------

last_blink_time = None
fast_blink_counter = 0
FAST_BLINK_THRESHOLD = 1.5
CONSECUTIVE_LIMIT = 2

# -------------------- VIDEO INPUT --------------------

cap = cv2.VideoCapture("DMS_Test.mp4")

# -------------------- FUNCTIONS --------------------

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

    return (A + B) / (2.0 * C)


# Iris center function
def get_iris_center(landmarks, iris_indices, w, h):
    points = []
    for i in iris_indices:
        x = int(landmarks[i].x * w)
        y = int(landmarks[i].y * h)
        points.append((x, y))

    points = np.array(points)
    center = np.mean(points, axis=0)

    return int(center[0]), int(center[1])


# -------------------- MAIN LOOP --------------------

while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape

    # -------------------- HAAR FACE DETECTION --------------------
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.25,
        minNeighbors=5,
        minSize=(50, 50),
    )

    # -------------------- SELECT MAIN FACE --------------------
    if len(faces) > 0:
        (x, y, w_face, h_face) = max(faces, key=lambda f: f[2]*f[3])
        face_roi = frame[y:y+h_face, x:x+w_face]

        cv2.rectangle(frame, (x, y), (x+w_face, y+h_face), (255, 0, 0), 2)

        rgb = cv2.cvtColor(face_roi, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb)
    else:
        results = None
        cv2.putText(frame, f"No Face Detected", (20,320),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    #state = "Normal"

    if results and results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:

            # -------------------- EAR --------------------
            left_EAR = calculate_EAR(LEFT_EYE, face_landmarks.landmark, w_face, h_face)
            right_EAR = calculate_EAR(RIGHT_EYE, face_landmarks.landmark, w_face, h_face)
            EAR = (left_EAR + right_EAR) / 2.0

            # -------------------- BLINK --------------------
            if EAR < EAR_THRESHOLD:
                frame_counter += 1
            else:
                if frame_counter >= CLOSED_FRAMES:
                    blink_count += 1
                    window_blink_count += 1

                    current_time = time.time()

                    if last_blink_time is not None:
                        gap = current_time - last_blink_time
                        if gap < FAST_BLINK_THRESHOLD:
                            fast_blink_counter += 1
                        else:
                            fast_blink_counter = 0

                    last_blink_time = current_time

                frame_counter = 0

            # -------------------- BLINK RATE --------------------
            current_time = time.time()
            window_elapsed = current_time - window_start_time

            if window_elapsed >= 5:
                blink_rate_5s = (window_blink_count / window_elapsed) * 60
                window_blink_count = 0
                window_start_time = current_time

            # -------------------- HEAD TILT --------------------
            left_eye = face_landmarks.landmark[LEFT_EYE_POINT]
            right_eye = face_landmarks.landmark[RIGHT_EYE_POINT]

            left_x, left_y = int(left_eye.x * w_face), int(left_eye.y * h_face)
            right_x, right_y = int(right_eye.x * w_face), int(right_eye.y * h_face)

            left_x += x; left_y += y
            right_x += x; right_y += y

            cv2.circle(frame, (left_x, left_y), 2, (0,255,0), -1)
            cv2.circle(frame, (right_x, right_y), 2, (0,255,0), -1)

            delta_y = left_y - right_y
            delta_x = left_x - right_x
            angle = np.degrees(np.arctan2(delta_y, delta_x))

            if 100 < angle < 170:
                head_state = "Tilt Left"
            elif -170 < angle < -100:
                head_state = "Tilt Right"
            else:
                head_state = "Straight"

            if head_state in ["Tilt Left", "Tilt Right"]:
                tilt_counter += 1
            else:
                tilt_counter = 0

            if EAR < EAR_THRESHOLD:
                eye_closed_counter += 1
            else:
                eye_closed_counter = 0

            # -------------------- IRIS TRACKING --------------------
            
            # ---------------- LEFT EYE ----------------
            lx_inner = int(face_landmarks.landmark[LEFT_EYE_INNER].x * w_face)
            lx_outer = int(face_landmarks.landmark[LEFT_EYE_OUTER].x * w_face)

            lx_iris, ly_iris = get_iris_center(
                face_landmarks.landmark, LEFT_IRIS, w_face, h_face
            )

            # ---------------- RIGHT EYE ----------------
            rx_inner = int(face_landmarks.landmark[RIGHT_EYE_INNER].x * w_face)
            rx_outer = int(face_landmarks.landmark[RIGHT_EYE_OUTER].x * w_face)

            rx_iris, ry_iris = get_iris_center(
                face_landmarks.landmark, RIGHT_IRIS, w_face, h_face
            )

            # ---------------- GAZE RATIO ----------------
            min_x = min(lx_inner, lx_outer)
            max_x = max(lx_inner, lx_outer)

            gaze_ratio = (lx_iris - min_x) / (max_x - min_x + 1e-6)

            # ---------------- DRAW IRIS ----------------
            lx_iris += x; ly_iris += y # ROI to main frame
            rx_iris += x; ry_iris += y
            cv2.circle(frame, (lx_iris, ly_iris), 3, (255, 0, 0), -1)
            cv2.circle(frame, (rx_iris, ry_iris), 3, (255, 0, 0), -1)

            
            if gaze_ratio < 0.4:
                gaze_state = "Looking Right"
            elif gaze_ratio > 0.65:
                gaze_state = "Looking Left"
            else:
                gaze_state = "Center"

            if gaze_state != "Center":
                gaze_counter += 1
            else:
                gaze_counter = 0

            # -------------------- FINAL STATE --------------------

            if tilt_counter > Tilt_THRESHOLD:
                state = "Distracted (Head Tilt)"
            elif gaze_counter > GAZE_THRESHOLD_FRAMES:
                state = "Distracted (Gaze)"
            elif fast_blink_counter >= CONSECUTIVE_LIMIT:
                state = "Drowsy (Frequent Blinks)"
            elif eye_closed_counter > Eye_closed_THRESHOLD:
                state = "Sleepy (Eyes Closed)"
            else:
                state = "Alert"


    # -------------------- EVALUATION --------------------

    # Get video FPS
    fps = cap.get(cv2.CAP_PROP_FPS)

    # Convert frame number → time (seconds)
    time_sec = frame_id / fps if fps > 0 else 0

    # Get actual state from ground truth
    actual = get_ground_truth(time_sec)

    # Skip ignored regions
    if actual != "Ignore":

        if state == "Alert":
            predicted = "Alert"
        else:
            predicted = "Distracted"

        if actual == "Alert":
            if predicted == "Alert":
                TN += 1
            else:
                FP += 1

        elif actual == "Distracted":
            if predicted == "Distracted":
                TP += 1
            else:
                FN += 1


    # -------------------- DISPLAY --------------------

    cv2.putText(frame, f"EAR: {EAR:.2f}", (20,40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

    cv2.putText(frame, f"Blinks: {blink_count}", (20,80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,0), 2)

    cv2.putText(frame, f"Blink Rate: {blink_rate_5s:.2f}/min", (20,120),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,0), 2)

    cv2.putText(frame, f"Tilt Angle: {angle:.2f}", (20,160),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,0), 2)

    cv2.putText(frame, f"Head: {head_state}", (20,200),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)

    cv2.putText(frame, f"Gaze: {gaze_state}", (20,280),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,0,0), 2)

    cv2.putText(frame, f"State: {state}", (20,240),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 3)


    # -------------------- SHOW FRAME --------------------

    cv2.imshow("Output", frame)

    delay = int((1000 / fps)/10) if fps > 0 else 1

    if cv2.waitKey(delay) & 0xFF == 27:
        break
cap.release()
cv2.destroyAllWindows()

    # increment frame count (IMPORTANT)
frame_id += 1

accuracy = (TP + TN) / (TP + TN + FP + FN + 1e-6)
fpr = FP / (FP + TN + 1e-6)
fnr = FN / (FN + TP + 1e-6)

print("Accuracy:", accuracy)
print("False Positive Rate:", fpr)
print("False Negative Rate:", fnr)