import cv2
import dlib
import numpy as np
from scipy.spatial import distance
import time
import threading
import json
import os
from playsound import playsound

# -----------------------------
# LOAD MODELS
# -----------------------------
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")

LEFT_EYE = list(range(42, 48))
RIGHT_EYE = list(range(36, 42))

# -----------------------------
# USER PROFILE FILE
# -----------------------------
PROFILE_FILE = "user_profiles.json"

if not os.path.exists(PROFILE_FILE):
    with open(PROFILE_FILE, "w") as f:
        json.dump({}, f)

with open(PROFILE_FILE, "r") as f:
    user_profiles = json.load(f)

# -----------------------------
# ENTER DRIVER NAME
# -----------------------------
current_user = input("Enter Driver Name: ")

if current_user not in user_profiles:
    user_profiles[current_user] = {}

adaptive_threshold = 0.25  # temporary before calibration

# -----------------------------
# EAR FUNCTION
# -----------------------------
def eye_aspect_ratio(eye):
    A = distance.euclidean(eye[1], eye[5])
    B = distance.euclidean(eye[2], eye[4])
    C = distance.euclidean(eye[0], eye[3])
    return (A + B) / (2.0 * C)

# -----------------------------
# PLAY ALARM FUNCTION
# -----------------------------
def play_alarm():
    playsound("alarm.wav")

# -----------------------------
# START CAMERA (FAST MODE)
# -----------------------------
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

calibration_start = time.time()
calibration_duration = 20  # seconds
calibration_ears = []

FRAME_CHECK = 20   # ≈ 1 second (if ~20 FPS)
frame_count = 0
alarm_on = False

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (640, 480))
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detector(gray)

    for face in faces:
        landmarks = predictor(gray, face)
        landmarks = np.array([(landmarks.part(n).x, landmarks.part(n).y) for n in range(68)])

        left_eye = landmarks[LEFT_EYE]
        right_eye = landmarks[RIGHT_EYE]

        left_EAR = eye_aspect_ratio(left_eye)
        right_EAR = eye_aspect_ratio(right_eye)
        avg_EAR = (left_EAR + right_EAR) / 2.0

        cv2.polylines(frame, [left_eye], True, (0, 255, 0), 1)
        cv2.polylines(frame, [right_eye], True, (0, 255, 0), 1)

        # -----------------------------
        # CALIBRATION PHASE
        # -----------------------------
        if time.time() - calibration_start < calibration_duration:
            calibration_ears.append(avg_EAR)
            cv2.putText(frame, "Calibrating...", (50, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
        else:
            if adaptive_threshold == 0.25:
                mean_ear = np.mean(calibration_ears)

                # FINAL RECOMMENDED SETTING
                adaptive_threshold = mean_ear * 0.75

                user_profiles[current_user]["threshold"] = adaptive_threshold
                with open(PROFILE_FILE, "w") as f:
                    json.dump(user_profiles, f)

                print("Personalized Threshold Set:", adaptive_threshold)

        # -----------------------------
        # DISPLAY VALUES (BLACK COLOR)
        # -----------------------------
        cv2.putText(frame, f"EAR: {round(avg_EAR,3)}", (30, 450),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)

        cv2.putText(frame, f"Threshold: {round(adaptive_threshold,3)}", (30, 420),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)

        # -----------------------------
        # DROWSINESS LOGIC
        # -----------------------------
        if avg_EAR < adaptive_threshold:
            frame_count += 1

            # FATIGUE RISK (~0.5 sec)
            if 10 <= frame_count < FRAME_CHECK:
                cv2.putText(frame, "FATIGUE RISK!", (100, 150),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

                if not alarm_on:
                    alarm_on = True
                    threading.Thread(target=play_alarm).start()

            # FULL DROWSINESS (~1 sec)
            if frame_count >= FRAME_CHECK:
                cv2.putText(frame, "DROWSINESS ALERT!", (100, 100),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)


                if not alarm_on:
                    alarm_on = True
                    threading.Thread(target=play_alarm).start()

        else:
            frame_count = 0
            alarm_on = False

    cv2.imshow("Intelligent Driver Monitoring System", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
