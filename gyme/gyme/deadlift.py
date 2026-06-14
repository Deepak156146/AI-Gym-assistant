import cv2
import mediapipe as mp
import numpy as np

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

def calc_angle(a, b, c):
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)

    ba = a - b
    bc = c - b

    cosine = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
    angle = np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))
    return int(angle)

cap = cv2.VideoCapture(0)
cap.set(3, 1280)
cap.set(4, 720)

counter = 0
stage = "up"

with mp_pose.Pose(model_complexity=2,
                  min_detection_confidence=0.6,
                  min_tracking_confidence=0.6) as pose:

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(rgb)

        if results.pose_landmarks:

            lm = results.pose_landmarks.landmark

            shoulder = [lm[mp_pose.PoseLandmark.RIGHT_SHOULDER].x,
                        lm[mp_pose.PoseLandmark.RIGHT_SHOULDER].y]

            hip = [lm[mp_pose.PoseLandmark.RIGHT_HIP].x,
                   lm[mp_pose.PoseLandmark.RIGHT_HIP].y]

            knee = [lm[mp_pose.PoseLandmark.RIGHT_KNEE].x,
                    lm[mp_pose.PoseLandmark.RIGHT_KNEE].y]

            ankle = [lm[mp_pose.PoseLandmark.RIGHT_ANKLE].x,
                     lm[mp_pose.PoseLandmark.RIGHT_ANKLE].y]

            back_angle = calc_angle(shoulder, hip, knee)
            torso_angle = calc_angle(shoulder, hip, ankle)
            knee_angle = calc_angle(hip, knee, ankle)

            # Display
            cv2.putText(frame, f"Back: {back_angle}",
                        (50,50), cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)

            cv2.putText(frame, f"Torso: {torso_angle}",
                        (50,100), cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,255),2)

            cv2.putText(frame, f"Knee: {knee_angle}",
                        (50,150), cv2.FONT_HERSHEY_SIMPLEX,1,(255,255,0),2)

            # ------------ FORM CHECKS ---------------
            back_straight = back_angle > 165
            knees_ok = knee_angle > 140
            hinge_reached = torso_angle < 135  # bend threshold

            form_good = back_straight and knees_ok

            if hinge_reached and stage == "up" and form_good:
                stage = "down"

            if torso_angle > 160 and stage == "down" and form_good:
                stage = "up"
                counter += 1

            # Rep counter display
            color = (0,255,0) if form_good else (0,0,255)
            cv2.putText(frame, f"Reps: {counter}",
                        (50,220), cv2.FONT_HERSHEY_SIMPLEX,1.2,color,3)

            if not back_straight:
                cv2.putText(frame, "Keep BACK STRAIGHT!",
                            (400,80), cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,255),3)

            if not knees_ok:
                cv2.putText(frame, "Don't bend knees too much!",
                            (400,130), cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,255),3)

            mp_drawing.draw_landmarks(
                frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

        cv2.imshow("Deadlift Trainer", frame)

        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
