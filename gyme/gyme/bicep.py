import cv2
import mediapipe as mp
import numpy as np
import time
import pyttsx3
import threading
import queue

# ================= CONFIG =================
TARGET_REPS = 10
TOTAL_SETS = 3
REST_TIME = 20  # seconds

# ================= VOICE =================
engine = pyttsx3.init()
engine.setProperty('rate', 170)

speech_queue = queue.Queue()
last_speech_time = 0
last_message = ""

def speech_worker():
    while True:
        text = speech_queue.get()
        if text is None:
            break
        engine.say(text)
        engine.runAndWait()

threading.Thread(target=speech_worker, daemon=True).start()

def speak(msg, cooldown=1.2):
    global last_speech_time, last_message
    t = time.time()
    if msg != last_message and t - last_speech_time > cooldown:
        speech_queue.put(msg)
        last_speech_time = t
        last_message = msg


# ================= ANGLE =================
def calc_angle(a,b,c):
    a=np.array(a); b=np.array(b); c=np.array(c)
    ba=a-b; bc=c-b
    cos=np.dot(ba,bc)/(np.linalg.norm(ba)*np.linalg.norm(bc))
    return int(np.degrees(np.arccos(np.clip(cos,-1,1))))


# ================= MEDIAPIPE =================
mp_drawing=mp.solutions.drawing_utils
mp_pose=mp.solutions.pose

cap=cv2.VideoCapture(0)
cap.set(3,1280); cap.set(4,720)

counter=0
stage="idle"
rep_start_time=None
max_angle=0
min_angle=180

current_set = 1
workout_started = False
resting = False
rest_start = None

shoulder_baseline=None

# ================= COUNTDOWN =================
def voice_countdown():
    speak("Get ready")
    for i in range(5,0,-1):
        speak(str(i),0.3)
        time.sleep(1)
    speak("Go")

# ================= BUTTON =================
BUTTON_POS = (450, 200, 400, 150) # x,y,w,h

def draw_start_button(frame):
    x,y,w,h = BUTTON_POS
    cv2.rectangle(frame,(x,y),(x+w,y+h),(0,255,0),-1)
    cv2.putText(frame,"START WORKOUT",(x+40,y+90),
                cv2.FONT_HERSHEY_SIMPLEX,1.4,(0,0,0),4)

def inside_button(x,y):
    bx,by,bw,bh = BUTTON_POS
    return bx < x < bx+bw and by < y < by+bh


# ================= MAIN =================
with mp_pose.Pose(
    model_complexity=2,
    min_detection_confidence=0.75,
    min_tracking_confidence=0.75) as pose:

    while True:
        ret,frame=cap.read()
        if not ret: break
        frame=cv2.flip(frame,1)
        rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
        results=pose.process(rgb)

        # ---------- WORKOUT NOT STARTED ----------
        if not workout_started:
            draw_start_button(frame)
            cv2.putText(frame,"Bicep Curl AI Trainer",
                        (380,120),cv2.FONT_HERSHEY_SIMPLEX,
                        1.5,(255,255,255),4)
            cv2.imshow("PRO AI Trainer",frame)

            key=cv2.waitKey(10)
            if key==ord('q'): break

            # Mouse click detection
            def mouse_click(event,x,y,flags,param):
                global workout_started
                if event==cv2.EVENT_LBUTTONDOWN and inside_button(x,y):
                    workout_started=True
                    threading.Thread(target=voice_countdown).start()

            cv2.setMouseCallback("PRO AI Trainer",mouse_click)
            continue


        # ---------- REST MODE ----------
        if resting:
            elapsed = time.time() - rest_start
            remaining = int(REST_TIME - elapsed)

            cv2.putText(frame,f"Rest {remaining} seconds",
                        (430,200),cv2.FONT_HERSHEY_SIMPLEX,
                        1.6,(0,255,255),4)

            if remaining <= 0:
                resting = False
                counter = 0
                stage = "idle"
                threading.Thread(target=voice_countdown).start()

            cv2.imshow("PRO AI Trainer",frame)
            if cv2.waitKey(10)&0xFF==ord('q'): break
            continue


        # ---------- ACTIVE WORKOUT ----------
        if results.pose_landmarks:
            lm=results.pose_landmarks.landmark

            shoulder=[lm[mp_pose.PoseLandmark.RIGHT_SHOULDER].x,
                      lm[mp_pose.PoseLandmark.RIGHT_SHOULDER].y]
            elbow=[lm[mp_pose.PoseLandmark.RIGHT_ELBOW].x,
                   lm[mp_pose.PoseLandmark.RIGHT_ELBOW].y]
            wrist=[lm[mp_pose.PoseLandmark.RIGHT_WRIST].x,
                   lm[mp_pose.PoseLandmark.RIGHT_WRIST].y]
            hip=[lm[mp_pose.PoseLandmark.RIGHT_HIP].x,
                 lm[mp_pose.PoseLandmark.RIGHT_HIP].y]

            angle=calc_angle(shoulder,elbow,wrist)

            if shoulder_baseline is None:
                shoulder_baseline = shoulder[1]

            shoulder_move = abs(shoulder[1]-shoulder_baseline)

            max_angle=max(max_angle,angle)
            min_angle=min(min_angle,angle)

            # ---------- REP LOGIC ----------
            if angle > 165 and stage!="down":
                stage="down"
                rep_start_time=time.time()
                max_angle=0
                min_angle=180
                speak("Good. Start your curl")

            elif angle < 40 and stage=="down":
                stage="up"
                counter+=1
                rep_time=time.time()-rep_start_time
                quality=10

                if max_angle<155:
                    quality-=3; speak("Fully extend next time",1)
                if min_angle>45:
                    quality-=3; speak("Curl higher",1)
                if rep_time<0.6:
                    quality-=3; speak("Too fast. No momentum",1)
                if shoulder_move>0.04:
                    quality-=2; speak("Stop swinging shoulder",1)

                speak(f"Rep {counter} complete")

                if counter>=TARGET_REPS:
                    speak(f"Set {current_set} complete")
                    if current_set < TOTAL_SETS:
                        speak(f"Rest {REST_TIME} seconds")
                        resting=True
                        rest_start=time.time()
                        current_set += 1
                    else:
                        speak("Workout complete. Amazing job")
                        workout_started=False

            cv2.putText(frame,f"Set: {current_set}/{TOTAL_SETS}",
                        (50,80),cv2.FONT_HERSHEY_SIMPLEX,
                        1,(255,255,0),3)

            cv2.putText(frame,f"Reps: {counter}/{TARGET_REPS}",
                        (50,150),cv2.FONT_HERSHEY_SIMPLEX,
                        1.7,(0,255,0),4)

            mp_drawing.draw_landmarks(frame,results.pose_landmarks,
                                      mp_pose.POSE_CONNECTIONS)

        cv2.imshow("PRO AI Trainer",frame)
        if cv2.waitKey(10)&0xFF==ord('q'): break


speech_queue.put(None)
cap.release()
cv2.destroyAllWindows()
