import cv2
import mediapipe as mp
import numpy as np
import time
import random

mp_pose = mp.solutions.pose

cap = cv2.VideoCapture(0)
cap.set(3,1280)
cap.set(4,720)

player_health = 100
enemy_health = 100
round_num = 1
max_rounds = 3

last_punch_time = 0
cooldown = 0.4  # seconds between punches

enemy_hit_flash = 0
score = 0

font = cv2.FONT_HERSHEY_SIMPLEX

def draw_health_bar(frame, x, y, health, color):
    cv2.rectangle(frame,(x,y),(x+300,y+30),(255,255,255),2)
    cv2.rectangle(frame,(x,y),(x+int(3*health),y+30),color,-1)

with mp_pose.Pose(
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7) as pose:

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame,1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(rgb)

        h,w,_ = frame.shape

        # Enemy sprite area
        enemy_x, enemy_y = int(w*0.65), int(h*0.4)

        # Enemy Draw
        enemy_color = (0,0,255)
        if enemy_hit_flash > 0:
            enemy_color = (0,255,255)
            enemy_hit_flash -= 1
        
        cv2.rectangle(frame,(enemy_x-120,enemy_y-180),(enemy_x+120,enemy_y+180),enemy_color,5)

        cv2.putText(frame,"ENEMY",(enemy_x-70,enemy_y-200),font,1,(0,255,255),3)

        draw_health_bar(frame, 850, 50, enemy_health, (0,0,255))
        draw_health_bar(frame, 100, 50, player_health, (0,255,0))

        cv2.putText(frame,f"Round: {round_num}",(500,70),font,1.4,(255,255,255),3)
        cv2.putText(frame,f"Score: {score}",(500,120),font,1.3,(0,255,0),3)

        if results.pose_landmarks:
            lm = results.pose_landmarks.landmark
            
            right_hand = lm[mp_pose.PoseLandmark.RIGHT_WRIST]
            left_hand = lm[mp_pose.PoseLandmark.LEFT_WRIST]
            nose = lm[mp_pose.PoseLandmark.NOSE]

            right_pos = (int(right_hand.x*w), int(right_hand.y*h))
            left_pos = (int(left_hand.x*w), int(left_hand.y*h))

            cv2.circle(frame,right_pos,15,(0,255,0),-1)
            cv2.circle(frame,left_pos,15,(255,0,0),-1)

            # ---------- Punch Detection ----------
            now = time.time()

            def detect_punch(hand):
                global enemy_health, enemy_hit_flash, score, last_punch_time
                if now - last_punch_time < cooldown:
                    return False
                
                if hand.x > 0.55: # punch forward threshold
                    distance = abs(hand.y - nose.y)
                    if distance < 0.2:  # straight punch
                        enemy_health -= random.randint(8,15)
                        score += 10
                        enemy_hit_flash = 5
                        last_punch_time = now
                        return True
                return False

            punch1 = detect_punch(right_hand)
            punch2 = detect_punch(left_hand)

            if punch1 or punch2:
                cv2.putText(frame,"HIT!",(enemy_x-40,enemy_y),font,2,(0,255,255),4)

        # ---------- Round / Win Logic ----------
        if enemy_health <= 0:
            round_num += 1
            enemy_health = 100
            score += 100

            if round_num > max_rounds:
                cv2.putText(frame,"YOU WON THE MATCH!",(300,300),font,2,(0,255,0),5)
                cv2.imshow("BOXING GAME",frame)
                cv2.waitKey(3000)
                break

        # (Player health + enemy attack coming next upgrade)

        cv2.imshow("BOXING GAME", frame)

        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
