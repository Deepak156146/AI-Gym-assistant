import cv2
import mediapipe as mp
import time

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1,
                       min_detection_confidence=0.7,
                       min_tracking_confidence=0.7)

cap = cv2.VideoCapture(0)
cap.set(3,1280)
cap.set(4,720)

keyboard = [
    ["Q","W","E","R","T","Y","U","I","O","P"],
    ["A","S","D","F","G","H","J","K","L"],
    ["Z","X","C","V","B","N","M","<","SPACE"]
]

key_boxes = []
typed_text = ""
last_key = None
last_time = 0
press_delay = 0.4  # seconds

def draw_keyboard(frame):
    global key_boxes
    key_boxes = []
    x_start = 150
    y_start = 300
    box_w = 90
    box_h = 90
    gap = 10

    for row_idx,row in enumerate(keyboard):
        for col_idx, key in enumerate(row):
            x = x_start + col_idx*(box_w+gap) - (row_idx*40)
            y = y_start + row_idx*(box_h+gap)

            cv2.rectangle(frame,(x,y),(x+box_w,y+box_h),(255,255,255),2)
            cv2.putText(frame,key,(x+20,y+60),
                        cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,255),3)

            key_boxes.append((key,x,y,x+box_w,y+box_h))

    return frame

while True:
    ret, frame = cap.read()
    if not ret: break

    frame = cv2.flip(frame,1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    draw_keyboard(frame)

    # text box
    cv2.rectangle(frame,(100,100),(1180,200),(0,0,0),-1)
    cv2.putText(frame,typed_text,(120,170),
                cv2.FONT_HERSHEY_SIMPLEX,2,(0,255,0),4)

    if results.multi_hand_landmarks:
        for hand in results.multi_hand_landmarks:
            lm = hand.landmark
            h,w,_ = frame.shape
            x = int(lm[8].x*w)    # index fingertip
            y = int(lm[8].y*h)

            cv2.circle(frame,(x,y),12,(0,255,0),-1)

            for key,kx,ky,kx2,ky2 in key_boxes:
                if kx < x < kx2 and ky < y < ky2:
                    cv2.rectangle(frame,(kx,ky),(kx2,ky2),(0,255,0),-1)
                    cv2.putText(frame,key,(kx+20,ky+60),
                                cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,0),3)

                    now = time.time()
                    if (key != last_key) or (now-last_time > press_delay):
                        last_key = key
                        last_time = now

                        if key == "SPACE":
                            typed_text += " "
                        elif key == "<":
                            typed_text = typed_text[:-1]
                        else:
                            typed_text += key

    cv2.imshow("AIR KEYBOARD", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
