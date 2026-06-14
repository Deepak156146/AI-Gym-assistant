import cv2
import mediapipe as mp

from mediapipe.python.solutions import pose
from mediapipe.python.solutions import drawing_utils as mp_drawing

cap = cv2.VideoCapture(0)

with pose.Pose(
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
) as p:

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = p.process(rgb)

        if results.pose_landmarks:
            mp_drawing.draw_landmarks(
                frame,
                results.pose_landmarks,
                pose.POSE_CONNECTIONS
            )

        cv2.imshow("Live Pose Detection", frame)

        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
