import cv2
import mediapipe as mp
import numpy as np
import csv
import json
import time
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

mp_pose = mp.solutions.pose

cap = cv2.VideoCapture(0)
cap.set(3,1280)
cap.set(4,720)

# ================= SAVE FILES =================
csv_file = open("motion_capture.csv", "w", newline="")
csv_writer = csv.writer(csv_file)

header = ["frame","time"]
for i in range(33):
    header += [f"lm_{i}_x",f"lm_{i}_y",f"lm_{i}_z"]
csv_writer.writerow(header)

json_data = []

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
video_writer = cv2.VideoWriter("camera_recording.mp4", fourcc, 20.0, (1280,720))

# ---------- 3D Skeleton Figure ----------
plt.ion()
fig = plt.figure(figsize=(8,6), dpi=100)
ax = fig.add_subplot(111, projection="3d")

skeleton_writer = None

frame_id = 0
start = time.time()

with mp_pose.Pose(
    model_complexity=2,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6) as pose:

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame = cv2.flip(frame,1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(rgb)

        # Save camera video
        video_writer.write(frame)
        cv2.imshow("Camera", frame)

        if results.pose_landmarks:

            lm = results.pose_landmarks.landmark

            xs = np.array([p.x for p in lm])
            ys = -np.array([p.y for p in lm])
            zs = np.array([p.z for p in lm])

            # -------- SAVE CSV --------
            row = [frame_id, round(time.time()-start,3)]
            for p in lm:
                row += [p.x,p.y,p.z]
            csv_writer.writerow(row)

            # -------- SAVE JSON --------
            json_data.append({
                "frame":frame_id,
                "time":round(time.time()-start,3),
                "points":[{"x":p.x,"y":p.y,"z":p.z} for p in lm]
            })

            # -------- 3D Skeleton --------
            ax.clear()

            ax.scatter(xs,ys,zs,c="cyan",s=20)

            for c in mp_pose.POSE_CONNECTIONS:
                xline=[lm[c[0]].x,lm[c[1]].x]
                yline=[-lm[c[0]].y,-lm[c[1]].y]
                zline=[lm[c[0]].z,lm[c[1]].z]
                ax.plot(xline,yline,zline,c="yellow")

            ax.set_xlim(0,1)
            ax.set_ylim(-1,0)
            ax.set_zlim(-1,1)
            ax.set_title("3D Motion Capture")

            fig.canvas.draw()

            # ---------- SAFE BUFFER (NO RESHAPE ERRORS) ----------
            rgba = np.asarray(fig.canvas.renderer.buffer_rgba())  # TRUE SHAPE
            img = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)

            h, w, _ = img.shape

            # Create skeleton writer once
            if skeleton_writer is None:
                skeleton_writer = cv2.VideoWriter(
                    "skeleton_recording.mp4",
                    fourcc,
                    20.0,
                    (w, h)
                )

            skeleton_writer.write(img)
            plt.pause(0.001)

        frame_id += 1

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

# ===== CLOSE EVERYTHING =====
csv_file.close()

with open("motion_capture.json","w") as f:
    json.dump(json_data,f,indent=2)

cap.release()
video_writer.release()
skeleton_writer.release()
cv2.destroyAllWindows()
plt.close()
