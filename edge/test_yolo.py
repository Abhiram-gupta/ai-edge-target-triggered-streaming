# test_yolo.py  (webcam test)
from ultralytics import YOLO
import cv2
import time

# Model (yolov8n is small & fast)
model = YOLO("yolov8n.pt")

# Choose camera index (0 is default). If your laptop has multiple cameras try 1,2...
CAM_INDEX = 0

# Optional: target frame width/height to reduce CPU
TARGET_W, TARGET_H = 640, 360

cap = cv2.VideoCapture(CAM_INDEX)
if not cap.isOpened():
    raise SystemExit(f"Cannot open camera index {CAM_INDEX}. Try a different index or check permissions.")

print("Camera opened. Press 'q' in the video window to quit.")

# Simple FPS meter
prev = time.time()
frame_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        print("Frame read failed, stopping.")
        break

    # resize for speed (optional)
    frame = cv2.resize(frame, (TARGET_W, TARGET_H))

    # Run inference (non-blocking-ish)
    results = model(frame, verbose=False)

    # Draw boxes
    annotated = results[0].plot()

    # show fps
    frame_count += 1
    if frame_count % 10 == 0:
        now = time.time()
        fps = 10 / (now - prev)
        prev = now
        cv2.putText(annotated, f"FPS: {fps:.1f}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

    cv2.imshow("YOLO Webcam Test (press q to quit)", annotated)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
