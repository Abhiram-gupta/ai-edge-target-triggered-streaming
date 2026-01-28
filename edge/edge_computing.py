"""
Edge AI Event Filtering System
Author: Abhiram

Concept:
- Camera (drone/webcam) always ON
- Vision always ON
- Cloud streaming ONLY when target person is detected

This simulates:
Drone → Edge AI → Conditional Cloud Streaming
"""

import cv2
import json
import uuid
import os
import time
from datetime import datetime
from ultralytics import YOLO
from edge.face_matcher import FaceMatcher

# ================= CONFIG =================
VIDEO_SOURCE = 0
CONF_THRESHOLD = 0.45

TARGET_IMAGE = "targets/target.jpg"

EVENT_CLASSES = ["person"]

ELECTRONICS_CLASSES = [
    "cell phone", "laptop", "tv", "keyboard", "mouse", "remote"
]

CONSECUTIVE_FRAMES_ELECTRONICS = 3

SAVE_DIR = "events"
os.makedirs(SAVE_DIR, exist_ok=True)
CLOUD_DIR = "cloud"
os.makedirs(CLOUD_DIR, exist_ok=True)

# -------- STREAMING CONTROL --------
streaming_active = False
last_target_time = 0
STREAM_TIMEOUT = 5        # seconds after target lost
STREAM_INTERVAL = 1.0     # stream 1 frame per second
last_stream_time = 0
# =========================================

# Load YOLO
model = YOLO("yolov8n.pt")
cap = cv2.VideoCapture(VIDEO_SOURCE)

# Face matcher (70% voting inside)
matcher = FaceMatcher(TARGET_IMAGE)

class_names = model.names
frame_counter = {}

print("🚀 Edge AI Filtering Started")
print("🎯 Target-triggered streaming ENABLED")
print("📱 Electronics detection ENABLED")

# ================= SAVE EVENT =================
def save_event(frame, detected_class, confidence, bbox):
    event_id = str(uuid.uuid4())[:8]
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    image_path = f"{SAVE_DIR}/{event_id}.jpg"
    meta_path = f"{SAVE_DIR}/{event_id}.json"

    cv2.imwrite(image_path, frame)

    metadata = {
        "event_id": event_id,
        "class": detected_class,
        "confidence": float(confidence),
        "bbox": [float(x) for x in bbox],
        "timestamp": timestamp
    }

    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=4)

    print(f"📸 EVENT SAVED → {detected_class}")

# ================= CLOUD STREAM (SIMULATION) =================
def stream_to_cloud(frame):
    """
    Simulated cloud streaming.
    Saves frames ONLY when target is confirmed.
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    cloud_path = f"{CLOUD_DIR}/cloud_{timestamp}.jpg"
    cv2.imwrite(cloud_path, frame)
    print(f"☁️ Frame streamed to cloud → {cloud_path}")


# ================= MAIN LOOP =================
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, verbose=False)
    detections = results[0].boxes

    for box in detections:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        cls_name = class_names[cls_id]

        if conf < CONF_THRESHOLD:
            continue

        # -------- PERSON + FACE VERIFICATION --------
        if cls_name in EVENT_CLASSES:
            result = matcher.check(frame)

            if result == "MATCH_CONFIRMED":
                if not streaming_active:
                    print("🚀 STREAMING STARTED (Target detected)")
                    streaming_active = True

                last_target_time = time.time()

                save_event(frame, "target_person", conf, box.xyxy[0])

                cv2.putText(
                    frame, "TARGET CONFIRMED", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2
                )

            elif result == "MATCH_REJECTED":
                cv2.putText(
                    frame, "PERSON NOT TARGET", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2
                )

            elif result == "INCONCLUSIVE":
                pass

        # -------- ELECTRONICS (UNCHANGED LOGIC) --------
        elif cls_name in ELECTRONICS_CLASSES:
            frame_counter["electronics"] = frame_counter.get("electronics", 0) + 1

            if frame_counter["electronics"] >= CONSECUTIVE_FRAMES_ELECTRONICS:
                save_event(frame, "electronics", conf, box.xyxy[0])
                frame_counter["electronics"] = 0

    # -------- STREAMING STATE MANAGEMENT --------
    if streaming_active:
        current_time = time.time()

        # Stream frames at fixed rate
        if current_time - last_stream_time >= STREAM_INTERVAL:
            stream_to_cloud(frame)
            last_stream_time = current_time

        # Stop streaming if target lost
        if current_time - last_target_time > STREAM_TIMEOUT:
            print("🛑 STREAMING STOPPED (Target lost)")
            streaming_active = False

    cv2.imshow("Edge AI Target-Triggered Streaming", results[0].plot())

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
