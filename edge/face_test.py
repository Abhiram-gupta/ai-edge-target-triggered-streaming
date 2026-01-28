import cv2
import time
from edge.face_matcher import FaceMatcher

# ---------------- CONFIG ----------------
TARGET_IMAGE = "targets/target.jpg"
THRESHOLD = 65
CAM_INDEX = 0
# ---------------------------------------

# Initialize face matcher
matcher = FaceMatcher(TARGET_IMAGE, threshold=THRESHOLD)

# Open webcam
cap = cv2.VideoCapture(CAM_INDEX)

if not cap.isOpened():
    print("❌ Cannot open camera")
    exit()

print("🎥 Webcam started. Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Check face status
    result = matcher.check(frame)

    if result == "MATCH":
        print("✅ TARGET MATCHED")
        cv2.putText(
            frame,
            "TARGET FOUND",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

    elif result == "NO_MATCH":
        print("❌ PERSON DETECTED – NOT TARGET")
        cv2.putText(
            frame,
            "PERSON NOT TARGET",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            2
        )

    # NO_FACE → do nothing

    cv2.imshow("Face Matcher Test", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
