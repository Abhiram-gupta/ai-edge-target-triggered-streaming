import cv2
import os
import numpy as np


class FaceMatcher:
    def __init__(
        self,
        target_image_path,
        threshold=60,
        min_frames=20,
        max_frames=60,
        decision_ratio=0.7
    ):
        if not os.path.exists(target_image_path):
            raise FileNotFoundError("Target image not found")

        self.threshold = threshold
        self.min_frames = min_frames
        self.max_frames = max_frames
        self.decision_ratio = decision_ratio

        # Counters
        self.total_frames = 0
        self.match_frames = 0
        self.no_match_frames = 0

        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )

        img = cv2.imread(target_image_path)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        faces = self.face_cascade.detectMultiScale(gray, 1.3, 5)
        if len(faces) == 0:
            raise ValueError("No face found in target image")

        (x, y, w, h) = faces[0]
        face_roi = gray[y:y+h, x:x+w]

        self.recognizer = cv2.face.LBPHFaceRecognizer_create()
        self.recognizer.train([face_roi], np.array([0]))

        print("✅ Target face trained successfully")

    def reset(self):
        self.total_frames = 0
        self.match_frames = 0
        self.no_match_frames = 0

    def check(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, 1.3, 5)

        if len(faces) == 0:
            return "WAIT"

        self.total_frames += 1

        matched = False
        for (x, y, w, h) in faces:
            face_roi = gray[y:y+h, x:x+w]
            _, confidence = self.recognizer.predict(face_roi)

            if confidence < self.threshold:
                matched = True
                break

        if matched:
            self.match_frames += 1
        else:
            self.no_match_frames += 1

        # --- Decision logic ---
        if self.total_frames >= self.min_frames:
            match_ratio = self.match_frames / self.total_frames
            no_match_ratio = self.no_match_frames / self.total_frames

            if match_ratio >= self.decision_ratio:
                self.reset()
                return "MATCH_CONFIRMED"

            if no_match_ratio >= self.decision_ratio:
                self.reset()
                return "MATCH_REJECTED"

        if self.total_frames >= self.max_frames:
            self.reset()
            return "INCONCLUSIVE"

        return "WAIT"
