"""Compare a single detected face with a reference image using SFace."""

import cv2
import numpy as np
from deepface import DeepFace


class FaceMatcher:
    def __init__(self, target_image_path, threshold=0.7):
        self.threshold = threshold
        self.detectors = [
            cv2.CascadeClassifier(cv2.data.haarcascades + name)
            for name in ("haarcascade_frontalface_alt.xml", "haarcascade_frontalface_alt2.xml")
        ]
        image = cv2.imread(str(target_image_path))
        if image is None:
            raise ValueError(f"Cannot read target image: {target_image_path}")
        self.target_embedding = self._embedding(image)
        if self.target_embedding is None:
            raise ValueError("Target image must contain exactly one detectable face")

    def _embedding(self, image):
        if image.size == 0:
            return None
        gray = cv2.equalizeHist(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
        faces = []
        for detector in self.detectors:
            faces = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4,
                                             minSize=(30, 30))
            if len(faces):
                break
        if len(faces) != 1:
            return None
        x, y, w, h = (int(value) for value in faces[0])
        height, width = image.shape[:2]
        crop = image[max(0, y):min(height, y + h), max(0, x):min(width, x + w)]
        if crop.size == 0:
            return None
        result = DeepFace.represent(
            img_path=crop, model_name="SFace", detector_backend="skip",
            enforce_detection=False
        )
        vector = np.asarray(result[0]["embedding"], dtype=np.float32)
        norm = np.linalg.norm(vector)
        return vector / norm if norm > 0 else None

    def similarity(self, person_crop):
        """Return cosine similarity, or None when a single face is unavailable."""
        embedding = self._embedding(person_crop)
        if embedding is None:
            return None
        return float(np.dot(self.target_embedding, embedding))

    def check(self, frame):
        score = self.similarity(frame)
        if score is None:
            return "INCONCLUSIVE"
        return "MATCH_CONFIRMED" if score >= self.threshold else "MATCH_REJECTED"
