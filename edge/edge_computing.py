"""Local camera demo with independent capture and latest-frame inference."""

import argparse
import os
import threading
import time
from collections import deque
from pathlib import Path

import cv2

from edge.event_store import EventStore

ROOT = Path(__file__).resolve().parent.parent
ELECTRONICS = {"cell phone", "laptop", "tv", "keyboard", "mouse", "remote"}


def overlap(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def iou(a, b):
    intersection = overlap(a, b)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return intersection / max(1, area_a + area_b - intersection)


class TargetVotes:
    def __init__(self):
        self.samples = deque(maxlen=5)
        self.box = None

    def update(self, box, matched):
        if box is None:
            self.samples.clear()
            self.box = None
            return False
        if self.box is not None and iou(self.box, box) < 0.25:
            self.samples.clear()
        self.box = box
        self.samples.append(matched)
        return matched and sum(self.samples) >= 3


def isolated_crop(frame, box, persons):
    x1, y1, x2, y2 = box
    crop = frame[y1:y2, x1:x2].copy()
    for other in persons:
        if other == box:
            continue
        left, top = max(x1, other[0]), max(y1, other[1])
        right, bottom = min(x2, other[2]), min(y2, other[3])
        if right > left and bottom > top:
            crop[top-y1:bottom-y1, left-x1:right-x1] = 0
    return crop


class Detector:
    def __init__(self, args):
        from ultralytics import YOLO
        from edge.face_matcher import FaceMatcher

        self.model = YOLO(args.model)
        self.matcher = FaceMatcher(args.target, args.threshold)
        self.store = EventStore(ROOT / "events", ROOT / "cloud")
        self.args = args
        self.votes = TargetVotes()
        self.counts = {}
        self.last_saved = {}
        self.last_cloud = float("-inf")
        self.frame_number = 0
        self.confirmed_box = None
        self.status = "Waiting for target"

    def process(self, frame):
        self.frame_number += 1
        now = time.monotonic()
        result = self.model(frame, conf=0.4, verbose=False)[0]
        height, width = frame.shape[:2]
        persons, electronics = [], []
        for detection in result.boxes:
            label = self.model.names[int(detection.cls.item())]
            confidence = float(detection.conf.item())
            coords = detection.xyxy[0].tolist()
            box = (max(0, int(coords[0])), max(0, int(coords[1])),
                   min(width, int(coords[2])), min(height, int(coords[3])))
            if box[2] <= box[0] or box[3] <= box[1]:
                continue
            if label == "person":
                persons.append(box)
            elif not self.args.no_electronics and label in ELECTRONICS:
                electronics.append((label, confidence, box))

        if not persons:
            self.votes.update(None, False)
            self.confirmed_box = None
            self.status = "Waiting for target"
        elif self.frame_number % self.args.face_interval == 0:
            self.confirmed_box = None
            candidates = []
            for box in persons:
                score = self.matcher.similarity(isolated_crop(frame, box, persons))
                if score is not None:
                    candidates.append((score, box))
            passing = [item for item in candidates if item[0] >= self.args.threshold]
            if len(passing) > 1:
                self.votes.update(None, False)
                self.status = "Ambiguous face match"
            elif candidates:
                score, box = max(candidates, key=lambda item: item[0])
                confirmed = self.votes.update(box, score >= self.args.threshold)
                self.status = "Target confirmed" if confirmed else "Checking faces"
                if confirmed:
                    self.confirmed_box = box
                    if now - self.last_cloud >= 1.0:
                        self.store.save("target", score, isolated_crop(frame, box, persons), cloud=True)
                        self.last_cloud = now
            else:
                self.votes.update(None, False)
                self.status = "No clear face"

        seen = {label for label, _, _ in electronics}
        for label in list(self.counts):
            if label not in seen:
                del self.counts[label]
        for label in seen:
            self.counts[label] = self.counts.get(label, 0) + 1
            if self.counts[label] >= 3 and now - self.last_saved.get(label, float("-inf")) >= 5:
                _, confidence, box = max(
                    (item for item in electronics if item[0] == label), key=lambda item: item[1])
                x1, y1, x2, y2 = box
                self.store.save(label, confidence, frame[y1:y2, x1:x2])
                self.last_saved[label] = now
        return persons, electronics, self.confirmed_box, self.status


class LatestFrames:
    """Keep one pending frame so inference never builds a backlog."""

    def __init__(self):
        self.condition = threading.Condition()
        self.frame = None
        self.result = ([], [], None, "Starting")
        self.stopped = False
        self.error = None

    def submit(self, frame):
        with self.condition:
            self.frame = frame.copy()
            self.condition.notify()

    def run(self, detector):
        try:
            while True:
                with self.condition:
                    self.condition.wait_for(lambda: self.stopped or self.frame is not None)
                    if self.stopped:
                        return
                    frame, self.frame = self.frame, None
                result = detector.process(frame)
                with self.condition:
                    self.result = result
        except Exception as error:
            with self.condition:
                self.error = error
                self.stopped = True

    def stop(self):
        with self.condition:
            self.stopped = True
            self.condition.notify_all()


def draw_preview(frame, result):
    persons, electronics, confirmed_box, status = result
    preview = frame.copy()
    target = None
    if confirmed_box and persons:
        nearest = max(persons, key=lambda box: iou(confirmed_box, box))
        if iou(confirmed_box, nearest) >= 0.5:
            target = nearest
    for box in persons:
        x1, y1, x2, y2 = box
        color = (0, 200, 0) if box == target else (150, 150, 150)
        cv2.rectangle(preview, (x1, y1), (x2, y2), color, 2)
        cv2.putText(preview, "Target" if box == target else "Person", (x1, max(15, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    for label, confidence, box in electronics:
        x1, y1, x2, y2 = box
        cv2.rectangle(preview, (x1, y1), (x2, y2), (255, 180, 0), 2)
        cv2.putText(preview, f"{label} {confidence:.2f}", (x1, max(15, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 180, 0), 1, cv2.LINE_AA)
    cv2.putText(preview, status, (15, 32), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (0, 255, 0), 2, cv2.LINE_AA)
    return preview


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--model", default=str(ROOT / "yolov8s.pt"))
    parser.add_argument("--target", default=str(ROOT / "targets" / "target.jpg"))
    parser.add_argument("--threshold", type=float, default=0.7)
    parser.add_argument("--face-interval", type=int, default=3)
    parser.add_argument("--no-electronics", action="store_true")
    parser.add_argument("--preview-file", type=Path)
    args = parser.parse_args()
    if args.face_interval < 1:
        parser.error("--face-interval must be at least 1")

    detector = Detector(args)
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Cannot open camera {args.camera}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    frames = LatestFrames()
    worker = threading.Thread(target=frames.run, args=(detector,), daemon=True)
    worker.start()
    last_preview = 0.0
    try:
        while not frames.stopped:
            ok, frame = cap.read()
            if not ok:
                break
            frames.submit(frame)
            now = time.monotonic()
            if args.preview_file and now - last_preview < 1 / 15:
                continue
            with frames.condition:
                result = frames.result
            preview = draw_preview(frame, result)
            if args.preview_file:
                ok, encoded = cv2.imencode(".jpg", preview, [cv2.IMWRITE_JPEG_QUALITY, 75])
                if ok:
                    temporary = args.preview_file.with_suffix(".tmp")
                    try:
                        temporary.write_bytes(encoded.tobytes())
                        os.replace(temporary, args.preview_file)
                    except OSError:
                        pass
                last_preview = now
            else:
                cv2.imshow("Edge AI demo", preview)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        if frames.error:
            raise RuntimeError("Detection worker failed") from frames.error
    finally:
        frames.stop()
        cap.release()
        worker.join(timeout=3)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
