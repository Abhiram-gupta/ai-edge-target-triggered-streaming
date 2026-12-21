"""Local event snapshots and metadata for the demo dashboard."""

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

import cv2


class EventStore:
    def __init__(self, events_dir, cloud_dir):
        self.events_dir = Path(events_dir)
        self.cloud_dir = Path(cloud_dir)
        self.events_dir.mkdir(parents=True, exist_ok=True)
        self.cloud_dir.mkdir(parents=True, exist_ok=True)

    def save(self, label, confidence, image, cloud=False):
        event_id = uuid.uuid4().hex
        image_name = f"{event_id}.jpg"
        if not cv2.imwrite(str(self.events_dir / image_name), image):
            raise OSError("Could not save event image")
        if cloud and not cv2.imwrite(str(self.cloud_dir / image_name), image):
            raise OSError("Could not save simulated cloud image")
        record = {
            "id": event_id,
            "label": label,
            "confidence": round(float(confidence), 4),
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "image": image_name,
            "cloud": cloud,
        }
        temporary = self.events_dir / f"{event_id}.tmp"
        temporary.write_text(json.dumps(record, indent=2), encoding="utf-8")
        temporary.replace(self.events_dir / f"{event_id}.json")
        return record
