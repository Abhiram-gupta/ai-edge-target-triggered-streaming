import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from edge.edge_computing import TargetVotes, isolated_crop
from edge.event_store import EventStore
from edge import local_dashboard


class DemoLogicTests(unittest.TestCase):
    def test_votes_require_independent_checks_and_reset_on_region_change(self):
        votes = TargetVotes()
        box = (0, 0, 20, 20)
        self.assertFalse(votes.update(box, True))
        self.assertFalse(votes.update(box, True))
        self.assertTrue(votes.update(box, True))
        self.assertFalse(votes.update(box, False))
        self.assertFalse(votes.update((50, 50, 70, 70), True))
        self.assertFalse(votes.update(None, False))

    def test_crop_masks_other_person(self):
        frame = np.ones((20, 20, 3), dtype=np.uint8) * 255
        crop = isolated_crop(frame, (0, 0, 15, 15),
                             [(0, 0, 15, 15), (10, 10, 20, 20)])
        self.assertTrue(np.all(crop[10:15, 10:15] == 0))
        self.assertTrue(np.all(crop[:5, :5] == 255))

    def test_event_and_cloud_files(self):
        with tempfile.TemporaryDirectory() as temp:
            events, cloud = Path(temp) / "events", Path(temp) / "cloud"
            store = EventStore(events, cloud)
            image = np.zeros((10, 10, 3), dtype=np.uint8)
            local = store.save("laptop", 0.8, image)
            target = store.save("target", 0.9, image, cloud=True)
            self.assertFalse((cloud / local["image"]).exists())
            self.assertTrue((cloud / target["image"]).exists())
            self.assertEqual(json.loads((events / (target["id"] + ".json")).read_text())["label"], "target")
            with patch.object(local_dashboard, "EVENTS", events):
                self.assertEqual(len(local_dashboard.recent_events()), 2)


if __name__ == "__main__":
    unittest.main()
