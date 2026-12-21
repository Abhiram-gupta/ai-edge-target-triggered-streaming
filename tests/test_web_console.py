import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

from edge import web_app


class ConsoleTests(unittest.TestCase):
    def test_worker_options_and_stop(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            process = Mock()
            process.poll.return_value = None
            with patch.multiple(web_app, RUNTIME=root, PREVIEW=root / "preview.jpg",
                                LOG=root / "worker.log", PROCESS=None, RUN_CONFIG=None,
                                LAST_ERROR=""), patch.object(web_app.subprocess, "Popen", return_value=process) as launch:
                web_app.start_worker({"target": "default", "camera": 1, "electronics": False})
                args = launch.call_args.args[0]
                self.assertIn("--no-electronics", args)
                self.assertIn("--preview-file", args)
                self.assertTrue(web_app.worker_state()["running"])
                web_app.stop_worker()
                process.terminate.assert_called_once()
                self.assertFalse(web_app.worker_state()["running"])

    def test_reject_invalid_settings(self):
        with self.assertRaises(ValueError):
            web_app.start_worker({"target": "../unknown", "camera": 0})
        with self.assertRaises(ValueError):
            web_app.start_worker({"target": "default", "camera": -1})
        with self.assertRaises(ValueError):
            web_app.start_worker({"target": "default", "electronics": "false"})

    def test_reference_library(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            identifier = "a" * 32
            cv2.imwrite(str(root / (identifier + ".jpg")), np.zeros((32, 32, 3), dtype=np.uint8))
            (root / (identifier + ".json")).write_text(json.dumps({"name": "Photo"}))
            with patch.object(web_app, "UPLOADS", root):
                self.assertEqual(web_app.target_path(identifier), root / (identifier + ".jpg"))
                self.assertIn({"id": identifier, "name": "Photo"}, web_app.target_list())
                self.assertIsNone(web_app.target_path("../photo"))


if __name__ == "__main__":
    unittest.main()
