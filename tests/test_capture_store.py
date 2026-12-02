import tempfile
import threading
import unittest
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from src.capture_store import delete_saved_capture, save_frame_capture
from src.database import fetch_captures
from src.video_processor import LitterVideoProcessor


class CaptureStoreTests(unittest.TestCase):
    def test_video_processor_returns_a_copy_of_latest_frame(self):
        processor = object.__new__(LitterVideoProcessor)
        processor._lock = threading.Lock()
        processor._latest_annotated_frame = np.zeros((8, 10, 3), dtype=np.uint8)
        processor._ended_at = datetime.now(timezone.utc)
        processor._last_frame_categories = {"Plastic": 1}
        processor._last_frame_count = 1
        processor._last_frame_average_confidence = 0.9
        processor._inference_ms = 12.5
        processor.session_id = "live-test-session"

        result = processor.capture_frame()
        self.assertIsNotNone(result)
        result["image"][0, 0] = 255
        self.assertFalse(processor._latest_annotated_frame[0, 0].any())
        self.assertEqual(result["category_counts"], {"Plastic": 1})
        self.assertEqual(result["session_id"], "live-test-session")

    def test_explicit_capture_saves_image_and_metadata_then_deletes_both(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            database = root / "street_litter.db"
            captures = root / "captures"
            frame = np.full((32, 48, 3), 120, dtype=np.uint8)

            capture_id = save_frame_capture(
                frame,
                session_id="live-test-session",
                captured_at="2026-12-01T10:00:00+00:00",
                category_counts={"Plastic": 2, "Metal": 1},
                average_confidence=0.8,
                inference_ms=10.5,
                latitude=12.97,
                longitude=77.59,
                database_path=database,
                captures_directory=captures,
            )

            records = fetch_captures(database)
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["capture_id"], capture_id)
            self.assertEqual(records[0]["total_detections"], 3)
            self.assertEqual(records[0]["category_counts"], {"Metal": 1, "Plastic": 2})
            self.assertEqual(records[0]["latitude"], 12.97)
            saved_image = Path(records[0]["image_path"])
            self.assertTrue(saved_image.is_file())

            self.assertTrue(delete_saved_capture(capture_id, database, captures))
            self.assertFalse(saved_image.exists())
            self.assertEqual(fetch_captures(database), [])


if __name__ == "__main__":
    unittest.main()
