import unittest
import tempfile
from pathlib import Path

import numpy as np

from src.detector import (
    Detection,
    _extract_detections,
    filter_by_confidence,
    LitterDetector,
    validate_model_class_names,
)
from src.tracker import TrackLedger


class DetectionTests(unittest.TestCase):
    class TensorValue:
        def __init__(self, values):
            self.values = np.asarray(values)

        def cpu(self):
            return self

        def numpy(self):
            return self.values

    class FakeBoxes:
        def __init__(self):
            self.xyxy = DetectionTests.TensorValue([[1, 2, 30, 40]])
            self.conf = DetectionTests.TensorValue([0.87])
            self.cls = DetectionTests.TensorValue([0])
            self.id = DetectionTests.TensorValue([17])

        def __len__(self):
            return 1

    class FakeResult:
        names = {
            0: "Plastic",
            1: "Paper and Cardboard",
            2: "Metal",
            3: "Glass",
            4: "Cigarette Waste",
            5: "Other Litter",
        }

        def __init__(self):
            self.boxes = DetectionTests.FakeBoxes()

    def test_extracts_structured_custom_model_output(self):
        detections = _extract_detections(self.FakeResult())
        self.assertEqual(len(detections), 1)
        self.assertEqual(detections[0].class_id, 0)
        self.assertEqual(detections[0].class_name, "Plastic")
        self.assertEqual(detections[0].confidence, 0.87)
        self.assertEqual(detections[0].bbox_xyxy, (1.0, 2.0, 30.0, 40.0))
        self.assertEqual(detections[0].track_id, 17)

    def test_confidence_thresholding(self):
        detections = [
            Detection(0, "Plastic", 0.34, (0, 0, 10, 10)),
            Detection(1, "Paper and Cardboard", 0.65, (1, 1, 9, 9)),
        ]
        self.assertEqual(filter_by_confidence(detections, 0.35), [detections[1]])
        with self.assertRaises(ValueError):
            filter_by_confidence(detections, 1.1)

    def test_missing_custom_checkpoint_never_falls_back(self):
        with tempfile.TemporaryDirectory() as temporary:
            missing_path = Path(temporary) / "missing.pt"
            with self.assertRaisesRegex(FileNotFoundError, "no generic model is substituted"):
                LitterDetector(missing_path)

    def test_tracker_id_is_counted_once(self):
        ledger = TrackLedger()
        one = Detection(0, "Plastic", 0.9, (0, 0, 1, 1), track_id=4)
        two = Detection(0, "Plastic", 0.8, (0, 0, 1, 1), track_id=4)
        other = Detection(2, "Metal", 0.8, (0, 0, 1, 1), track_id=8)
        self.assertEqual(ledger.update([one]), 1)
        self.assertEqual(ledger.update([two, other]), 2)
        self.assertEqual(ledger.category_counts, {"Plastic": 1, "Metal": 1})

    def test_custom_checkpoint_must_have_exact_litter_classes(self):
        expected = [
            "Plastic",
            "Paper and Cardboard",
            "Metal",
            "Glass",
            "Cigarette Waste",
            "Other Litter",
        ]
        validate_model_class_names(dict(enumerate(expected)), expected)
        with self.assertRaises(ValueError):
            validate_model_class_names({0: "person", 1: "bicycle"}, expected)


if __name__ == "__main__":
    unittest.main()

