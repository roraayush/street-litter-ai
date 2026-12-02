import unittest

from src.annotations import coco_bbox_to_yolo


class CocoToYoloTests(unittest.TestCase):
    def test_converts_coco_xywh_to_normalized_center_box(self):
        result = coco_bbox_to_yolo([10, 20, 30, 40], 100, 200)
        self.assertEqual(result, (0.25, 0.2, 0.3, 0.2))

    def test_clips_box_at_image_edge(self):
        result = coco_bbox_to_yolo([90, 90, 30, 30], 100, 100)
        self.assertEqual(result, (0.95, 0.95, 0.1, 0.1))

    def test_rejects_invalid_dimensions_and_boxes(self):
        self.assertIsNone(coco_bbox_to_yolo([0, 0, 0, 10], 100, 100))
        self.assertIsNone(coco_bbox_to_yolo([110, 10, 3, 5], 100, 100))
        self.assertIsNone(coco_bbox_to_yolo([0, 0, 1, 1], 0, 100))
        self.assertIsNone(coco_bbox_to_yolo([0, 0, float("nan"), 1], 100, 100))


if __name__ == "__main__":
    unittest.main()

