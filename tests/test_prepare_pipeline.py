import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from scripts.prepare_taco import prepare_dataset


class PreparePipelineTests(unittest.TestCase):
    def test_converts_fake_coco_and_replaces_old_generated_splits(self):
        with tempfile.TemporaryDirectory() as temporary:
            temp_root = Path(temporary)
            raw_root = temp_root / "raw"
            output_root = temp_root / "prepared"
            raw_root.mkdir()
            categories = [
                {"id": 1, "name": "Clear plastic bottle"},
                {"id": 2, "name": "Normal paper"},
                {"id": 3, "name": "Drink can"},
                {"id": 4, "name": "Glass bottle"},
                {"id": 5, "name": "Cigarette"},
                {"id": 6, "name": "Rope & strings"},
            ]
            images = []
            annotations = []
            for image_id in range(1, 11):
                file_name = f"batch/image_{image_id}.jpg"
                path = raw_root / file_name
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (100, 80), color=(40, 120, 60)).save(path)
                category_id = ((image_id - 1) % len(categories)) + 1
                images.append({"id": image_id, "file_name": file_name, "width": 100, "height": 80})
                annotations.append(
                    {
                        "id": image_id,
                        "image_id": image_id,
                        "category_id": category_id,
                        "bbox": [10, 20, 30, 20],
                    }
                )
            (raw_root / "annotations.json").write_text(
                json.dumps(
                    {
                        "images": images,
                        "annotations": annotations,
                        "categories": categories,
                    }
                ),
                encoding="utf-8",
            )
            stale = output_root / "images" / "train" / "stale.jpg"
            stale.parent.mkdir(parents=True)
            Image.new("RGB", (10, 10)).save(stale)

            result = prepare_dataset(
                raw_root=raw_root,
                dataset_root=output_root,
                seed=42,
                ensure_download=False,
            )

            self.assertEqual(result["mapped_valid_annotations"], 10)
            self.assertEqual(
                {name: values["images"] for name, values in result["split"].items()},
                {"train": 7, "val": 2, "test": 1},
            )
            self.assertFalse(stale.exists())
            labels = list((output_root / "labels").rglob("*.txt"))
            self.assertEqual(len(labels), 10)
            self.assertEqual((output_root / "data.yaml").is_file(), True)
            self.assertEqual((output_root / "taco_attribution.json").is_file(), True)


if __name__ == "__main__":
    unittest.main()
