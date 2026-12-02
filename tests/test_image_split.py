import unittest

from scripts.prepare_taco import _split_image_ids


class ImageSplitTests(unittest.TestCase):
    def test_split_is_reproducible_disjoint_and_image_level(self):
        image_ids = list(range(100))
        first = _split_image_ids(image_ids, seed=42, train=0.70, val=0.20)
        second = _split_image_ids(image_ids, seed=42, train=0.70, val=0.20)
        self.assertEqual(first, second)
        self.assertEqual([len(first[key]) for key in ("train", "val", "test")], [70, 20, 10])
        sets = [set(first[key]) for key in ("train", "val", "test")]
        self.assertFalse(sets[0] & sets[1])
        self.assertFalse(sets[0] & sets[2])
        self.assertFalse(sets[1] & sets[2])
        self.assertEqual(set.union(*sets), set(image_ids))


if __name__ == "__main__":
    unittest.main()
