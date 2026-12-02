import unittest

from src.classes import category_to_class_id, class_names, map_category_name


class ClassMappingTests(unittest.TestCase):
    def test_has_six_ordered_target_classes(self):
        self.assertEqual(
            class_names(),
            ["Plastic", "Paper and Cardboard", "Metal", "Glass", "Cigarette Waste", "Other Litter"],
        )

    def test_maps_only_exact_configured_taco_categories(self):
        mapping = category_to_class_id()
        self.assertEqual(map_category_name("Clear plastic bottle"), 0)
        self.assertEqual(map_category_name("  CLEAR   PLASTIC BOTTLE "), 0)
        self.assertEqual(map_category_name("Foam food container"), 0)
        self.assertEqual(map_category_name("Cigarette"), 4)
        self.assertEqual(map_category_name("Rope & strings"), 5)
        self.assertEqual(map_category_name("Battery"), 5)
        self.assertEqual(mapping["battery"], 5)
        self.assertIsNone(map_category_name("Unlisted category"))
        self.assertIsNone(map_category_name("plastic bottle"))


if __name__ == "__main__":
    unittest.main()

