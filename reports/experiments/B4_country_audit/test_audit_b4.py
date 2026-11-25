"""Synthetic audit calculations only; no data/model/network access."""

import unittest
from PIL import Image
from audit_b4 import (CLASSES, attainable, describe, india_reduction, loose_bounds,
                      parse_xml, sample_rows, visual_scores)
from complete_audit import joint_feasibility


def row(name, country="India", group=None, counts=None, category=None):
    counts = counts or {}
    return {"image_path": name, "country": country, "historical_group": group or name,
            "_valid": counts, "_area": [.02] if counts else [], "_other": {},
            "category": category or ("target_only" if counts else "empty_xml"),
            "invalid_boxes": 0, "width": 640, "height": 640}


class AuditCalculationsTests(unittest.TestCase):
    def test_group_cardinality_and_impossible_quota(self):
        self.assertTrue(attainable([2, 3, 7], 5))
        self.assertFalse(attainable([2, 4], 3))
        self.assertTrue(attainable([], 0))
        self.assertFalse(attainable([2], -1))

    def test_instance_bounds_are_not_a_fabricated_selection(self):
        rows = [row(str(i), counts={"D40": value}) for i, value in enumerate([0, 1, 3, 5])]
        self.assertEqual(loose_bounds(rows, 2, "D40"), [1, 8])
        self.assertEqual(loose_bounds(rows, 0, "D40"), [0, 0])
        with self.assertRaises(ValueError):
            loose_bounds(rows, 5, "D40")

    def test_reduction_keeps_positive_and_cross_country_groups(self):
        rows = [row("positive", group="a", counts={"D40": 2}), row("attached_negative", group="a"),
                row("Japan", "Japan", "b", {"D00": 1}), row("India_bridge", group="b"),
                row("negative_c", group="c"), row("negative_d", group="d")]
        result = india_reduction(rows, 4)
        self.assertEqual(result["minimum_backbone_images"], 3)
        self.assertTrue(result["all_positive_instances_preservable_by_original_groups"])
        self.assertEqual(result["counts_if_all_positive_images_kept"]["D40"], 2)
        self.assertEqual(result["negative_images_at_quota_if_all_positives_kept"], 3)

    def test_india_group_constraints_can_prevent_reduction(self):
        rows = [row("p", group="a", counts={"D40": 1}), row("n", group="a")]
        self.assertFalse(india_reduction(rows, 1)["all_positive_instances_preservable_by_original_groups"])

    def test_box_convention_zero_allowed_no_inclusive_plus_one(self):
        xml = b'<annotation><filename>synthetic.jpg</filename><size><width>640</width><height>640</height></size><object><name>D40</name><bndbox><xmin>0</xmin><ymin>0</ymin><xmax>10</xmax><ymax>20</ymax></bndbox></object></annotation>'
        size, name, boxes = parse_xml(xml)
        self.assertEqual(size, (640, 640))
        self.assertIsNone(boxes[0]["error"])
        self.assertEqual(boxes[0]["xyxy"], (0, 0, 10, 20))
        self.assertTrue(parse_xml(xml.replace(b'<xmax>10', b'<xmax>0'))[2][0]["error"])

    def test_invalid_xml_and_dimensions_are_rejected(self):
        with self.assertRaises(Exception):
            parse_xml(b'<not-a-valid-xml')
        with self.assertRaises(ValueError):
            parse_xml(b'<annotation><size><width>0</width><height>2</height></size></annotation>')

    def test_visual_constant_and_texture_descriptors(self):
        image = Image.new("RGB", (640, 640), (80, 80, 80))
        before = image.tobytes()
        metrics, resized = visual_scores(image)
        self.assertEqual(metrics["laplacian_variance_640"], 0)
        self.assertEqual(metrics["local_contrast_16px_640"], 0)
        self.assertEqual(metrics["luminance_mean_640"], 80)
        self.assertEqual(image.tobytes(), before)
        image.putpixel((300, 300), (255, 255, 255))
        self.assertGreater(visual_scores(image)[0]["laplacian_variance_640"], 0)

    def test_sample_strata_and_order_reproducibility(self):
        rows = [row(f"synthetic_{i}", counts={CLASSES[i % 4]: 1} if i < 24 else {}) for i in range(30)]
        first = sample_rows(rows)
        self.assertEqual([(r["image_path"], s) for r, s in first],
                         [(r["image_path"], s) for r, s in sample_rows(list(reversed(rows)))])
        self.assertEqual(len(first), 16)
        self.assertEqual(len({r["image_path"] for r, _ in first}), 16)
        self.assertEqual(set(c for r, _ in first for c in r["_valid"]), set(CLASSES))
        self.assertTrue(any(r["category"] == "empty_xml" for r, _ in first))

    def test_presence_cooccurrence_and_non_target_separate(self):
        rows = [row("mixed", counts={"D00": 2, "D40": 1}, category="mixed"), row("empty")]
        rows[0]["_other"] = {"Repair": 1}
        stats = describe(rows)
        self.assertEqual(stats["instances"]["D00"], 2)
        self.assertEqual(stats["presence"]["D00"], 1)
        self.assertEqual(stats["cooccurrence_image_counts"]["D00+D40"], 1)
        self.assertEqual(stats["unknown_instances"], {"Repair": 1})
        self.assertEqual(stats["true_empty_xml"], 1)

    def test_joint_quotas_force_india_us_bridges(self):
        rows = [{"country": c, "combined_group": g, **dict.fromkeys(CLASSES, 0), "D40": positive}
                for c, g, positive in [("India", "positive", 1), ("India", "bridge", 0),
                                      ("United_States", "bridge", 0), ("India", "optional", 0),
                                      ("Japan", "Japan", 1), ("United_States", "US_optional", 1)]]
        result = joint_feasibility(rows, "C", us_quota=2, india_quota=2)
        self.assertTrue(result["feasible_with_complete_combined_components"])
        self.assertEqual(result["forced_country_image_counts"]["United_States"], 1)
        self.assertEqual(result["forced_country_image_counts"]["India"], 2)
        self.assertFalse(joint_feasibility(rows, "C", us_quota=2, india_quota=1)["feasible_with_complete_combined_components"])


if __name__ == "__main__":
    unittest.main()
