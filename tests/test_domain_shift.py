"""Synthetic metadata and saved-result fixtures, without images or real weights."""

import contextlib
import csv
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from src.data.audit import CLASSES
from src.data.build_manifest import write_csv
from src.data.prepare_yolo import read_csv, sha, write_json
from src.analysis.domain_shift import (
    TRAIN_DIRS, REPORTED_B2, discover_metrics, geometry, inventory_rows,
    js_divergence, ks_distance, metric_gaps, quantile, run,
)


class DomainShiftTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.repo = Path(self.temp.name) / "SYNTHETIC Windows path with spaces"
        self.inventory = self.repo / "reports/data_preparation"
        self.eda = self.repo / "reports/eda"
        self.output = self.repo / "reports/domain_shift"
        self.inventory.mkdir(parents=True)
        self.eda.mkdir(parents=True)

    def fixtures(self):
        manifest, records = [], []
        for country in ("India", "Japan", "Czech"):
            items = [("a", "target_only", CLASSES, 0), ("b", "empty_xml", (), 0), ("c", "empty_xml", (), 0)] if country == "Czech" else [
                ("a", "target_only", CLASSES, 0), ("b", "mixed", ("D00",), 2),
                ("c", "empty_xml", (), 0), ("d", "target_only", CLASSES, 0),
                ("e", "empty_xml", (), 0), ("f", "non_target_only", (), 3)]
            for suffix, category, names, other in items:
                source = f"{country}/train/images/SYNTHETIC_{suffix}.jpg"
                counts = {c: names.count(c) for c in CLASSES}
                manifest.append({"country": country, "image_path": source, "category": category,
                                 "width": "720" if country == "India" else "600", "height": "720" if country == "India" else "600",
                                 "object_count": len(names) + other, "target_count": len(names),
                                 "valid_target_count": len(names), "non_target_count": other,
                                 "invalid_target_box_count": 0, "non_target_counts": json.dumps({"D44": other} if other else {}), **counts})
                if category == "non_target_only":
                    continue
                split = "test_ood" if country == "Czech" else "test_id" if suffix == "d" else "val_id" if suffix == "e" else "train_id"
                label = f"labels/{split}/SYNTHETIC_{country}_{suffix}.txt"
                text = "".join(f"{CLASSES.index(c)} 0.5 0.5 0.1 0.2\n" for c in names)
                path = self.repo / "data/processed/roadguard_v1" / label
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text, encoding="utf-8")
                records.append({"country": country, "source_image": source, "split": split, "category": category,
                                "label_path": label, "label_sha256": sha(path), **counts})
        write_csv(self.inventory / "manifest.csv", tuple(manifest[0]), manifest)
        write_csv(self.inventory / "split_manifest.csv", tuple(records[0]), records)
        write_json(self.inventory / "summary.json", {"output_sha256": {"manifest.csv": sha(self.inventory / "manifest.csv")}})
        class_rows = [{"country": country, "class": name, "valid_boxes": sum(int(r[name]) for r in manifest if r["country"] == country)}
                      for country in ("India", "Japan", "Czech") for name in CLASSES]
        write_csv(self.eda / "class_counts.csv", tuple(class_rows[0]), class_rows)
        for name in ("dimension_statistics.csv", "country_summary.csv"):
            (self.eda / name).write_text("SYNTHETIC metadata placeholder\n", encoding="utf-8")
        write_json(self.eda / "summary.json", {"SYNTHETIC": True})
        for model in ("B0", "B1", "B2"):
            folder = self.repo / TRAIN_DIRS[model]
            (folder / "weights").mkdir(parents=True)
            (folder / "weights/best.pt").write_bytes(f"SYNTHETIC NON-MODEL {model}".encode())
            write_csv(folder / "results.csv", ("epoch", "metrics/mAP50-95(B)"), [{"epoch": 1, "metrics/mAP50-95(B)": 0.2}])
            for split in ("test_id", "test_ood"):
                path = self.repo / "artifacts/SYNTHETIC_exports" / f"{model}_{split}/metrics_summary.json"
                path.parent.mkdir(parents=True)
                score = REPORTED_B2[split] if model == "B2" else 0.2 if split == "test_id" else 0.05
                data = {"model": model, "split": split, "map50": 0.4 if split == "test_id" else 0.1, "map50_95": score,
                        "images_expected": sum(r["split"] == split for r in records), "checkpoint_sha256": sha(folder / "weights/best.pt"),
                        "ultralytics_version": "8.4.211", "imgsz": 640, "batch": 16, "conf": 0.001, "iou_nms": 0.7}
                if model == "B2" or split == "test_ood":
                    data["per_class_map50_95"] = dict.fromkeys(CLASSES, score)
                write_json(path, data)

    def analyze(self, output=None):
        with contextlib.redirect_stdout(io.StringIO()):
            return run(self.repo, output or self.output)

    def test_quantile_interpolation_and_empty_population(self):
        self.assertIsNone(quantile([], 0.5))
        self.assertEqual(quantile([4, 1, 3, 2], 0.5), 2.5)
        self.assertAlmostEqual(quantile([0, 10], 0.1), 1)
        with self.assertRaises(ValueError):
            quantile([1], 1.1)

    def test_ks_handles_ties_and_missing_samples(self):
        self.assertEqual(ks_distance([1, 1, 2], [1, 1, 2]), 0)
        self.assertEqual(ks_distance([0, 0], [1, 1]), 1)
        self.assertAlmostEqual(ks_distance([0, 0, 1], [0, 1, 1]), 1 / 3)
        self.assertIsNone(ks_distance([], [1]))

    def test_js_divergence_bounds_symmetry_and_pooled_counts(self):
        self.assertEqual(js_divergence({"a": 2}, {"a": 9}), 0)
        self.assertEqual(js_divergence({"a": 1}, {"b": 1}), 1)
        self.assertAlmostEqual(js_divergence({"a": 3, "b": 1}, {"a": 1, "b": 3}),
                               js_divergence({"a": 1, "b": 3}, {"a": 3, "b": 1}))
        self.assertIsNone(js_divergence({}, {"a": 1}))

    def test_geometry_half_open_bins_and_rounding_tolerance(self):
        at32 = geometry(32 / 640, 32 / 640)
        self.assertEqual(at32["small640"], 0)
        self.assertEqual(at32["medium640"], 1)
        self.assertEqual(geometry(96 / 640, 96 / 640)["large640"], 1)
        self.assertEqual(geometry(0.01, 0.02)["small640"], 1)
        self.assertEqual(geometry(8 / 640, 0.2)["thin640"], 0)
        self.assertEqual(geometry(7 / 640, 0.2)["thin640"], 1)
        self.assertAlmostEqual(geometry(0.1, 0.2)["aspect_ratio"], 0.5)

    def test_inventory_distinguishes_non_target_from_genuinely_empty(self):
        self.fixtures()
        rows = inventory_rows(read_csv(self.inventory / "manifest.csv"))
        index = {(r["country"], r["class"], r["metric"]): r["value"] for r in rows}
        self.assertEqual(index[("India", "all", "images_without_valid_target")], 3)
        self.assertEqual(index[("India", "all", "category:empty_xml")], 2)
        self.assertEqual(index[("ID", "all", "images")], 12)
        self.assertEqual(index[("ID", "D44", "non_target_instances")], 10)

    def test_all_real_style_reports_found_and_missing_ap_not_invented(self):
        self.fixtures()
        evidence = discover_metrics(self.repo)
        self.assertTrue(all(e["status"] == "saved_report" for e in evidence.values()))
        rows = metric_gaps(evidence)
        missing = next(r for r in rows if r["model"] == "B0" and r["metric"] == "map50_95" and r["class"] == "D00")
        self.assertIsNone(missing["id_value"])
        self.assertIsNone(missing["gap_id_minus_ood"])
        self.assertEqual(missing["ood_value"], 0.05)

    def test_gap_units_relative_drop_and_zero_id(self):
        self.fixtures()
        evidence = discover_metrics(self.repo)
        for key in ("B0_test_id", "B0_test_ood"):
            evidence[key]["data"]["map50"] = 0
        row = next(r for r in metric_gaps(evidence) if r["model"] == "B0" and r["class"] == "all" and r["metric"] == "map50")
        self.assertEqual(row["gap_percentage_points"], 0)
        self.assertIsNone(row["relative_drop_fraction"])
        row = next(r for r in metric_gaps(evidence) if r["model"] == "B2" and r["class"] == "all" and r["metric"] == "map50_95")
        self.assertAlmostEqual(row["gap_percentage_points"], 100 * (REPORTED_B2["test_id"] - REPORTED_B2["test_ood"]))

    def test_conflicting_duplicates_are_not_selected_arbitrarily(self):
        self.fixtures()
        path = self.repo / "artifacts/another/B2_test_id/metrics_summary.json"
        path.parent.mkdir(parents=True)
        write_json(path, {"model": "B2", "split": "test_id", "map50": 0.99})
        result = discover_metrics(self.repo)["B2_test_id"]
        self.assertEqual(result["status"], "ambiguous_conflicting_reports")
        self.assertIsNone(result["data"])

    def test_invalid_metric_and_inconsistent_macro_average_are_rejected(self):
        self.fixtures()
        path = self.repo / "artifacts/SYNTHETIC_exports/B2_test_id/metrics_summary.json"
        data = json.loads(path.read_text())
        data["map50"] = float("nan")
        write_json(path, data)
        self.assertEqual(discover_metrics(self.repo)["B2_test_id"]["status"], "invalid_report")
        data["map50"] = 0.4
        data["per_class_map50_95"]["D00"] = 0.9
        write_json(path, data)
        self.assertEqual(discover_metrics(self.repo)["B2_test_id"]["status"], "invalid_report")

    def test_absent_b2_is_reported_without_using_user_values_as_results(self):
        self.fixtures()
        for split in ("test_id", "test_ood"):
            path = self.repo / f"artifacts/SYNTHETIC_exports/B2_{split}/metrics_summary.json"
            path.rename(path.with_name("SYNTHETIC_not_metrics.json"))
        result = self.analyze()
        self.assertEqual(result["metric_reports"]["B2_test_id"], "missing")
        self.assertTrue(all(r["id_value"] is None for r in result["b2_global_gaps"]))
        self.assertIn("NON réconcilié", (self.output / "missing_evidence.md").read_text(encoding="utf-8"))

    def test_end_to_end_is_metadata_only_and_preserves_source_files(self):
        self.fixtures()
        before = {p: sha(p) for p in self.repo.rglob("*") if p.is_file()}
        original_open = Path.open

        def guard(path, *args, **kwargs):
            if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".xml"}:
                raise AssertionError("No dataset image or raw XML may be opened")
            return original_open(path, *args, **kwargs)

        with patch.object(Path, "open", guard):
            result = self.analyze()
        self.assertEqual(result["valid_boxes"], 22)
        self.assertEqual(result["nonempty_labels_read"], 7)
        self.assertEqual(before, {p: sha(p) for p in before})
        self.assertEqual({p.name for p in self.output.iterdir()}, {"country_comparison.csv", "class_gap.csv", "missing_evidence.md", "diagnostic_2_7A.md"})

    def test_corrupt_or_missing_label_cannot_become_zero_geometry(self):
        self.fixtures()
        record = next(r for r in read_csv(self.inventory / "split_manifest.csv") if int(r["D00"]) > 0)
        (self.repo / "data/processed/roadguard_v1" / record["label_path"]).write_text("SYNTHETIC corruption")
        with self.assertRaisesRegex(ValueError, "YOLO metadata SHA"):
            self.analyze()
        self.assertFalse(self.output.exists())

    def test_reproducible_reports_and_refusal_to_overwrite(self):
        self.fixtures()
        self.analyze()
        second = self.repo / "reports/second_diagnostic"
        self.analyze(second)
        for p in self.output.iterdir():
            self.assertEqual(p.read_bytes(), (second / p.name).read_bytes())
        with self.assertRaisesRegex(ValueError, "already exists"):
            self.analyze()

    def test_prior_inventory_sha_mismatch_stops_analysis(self):
        self.fixtures()
        path = self.inventory / "manifest.csv"
        path.write_text(path.read_text(encoding="utf-8-sig") + "SYNTHETIC changed", encoding="utf-8-sig")
        with self.assertRaisesRegex(ValueError, "inventory manifest changed"):
            self.analyze()


if __name__ == "__main__":
    unittest.main()
