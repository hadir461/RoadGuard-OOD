"""SYNTHETIC cohorts/results only; no Torch, GPU, checkpoint loading or inference."""

import copy
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from src.analysis import compare_b2_b4 as paired


class PairedEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="SYNTHETIC_B2_B4_")
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.tools, self.root = self.base / "toolkit", self.base / "dataset"
        self.tools.mkdir()
        self.rows = []
        for i in range(5):
            country = "India" if i < 3 else "Japan"
            image = self.root / f"images/test_id/SYNTHETIC_{i}.jpg"
            label = self.root / f"labels/test_id/SYNTHETIC_{i}.txt"
            for p in (image, label):
                p.parent.mkdir(parents=True, exist_ok=True)
            image.write_bytes(f"SYNTHETIC_NOT_DECODED_{i}".encode())
            label.write_text(f"{i} .5 .5 .2 .2\n" if i < 4 else "")
            self.rows.append({"split": "test_id", "country": country, "image_path": image.relative_to(self.root).as_posix(),
                              "label_path": label.relative_to(self.root).as_posix(), "image_sha256": paired.digest(image),
                              "label_sha256": paired.digest(label), **{c: int(j == i) for j, c in enumerate(paired.CLASSES)}})
        self.manifest = self.tools / "test_id.csv"
        self.write_manifest()
        self.checkpoints = {}
        for model in ("B2", "B4"):
            file = self.tools / f"SYNTHETIC_{model}.pt"
            file.write_bytes(f"SYNTHETIC_NOT_A_CHECKPOINT_{model}".encode())
            self.checkpoints[model] = file
        self.expected = {"test_id": {"images": 5, "countries": {"India": 3, "Japan": 2}, "empty_labels": 1, "instances": dict.fromkeys(paired.CLASSES, 1)},
                         "test_ood": copy.deepcopy(paired.EXPECTED["test_ood"])}
        for name, value in (("CHECKPOINTS", {m: paired.digest(p) for m, p in self.checkpoints.items()}),
                            ("MANIFESTS", {"test_id": paired.digest(self.manifest), "test_ood": "SYNTHETIC_OOD"}), ("EXPECTED", self.expected)):
            self.addCleanup(patch.stopall)
            patch.object(paired, name, value).start()
        self.protocol = {"schema": paired.SCHEMA, "checkpoints": paired.CHECKPOINTS, "manifests": paired.MANIFESTS,
                         "expected": paired.EXPECTED, "fixed": paired.FIXED, "files_sha256": {}}
        (self.tools / "comparison_protocol.json").write_text(json.dumps(self.protocol))

    def write_manifest(self):
        with self.manifest.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(self.rows[0]))
            writer.writeheader()
            writer.writerows(self.rows)

    def receipt(self, model, value=.2):
        return {"schema": paired.SCHEMA, "complete": True, "model": model, "checkpoint_sha256": paired.CHECKPOINTS[model],
                "effective_args": {**paired.FIXED, "quantize": None}, "split": "test_id", "manifest_sha256": paired.MANIFESTS["test_id"],
                "protocol_sha256": paired.digest(self.tools / "comparison_protocol.json"), "versions": {"ultralytics": paired.VERSION, "torch": "SYNTHETIC"},
                "gpu": {"name": "SYNTHETIC_GPU"}, "evaluator_sources_sha256": {"validator": "SYNTHETIC_SHA"}, "script_sha256": "SYNTHETIC_SHA",
                "image_order_sha256": "SYNTHETIC_SAME_ORDER", "cohort": self.expected["test_id"], "precision": ["torch.float32"],
                "metrics": {"precision": value, "recall": value, "map50": value, "map50_95": value,
                            "per_class_map50": dict.fromkeys(paired.CLASSES, value), "per_class_map50_95": dict.fromkeys(paired.CLASSES, value)},
                "speed_ms_per_image": {"inference": 2.0 if model == "B2" else 3.0}}

    def test_frozen_cohort_associations_bounds_hashes_and_no_source_changes(self):
        before = {p: paired.digest(p) for p in self.root.rglob("*") if p.is_file()}
        _, rows, stats = paired.verify(self.tools, self.root, self.checkpoints)
        self.assertEqual(stats, self.expected["test_id"])
        self.assertEqual(len(rows), 5)
        self.assertEqual(before, {p: paired.digest(p) for p in before})

    def test_changed_checkpoint_or_manifest_rejected(self):
        self.checkpoints["B4"].write_bytes(b"CHANGED")
        with self.assertRaisesRegex(ValueError, "best.pt"):
            paired.verify(self.tools, self.root, self.checkpoints)
        self.manifest.write_text("CHANGED")
        with self.assertRaisesRegex(ValueError, "manifest SHA"):
            paired.verify_dataset(self.tools, self.root, "test_id")

    def test_extra_or_missing_assets_are_rejected(self):
        extra = self.root / "images/test_id/EXTRA_SYNTHETIC.jpg"
        extra.write_bytes(b"SYNTHETIC")
        with self.assertRaisesRegex(ValueError, "extra"):
            paired.verify_dataset(self.tools, self.root, "test_id")
        extra.unlink()
        (self.root / self.rows[0]["label_path"]).unlink()
        with self.assertRaises(FileNotFoundError):
            paired.verify_dataset(self.tools, self.root, "test_id")

    def test_Czech_or_train_row_cannot_enter_ID(self):
        for key, value in (("country", "Czech"), ("split", "train_id"), ("image_path", "images/train/SYNTHETIC.jpg")):
            row = self.rows[0].copy()
            self.rows[0][key] = value
            self.write_manifest()
            with patch.dict(paired.MANIFESTS, {"test_id": paired.digest(self.manifest)}), self.assertRaisesRegex(ValueError, "contamination"):
                paired.verify_dataset(self.tools, self.root, "test_id")
            self.rows[0] = row

    def test_unknown_class_and_invalid_box_rejected_with_updated_file_SHA(self):
        label = self.root / self.rows[0]["label_path"]
        for text in ("4 .5 .5 .2 .2", "0 .1 .1 .9 .9", "0 nan .5 .2 .2"):
            label.write_text(text)
            self.rows[0]["label_sha256"] = paired.digest(label)
            self.write_manifest()
            with patch.dict(paired.MANIFESTS, {"test_id": paired.digest(self.manifest)}), self.assertRaises(ValueError):
                paired.verify_dataset(self.tools, self.root, "test_id")

    def test_absolute_relative_gains_and_latency_direction(self):
        result = paired.compare_receipts(self.receipt("B2"), self.receipt("B4", .25))
        row = next(r for r in result["comparison"] if r["metric"] == "map50_95")
        self.assertAlmostEqual(row["delta_B4_minus_B2"], .05)
        self.assertAlmostEqual(row["delta_percentage_points"], 5)
        self.assertAlmostEqual(row["relative_change_percent"], 25)
        self.assertEqual(result["comparison"][-1]["better_direction"], "lower")
        self.assertFalse(result["automatic_promotion"])
        self.assertIsNone(paired.gains(0, .1)["relative_change_percent"])

    def test_negative_gain_and_zero_denominator_are_not_fabricated(self):
        self.assertAlmostEqual(paired.gains(.2, .1)["relative_change_percent"], -50)
        self.assertIsNone(paired.gains(0, 0)["relative_change_percent"])
        with self.assertRaises(ValueError):
            paired.gains(float("nan"), .1)

    def test_mismatched_conditions_cannot_be_compared(self):
        for key, value in (("split", "test_ood"), ("manifest_sha256", "OTHER"), ("versions", {}), ("gpu", {}),
                           ("evaluator_sources_sha256", {}), ("image_order_sha256", "OTHER"), ("precision", ["torch.float16"]),
                           ("checkpoint_sha256", "OTHER"), ("complete", False)):
            a, b = self.receipt("B2"), self.receipt("B4")
            b[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                paired.compare_receipts(a, b)
        for key, value in (("conf", .25), ("iou", .5), ("batch", 8), ("imgsz", 896), ("quantize", 16), ("augment", True)):
            a, b = self.receipt("B2"), self.receipt("B4")
            b["effective_args"][key] = value
            with self.assertRaises(ValueError):
                paired.compare_receipts(a, b)

    def test_missing_class_or_fake_global_mean_is_rejected(self):
        a, b = self.receipt("B2"), self.receipt("B4")
        del b["metrics"]["per_class_map50_95"]["D40"]
        with self.assertRaises(ValueError):
            paired.compare_receipts(a, b)
        b = self.receipt("B4")
        b["metrics"]["map50_95"] = .9
        with self.assertRaises(ValueError):
            paired.compare_receipts(a, b)

    def test_confusion_export_preserves_orientation_and_background(self):
        matrix = [[int(i == j) for j in range(5)] for i in range(5)]
        result = paired.export_matrix(matrix, self.base)
        self.assertEqual(result["rows"], "predicted")
        with (self.base / "confusion_matrix_counts.csv").open() as f:
            rows = list(csv.reader(f))
        self.assertEqual(rows[0], ["predicted_vs_true", *paired.CLASSES, "background"])
        self.assertFalse(paired.export_matrix(None, self.base)["available"])
        with self.assertRaises(ValueError):
            paired.export_matrix([[0]], self.base)

    def test_OOD_requires_complete_ID_evidence_without_gain_selection(self):
        with self.assertRaises(ValueError):
            paired.check_id_evidence(self.tools, None)
        for m in ("B2", "B4"):
            folder = self.base / f"{m}_test_id"
            folder.mkdir()
            (folder / "metrics.json").write_text(json.dumps(self.receipt(m, .3 if m == "B2" else .2)))
        proof = paired.check_id_evidence(self.tools, self.base)
        self.assertTrue(proof["complete"])  # B4 loss is not a reason to tune or suppress the diagnostic.

    def test_execution_is_gated_before_GPU_imports(self):
        with self.assertRaisesRegex(ValueError, "approval"):
            paired.run_pair(self.tools, self.root, self.checkpoints, self.base / "out")
        with self.assertRaisesRegex(ValueError, "Kaggle"):
            paired.run_pair(self.tools, self.root, self.checkpoints, self.base / "out", approved=True)


if __name__ == "__main__":
    unittest.main()
