"""Synthetic B4 archives only. No real checkpoints, model loading or MLflow dependency."""

import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from src.mlops import b4_history as b4
from src.mlops.history import HISTORY_KEYS, fingerprint, sha256


class B4EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="synthetic_b4_")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.base = self.root / b4.B4_BASE
        self.base.mkdir(parents=True)
        self.write("weights/best.pt", "SYNTHETIC bytes, never a real checkpoint")
        self.digest = sha256(self.base / "weights/best.pt")
        self.addCleanup(patch.stopall)
        patch.object(b4, "B4_SHA", self.digest).start()
        self.write("args.yaml", "epochs: 2\nname: B4_synthetic\nseed: 42\nmodel: synthetic_resume.pt\n")
        with (self.base / "results.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["epoch", *HISTORY_KEYS])
            writer.writeheader()
            for epoch, score in [(1, 0.2), (2, 0.1)]:
                writer.writerow({"epoch": epoch, **{k: score for k in HISTORY_KEYS}})
        self.write("scientific_protocol.json", {"pretrained_sha256": "a"*64,
                   "frozen_validation_manifest_sha256": "b"*64})
        self.write("input_provenance/preflight.json", {
            "protocol_sha256": sha256(self.base / "scientific_protocol.json"),
            "pretrained_sha256": "a"*64,
            "stats": {"splits": {"train_id": {"images": 12673}, "val_id": {"images": 1583}},
                      "countries": {"train_id": {"India": 5718, "Japan": 6955},
                                    "val_id": {"India": 713, "Japan": 870}}}})
        self.write("environment.json", {"ultralytics": "8.4.211"})
        self.manifest = {"architecture": "YOLO11s", "epochs_completed": 2,
                         "best_epoch": 2, "best_validation_map50_95": 0.2,
                         "files_sha256": {p.relative_to(self.base).as_posix(): sha256(p)
                                          for p in self.base.rglob("*") if p.is_file()}}
        self.write("archive_manifest.json", self.manifest)
        self.eval_records = {}
        for split, relative in b4.EVALUATIONS.items():
            folder = self.root / relative
            source_manifest = self.root / f"reports/data_preparation/{split}.csv"
            source_manifest.parent.mkdir(parents=True, exist_ok=True)
            source_manifest.write_text("SYNTHETIC manifest only", encoding="utf-8")
            shared = {"manifest_sha256": sha256(source_manifest), "image_order_sha256": "c"*64,
                      "protocol_sha256": "d"*64, "evaluator_sources_sha256": {},
                      "versions": {"ultralytics": "8.4.211"}, "gpu": {"name": "synthetic"},
                      "images_seen": 1582 if split == "test_id" else 2829, "instances": 2,
                      "complete": True, "split": split, "precision": ["torch.float32"],
                      "effective_args": {"imgsz": 640, "batch": 16, "conf": 0.001, "iou": 0.7,
                                         "max_det": 300, "augment": False, "agnostic_nms": False,
                                         "seed": 42, "rect": True, "quantize": None, "split": "test"},
                      "metrics": {"map50_95": 0.1, "per_class_map50_95": {"D00": 0.12}},
                      "checkpoint_metadata": {"train_metrics": {"metrics/mAP50-95(B)": 0.2}},
                      "script_sha256": fingerprint("unused"), "speed_ms_per_image": {"inference": 1.0},
                      "artifacts_sha256": {}}
            code = folder / "code/compare_b2_b4.py"
            code.parent.mkdir(parents=True)
            code.write_text("# Synthetic script, never executed", encoding="utf-8")
            shared["script_sha256"] = sha256(code)
            for model, digest in [("B2", b4.B2_SHA), ("B4", self.digest)]:
                p = folder / f"evaluation/{model}_{split}/metrics.json"
                p.parent.mkdir(parents=True)
                data = {**shared, "model": model, "checkpoint_sha256": digest}
                p.write_text(json.dumps(data), encoding="utf-8")
                self.eval_records[(split, model)] = (p, data)
            for name in ["evaluation/comparison.json", "evaluation/execution_protocol.json", "code/patch_provenance.json"]:
                (folder / name).write_text("{}", encoding="utf-8")
            self.refresh_evaluation(split)

    def write(self, name, value):
        path = self.base / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value) if isinstance(value, dict) else value, encoding="utf-8")

    def refresh_evaluation(self, split):
        folder = self.root / b4.EVALUATIONS[split]
        evidence = {"files_sha256": {p.relative_to(folder).as_posix(): sha256(p)
                    for p in folder.rglob("*") if p.is_file() and p.name != "evidence_manifest.json"}}
        (folder / "evidence_manifest.json").write_text(json.dumps(evidence), encoding="utf-8")

    def change_evaluation(self, split, key, value):
        p, data = self.eval_records[(split, "B4")]
        data[key] = value
        p.write_text(json.dumps(data), encoding="utf-8")
        self.refresh_evaluation(split)

    def test_namespaces_roles_epochs_and_no_fabricated_validation_class_ap(self):
        entry = b4.build_b4_catalog(self.root)["experiments"]["B4"]
        self.assertEqual(entry["tags"]["model_role"], "challenger")
        self.assertEqual(entry["metrics"]["val_id.best_logged_epoch"], 1)
        self.assertEqual(entry["params"]["provenance.manifest_best_epoch"], "2")
        self.assertTrue(entry["epoch_provenance"]["disagreement"])
        self.assertIn("test_id.class.D00.map50_95", entry["metrics"])
        self.assertIn("ood_diagnostic.Czech.class.D00.map50_95", entry["metrics"])
        self.assertFalse(any(k.startswith("val_id.class.") for k in entry["metrics"]))
        self.assertEqual(entry["params"]["train.model"], "synthetic_resume.pt")

    def test_reproducible_catalog_and_source_bytes_unchanged(self):
        before = {p: sha256(p) for p in self.root.rglob("*") if p.is_file()}
        self.assertEqual(b4.build_b4_catalog(self.root), b4.build_b4_catalog(self.root))
        self.assertEqual(before, {p: sha256(p) for p in before})

    def test_changed_checkpoint_refused(self):
        self.write("weights/best.pt", "SYNTHETIC tampering")
        with self.assertRaisesRegex(ValueError, "SHA mismatch"):
            b4.build_b4_catalog(self.root)

    def test_changed_evaluation_refused(self):
        p, _ = self.eval_records[("test_id", "B4")]
        p.write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "SHA mismatch"):
            b4.build_b4_catalog(self.root)

    def test_wrong_evaluation_checkpoint_refused(self):
        self.change_evaluation("test_id", "checkpoint_sha256", "f"*64)
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            b4.build_b4_catalog(self.root)

    def test_different_image_order_refused(self):
        self.change_evaluation("test_id", "image_order_sha256", "f"*64)
        with self.assertRaisesRegex(ValueError, "Unpaired evaluation"):
            b4.build_b4_catalog(self.root)

    def test_protocol_change_refused(self):
        p, data = self.eval_records[("test_ood", "B4")]
        data["effective_args"] = {**data["effective_args"], "conf": 0.25}
        self.change_evaluation("test_ood", "effective_args", data["effective_args"])
        with self.assertRaisesRegex(ValueError, "Unexpected evaluation protocol"):
            b4.build_b4_catalog(self.root)

    def test_unknown_classes_and_missing_metrics(self):
        self.change_evaluation("test_id", "metrics", {"map50": 0.2, "per_class_map50": {"Repair": 0.3}})
        with self.assertRaisesRegex(ValueError, "Unknown evaluation class"):
            b4.build_b4_catalog(self.root)

    def test_unsafe_manifest_paths_refused(self):
        self.manifest["files_sha256"]["../../outside.txt"] = "f"*64
        self.write("archive_manifest.json", self.manifest)
        with self.assertRaisesRegex(ValueError, "Unsafe source path"):
            b4.build_b4_catalog(self.root)


if __name__ == "__main__":
    unittest.main()
