"""Synthetic archived records only; no training, model or MLflow dependency."""

import csv
import json
from pathlib import Path
import tempfile
import unittest

from src.mlops.history import (HISTORY_KEYS, best_logged, evaluation_metrics,
                               fingerprint, manifest_stats, read_args, read_history, sha256)


class HistoricalEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def write(self, name, contents):
        path = self.root / name
        path.write_text(contents, encoding="utf-8")
        return path

    def history(self, scores=(0.2, 0.3, 0.25)):
        path = self.root / "synthetic_results.csv"
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=["epoch", *HISTORY_KEYS])
            writer.writeheader()
            for epoch, score in enumerate(scores, 1):
                row = {key: 0.1 for key in HISTORY_KEYS}
                writer.writerow({**row, "epoch": epoch, "metrics/mAP50-95(B)": score})
        return path

    def test_scalar_yaml_types_and_windows_path(self):
        path = self.write("args.yaml", 'seed: 42\npretrained: true\nresume: false\nmodel: C:/models/yolo11n.pt\ndevice: "0"\nconf: null\n')
        args = read_args(path)
        self.assertEqual(args["seed"], 42)
        self.assertIs(args["pretrained"], True)
        self.assertIs(args["resume"], False)
        self.assertIsNone(args["conf"])
        self.assertEqual(args["device"], "0")
        self.assertEqual(args["model"], "C:/models/yolo11n.pt")

    def test_yaml_rejects_duplicates_and_nested_structures(self):
        for content in ("seed: 42\nseed: 7", "data:\n  train: x", "data: [x, y]", "model: !!python/object:x"):
            with self.subTest(content=content), self.assertRaises(ValueError):
                read_args(self.write("args.yaml", content))

    def test_history_keeps_actual_epoch_and_best_not_final(self):
        rows = read_history(self.history())
        self.assertEqual(best_logged(rows)["epoch"], 2)
        self.assertEqual(rows[-1]["history.val_id.map50_95"], 0.25)
        self.assertEqual(len(rows), 3)

    def test_history_rejects_nonfinite(self):
        with self.assertRaises(ValueError):
            read_history(self.history((float("nan"),)))

    def test_history_rejects_duplicate_epochs(self):
        path = self.history()
        lines = path.read_text().splitlines()
        lines[2] = lines[1]
        path.write_text("\n".join(lines))
        with self.assertRaises(ValueError):
            read_history(path)

    def test_missing_class_metrics_not_fabricated(self):
        self.assertEqual(evaluation_metrics({"map50_95": 0.2}, "test_id"), {"test_id.map50_95": 0.2})

    def test_diagnostic_namespace_and_class_metrics(self):
        metrics = evaluation_metrics({"map50": 0.2, "per_class_map50_95": {"D20": 0.1}}, "ood_diagnostic.Czech")
        self.assertEqual(metrics["ood_diagnostic.Czech.class.D20.map50_95"], 0.1)
        self.assertFalse(any(k.startswith("val_id") for k in metrics))

    def test_evaluation_rejects_unknown_class_and_invalid_scores(self):
        for data in ({"map50": -1}, {"map50": float("inf")}, {"map50": True},
                     {"per_class_map50": {"Repair": 0.2}}):
            with self.subTest(data=data), self.assertRaises(ValueError):
                evaluation_metrics(data, "test_id")

    def test_fingerprint_order_independent_and_sha_read_only(self):
        self.assertEqual(fingerprint({"a": 1, "b": 2}), fingerprint({"b": 2, "a": 1}))
        path = self.write("synthetic.pt", "not a real checkpoint")
        original = path.read_bytes()
        self.assertEqual(len(sha256(path)), 64)
        self.assertEqual(path.read_bytes(), original)

    def manifest(self, country="India", split="val_id"):
        row = dict(source_image="synthetic.jpg", image_path="images/val/synthetic.jpg",
                   label_path="labels/val/synthetic.txt", image_sha256="a"*64, label_sha256="b"*64,
                   group_id="synthetic-group", country=country, split=split, D00="1", D10="0", D20="0", D40="0")
        path = self.root / "manifest.csv"
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            writer.writeheader()
            writer.writerow(row)
        return path

    def test_common_validation_fingerprint(self):
        first = manifest_stats(self.manifest())
        self.assertEqual(first[0]["val_id"]["countries"], {"India": 1})
        self.assertEqual(first[1], manifest_stats(self.manifest())[1])
        self.assertNotEqual(first[1], manifest_stats(self.manifest("Japan"))[1])

    def test_manifest_rejects_czech_and_tests(self):
        for country, split in (("Czech", "train_id"), ("India", "test_id")):
            with self.subTest(country=country, split=split), self.assertRaises(ValueError):
                manifest_stats(self.manifest(country, split))


if __name__ == "__main__":
    unittest.main()
