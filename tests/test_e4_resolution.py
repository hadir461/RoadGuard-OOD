"""SYNTHETIC E4 tests only: never import Torch or evaluate a model."""

import csv
import json
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image

from src.analysis import e4_validate as e4
from src.analysis.e4_compare import compare, load_receipt


def receipt(size, gains=None):
    gains = gains or dict.fromkeys(e4.CLASSES, 0.0)
    ap = {c: .21214+gains[c] for c in e4.CLASSES}
    return {"schema": "roadguard_E4_metrics_v1", "complete": True, "imgsz": size,
            "batch": 16, "split": "val", "images_seen": 1583, "instances": [529, 428, 825, 571],
            "checkpoint_sha256": e4.B2_SHA, "manifest_sha256": e4.VAL_SHA,
            "protocol_sha256": "SYNTHETIC_same_protocol", "script_sha256": e4.digest(e4.__file__),
            "versions": {"ultralytics": e4.VERSION}, "gpu": "SYNTHETIC GPU", "validation": e4.EXPECTED,
            "effective_args": {**e4.FIXED, "quantize": None, "imgsz": size, "batch": 16, "name": f"E4_B2_{size}"},
            "metrics": {"precision": .5, "recall": .4, "map50": .48208, "map50_95": sum(ap.values())/4,
                        "per_class_map50": dict.fromkeys(e4.CLASSES, .48208), "per_class_map50_95": ap}}


class E4MetricTests(unittest.TestCase):
    def test_real_object_api_class_indices_not_class_order_or_fallback_maps(self):
        box = SimpleNamespace(mp=.5, mr=.4, map50=.5, map=.25, ap_class_index=[2, 0, 3, 1],
                              ap50=[.6, .4, .7, .3], ap=[.3, .1, .4, .2])
        result = e4.extract_metrics(SimpleNamespace(box=box))
        self.assertEqual(result["per_class_map50_95"], {"D20": .3, "D00": .1, "D40": .4, "D10": .2})
        box.ap_class_index = [0, 1, 2]
        with self.assertRaises(ValueError):
            e4.extract_metrics(SimpleNamespace(box=box))

    def test_global_gain_boundary_is_inclusive_but_deployment_stays_640(self):
        result = compare(receipt(640), receipt(896, dict.fromkeys(e4.CLASSES, .015)))
        self.assertEqual(result["status"], "CANDIDATE_896_PENDING_TARGET_CPU_ONNX")
        self.assertEqual(result["deployment_resolution"], 640)
        self.assertFalse(result["deployment_change_approved"])
        self.assertEqual(result["criteria"]["ONNX_and_target_CPU_ratio_le_2"], "NOT_VERIFIED_IN_THIS_MISSION")

    def test_insufficient_global_gain_no_go(self):
        result = compare(receipt(640), receipt(896, dict.fromkeys(e4.CLASSES, .01499)))
        self.assertEqual(result["status"], "NO_GO_896_KEEP_640")

    def test_D20_D40_gain_required(self):
        result = compare(receipt(640), receipt(896, {"D00": .04, "D10": .04, "D20": 0, "D40": 0}))
        self.assertFalse(result["criteria"]["D20_or_D40_gain_ge_0_01"])

    def test_exact_rare_class_gain_and_max_class_drop_boundaries(self):
        result = compare(receipt(640), receipt(896, {"D00": .04, "D10": .02, "D20": .01, "D40": -.01}))
        self.assertTrue(result["criteria"]["D20_or_D40_gain_ge_0_01"])
        self.assertTrue(result["criteria"]["no_class_drop_gt_0_01"])
        result = compare(receipt(640), receipt(896, {"D00": .04, "D10": .01, "D20": .08, "D40": -.01001}))
        self.assertFalse(result["criteria"]["no_class_drop_gt_0_01"])

    def test_baseline_discrepancy_blocks_conclusion(self):
        a = receipt(640, dict.fromkeys(e4.CLASSES, .006))
        result = compare(a, receipt(896, dict.fromkeys(e4.CLASSES, .05)))
        self.assertFalse(result["criteria"]["baseline_compatible"])
        self.assertEqual(result["status"], "NO_GO_896_KEEP_640")

    def test_mismatched_batch_checkpoint_split_environment_rejected(self):
        for key, value in (("batch", 8), ("checkpoint_sha256", "other"), ("split", "test_ood"),
                           ("manifest_sha256", "other"), ("gpu", "SYNTHETIC other GPU"), ("script_sha256", "other")):
            a, b = receipt(640), receipt(896)
            b[key] = value
            with self.assertRaises(ValueError, msg=key):
                compare(a, b)

    def test_hidden_evaluator_change_and_missing_class_rejected(self):
        a, b = receipt(640), receipt(896)
        b["effective_args"]["rect"] = False
        with self.assertRaises(ValueError):
            compare(a, b)
        b = receipt(896)
        del b["metrics"]["per_class_map50"]["D10"]
        with self.assertRaises(ValueError):
            compare(a, b)

    def test_fp32_canonicalization_and_invalid_fp16(self):
        args = {**e4.FIXED, "quantize": None, "batch": 16, "imgsz": 640}
        e4.validate_effective(args, 16, 640)
        args["quantize"] = 16
        with self.assertRaises(ValueError):
            e4.validate_effective(args, 16, 640)


class E4IntegrityTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="SYNTHETIC_E4_")
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.root, self.tools = self.base / "SYNTHETIC_existing_dataset", self.base / "tools"
        self.tools.mkdir()
        rows = []
        for i in range(5):
            country = "India" if i < 3 else "Japan"
            image = self.root / f"images/val/SYNTHETIC_{country}_{i}.png"
            label = self.root / f"labels/val/SYNTHETIC_{country}_{i}.txt"
            image.parent.mkdir(parents=True, exist_ok=True)
            label.parent.mkdir(parents=True, exist_ok=True)
            with Image.new("RGB", (12, 12), (i*30, 40, 60)) as im:
                im.save(image)
            label.write_text(f"{i} .5 .5 .2 .2\n" if i < 4 else "", encoding="utf-8")
            rows.append(dict(split="val_id", country=country, image_path=image.relative_to(self.root).as_posix(),
                             label_path=label.relative_to(self.root).as_posix(), image_sha256=e4.digest(image), label_sha256=e4.digest(label),
                             **{c: int(j == i) for j, c in enumerate(e4.CLASSES)}))
        self.manifest = self.tools / "val_id.csv"
        with self.manifest.open("x", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=tuple(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        self.weights = self.base / "SYNTHETIC_best.pt"
        self.weights.write_bytes(b"SYNTHETIC fake checkpoint, never loaded")
        for name, value in (("B2_SHA", e4.digest(self.weights)), ("VAL_SHA", e4.digest(self.manifest)),
                            ("EXPECTED", {"images": 5, "countries": {"India": 3, "Japan": 2}, "instances": dict.fromkeys(e4.CLASSES, 1), "empty_labels": 1})):
            patcher = patch.object(e4, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        scripts = {}
        for name, source in (("e4_validate.py", Path(e4.__file__)),
                             ("e4_compare.py", Path(e4.__file__).with_name("e4_compare.py")),
                             ("kaggle_test_runtime.py", Path(e4.label_counts.__code__.co_filename))):
            shutil.copyfile(source, self.tools / name)
            scripts[name] = e4.digest(self.tools / name)
        e4.write_json(self.tools / "e4_protocol.json", e4.protocol(scripts))

    def test_verification_is_read_only_and_empty_labels_are_counted(self):
        before = {p: e4.digest(p) for p in self.base.rglob("*") if p.is_file()}
        _, stats = e4.verify(self.tools, self.root, self.weights)
        self.assertEqual(stats["empty_labels"], 1)
        self.assertEqual(before, {p: e4.digest(p) for p in before})

    def test_dataset_mutation_and_extra_validation_file_rejected(self):
        extra = self.root / "images/val/SYNTHETIC_extra.jpg"
        extra.write_bytes(b"SYNTHETIC extra")
        with self.assertRaisesRegex(ValueError, "extra"):
            e4.verify(self.tools, self.root, self.weights)

    def test_label_mutation_rejected(self):
        label = next((self.root / "labels/val").glob("*"))
        label.write_text("0 .5 .5 .1 .1")
        with self.assertRaisesRegex(ValueError, "SHA"):
            e4.verify(self.tools, self.root, self.weights)

    def test_protocol_mutation_rejected(self):
        p = self.tools / "e4_protocol.json"
        frozen = json.loads(p.read_text())
        frozen["resolutions"].append(1024)
        p.write_text(json.dumps(frozen))
        with self.assertRaisesRegex(ValueError, "protocol"):
            e4.verify(self.tools, self.root, self.weights)

    def test_no_execution_without_approval_or_on_windows(self):
        for approved in (False, True):
            with self.assertRaises(ValueError):
                e4.run(self.tools, self.root, self.weights, self.base / "never_created", approved=approved)
        self.assertFalse((self.base / "never_created").exists())

    def test_native_outputs_tampering_rejected(self):
        native = self.base / "SYNTHETIC_native.txt"
        native.write_text("SYNTHETIC plot")
        value = receipt(640)
        value["native_artifacts_sha256"] = {native.name: e4.digest(native)}
        path = self.base / "e4_metrics.json"
        e4.write_json(path, value)
        self.assertEqual(load_receipt(path), value)
        native.write_text("SYNTHETIC tampered")
        with self.assertRaisesRegex(ValueError, "SHA"):
            load_receipt(path)


if __name__ == "__main__":
    unittest.main()
