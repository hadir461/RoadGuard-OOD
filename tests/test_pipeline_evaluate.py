"""SYNTHETIC data, checkpoints and fake engines only. No real evaluation/train.

Each test owns a temporary repository. Existing data/train stages build their
contracts against synthetic fixtures, with the training engine explicitly mocked.
No synthetic numbers are used as scientific project results.
"""

import copy
import csv
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import zipfile

import yaml

from src.pipeline import data, train, evaluate


class SyntheticBox:
    def __init__(self, value=0.25):
        self.map = self.map50 = self.map75 = self.mp = self.mr = value
        self.ap_class_index = [0, 1, 2, 3]
        self.all_ap = [[value] * 10 for _ in range(4)]

    def class_result(self, i):
        return (self.mp, self.mr, self.all_ap[i][0], sum(self.all_ap[i]) / 10)


class PipelineEvaluateTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="roadguard-eval-SYNTHETIC-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.output = self.root / data.OUTPUT
        self.source = self.root / data.SOURCE
        self.params = {
            "pipeline": {"profile": "smoke", "output_dir": data.OUTPUT,
                         "scientific_comparison": False, "promote_model": False},
            "data": {"source": data.SOURCE, "train_split": "train", "val_split": "val",
                     "train_images": 5, "val_images": 5, "seed": 42, "classes": list(data.CLASSES)},
            "train": {"architecture": "yolo11n.yaml", "pretrained": False, "epochs": 1, "imgsz": 320,
                      "batch": 4, "device": "cpu", "workers": 0, "seed": 42, "optimizer": "AdamW",
                      "lr0": 0.001, "deterministic": True, "amp": False, "plots": False},
            "evaluate": {"split": "val", "imgsz": 320, "batch": 4, "device": "cpu", "workers": 0,
                         "conf": 0.001, "iou": 0.7, "max_det": 300, "plots": False},
        }
        self.write_params()
        for split in ("train", "val"):
            for kind in ("images", "labels"):
                (self.source / kind / split).mkdir(parents=True)
            for i in range(5):
                stem = f"SYNTHETIC_{split}_{i}"
                (self.source / "images" / split / (stem + ".jpg")).write_bytes(b"SYNTHETIC nondecoded image")
                (self.source / "labels" / split / (stem + ".txt")).write_text(
                    f"{i} 0.5 0.5 0.2 0.2\n" if i < 4 else "", encoding="utf-8")
        (self.source / "data.yaml").write_text(yaml.safe_dump(
            {"names": list(data.CLASSES), "train": "images/train", "val": "images/val"}), encoding="utf-8")
        architecture = self.root / "SYNTHETIC-yolo11.yaml"
        architecture.write_bytes(b"SYNTHETIC architecture for mocked training")
        font = self.root / "SYNTHETIC-font.ttf"
        font.write_bytes(b"SYNTHETIC font")
        self.environment = {"versions": {"ultralytics": train.ULTRALYTICS_VERSION, "python": "synthetic"},
                            "architecture": architecture, "font": font, "problems": []}
        self.calls = []

    def write_params(self):
        (self.root / "params.yaml").write_text(yaml.safe_dump(self.params), encoding="utf-8")

    def config(self):
        return evaluate.load_config(root=self.root)

    def snapshot(self):
        return {p.relative_to(self.root).as_posix():
                (p.read_bytes(), p.stat().st_ino, p.stat().st_mtime_ns, p.stat().st_nlink)
                for p in self.root.rglob("*") if p.is_file()}

    def training_fixture(self, config, workspace, environment):
        """Only the tests can substitute these dummy PT/CSV bytes for a trainer."""
        folder = workspace / "run"
        (folder / "weights").mkdir(parents=True)
        for name in ("best.pt", "last.pt"):
            with zipfile.ZipFile(folder / "weights" / name, "w") as z:
                z.writestr("archive/data.pkl", b"SYNTHETIC non-pickle model")
                z.writestr("archive/version", "3")
        with (folder / "results.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["epoch", *train.LOSSES, *train.METRICS])
            w.writerow([1, *([1] * len(train.LOSSES)), *([0.01] * len(train.METRICS))])
        return {"architecture": "YOLO11n", "scale": "n", "returned_metrics": {"metrics/mAP50-95(B)": 0.01},
                "used_statistics": train.verify_inputs(config)["statistics"]}

    def make_inputs(self):
        dc = data.load_config(root=self.root)
        data.validate(dc)
        data.prepare(dc)
        with patch.object(train, "prerequisites", return_value=self.environment), \
                patch.object(train, "_run_engine", side_effect=self.training_fixture):
            train.run(train.load_config(root=self.root))
        return self.config()

    def result(self, value=0.25):
        return SimpleNamespace(box=SyntheticBox(value), names=dict(enumerate(data.CLASSES)))

    def engine(self, config, workspace, environment, inputs):
        self.calls.append((config, workspace, environment, inputs))
        (workspace / "dataset/labels/val.cache").write_bytes(b"SYNTHETIC validator cache")
        next((workspace / "dataset/images/val").glob("*.jpg")).write_bytes(b"SYNTHETIC working-copy rewrite")
        return {"result": self.result(), "images_seen": inputs["statistics"]["val"]["images"],
                "instances_per_class": [inputs["statistics"]["val"]["per_class"][c]["instances"] for c in data.CLASSES],
                "image_order_sha256": data._sha(b"SYNTHETIC image order")}

    def run_fake(self, config, engine=None, check_only=False):
        with patch.object(train, "prerequisites", return_value=self.environment), \
                patch.object(evaluate, "_run_engine", side_effect=engine or self.engine) as mocked:
            result = evaluate.run(config, check_only=check_only)
            return result, mocked.call_count

    def no_evaluation(self):
        self.assertFalse((self.output / "evaluation").exists())
        self.assertEqual(list(self.output.glob(".evaluation-*")), [])

    def test_load_configuration(self):
        config = self.config()
        self.assertEqual(config.evaluate, self.params["evaluate"])
        self.assertEqual(config.training.train, self.params["train"])

    def test_invalid_evaluate_parameters(self):
        original = copy.deepcopy(self.params["evaluate"])
        for key, value in [("imgsz", 321), ("imgsz", 640), ("batch", 0), ("batch", True), ("batch", 16),
                           ("workers", 1), ("device", "0"), ("plots", True), ("conf", float("nan")),
                           ("conf", float("inf")), ("conf", -0.1), ("conf", "0.1"), ("iou", 1.1),
                           ("iou", False), ("max_det", 0), ("max_det", 301), ("project", "historical")]:
            with self.subTest(key=key, value=value):
                self.params["evaluate"] = {**original, key: value}
                self.write_params()
                with self.assertRaises(evaluate.EvaluationError):
                    self.config()
        del self.params["evaluate"]["conf"]
        self.write_params()
        with self.assertRaises(evaluate.EvaluationError):
            self.config()

    def test_other_splits_and_scientific_flags_refused(self):
        for split in ("train", "test", "test_id", "test_ood", "Czech", "Norway"):
            with self.subTest(split=split):
                self.params["evaluate"]["split"] = split
                self.write_params()
                with self.assertRaises(evaluate.EvaluationError):
                    self.config()
        self.params["evaluate"]["split"] = "val"
        for flag in ("scientific_comparison", "promote_model"):
            self.params["pipeline"][flag] = True
            self.write_params()
            with self.assertRaises(data.DataError):
                self.config()
            self.params["pipeline"][flag] = False

    def test_missing_real_inputs_check_only_fails_without_output(self):
        with self.assertRaisesRegex(evaluate.EvaluationError, "Missing smoke evaluation inputs"):
            self.run_fake(self.config(), check_only=True)
        self.assertFalse(self.output.exists())

    def test_missing_checkpoint_never_uses_historical_fallback(self):
        config = self.make_inputs()
        checkpoint = self.root / evaluate.CHECKPOINT
        shutil.copy2(checkpoint, self.root / "B2_best.pt")
        checkpoint.unlink()
        with self.assertRaisesRegex(evaluate.EvaluationError, "weights/best.pt"):
            self.run_fake(config)
        self.assertEqual(self.calls, [])
        self.no_evaluation()

    def test_empty_or_corrupt_checkpoint_refused(self):
        config = self.make_inputs()
        for payload in (b"", b"SYNTHETIC not a PT archive"):
            with self.subTest(payload=payload):
                (self.root / evaluate.CHECKPOINT).write_bytes(payload)
                with self.assertRaises(evaluate.EvaluationError):
                    self.run_fake(config)
                self.no_evaluation()

    def test_checkpoint_sha_mismatch_refused(self):
        config = self.make_inputs()
        with zipfile.ZipFile(self.root / evaluate.CHECKPOINT, "a") as z:
            z.writestr("archive/SYNTHETIC-modification", b"changed")
        with self.assertRaisesRegex(evaluate.EvaluationError, "SHA-256"):
            self.run_fake(config)
        self.no_evaluation()

    def test_failed_inconsistent_or_invalid_training_report(self):
        config = self.make_inputs()
        path = self.root / evaluate.TRAIN_REPORT
        original = json.loads(path.read_bytes())
        for key, value in [("status", "failed"), ("training_executed", False), ("scale", "s"),
                           ("initialization", "pretrained"), ("epochs_completed", 99), ("promote_model", True),
                           ("configured_train_parameters", {})]:
            with self.subTest(key=key):
                path.write_text(json.dumps({**original, key: value}), encoding="utf-8")
                with self.assertRaises(evaluate.EvaluationError):
                    self.run_fake(config)
        path.write_text("[]", encoding="utf-8")
        with self.assertRaises(evaluate.EvaluationError):
            self.run_fake(config)
        self.no_evaluation()

    def test_provenance_hashes_are_verified(self):
        config = self.make_inputs()
        path = self.root / evaluate.TRAIN_REPORT
        original = json.loads(path.read_bytes())
        for key in ("training_module_sha256", "data_module_sha256", "validation_report", "prepared_dataset", "params"):
            with self.subTest(key=key):
                report = copy.deepcopy(original)
                if isinstance(report["provenance"][key], dict):
                    report["provenance"][key] = {}
                else:
                    report["provenance"][key] = "0" * 64
                path.write_text(json.dumps(report), encoding="utf-8")
                with self.assertRaises(evaluate.EvaluationError):
                    self.run_fake(config)

    def test_data_report_invalid_or_inconsistent_refused(self):
        config = self.make_inputs()
        path = self.output / "data_validation.json"
        report = json.loads(path.read_bytes())
        report["selection"]["val"]["images"] = 99
        for payload in ("not JSON", "[]", json.dumps(report)):
            with self.subTest(payload=payload[:15]):
                path.write_text(payload, encoding="utf-8")
                with self.assertRaises(evaluate.EvaluationError):
                    self.run_fake(config)

    def test_incomplete_or_changed_prepared_dataset_refused(self):
        config = self.make_inputs()
        image = next((self.output / "dataset/images/val").glob("*.jpg"))
        image.write_bytes(b"SYNTHETIC changed image")
        with self.assertRaisesRegex(evaluate.EvaluationError, "SHA-256"):
            self.run_fake(config)
        image.unlink()
        with self.assertRaisesRegex(evaluate.EvaluationError, "Incomplete prepared dataset"):
            self.run_fake(config)
        self.no_evaluation()

    def test_evaluate_only_change_is_accepted_without_rewriting_old_reports(self):
        self.make_inputs()
        data_before = (self.output / "data_validation.json").read_bytes()
        train_before = (self.root / evaluate.TRAIN_REPORT).read_bytes()
        self.params["evaluate"].update(conf=0.02, iou=0.6, max_det=100, batch=2)
        self.write_params()
        inputs = evaluate.verify_inputs(self.config())
        self.assertFalse(inputs["provenance"]["full_params_hash_matches_training"])
        self.assertNotEqual(inputs["provenance"]["current_params"]["sha256"], inputs["provenance"]["training_params"]["sha256"])
        result, _ = self.run_fake(self.config())
        self.assertEqual(result["status"], "completed")
        self.assertEqual(data_before, (self.output / "data_validation.json").read_bytes())
        self.assertEqual(train_before, (self.root / evaluate.TRAIN_REPORT).read_bytes())

    def test_training_parameter_change_is_refused(self):
        self.make_inputs()
        self.params["train"]["lr0"] = 0.002
        self.write_params()
        with self.assertRaisesRegex(evaluate.EvaluationError, "data/train"):
            self.run_fake(self.config())
        self.no_evaluation()

    def test_data_seed_change_is_refused(self):
        self.make_inputs()
        self.params["data"]["seed"] = self.params["train"]["seed"] = 43
        self.write_params()
        with self.assertRaises(evaluate.EvaluationError):
            self.run_fake(self.config())

    def test_metrics_extracted_from_new_result_not_training_csv(self):
        config = self.make_inputs()
        # These are not evaluation inputs and must never be a metric fallback.
        (self.output / "training/results.csv").unlink()
        (self.output / "training/weights/last.pt").unlink()
        result, calls = self.run_fake(config)
        self.assertEqual(calls, 1)
        self.assertEqual(result["metrics"], dict.fromkeys(("map50_95", "map50", "map75", "precision", "recall"), 0.25))

    def test_zero_metrics_are_valid_and_missing_classes_not_invented(self):
        result = self.result(0.0)
        result.box.ap_class_index, result.box.all_ap = [], []
        metrics, classes = evaluate.extract_metrics(result)
        self.assertTrue(all(v == 0.0 for v in metrics.values()))
        self.assertEqual(classes, {})

    def test_nonfinite_nonnumeric_and_out_of_range_metrics_refused(self):
        for value in (None, "0.1", True, float("nan"), float("inf"), -0.01, 1.01):
            with self.subTest(value=value), self.assertRaises(evaluate.EvaluationError):
                evaluate.extract_metrics(self.result(value))

    def test_missing_mandatory_metrics_refused(self):
        for name in ("map", "map50", "map75", "mp", "mr"):
            result = self.result()
            delattr(result.box, name)
            with self.subTest(name=name), self.assertRaises(evaluate.EvaluationError):
                evaluate.extract_metrics(result)

    def test_per_class_indices_are_not_row_numbers(self):
        result = self.result()
        result.box.ap_class_index = [3, 0]
        result.box.all_ap = [[0.1] * 10, [0.8] * 10]
        metrics, per_class = evaluate.extract_metrics(result)
        self.assertEqual(set(per_class), {"0", "3"})
        self.assertEqual(per_class["3"]["class_name"], "D40")
        self.assertEqual(per_class["3"]["map75"], 0.1)
        self.assertEqual(per_class["0"]["class_name"], "D00")
        self.assertEqual(per_class["0"]["map50"], 0.8)

    def test_invalid_class_mapping_and_names_refused(self):
        for indices in ([0, 0], [4], [1.0], None):
            result = self.result()
            result.box.ap_class_index = indices
            with self.subTest(indices=indices), self.assertRaises(evaluate.EvaluationError):
                evaluate.extract_metrics(result)
        result = self.result()
        result.names = {0: "D10", 1: "D00", 2: "D20", 3: "D40"}
        with self.assertRaises(evaluate.EvaluationError):
            evaluate.extract_metrics(result)

    def test_nonfinite_per_class_ap_and_wrong_shape_refused(self):
        for ap in ([float("nan")] * 10, [0.2] * 9):
            result = self.result()
            result.box.all_ap[0] = ap
            with self.subTest(ap=ap), self.assertRaises(evaluate.EvaluationError):
                evaluate.extract_metrics(result)

    def test_actual_image_or_annotation_counts_must_match(self):
        config = self.make_inputs()
        for key, value in (("images_seen", 4), ("instances_per_class", [0, 1, 1, 1])):
            def wrong(c, w, env, inputs):
                result = self.engine(c, w, env, inputs)
                result[key] = value
                return result
            with self.subTest(key=key), self.assertRaises(evaluate.EvaluationError):
                self.run_fake(config, wrong)
            self.no_evaluation()

    def test_two_reports_relative_paths_and_source_preservation(self):
        config = self.make_inputs()
        before = self.snapshot()
        result, _ = self.run_fake(config)
        destination = self.output / "evaluation"
        self.assertEqual({p.name for p in destination.iterdir()}, {"metrics.json", "evaluation_report.json"})
        metrics = json.loads((destination / "metrics.json").read_bytes())
        report = json.loads((destination / "evaluation_report.json").read_bytes())
        self.assertEqual(metrics, result["metrics"])
        self.assertEqual(report["metrics"], metrics)
        self.assertEqual(report["images_seen"], 5)
        self.assertEqual(report["statistics"]["empty_labels"], 1)
        self.assertEqual(report["checkpoint"]["sha256"], data._sha((self.root / evaluate.CHECKPOINT).read_bytes()))
        self.assertFalse(report["scientific_comparison"])
        self.assertFalse(report["promote_model"])
        self.assertNotIn(str(self.root), json.dumps(report))
        after = {k: v for k, v in self.snapshot().items() if not k.startswith(data.OUTPUT + "/evaluation/")}
        self.assertEqual(before, after)
        self.assertEqual(list(self.output.glob(".evaluation-*")), [])

    def test_existing_output_is_not_overwritten(self):
        config = self.make_inputs()
        destination = self.output / "evaluation"
        destination.mkdir()
        (destination / "manual.txt").write_bytes(b"KEEP existing work")
        before = self.snapshot()
        with self.assertRaisesRegex(evaluate.EvaluationError, "overwrite"):
            self.run_fake(config)
        self.assertEqual(before, self.snapshot())

    def test_dangerous_paths_and_linked_outputs_refused(self):
        self.params["pipeline"]["output_dir"] = "../historical"
        self.write_params()
        with self.assertRaises(data.DataError):
            self.config()
        self.params["pipeline"]["output_dir"] = data.OUTPUT
        self.write_params()
        destination = self.root / evaluate.OUTPUT
        with patch.object(data, "_linked", side_effect=lambda p: p == destination):
            with self.assertRaises(data.DataError):
                self.config()

    def test_engine_failure_cleans_temporary_files_and_propagates(self):
        config = self.make_inputs()
        before = self.snapshot()

        def failed(*args):
            raise RuntimeError("SYNTHETIC engine failure " + str(self.root))

        with self.assertRaisesRegex(evaluate.EvaluationError, "RuntimeError") as caught:
            self.run_fake(config, failed)
        self.assertNotIn(str(self.root), str(caught.exception))
        self.assertEqual(before, self.snapshot())
        self.no_evaluation()

    def test_copy_failure_cleans_temporary_files(self):
        config = self.make_inputs()
        before = self.snapshot()
        with patch.object(evaluate.shutil, "copytree", side_effect=OSError("SYNTHETIC copy failure")):
            with self.assertRaises(evaluate.EvaluationError):
                self.run_fake(config)
        self.assertEqual(before, self.snapshot())
        self.no_evaluation()

    def test_invalid_engine_metrics_prevent_publication_and_cleanup(self):
        config = self.make_inputs()
        before = self.snapshot()

        def invalid(c, w, env, inputs):
            result = self.engine(c, w, env, inputs)
            result["result"].box.map = float("nan")
            return result

        with self.assertRaises(evaluate.EvaluationError):
            self.run_fake(config, invalid)
        self.assertEqual(before, self.snapshot())
        self.no_evaluation()

    def test_publication_failure_leaves_inputs_intact(self):
        config = self.make_inputs()
        before = self.snapshot()
        with patch.object(evaluate.os, "rename", side_effect=OSError("SYNTHETIC publish failure")):
            with self.assertRaises(evaluate.EvaluationError):
                self.run_fake(config)
        self.assertEqual(before, self.snapshot())
        self.no_evaluation()

    def test_hardlinked_checkpoint_refused(self):
        config = self.make_inputs()
        os.link(self.root / evaluate.CHECKPOINT, self.root / "SYNTHETIC-shared-checkpoint.pt")
        with self.assertRaisesRegex(evaluate.EvaluationError, "hardlinks"):
            self.run_fake(config)
        self.assertEqual(self.calls, [])
        self.no_evaluation()

    def test_mutated_original_inputs_during_engine_refused(self):
        config = self.make_inputs()

        def changed(c, w, env, inputs):
            result = self.engine(c, w, env, inputs)
            with zipfile.ZipFile(self.root / evaluate.CHECKPOINT, "a") as z:
                z.writestr("archive/SYNTHETIC-change", b"changed concurrently")
            return result

        with self.assertRaises(evaluate.EvaluationError):
            self.run_fake(config, changed)
        self.no_evaluation()

    def test_check_only_is_read_only_and_does_not_call_engine(self):
        config = self.make_inputs()
        before = self.snapshot()
        result, calls = self.run_fake(config, check_only=True)
        self.assertEqual(calls, 0)
        self.assertFalse(result["evaluation_executed"])
        self.assertEqual(before, self.snapshot())
        self.no_evaluation()

    def test_cli_missing_inputs_has_nonzero_exit(self):
        with patch.object(data, "REPO_ROOT", self.root), \
                patch.object(train, "prerequisites", return_value=self.environment), \
                patch.object(evaluate, "_run_engine") as engine, \
                patch("sys.stderr", new_callable=io.StringIO) as stderr:
            self.assertEqual(evaluate.main(["--params", "params.yaml", "--check-only"]), 1)
        self.assertIn("Missing smoke evaluation inputs", stderr.getvalue())
        engine.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_deferred_imports(self):
        code = ("import sys; from src.pipeline import evaluate; "
                "assert 'torch' not in sys.modules; assert 'ultralytics' not in sys.modules")
        result = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr.decode(errors="replace"))

    def test_engine_adapter_parameters_callbacks_and_local_checkpoint_only(self):
        config = self.make_inputs()
        inputs = evaluate.verify_inputs(config)
        workspace = self.root / "SYNTHETIC-adapter-workspace"
        checkpoint = workspace / "run/weights/best.pt"
        checkpoint.parent.mkdir(parents=True)
        shutil.copy2(self.root / evaluate.CHECKPOINT, checkpoint)
        events, captured = [], {}
        expected_rows = inputs["records"]["val"]

        class FakeDataset:
            im_files = [workspace / "dataset" / row["image"] for row in expected_rows]
            labels = [{"cls": SimpleNamespace(tolist=lambda rr=row: [[float(i)] for i, n in enumerate(rr["class_counts"]) for _ in range(n)])}
                      for row in expected_rows]

            def __len__(self):
                return len(self.im_files)

        test_result = self.result()

        class FakeYOLO:
            def __init__(self, model, **kwargs):
                events.append("load")
                captured["checkpoint"] = model
                self.model = SimpleNamespace(yaml={"scale": "n", "nc": 4})
                self.names = dict(enumerate(data.CLASSES))
                self.callbacks = {}
                # Resolve the generated copy while the real offline adapter is active.
                downloads.attempt_download_asset(model)
                with self_outer.assertRaises(evaluate.EvaluationError):
                    downloads.attempt_download_asset(str(self_outer.root / "B2_best.pt"))
                with self_outer.assertRaises(evaluate.EvaluationError):
                    downloads.safe_download("https://example.invalid/weight.pt")

            def add_callback(self, event, callback):
                self.callbacks[event] = callback

            def val(self, **kwargs):
                events.append("val")
                captured["kwargs"] = kwargs
                validator = SimpleNamespace(args=SimpleNamespace(**kwargs), save_dir=workspace / "validation",
                    dataloader=SimpleNamespace(dataset=FakeDataset()), seen=5,
                    metrics=SimpleNamespace(nt_per_class=[1, 1, 1, 1]))
                self.callbacks["on_val_start"](validator)
                self.callbacks["on_val_end"](validator)
                captured["validator"] = validator
                return test_result

        self_outer = self
        torch = ModuleType("torch")
        torch.use_deterministic_algorithms = Mock(side_effect=lambda v: events.append("deterministic"))
        ultra = ModuleType("ultralytics")
        ultra.__version__, ultra.YOLO = train.ULTRALYTICS_VERSION, FakeYOLO
        utils = ModuleType("ultralytics.utils")
        utils.ONLINE = utils.AUTOINSTALL = False
        utils.USER_CONFIG_DIR = workspace / "config/Ultralytics"
        utils.SETTINGS = {}
        checks = SimpleNamespace(check_font=Mock(), check_pip_update_available=Mock())
        downloads = SimpleNamespace(safe_download=Mock(), attempt_download_asset=Mock(), download=Mock())
        utils.callbacks = SimpleNamespace(add_integration_callbacks=Mock())
        utils.checks, utils.downloads, utils.plotting = checks, downloads, SimpleNamespace(check_font=Mock())
        data_package = ModuleType("ultralytics.data")
        data_package.utils = SimpleNamespace(check_font=Mock())
        torch_utils = ModuleType("ultralytics.utils.torch_utils")
        torch_utils.init_seeds = Mock(side_effect=lambda *a, **k: events.append("seed"))
        ultra.utils = utils
        modules = {"torch": torch, "ultralytics": ultra, "ultralytics.utils": utils,
                   "ultralytics.data": data_package, "ultralytics.utils.torch_utils": torch_utils}
        with patch.dict(sys.modules, modules):
            evaluated = evaluate._run_engine(config, workspace, self.environment, inputs)
        self.assertEqual(events, ["seed", "deterministic", "load", "val"])
        self.assertEqual(captured["checkpoint"], str(checkpoint))
        for key, value in config.evaluate.items():
            self.assertEqual(captured["kwargs"][key], value)
        self.assertEqual(captured["kwargs"]["data"], str(workspace / "dataset/data.yaml"))
        self.assertEqual(captured["kwargs"]["project"], str(workspace))
        self.assertEqual(evaluated["images_seen"], 5)
        self.assertEqual(evaluated["instances_per_class"], [1, 1, 1, 1])
        self.assertFalse(utils.SETTINGS["mlflow"])
        validator = captured["validator"]
        validator.dataloader.dataset.im_files = validator.dataloader.dataset.im_files[:-1]
        with self.assertRaises(evaluate.EvaluationError):
            evaluate._cohort(validator, workspace, expected_rows)


if __name__ == "__main__":
    unittest.main()
