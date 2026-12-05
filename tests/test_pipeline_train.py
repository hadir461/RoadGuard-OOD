"""Synthetic fixtures and SIMULATED engines only; no genuine YOLO training.

Dummy image/checkpoint bytes are deliberately synthetic and never presented as
model predictions, training results or historical scientific evidence.
"""

import copy
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import zipfile

import yaml

from src.pipeline import data, train


class PipelineTrainTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="roadguard-train-SYNTHETIC-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.output = self.root / data.OUTPUT
        self.source = self.root / data.SOURCE
        self.parameters = {
            "pipeline": {"profile": "smoke", "output_dir": data.OUTPUT,
                         "scientific_comparison": False, "promote_model": False},
            "data": {"source": data.SOURCE, "train_split": "train", "val_split": "val",
                     "train_images": 4, "val_images": 4, "seed": 42, "classes": list(data.CLASSES)},
            "train": {"architecture": "yolo11n.yaml", "pretrained": False, "epochs": 1, "imgsz": 320,
                      "batch": 4, "device": "cpu", "workers": 0, "seed": 42, "optimizer": "AdamW",
                      "lr0": 0.001, "deterministic": True, "amp": False, "plots": False},
        }
        self.write_params()
        for split in ("train", "val"):
            for kind in ("images", "labels"):
                (self.source / kind / split).mkdir(parents=True)
            for i in range(8):
                name = f"SYNTHETIC_{split}_{i}"
                (self.source / "images" / split / (name + ".jpg")).write_bytes(b"SYNTHETIC nondecoded image")
                label = "" if i == 7 else f"{i % 4} 0.5 0.5 0.2 0.2\n"
                (self.source / "labels" / split / (name + ".txt")).write_text(label, encoding="utf-8")
        (self.source / "data.yaml").write_text(yaml.safe_dump(
            {"names": list(data.CLASSES), "train": "images/train", "val": "images/val"}), encoding="utf-8")
        self.architecture = self.root / "SYNTHETIC-local-yolo11.yaml"
        self.architecture.write_text("scales: {n: [0.5, 0.25, 1024]}\nbackbone: [synthetic]\nhead: [synthetic]\n", encoding="utf-8")
        self.font = self.root / "SYNTHETIC-arial.ttf"
        self.font.write_bytes(b"SYNTHETIC font, no font decoding in mock tests")
        self.environment = {"versions": {"python": "synthetic", "ultralytics": train.ULTRALYTICS_VERSION},
                            "architecture": self.architecture, "font": self.font, "problems": []}
        self.engine_calls = []

    def write_params(self):
        (self.root / "params.yaml").write_text(yaml.safe_dump(self.parameters), encoding="utf-8")

    def config(self):
        return train.load_config(root=self.root)

    def prepare_synthetic(self):
        config = data.load_config(root=self.root)
        data.validate(config)
        data.prepare(config)
        return self.config()

    def snapshot(self, base):
        return {p.relative_to(base).as_posix():
                (p.read_bytes(), p.stat().st_ino, p.stat().st_mtime_ns, p.stat().st_nlink)
                for p in base.rglob("*") if p.is_file()}

    def fake_engine(self, config, workspace, environment):
        """SIMULATED artifacts; never used by normal CLI execution."""
        self.engine_calls.append((config, workspace, environment))
        run = workspace / "run"
        (run / "weights").mkdir(parents=True)
        for filename in ("best.pt", "last.pt"):
            with zipfile.ZipFile(run / "weights" / filename, "w") as archive:
                archive.writestr("archive/data.pkl", b"SYNTHETIC, NOT A PICKLED MODEL")
                archive.writestr("archive/version", "3")
        header = ["epoch", "time", *train.LOSSES, *train.METRICS]
        with (run / "results.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            writer.writerow([1, 1, *([1] * len(train.LOSSES)), 0.2, 0.3, 0.1, 0.05])
        (run / "args.yaml").write_text("synthetic_test_fixture: true\ndata: /SYNTHETIC/runtime/path\n", encoding="utf-8")
        # Simulate upstream caches and image/label repair on the WORK copy only.
        (workspace / "dataset/labels/train.cache").write_bytes(b"SYNTHETIC cache")
        image = next((workspace / "dataset/images/train").glob("*.jpg"))
        image.write_bytes(b"SYNTHETIC rewritten working image")
        return {"architecture": "YOLO11n", "scale": "n", "returned_metrics": {"metrics/mAP50-95(B)": 0.05},
                "used_statistics": train.verify_inputs(config)["statistics"]}

    def run_fake(self, config, engine=None, check_only=False):
        with patch.object(train, "prerequisites", return_value=self.environment), \
                patch.object(train, "_run_engine", side_effect=engine or self.fake_engine) as mocked:
            result = train.run(config, check_only=check_only)
            return result, mocked.call_count

    def assert_no_training(self):
        self.assertFalse((self.output / "training").exists())
        self.assertEqual(list(self.output.glob(".training-*")), [])

    def test_configuration_loads_all_train_parameters(self):
        self.assertEqual(self.config().train, self.parameters["train"])
        self.assertEqual(self.config().data.seed, 42)

    def test_invalid_hyperparameters_are_refused(self):
        cases = [("epochs", 2), ("epochs", True), ("imgsz", 321), ("imgsz", 640), ("batch", 0),
                 ("batch", 16), ("workers", 1), ("seed", 43), ("seed", True), ("lr0", 0),
                 ("lr0", float("nan")), ("lr0", float("inf")), ("lr0", True), ("lr0", 1),
                 ("project", "historical"), ("optimizer", "auto")]
        original = copy.deepcopy(self.parameters["train"])
        for key, value in cases:
            with self.subTest(key=key, value=value):
                self.parameters["train"] = {**original, key: value}
                self.write_params()
                with self.assertRaises(train.TrainError):
                    self.config()

    def test_unsafe_architecture_initialization_and_flags_refused(self):
        original = copy.deepcopy(self.parameters["train"])
        for key, value in [("architecture", "B2_best.pt"), ("architecture", "yolo11s.yaml"),
                           ("architecture", "../yolo11n.yaml"), ("pretrained", True),
                           ("pretrained", "false"), ("device", "0"), ("amp", True),
                           ("plots", True), ("deterministic", False)]:
            with self.subTest(key=key, value=value):
                self.parameters["train"] = {**original, key: value}
                self.write_params()
                with self.assertRaises(train.TrainError):
                    self.config()
        self.parameters["train"] = original
        for key in ("scientific_comparison", "promote_model"):
            self.parameters["pipeline"][key] = True
            self.write_params()
            with self.assertRaises(data.DataError):
                self.config()
            self.parameters["pipeline"][key] = False

    def test_missing_train_parameter_refused(self):
        del self.parameters["train"]["seed"]
        self.write_params()
        with self.assertRaises(train.TrainError):
            self.config()

    def test_smoke_data_budget_is_bounded(self):
        self.parameters["data"]["train_images"] = 5000
        self.write_params()
        with self.assertRaisesRegex(train.TrainError, "smoke budget"):
            self.config()

    def test_missing_prepared_inputs_fail_without_creating_output(self):
        with self.assertRaisesRegex(train.TrainError, "Missing prepared inputs"):
            self.run_fake(self.config(), check_only=True)
        self.assertFalse(self.output.exists())

    def test_incomplete_dataset_refused(self):
        config = self.prepare_synthetic()
        next((self.output / "dataset/labels/train").glob("*.txt")).unlink()
        with self.assertRaises(train.TrainError):
            self.run_fake(config)
        self.assert_no_training()

    def test_changed_image_hash_refused(self):
        config = self.prepare_synthetic()
        next((self.output / "dataset/images/val").glob("*.jpg")).write_bytes(b"SYNTHETIC changed image")
        with self.assertRaisesRegex(train.TrainError, "SHA-256"):
            self.run_fake(config)
        self.assert_no_training()

    def test_changed_class_order_refused(self):
        config = self.prepare_synthetic()
        yaml_path = self.output / "dataset/data.yaml"
        spec = yaml.safe_load(yaml_path.read_bytes())
        spec["names"].reverse()
        yaml_path.write_text(yaml.safe_dump(spec), encoding="utf-8")
        with self.assertRaises(data.DataError):
            train.verify_inputs(config)

    def test_report_invalid_stale_or_inconsistent_refused(self):
        config = self.prepare_synthetic()
        path = self.output / "data_validation.json"
        original = json.loads(path.read_bytes())
        corrupt = []
        # Full-YAML SHA is historical metadata, not a cross-stage equality gate.
        for key, value in [("params_sha256", "invalid SHA"), ("schema_version", 999), ("profile", "science")]:
            corrupt.append(json.dumps({**original, key: value}))
        scoped = copy.deepcopy(original)
        scoped["parameters"]["sha256"] = "0" * 64
        corrupt.append(json.dumps(scoped))
        changed = copy.deepcopy(original)
        changed["selection"]["train"]["images"] = 99
        corrupt.extend((json.dumps(changed), "[]", "invalid JSON"))
        for payload in corrupt:
            with self.subTest(payload=payload[:30]):
                path.write_text(payload, encoding="utf-8")
                with self.assertRaises(train.TrainError):
                    self.run_fake(config)
                self.assert_no_training()

    def test_forbidden_dataset_partition_refused(self):
        config = self.prepare_synthetic()
        (self.output / "dataset/test_ood").mkdir()
        with self.assertRaisesRegex(train.TrainError, "Unexpected directory"):
            self.run_fake(config)

    def test_dangerous_report_paths_refused(self):
        config = self.prepare_synthetic()
        path = self.output / "data_validation.json"
        report = json.loads(path.read_bytes())
        report["source_inventory"]["train"][0]["image"] = "../outside.jpg"
        path.write_text(json.dumps(report), encoding="utf-8")
        with self.assertRaises(data.DataError):
            train.verify_inputs(config)
        self.assert_no_training()

    def test_output_configuration_and_links_refused(self):
        self.parameters["pipeline"]["output_dir"] = "artifacts/historical"
        self.write_params()
        with self.assertRaises(data.DataError):
            self.config()
        self.parameters["pipeline"]["output_dir"] = data.OUTPUT
        self.write_params()
        destination = self.output / "training"
        with patch.object(data, "_linked", side_effect=lambda p: p == destination):
            with self.assertRaises(data.DataError):
                self.config()

    def test_existing_manual_output_preserved(self):
        config = self.prepare_synthetic()
        destination = self.output / "training"
        destination.mkdir()
        (destination / "manual.txt").write_bytes(b"KEEP existing work")
        before = self.snapshot(self.root)
        with self.assertRaisesRegex(train.TrainError, "overwrite"):
            self.run_fake(config)
        self.assertEqual(before, self.snapshot(self.root))

    def test_success_report_artifacts_hashes_and_prepared_sources_preserved(self):
        config = self.prepare_synthetic()
        before_source = self.snapshot(self.source)
        before_prepared = self.snapshot(self.output / "dataset")
        before_report = (self.output / "data_validation.json").read_bytes()
        result, calls = self.run_fake(config)
        self.assertEqual(calls, 1)
        self.assertEqual(result["status"], "completed")
        destination = self.output / "training"
        self.assertEqual({p.relative_to(destination).as_posix() for p in destination.rglob("*") if p.is_file()},
                         {"weights/best.pt", "weights/last.pt", "results.csv", "train_report.json", "args.yaml"})
        report = json.loads((destination / "train_report.json").read_bytes())
        self.assertEqual(report["epochs_completed"], 1)
        self.assertEqual(report["statistics"]["train"]["images"], 4)
        self.assertEqual(report["statistics"]["val"]["images"], 4)
        self.assertEqual(report["returned_validation_metrics"], {"metrics/mAP50-95(B)": 0.05})
        self.assertEqual(report["last_epoch_csv"]["metrics/mAP50-95(B)"], 0.05)
        for relative, info in report["artifacts"].items():
            payload = (destination / relative).read_bytes()
            self.assertEqual(info, {"bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()})
        self.assertEqual(report["provenance"]["params"]["sha256"], config.data.params_sha256)
        self.assertNotIn(str(self.root), json.dumps(report))
        self.assertIn("/SYNTHETIC/runtime/path", (destination / "args.yaml").read_text(encoding="utf-8"))
        self.assertEqual(before_source, self.snapshot(self.source))
        self.assertEqual(before_prepared, self.snapshot(self.output / "dataset"))
        self.assertEqual(before_report, (self.output / "data_validation.json").read_bytes())
        self.assertEqual(list(self.output.glob(".training-*")), [])

    def test_engine_failure_propagates_and_cleans_temporary_files(self):
        config = self.prepare_synthetic()
        before = self.snapshot(self.root)

        def failure(c, workspace, env):
            (workspace / "partial.txt").write_bytes(b"SYNTHETIC partial output")
            raise RuntimeError("SYNTHETIC engine failure with personal path " + str(self.root))

        with self.assertRaisesRegex(train.TrainError, "RuntimeError") as caught:
            self.run_fake(config, failure)
        self.assertNotIn(str(self.root), str(caught.exception))
        self.assertEqual(before, self.snapshot(self.root))
        self.assert_no_training()

    def test_working_copy_failure_cleans_temporary_files(self):
        config = self.prepare_synthetic()
        with patch.object(train.shutil, "copytree", side_effect=OSError("SYNTHETIC copy error")):
            with self.assertRaises(train.TrainError):
                self.run_fake(config)
        self.assert_no_training()

    def test_missing_empty_and_corrupt_checkpoints_refused(self):
        config = self.prepare_synthetic()
        for mode in ("missing", "empty", "corrupt"):
            def broken(c, workspace, env):
                result = self.fake_engine(c, workspace, env)
                path = workspace / "run/weights/best.pt"
                if mode == "missing":
                    path.unlink()
                else:
                    path.write_bytes(b"" if mode == "empty" else b"SYNTHETIC not a checkpoint ZIP")
                return result
            with self.subTest(mode=mode), self.assertRaises(train.TrainError):
                self.run_fake(config, broken)
            self.assert_no_training()

    def test_invalid_results_csv_refused(self):
        config = self.prepare_synthetic()
        for mode in ("empty", "columns", "nan", "incomplete", "epoch", "extra_cell"):
            def broken(c, workspace, env):
                result = self.fake_engine(c, workspace, env)
                path = workspace / "run/results.csv"
                rows = list(csv.reader(io.StringIO(path.read_text(encoding="utf-8"))))
                if mode == "empty":
                    path.write_bytes(b"")
                    return result
                if mode == "columns":
                    rows[0][2] = "not_a_required_loss"
                elif mode == "nan":
                    rows[1][-1] = "nan"
                elif mode == "incomplete":
                    rows.pop()
                elif mode == "epoch":
                    rows[1][0] = "2"
                else:
                    rows[1].append("extra")
                with path.open("w", newline="", encoding="utf-8") as stream:
                    csv.writer(stream).writerows(rows)
                return result
            with self.subTest(mode=mode), self.assertRaises(train.TrainError):
                self.run_fake(config, broken)
            self.assert_no_training()

    def test_changed_inputs_during_engine_refused(self):
        config = self.prepare_synthetic()

        def broken(c, workspace, env):
            result = self.fake_engine(c, workspace, env)
            (self.output / "dataset/data.yaml").write_bytes(b"SYNTHETIC external concurrent modification")
            return result

        with self.assertRaises((train.TrainError, data.DataError)):
            self.run_fake(config, broken)
        self.assert_no_training()

    def test_engine_discarded_images_or_annotations_refused(self):
        config = self.prepare_synthetic()

        def broken(c, workspace, env):
            result = self.fake_engine(c, workspace, env)
            result["used_statistics"]["train"]["images"] -= 1
            return result

        with self.assertRaisesRegex(train.TrainError, "different image/annotation counts"):
            self.run_fake(config, broken)
        self.assert_no_training()

    def test_check_only_never_calls_engine_and_writes_nothing(self):
        config = self.prepare_synthetic()
        before = self.snapshot(self.root)
        result, calls = self.run_fake(config, check_only=True)
        self.assertEqual(calls, 0)
        self.assertFalse(result["training_executed"])
        self.assertEqual(before, self.snapshot(self.root))
        self.assert_no_training()

    def test_cli_missing_inputs_returns_nonzero_without_output(self):
        with patch.object(data, "REPO_ROOT", self.root), \
                patch.object(train, "prerequisites", return_value=self.environment), \
                patch.object(train, "_run_engine") as engine, \
                patch("sys.stderr", new_callable=io.StringIO) as stderr:
            self.assertEqual(train.main(["--params", "params.yaml", "--check-only"]), 1)
        self.assertIn("Missing prepared inputs", stderr.getvalue())
        engine.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_cli_success_is_explicitly_mocked(self):
        self.prepare_synthetic()
        with patch.object(data, "REPO_ROOT", self.root), \
                patch.object(train, "prerequisites", return_value=self.environment), \
                patch.object(train, "_run_engine", side_effect=self.fake_engine), \
                patch("sys.stdout", new_callable=io.StringIO) as stdout:
            self.assertEqual(train.main(["--params", "params.yaml"]), 0)
        self.assertEqual(json.loads(stdout.getvalue())["status"], "completed")

    def test_prerequisites_report_missing_dependencies_without_importing_engine(self):
        with patch.object(train.metadata, "version", side_effect=train.metadata.PackageNotFoundError), \
                patch.object(train.metadata, "distribution", side_effect=train.metadata.PackageNotFoundError):
            result = train.prerequisites()
        self.assertTrue(any("Missing installed dependency: torch" in p for p in result["problems"]))
        self.assertTrue(any("YOLO11 architecture" in p for p in result["problems"]))

    def test_missing_resource_or_unsupported_version_blocks_training(self):
        config = self.prepare_synthetic()
        self.environment["problems"] = ["Missing local font", "Unsupported runtime"]
        with self.assertRaisesRegex(train.TrainError, "Missing local font"):
            self.run_fake(config)
        self.assert_no_training()

    def test_module_import_does_not_load_torch_or_ultralytics(self):
        code = ("import sys; from src.pipeline import train; "
                "assert 'torch' not in sys.modules; assert 'ultralytics' not in sys.modules")
        completed = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, timeout=30)
        self.assertEqual(completed.returncode, 0, completed.stderr.decode(errors="replace"))

    def test_offline_environment_blocks_network_and_restores_configuration(self):
        before = dict(os.environ)
        connect = socket.create_connection
        with train.offline_environment(self.root, 42):
            self.assertEqual(os.environ["YOLO_OFFLINE"], "true")
            self.assertEqual(os.environ["YOLO_AUTOINSTALL"], "false")
            self.assertTrue(Path(os.environ["YOLO_CONFIG_DIR"]).is_relative_to(self.root))
            with self.assertRaises(OSError):
                socket.create_connection(("example.invalid", 443))
        self.assertIs(socket.create_connection, connect)
        self.assertEqual(dict(os.environ), before)

    def test_local_weight_resolver_allows_generated_files_only(self):
        workspace = self.root / "SYNTHETIC-workspace"
        checkpoint = workspace / "run/weights/best.pt"
        checkpoint.parent.mkdir(parents=True)
        checkpoint.write_bytes(b"SYNTHETIC local checkpoint")
        self.assertEqual(train._local_weight(checkpoint, workspace), str(checkpoint))
        for invalid in (self.root / "B2_best.pt", "https://example.invalid/yolo11n.pt",
                        workspace / "yolo11n.pt", workspace / "run/weights/missing.pt",
                        workspace / "run/weights/../../historical.pt"):
            with self.subTest(invalid=str(invalid)), self.assertRaises((train.TrainError, data.DataError)):
                train._local_weight(invalid, workspace)
        checkpoint.write_bytes(b"")
        with self.assertRaises(train.TrainError):
            train._local_weight(checkpoint, workspace)

    def test_true_engine_adapter_with_mock_modules_seeds_before_construction(self):
        config = self.prepare_synthetic()
        events, captured = [], {}
        workspace = self.root / "SYNTHETIC-engine-workspace"
        workspace.mkdir()

        class FakeYOLO:
            def __init__(self, architecture, **kwargs):
                events.append("construct")
                captured["architecture"] = architecture
                self.model = SimpleNamespace(yaml={"scale": "n", "nc": 80})
                self.ckpt, self.ckpt_path = {}, None

            def train(self, **kwargs):
                events.append("train")
                captured["kwargs"] = kwargs
                self.trainer = SimpleNamespace(args=SimpleNamespace(**kwargs), save_dir=workspace / "run")
                self.model.yaml["nc"] = 4
                self.names = dict(enumerate(data.CLASSES))
                return SimpleNamespace(results_dict={"metrics/mAP50-95(B)": 0.05})

        torch = ModuleType("torch")
        torch.use_deterministic_algorithms = Mock(side_effect=lambda value: events.append("deterministic"))
        ultra = ModuleType("ultralytics")
        ultra.__version__, ultra.YOLO = train.ULTRALYTICS_VERSION, FakeYOLO
        utils = ModuleType("ultralytics.utils")
        utils.ONLINE, utils.AUTOINSTALL = False, False
        utils.USER_CONFIG_DIR = workspace / "config/Ultralytics"
        utils.SETTINGS = {}
        checks = SimpleNamespace(check_font=Mock(), check_pip_update_available=Mock())
        downloads = SimpleNamespace(safe_download=Mock(), attempt_download_asset=Mock(), download=Mock())
        callbacks = SimpleNamespace(add_integration_callbacks=Mock())
        plotting = SimpleNamespace(check_font=Mock())
        utils.checks, utils.downloads, utils.callbacks, utils.plotting = checks, downloads, callbacks, plotting
        data_package = ModuleType("ultralytics.data")
        data_package.utils = SimpleNamespace(check_font=Mock())
        torch_utils = ModuleType("ultralytics.utils.torch_utils")
        torch_utils.init_seeds = Mock(side_effect=lambda *a, **k: events.append("seed"))
        modules = {"torch": torch, "ultralytics": ultra, "ultralytics.utils": utils,
                   "ultralytics.data": data_package, "ultralytics.utils.torch_utils": torch_utils}
        ultra.utils = utils
        with patch.dict(sys.modules, modules):
            with patch.object(train, "_loader_statistics", return_value={"synthetic": True}):
                result = train._run_engine(config, workspace, self.environment)
        self.assertEqual(events, ["seed", "deterministic", "construct", "train"])
        torch_utils.init_seeds.assert_called_once_with(42, deterministic=True)
        self.assertEqual(Path(captured["architecture"]).name, "yolo11n.yaml")
        passed = captured["kwargs"]
        for key, expected in config.train.items():
            if key != "architecture":
                self.assertEqual(passed[key], expected)
        self.assertEqual(passed["data"], str(workspace / "dataset/data.yaml"))
        self.assertEqual(passed["project"], str(workspace))
        for key, expected in train.SAFETY.items():
            self.assertEqual(passed[key], expected)
        self.assertEqual(result["scale"], "n")
        self.assertFalse(utils.SETTINGS["mlflow"])
        self.assertFalse(utils.SETTINGS["sync"])

    def test_loader_statistics_rejects_dropped_images_and_counts_classes(self):
        config = self.prepare_synthetic()
        workspace = self.output  # Synthetic prepared dataset lives here for this unit test.

        class FakeDataset:
            def __init__(self, split):
                self.im_files = sorted((workspace / f"dataset/images/{split}").glob("*.jpg"))
                self.labels = []
                for image in self.im_files:
                    label = workspace / f"dataset/labels/{split}" / (image.stem + ".txt")
                    classes = [[float(line.split()[0])] for line in label.read_text().splitlines() if line.strip()]
                    self.labels.append({"cls": SimpleNamespace(tolist=lambda values=classes: values)})

            def __len__(self):
                return len(self.im_files)

        trainer = SimpleNamespace(train_loader=SimpleNamespace(dataset=FakeDataset("train")),
                                  test_loader=SimpleNamespace(dataset=FakeDataset("val")))
        self.assertEqual(train._loader_statistics(trainer, workspace), train.verify_inputs(config)["statistics"])
        trainer.train_loader.dataset.im_files.pop()
        with self.assertRaisesRegex(train.TrainError, "discarded"):
            train._loader_statistics(trainer, workspace)


if __name__ == "__main__":
    unittest.main()
