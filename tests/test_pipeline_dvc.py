"""M2.5 contracts and isolated SYNTHETIC DVC runs; never run the main pipeline.

The native DVC test uses its own --no-scm temporary repository and a JSON-marker
worker, not RoadGuard training/evaluation/export. Semantic regression fixtures
use fake checkpoints and a mocked trainer. No historical resources are written.
"""

import copy
import csv
import hashlib
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import yaml

from src.pipeline import data, train, evaluate


ROOT = Path(__file__).resolve().parents[1]
DVC_PYTHON = ROOT / ".venv-dvc/Scripts/python.exe"
EXPORT_PYTHON = ROOT / ".venv-export/Scripts/python.exe"
STAGES = ("validate_data", "prepare_data", "train", "evaluate", "export_onnx", "validate_export")
GROUPS = {
    "validate_data": ["pipeline", "data"], "prepare_data": ["pipeline", "data"],
    "train": ["pipeline", "data", "train"], "evaluate": ["pipeline", "data", "train", "evaluate"],
    "export_onnx": ["pipeline", "data", "train", "evaluate", "export"],
    "validate_export": ["pipeline", "data", "train", "evaluate", "export"],
}
OUTPUTS = dict(zip(STAGES, (data.OUTPUT + "/data_validation.json", data.OUTPUT + "/dataset",
    data.OUTPUT + "/training", data.OUTPUT + "/evaluation", data.OUTPUT + "/export", data.OUTPUT + "/export_validation")))


def run_process(args, cwd=ROOT):
    environment = {**os.environ, "DVC_NO_ANALYTICS": "1", "PYTHONDONTWRITEBYTECODE": "1", "NO_COLOR": "1"}
    completed = subprocess.run(list(map(str, args)), cwd=cwd, env=environment, capture_output=True,
                               text=True, encoding="utf-8", errors="replace", timeout=120)
    if completed.returncode:
        raise AssertionError(completed.stdout + completed.stderr)
    return completed.stdout


class DvcConfigurationTests(unittest.TestCase):
    def setUp(self):
        self.document = yaml.safe_load((ROOT / "dvc.yaml").read_text(encoding="utf-8"))
        self.stages = self.document["stages"]

    def test_six_stages_and_yaml_native_schema(self):
        self.assertEqual(tuple(self.stages), STAGES)
        code = ("import pathlib,yaml;from dvc.schema import COMPILED_MULTI_STAGE_SCHEMA;"
                "COMPILED_MULTI_STAGE_SCHEMA(yaml.safe_load(pathlib.Path('dvc.yaml').read_text()));print('schema OK')")
        self.assertIn("schema OK", run_process([DVC_PYTHON, "-B", "-c", code]))

    def test_explicit_windows_interpreters_and_cli_commands(self):
        commands = ("data validate", "data prepare", "train", "evaluate", "export export", "export validate")
        for index, (name, command) in enumerate(zip(STAGES, commands)):
            interpreter = ".venv-dvc" if index < 2 else ".venv-export"
            expected = f'"{interpreter}/Scripts/python.exe" -B -m src.pipeline.{command} --params params.yaml'
            self.assertEqual(self.stages[name]["cmd"], expected)
            self.assertTrue((ROOT / interpreter / "Scripts/python.exe").is_file())

    def test_consumed_parameter_groups_no_global_yaml_dependency(self):
        for stage, groups in GROUPS.items():
            self.assertEqual(self.stages[stage]["params"], groups)
            self.assertNotIn("params.yaml", self.stages[stage]["deps"])
        self.assertIn("data", self.stages["train"]["params"])  # shared data/train seed

    def test_direct_and_indirect_code_environment_dependencies(self):
        for name, stage in self.stages.items():
            deps = stage["deps"]
            for source in ("src/__init__.py", "src/pipeline/__init__.py", "src/pipeline/data.py"):
                self.assertIn(source, deps)
            if name not in STAGES[:2]:
                self.assertIn("src/pipeline/train.py", deps)
                self.assertIn("requirements-data.txt", deps)
                self.assertIn("requirements-train.txt", deps)
            else:
                self.assertIn("requirements-dvc.txt", deps)
                self.assertIn("requirements-dvc.lock.txt", deps)
            if name in STAGES[3:]:
                self.assertIn("src/pipeline/evaluate.py", deps)
            if name in STAGES[4:]:
                self.assertIn("src/pipeline/export.py", deps)
                self.assertIn("requirements-export.txt", deps)
            for dep in deps:
                if not dep.startswith("pipeline_runs/"):
                    self.assertTrue((ROOT / dep).exists(), dep)

    def test_actual_stage_input_edges_and_single_historical_source(self):
        for name in STAGES[1:]:
            self.assertIn(OUTPUTS["validate_data"], self.stages[name]["deps"])
        for name in STAGES[2:]:
            self.assertIn(OUTPUTS["prepare_data"], self.stages[name]["deps"])
        for name in STAGES[3:]:
            for child in ("weights/best.pt", "train_report.json"):
                self.assertIn(OUTPUTS["train"] + "/" + child, self.stages[name]["deps"])
        for name in STAGES[4:]:
            for child in ("metrics.json", "evaluation_report.json"):
                self.assertIn(OUTPUTS["evaluate"] + "/" + child, self.stages[name]["deps"])
        for child in ("model.onnx", "export_report.json"):
            self.assertIn(OUTPUTS["export_onnx"] + "/" + child, self.stages["validate_export"]["deps"])
        historical = {p for stage in self.stages.values() for p in stage["deps"] if p.startswith(("data/", "artifacts/"))}
        self.assertEqual(historical, {data.SOURCE})
        self.assertIn(data.SOURCE, self.stages["prepare_data"]["deps"])  # prepare rereads source hashes

    def test_outputs_are_distinct_cached_scoped_and_nonhistorical(self):
        paths = []
        for name, stage in self.stages.items():
            self.assertEqual(stage["outs"], [OUTPUTS[name]])
            self.assertNotIn("persist", stage)
            self.assertNotIn("always_changed", stage)
            self.assertNotIn("metrics", stage)  # no second, overlapping metric output
            paths.append(PurePosixPath(stage["outs"][0]))
        for first in paths:
            self.assertTrue(str(first).startswith(data.OUTPUT + "/"))
            for second in paths:
                if first != second:
                    self.assertFalse(first.is_relative_to(second))

    def test_metrics_top_level_inside_one_cached_output(self):
        self.assertEqual(self.document["metrics"], [data.OUTPUT + "/evaluation/metrics.json"])
        self.assertEqual(self.stages["evaluate"]["outs"], [data.OUTPUT + "/evaluation"])

    def test_no_personal_absolute_paths_or_unsafe_relative_paths(self):
        content = (ROOT / "dvc.yaml").read_text(encoding="utf-8")
        self.assertNotIn("C:\\", content)
        self.assertNotIn("C:/", content)
        self.assertNotIn("Users/", content)
        for stage in self.stages.values():
            for path in stage["deps"] + stage["outs"]:
                self.assertFalse(PurePosixPath(path).is_absolute())
                self.assertFalse(PureWindowsPath(path).drive)
                self.assertNotIn("..", PurePosixPath(path).parts)

    def test_historical_pointers_match_published_head(self):
        listed = run_process(["git", "ls-files", "--", "*.dvc"]).splitlines()
        self.assertEqual(len(listed), 17)
        # Git applies its existing line-ending filters. Task-level before/after
        # byte SHA-256 checks additionally protect the actual working-tree bytes.
        self.assertEqual(run_process(["git", "diff", "HEAD", "--", *listed]), "")

    def test_smoke_outputs_gitignored_and_cache_uses_independent_files(self):
        out = run_process(["git", "check-ignore", "pipeline_runs/smoke/data_validation.json"])
        self.assertIn("pipeline_runs/smoke/data_validation.json", out)
        code = "from dvc.repo import Repo;import json;r=Repo();print(json.dumps(r.cache.repo.cache_types))"
        configured = json.loads(run_process([DVC_PYTHON, "-B", "-c", code]))
        self.assertTrue(configured)
        self.assertTrue(set(configured) <= {"reflink", "copy"})
        self.assertIn("copy", configured)  # default independent-file fallback, no hardlinks/symlinks

    def test_requirements_pins_match_verified_export_environment(self):
        pins = {}

        def read(path):
            for line in path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                if line.startswith("-r "):
                    read(path.parent / line[3:])
                else:
                    name, version = line.split("==")
                    self.assertNotIn(name.lower(), pins)
                    pins[name.lower()] = version
        read(ROOT / "requirements-export.txt")
        code = ("import importlib.metadata as m,json;"
                f"print(json.dumps({{n:m.version(n) for n in {list(pins)!r}}}))")
        self.assertEqual(json.loads(run_process([EXPORT_PYTHON, "-B", "-c", code])), pins)


class ScopedProvenanceTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="roadguard-scopes-SYNTHETIC-")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.assertFalse(self.root.resolve().is_relative_to(ROOT.resolve()))
        self.params = yaml.safe_load((ROOT / "params.yaml").read_text(encoding="utf-8"))
        self.params["data"].update(train_images=5, val_images=5)
        self.write_params()
        source = self.root / data.SOURCE
        for split in ("train", "val"):
            for kind in ("images", "labels"):
                (source / kind / split).mkdir(parents=True)
            for i in range(5):
                stem = f"SYNTHETIC_{split}_{i}"
                (source / "images" / split / (stem + ".jpg")).write_bytes(b"SYNTHETIC nondecoded image")
                (source / "labels" / split / (stem + ".txt")).write_text(
                    f"{i} 0.5 0.5 0.2 0.2" if i < 4 else "", encoding="utf-8")
        (source / "data.yaml").write_text(yaml.safe_dump(
            {"names": list(data.CLASSES), "train": "images/train", "val": "images/val"}), encoding="utf-8")

    def write_params(self):
        (self.root / "params.yaml").write_text(yaml.safe_dump(self.params), encoding="utf-8")

    def prepare(self):
        dc = data.load_config(root=self.root)
        report = data.validate(dc)
        data.prepare(dc)
        return report

    def training(self):
        config = train.load_config(root=self.root)
        architecture = self.root / "SYNTHETIC.yaml"
        architecture.write_bytes(b"SYNTHETIC architecture, mocked engine")
        font = self.root / "SYNTHETIC.ttf"
        font.write_bytes(b"SYNTHETIC font")
        environment = {"versions": {"ultralytics": train.ULTRALYTICS_VERSION}, "architecture": architecture,
                       "font": font, "problems": []}

        def fake_engine(c, workspace, env):
            folder = workspace / "run"
            (folder / "weights").mkdir(parents=True)
            for name in ("best.pt", "last.pt"):
                with zipfile.ZipFile(folder / "weights" / name, "w") as z:
                    z.writestr("archive/data.pkl", b"SYNTHETIC, NOT a pickled model")
                    z.writestr("archive/version", "3")
            with (folder / "results.csv").open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["epoch", *train.LOSSES, *train.METRICS])
                writer.writerow([1, *([1] * len(train.LOSSES)), *([0.0] * len(train.METRICS))])
            return {"architecture": "YOLO11n", "scale": "n", "returned_metrics": {},
                    "used_statistics": train.verify_inputs(c)["statistics"]}

        with patch.object(train, "prerequisites", return_value=environment), patch.object(train, "_run_engine", side_effect=fake_engine):
            train.run(config)

    def test_prepare_accepts_later_stage_edits_and_keeps_original_full_hash(self):
        old = data.validate(data.load_config(root=self.root))
        self.params["train"]["lr0"] = 0.002
        self.params["evaluate"]["conf"] = 0.02
        self.params["export"]["imgsz"] = 160
        self.write_params()
        current = data.load_config(root=self.root)
        before = (self.root / train.REPORT).read_bytes()
        data.prepare(current)
        self.assertEqual(before, (self.root / train.REPORT).read_bytes())
        self.assertNotEqual(current.params_sha256, old["params_sha256"])
        self.assertEqual(old["parameters"], data.parameter_provenance(current, ("pipeline", "data")))

    def test_eval_export_changes_preserve_existing_checkpoint_provenance(self):
        self.prepare()
        self.training()
        before = (self.root / evaluate.TRAIN_REPORT).read_bytes()
        self.params["evaluate"]["conf"] = 0.02
        self.params["export"]["imgsz"] = 160
        self.write_params()
        train.verify_inputs(train.load_config(root=self.root))
        inputs = evaluate.verify_inputs(evaluate.load_config(root=self.root))
        self.assertFalse(inputs["provenance"]["full_params_hash_matches_training"])
        self.assertEqual(before, (self.root / evaluate.TRAIN_REPORT).read_bytes())

    def test_new_training_with_changed_train_params_reuses_data_report(self):
        report = self.prepare()
        before = (self.root / train.REPORT).read_bytes()
        self.params["train"]["lr0"] = 0.002
        self.write_params()
        self.training()
        inputs = evaluate.verify_inputs(evaluate.load_config(root=self.root))
        self.assertEqual(before, (self.root / train.REPORT).read_bytes())
        self.assertNotEqual(inputs["provenance"]["training_params"]["sha256"], report["params_sha256"])
        self.assertTrue(inputs["provenance"]["full_params_hash_matches_training"])

    def test_changed_train_parameters_reject_old_checkpoint(self):
        self.prepare()
        self.training()
        self.params["train"]["lr0"] = 0.002
        self.write_params()
        train.verify_inputs(train.load_config(root=self.root))  # data still coherent
        with self.assertRaises(evaluate.EvaluationError):
            evaluate.verify_inputs(evaluate.load_config(root=self.root))

    def test_changed_data_parameters_reject_old_report(self):
        self.prepare()
        self.params["data"]["train_images"] = 4
        self.write_params()
        with self.assertRaises(train.TrainError):
            train.verify_inputs(train.load_config(root=self.root))

    def test_scoped_hash_tampering_and_data_modification_are_refused(self):
        self.prepare()
        path = self.root / train.REPORT
        original = path.read_bytes()
        report = json.loads(original)
        report["parameters"]["sha256"] = "0" * 64
        path.write_text(json.dumps(report), encoding="utf-8")
        with self.assertRaises(train.TrainError):
            train.verify_inputs(train.load_config(root=self.root))
        path.write_bytes(original)
        image = next((self.root / train.DATASET / "images/train").glob("*.jpg"))
        image.write_bytes(b"SYNTHETIC changed input")
        with self.assertRaises(train.TrainError):
            train.verify_inputs(train.load_config(root=self.root))

    def test_shared_seed_must_remain_coherent(self):
        self.prepare()
        self.params["data"]["seed"] = 43
        self.write_params()
        with self.assertRaises(train.TrainError):
            train.load_config(root=self.root)


class NativeSyntheticDvcTests(unittest.TestCase):
    def test_real_dvc_cache_metrics_no_overwrite_and_selective_reexecution(self):
        """Actual DVC, tiny JSON markers only, in an independent --no-scm repo."""
        with tempfile.TemporaryDirectory(prefix="roadguard-dvc-SYNTHETIC-") as temporary:
            root = Path(temporary)
            self.assertFalse(root.resolve().is_relative_to(ROOT.resolve()))
            self.assertEqual(root.resolve().parent, Path(tempfile.gettempdir()).resolve())
            run_process([DVC_PYTHON, "-B", "-m", "dvc", "init", "--no-scm"], root)
            with (root / ".dvc/config").open("a", encoding="utf-8") as stream:
                stream.write("\n[cache]\n    type = reflink,copy\n")  # main repo's effective defaults; preserve core.no_scm
            groups = copy.deepcopy(GROUPS)
            params = {"pipeline": {"profile": "SYNTHETIC"}, "data": {"seed": 42}, "train": {"lr0": 0.001},
                      "evaluate": {"conf": 0.001}, "export": {"imgsz": 320}}
            outputs = {s: "out/" + s for s in STAGES}
            previous = {s: STAGES[i - 1] if i else None for i, s in enumerate(STAGES)}
            (root / "source.txt").write_text("SYNTHETIC marker input", encoding="utf-8")
            # Portable, quoted RELATIVE interpreter path; exercises Windows DVC's
            # real command shell, including a workspace/interpreter path with spaces.
            interpreter = os.path.relpath(DVC_PYTHON, root).replace("\\", "/")
            stages = {}
            for s in STAGES:
                deps = ["worker.py", "source.txt"]
                if previous[s]:
                    deps.append(outputs[previous[s]] + "/metrics.json")
                stages[s] = {"cmd": f'"{interpreter}" -B worker.py {s}', "deps": deps,
                             "params": groups[s], "outs": [outputs[s]]}
            (root / "dvc.yaml").write_text(yaml.safe_dump({"stages": stages,
                "metrics": [outputs["evaluate"] + "/metrics.json"]}, sort_keys=False), encoding="utf-8")
            worker = (
                "import hashlib,json,pathlib,sys,yaml\n"
                f"groups={groups!r}\nprevious={previous!r}\noutputs={outputs!r}\n"
                "stage=sys.argv[1]\nroot=pathlib.Path.cwd().resolve()\n"
                "target=root/outputs[stage]\nassert target.resolve().is_relative_to(root)\n"
                "assert not target.exists(), 'manual overwrite refused'\n"
                "params=yaml.safe_load(pathlib.Path('params.yaml').read_text())\n"
                "scope={key:params[key] for key in groups[stage]}\n"
                "prior=previous[stage]\n"
                "dependency=pathlib.Path(outputs[prior]+'/metrics.json').read_bytes() if prior else pathlib.Path('source.txt').read_bytes()\n"
                "signature=hashlib.sha256(json.dumps(scope,sort_keys=True).encode()+dependency).hexdigest()\n"
                "target.mkdir(parents=True)\n"
                "(target/'metrics.json').write_text(json.dumps({'synthetic_metric':0.0,'signature':signature}))\n"
                "with pathlib.Path('events.txt').open('a') as stream: stream.write(stage+'\\n')\n"
            )
            (root / "worker.py").write_text(worker, encoding="utf-8")

            def reproduce():
                (root / "params.yaml").write_text(yaml.safe_dump(params), encoding="utf-8")
                run_process([DVC_PYTHON, "-B", "-m", "dvc", "repro"], root)
                return (root / "events.txt").read_text().splitlines()

            events = reproduce()
            self.assertEqual(events, list(STAGES))
            self.assertTrue((root / "dvc.lock").is_file())  # generated by DVC, only in SYNTHETIC repo
            self.assertEqual(reproduce(), events)
            for group, key, value, expected in (
                    ("evaluate", "conf", 0.02, list(STAGES[3:])),
                    ("export", "imgsz", 160, list(STAGES[4:])),
                    ("train", "lr0", 0.002, list(STAGES[2:])),
                    ("data", "seed", 43, list(STAGES))):
                params[group][key] = value
                new_events = reproduce()
                self.assertEqual(new_events[len(events):], expected, group)
                events = new_events
            metrics = json.loads(run_process([DVC_PYTHON, "-B", "-m", "dvc", "metrics", "show", "--json"], root))
            self.assertIn("synthetic_metric", json.dumps(metrics))
            cached = list((root / ".dvc/cache/files/md5").glob("*/*"))
            self.assertTrue(cached)
            lock = yaml.safe_load((root / "dvc.lock").read_text())
            for stage in lock["stages"].values():
                for out in stage["outs"]:
                    self.assertTrue(out["md5"].endswith(".dir"))
            # Actual cache/workspace independence, including reflink fallback.
            oid = lock["stages"]["validate_data"]["outs"][0]["md5"]
            cache_root = root / ".dvc/cache/files/md5"
            entries = json.loads((cache_root / oid[:2] / oid[2:]).read_bytes())
            checksum = entries[0]["md5"]
            cached_file = cache_root / checksum[:2] / checksum[2:]
            workspace_file = root / outputs["validate_data"] / "metrics.json"
            self.assertFalse(os.path.samefile(cached_file, workspace_file))
            self.assertEqual(workspace_file.stat().st_nlink, 1)
            cache_bytes = cached_file.read_bytes()
            workspace_file.write_bytes(b"SYNTHETIC workspace mutation only")
            self.assertEqual(cached_file.read_bytes(), cache_bytes)


if __name__ == "__main__":
    unittest.main()
