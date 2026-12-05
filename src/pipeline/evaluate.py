"""Offline validation of the smoke checkpoint, never a historical benchmark.

metrics.json has five stable, flat, normalized DVC metrics: map50_95, map50,
map75, precision, recall. These come from a NEW Ultralytics val result.box,
never results.csv. Per-class results use box.ap_class_index, never box.maps
(which substitutes mean AP for absent classes). No F1 or COCOeval is added.

Full-YAML hashes are historical evidence. Scoped parameter values/hashes and
artifact hashes determine compatibility across stages. Full-file checks still
reject concurrent edits during an operation. Evaluation-only edits preserve
unchanged prepared data and checkpoints without rewriting their provenance.

Only metrics.json and evaluation_report.json are published. Runtime datasets,
checkpoint copies, native validator output, settings and caches are disposable.
Use a fresh CLI process; --check-only imports neither torch nor ultralytics.
"""

import argparse
from contextlib import ExitStack
from dataclasses import dataclass
import io
import json
import math
from numbers import Integral, Real
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import sys
import tempfile
import zipfile

import yaml

from . import data, train


OUTPUT = data.OUTPUT + "/evaluation"
CHECKPOINT = train.TRAINING + "/weights/best.pt"
TRAIN_REPORT = train.TRAINING + "/train_report.json"
KEYS = {"split", "imgsz", "batch", "device", "workers", "conf", "iou", "max_det", "plots"}
SAFETY = {"augment": False, "cache": False, "save_json": False, "save_txt": False,
          "save_conf": False, "exist_ok": False, "verbose": False, "quantize": None,
          "classes": None, "single_cls": False, "agnostic_nms": False, "rect": True}


class EvaluationError(ValueError):
    """Invalid smoke evaluation/provenance; no personal paths in our messages."""


@dataclass(frozen=True)
class Config:
    training: train.Config
    evaluate: dict


def load_config(params="params.yaml", *, root=None):
    training = train.load_config(params, root=root)
    dc = training.data
    content = data._read(data.safe_path(dc.root, dc.params_path))
    if data._sha(content) != dc.params_sha256:
        raise EvaluationError("Parameters changed while loading")
    values = data._yaml(content, "params").get("evaluate")
    if not isinstance(values, dict) or set(values) != KEYS:
        raise EvaluationError("Explicit evaluate parameters required; unknown keys refused")
    if values["split"] != "val" or values["device"] != "cpu" or values["plots"] is not False:
        raise EvaluationError("Only smoke val ID on CPU without plots is permitted")
    for key, lower, upper in (("imgsz", 32, 320), ("batch", 1, 4), ("workers", 0, 0), ("max_det", 1, 300)):
        if type(values[key]) is not int or not lower <= values[key] <= upper:
            raise EvaluationError(f"evaluate.{key} outside the current smoke budget")
    if values["imgsz"] % 32:
        raise EvaluationError("evaluate.imgsz must be a multiple of 32")
    for key in ("conf", "iou"):
        if type(values[key]) not in (int, float) or not math.isfinite(values[key]) or not 0 <= values[key] <= 1:
            raise EvaluationError(f"evaluate.{key} must be finite in [0,1]")
    data.safe_path(dc.root, OUTPUT)
    return Config(training, dict(values))


def _same(left, right):
    return json.dumps(left, sort_keys=True, allow_nan=False) == json.dumps(right, sort_keys=True, allow_nan=False)


def _json_read(path):
    content = data._read(path)
    try:
        value = json.loads(content.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise EvaluationError("Invalid JSON input report") from exc
    if not isinstance(value, dict):
        raise EvaluationError("JSON input report must be a mapping")
    return value, data._sha(content)


def checkpoint_info(path):
    content = data._read(path)
    if not content:
        raise EvaluationError("Empty smoke best.pt checkpoint")
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            names = archive.namelist()
            if (len(names) != len(set(names)) or not any(n.endswith("/data.pkl") for n in names)
                    or not any(n.endswith("/version") for n in names)):
                raise EvaluationError("Invalid smoke checkpoint ZIP structure")
            if any(PurePosixPath(n).is_absolute() or ".." in PurePosixPath(n).parts or "\\" in n or ":" in n for n in names):
                raise EvaluationError("Unsafe checkpoint ZIP paths")
            if archive.testzip() is not None:
                raise EvaluationError("Smoke checkpoint CRC verification failed")
    except (zipfile.BadZipFile, RuntimeError) as exc:
        raise EvaluationError("Corrupt smoke checkpoint ZIP") from exc
    return {"bytes": len(content), "sha256": data._sha(content)}


def verify_inputs(config):
    """Separate recorded training provenance from mutable evaluation options."""
    tc, dc = config.training, config.training.data
    required = (train.REPORT, train.DATASET, CHECKPOINT, TRAIN_REPORT)
    paths = {name: data.safe_path(dc.root, name) for name in required}
    absent = [name for name, path in paths.items() if not path.exists()]
    if absent:
        raise EvaluationError("Missing smoke evaluation inputs: " + ", ".join(absent))
    if data._sha(data._read(data.safe_path(dc.root, dc.params_path))) != dc.params_sha256:
        raise EvaluationError("Current parameters changed after configuration loading")
    report, data_hash = _json_read(paths[train.REPORT])
    training, training_hash = _json_read(paths[TRAIN_REPORT])
    try:
        expected_config = {"source": data.SOURCE, "output_dir": data.OUTPUT, "seed": dc.seed,
                           "train_images": dc.train_images, "val_images": dc.val_images,
                           "classes": list(data.CLASSES), "scientific_comparison": False, "promote_model": False}
        if (type(report["schema_version"]) is not int or report["schema_version"] != 1
                or report["profile"] != "smoke" or not _same(report["configuration"], expected_config)
                or report["params_file"] != dc.params_path
                or not _same(report["parameters"], data.parameter_provenance(dc, ("pipeline", "data")))
                or not re.fullmatch(r"[0-9a-f]{64}", report["params_sha256"])):
            raise EvaluationError("Inconsistent data report/configuration")
        inventory = report["source_inventory"]
        if not isinstance(inventory, dict) or set(inventory) != {"train", "val"}:
            raise EvaluationError("Only train/val inventories are permitted")
        source_names = {}
        for split, rows in inventory.items():
            if not isinstance(rows, list):
                raise EvaluationError("Invalid source inventory")
            source_names[split] = set()
            for row in rows:
                for key, kind in (("image", "images"), ("label", "labels")):
                    data.safe_path(dc.root, row[key])  # Portable syntax; no B0 source reads.
                    if not row[key].startswith(f"{kind}/{split}/"):
                        raise EvaluationError("Unexpected inventory partition")
                    if not re.fullmatch(r"[0-9a-f]{64}", row[key + "_sha256"]):
                        raise EvaluationError("Invalid recorded SHA-256")
                    size = row[key + "_bytes"]
                    if type(size) is not int or size < (1 if key == "image" else 0):
                        raise EvaluationError("Invalid recorded file size")
                counts = row["class_counts"]
                if not isinstance(counts, list) or len(counts) != 4 or any(type(n) is not int or n < 0 for n in counts):
                    raise EvaluationError("Invalid recorded class counts")
                name = PurePosixPath(row["image"]).stem.casefold()
                if name in source_names[split]:
                    raise EvaluationError("Ambiguous inventory image names")
                source_names[split].add(name)
        if source_names["train"] & source_names["val"]:
            raise EvaluationError("Overlapping train/val inventory names")
        chosen = {s: data.select_records(inventory[s], n, dc.seed)
                  for s, n in (("train", dc.train_images), ("val", dc.val_images))}
        if (not _same(chosen, report["selected_files"]) or not _same(report["source"], train._summaries(inventory))
                or not _same(report["selection"], train._summaries(chosen))):
            raise EvaluationError("Data selection/statistics inconsistent with deterministic selection")
        permitted = {"data.yaml"} | {row[k] for rows in chosen.values() for row in rows for k in ("image", "label")}
        train._tree(paths[train.DATASET], permitted)
        actual, yaml_hash = data.inspect_dataset(paths[train.DATASET])
        if not _same(actual, chosen):
            raise EvaluationError("Prepared dataset SHA-256 or selection mismatch")
        statistics = train._summaries(actual)
        prepared = {"path": train.DATASET, "data_yaml_sha256": yaml_hash,
                    "inventory_sha256": data._sha(json.dumps(actual, sort_keys=True).encode())}
        provenance = training["provenance"]
        used = {k: v for k, v in tc.train.items() if k != "architecture"}
        used.update(train.SAFETY, data="dataset/data.yaml", project=".", name="run")
        if (training["status"] != "completed" or training["profile"] != "smoke"
                or training["training_executed"] is not True or training["architecture"] != "YOLO11n"
                or training["scale"] != "n" or training["initialization"] != "random"
                or type(training["epochs_completed"]) is not int or training["epochs_completed"] != tc.train["epochs"]
                or training["scientific_comparison"] is not False or training["promote_model"] is not False
                or not _same(training["configured_train_parameters"], tc.train)
                or not _same(training["parameters_used"], used) or not _same(training["statistics"], statistics)
                or training["versions"]["ultralytics"] != train.ULTRALYTICS_VERSION
                or provenance["params"]["path"] != dc.params_path
                or not re.fullmatch(r"[0-9a-f]{64}", provenance["params"]["sha256"])
                or not _same(provenance["data_params_file"], {"path": dc.params_path, "sha256": report["params_sha256"]})
                or not _same(provenance["data_parameters"], report["parameters"])
                or not _same(provenance["training_parameters"], data.parameter_provenance(dc, ("pipeline", "data", "train")))
                or not _same(provenance["validation_report"], {"path": train.REPORT, "sha256": data_hash})
                or not _same(provenance["prepared_dataset"], prepared)):
            raise EvaluationError("Training report/provenance inconsistent with unchanged data/train inputs")
        for module, key in ((train, "training_module_sha256"), (data, "data_module_sha256")):
            if provenance[key] != data._sha(data._read(Path(module.__file__))):
                raise EvaluationError("Recorded training/data implementation differs")
        checkpoint = checkpoint_info(paths[CHECKPOINT])
        if not _same(checkpoint, training["artifacts"]["weights/best.pt"]):
            raise EvaluationError("Smoke best.pt SHA-256/size differs from training report")
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        if isinstance(exc, (EvaluationError, data.DataError, train.TrainError)):
            raise
        raise EvaluationError("Invalid input report contract") from exc
    return {"records": actual, "statistics": statistics,
            "checkpoint": {"path": CHECKPOINT, **checkpoint},
            "provenance": {"current_params": {"path": dc.params_path, "sha256": dc.params_sha256},
                           "training_params": provenance["params"],
                           "data_parameters": provenance["data_parameters"],
                           "training_parameters": provenance["training_parameters"],
                           "evaluation_parameters": data.parameter_provenance(dc, ("pipeline", "data", "train", "evaluate")),
                           "training_parameters_sha256": data._sha(json.dumps(tc.train, sort_keys=True).encode()),
                           "validation_report": {"path": train.REPORT, "sha256": data_hash},
                           "training_report": {"path": TRAIN_REPORT, "sha256": training_hash},
                           "prepared_dataset": prepared,
                           "full_params_hash_matches_training": dc.params_sha256 == provenance["params"]["sha256"]}}


def preflight(config):
    environment = train.prerequisites()
    problems = list(environment["problems"])
    if any(n == "ultralytics" or n.startswith("ultralytics.") for n in sys.modules):
        problems.append("Use a fresh CLI process: Ultralytics was already imported")
    if data.safe_path(config.training.data.root, OUTPUT).exists():
        problems.append("Refusing to overwrite existing smoke/evaluation output")
    try:
        inputs = verify_inputs(config)
    except (EvaluationError, data.DataError, train.TrainError, OSError) as exc:
        problems.append(str(exc) if isinstance(exc, ValueError) else "Unreadable smoke evaluation inputs")
        inputs = None
    if problems:
        raise EvaluationError("; ".join(problems))
    return inputs, environment


def _number(value):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or not 0 <= value <= 1:
        raise EvaluationError("Required metric must be numeric, finite and normalized in [0,1]")
    return float(value)


def _names(names):
    if isinstance(names, dict):
        if set(names) != {0, 1, 2, 3} or any(type(k) is not int for k in names):
            raise EvaluationError("Invalid model metric class IDs")
        names = [names[i] for i in range(4)]
    if names != list(data.CLASSES):
        raise EvaluationError("Class order must be D00 D10 D20 D40")


def extract_metrics(result):
    try:
        box = result.box
        metrics = {key: _number(getattr(box, attr)) for key, attr in
                   (("map50_95", "map"), ("map50", "map50"), ("map75", "map75"),
                    ("precision", "mp"), ("recall", "mr"))}
        _names(result.names)
        indices = getattr(box, "ap_class_index", None)
        per_class = {}
        if indices is None:
            if len(getattr(box, "all_ap", [])):
                raise EvaluationError("Per-class AP has no explicit class index mapping")
        else:
            indices = list(indices)
            if any(isinstance(c, bool) or not isinstance(c, Integral) or int(c) not in range(4) for c in indices):
                raise EvaluationError("Invalid per-class AP index")
            if len(indices) != len(set(indices)):
                raise EvaluationError("Duplicate per-class AP index")
            matrix = getattr(box, "all_ap", None)
            if matrix is not None and len(matrix) != len(indices):
                raise EvaluationError("Per-class AP rows/indices disagree")
            for position, class_id in enumerate(indices):
                values = list(box.class_result(position))
                if len(values) != 4:
                    raise EvaluationError("Invalid per-class metric tuple")
                row = dict(zip(("precision", "recall", "map50", "map50_95"), map(_number, values)))
                if matrix is not None:
                    ap = [_number(v) for v in matrix[position]]
                    if len(ap) != 10:
                        raise EvaluationError("Expected ten AP IoU thresholds from 0.50 to 0.95")
                    row["map75"] = ap[5]
                per_class[str(int(class_id))] = {"class_id": int(class_id), "class_name": data.CLASSES[int(class_id)], **row}
    except (AttributeError, TypeError, ValueError, IndexError) as exc:
        if isinstance(exc, EvaluationError):
            raise
        raise EvaluationError("Missing or invalid mandatory Ultralytics metrics") from exc
    return metrics, per_class


def _cohort(validator, workspace, expected):
    dataset = validator.dataloader.dataset
    paths = [Path(p) for p in dataset.im_files]
    expected_paths = {workspace / "dataset" / row["image"]: row for row in expected}
    if len(dataset) != len(expected) or len(paths) != len(expected) or set(paths) != set(expected_paths) or len(dataset.labels) != len(paths):
        raise EvaluationError("Evaluator excluded images or changed val split membership")
    for path, label in zip(paths, dataset.labels):
        counts = [0] * 4
        for item in label["cls"].tolist():
            if len(item) != 1 or item[0] not in (0, 1, 2, 3):
                raise EvaluationError("Evaluator has an invalid annotation class")
            counts[int(item[0])] += 1
        if counts != expected_paths[path]["class_counts"]:
            raise EvaluationError("Evaluator excluded or changed annotations")
    order = [p.relative_to(workspace / "dataset").as_posix() for p in paths]
    return data._sha(json.dumps(order).encode())


def _run_engine(config, workspace, environment, inputs):
    """Genuine val call; test engines may replace this function ONLY in tests."""
    import torch
    import ultralytics
    from ultralytics import YOLO, utils
    from ultralytics.data import utils as data_utils
    from ultralytics.utils import callbacks, checks, downloads, plotting
    from ultralytics.utils.torch_utils import init_seeds

    if ultralytics.__version__ != train.ULTRALYTICS_VERSION or utils.ONLINE or utils.AUTOINSTALL:
        raise EvaluationError("Runtime must be inspected Ultralytics 8.4.218 in offline mode")
    if utils.USER_CONFIG_DIR.resolve() != (workspace / "config/Ultralytics").resolve():
        raise EvaluationError("Ultralytics settings escaped the private workspace")
    utils.SETTINGS.update({**{k: False for k in ("sync", "clearml", "comet", "dvc", "mlflow", "raytune",
                           "tensorboard", "wandb", "vscode_msg", "openvino_msg")},
                           "api_key": "", "openai_api_key": "", "datasets_dir": str(workspace / "dataset"),
                           "weights_dir": str(workspace / "run/weights"), "runs_dir": str(workspace / "validation")})
    checkpoint = workspace / "run/weights/best.pt"

    def local_weight(file, *args, **kwargs):
        if Path(file) != checkpoint:
            raise EvaluationError("Only the verified private copy of smoke best.pt may be loaded")
        return train._local_weight(file, workspace)

    def blocked(*args, **kwargs):
        raise EvaluationError("Automatic downloads are forbidden")

    def local_font(font="Arial.ttf"):
        if Path(str(font)).name.lower() != "arial.ttf":
            raise EvaluationError("Requested font is not locally provisioned")
        data._regular(environment["font"])
        return environment["font"]

    kwargs = {**config.evaluate, **SAFETY, "seed": config.training.data.seed, "deterministic": True,
              "data": str(workspace / "dataset/data.yaml"), "project": str(workspace), "name": "validation"}
    observed = {}

    def start(validator):
        for key, value in kwargs.items():
            if getattr(validator.args, key, object()) != value:
                raise EvaluationError(f"Evaluator changed required argument: {key}")
        if validator.save_dir.resolve() != (workspace / "validation").resolve():
            raise EvaluationError("Validator output escaped the private workspace")
        observed["image_order_sha256"] = _cohort(validator, workspace, inputs["records"]["val"])

    def end(validator):
        start(validator)
        expected = inputs["statistics"]["val"]
        instances = list(validator.metrics.nt_per_class)
        if validator.seen != expected["images"] or instances != [expected["per_class"][c]["instances"] for c in data.CLASSES]:
            raise EvaluationError("Actual evaluated image/annotation counts differ from prepared val")
        observed.update(images_seen=int(validator.seen), instances_per_class=[int(n) for n in instances])

    with ExitStack() as stack:
        for module in (checks, data_utils, plotting):
            stack.enter_context(train._attribute(module, "check_font", local_font))
        for name in ("safe_download", "download"):
            stack.enter_context(train._attribute(downloads, name, blocked))
        stack.enter_context(train._attribute(downloads, "attempt_download_asset", local_weight))
        stack.enter_context(train._attribute(checks, "check_pip_update_available", lambda: None))
        stack.enter_context(train._attribute(callbacks, "add_integration_callbacks", lambda instance: None))
        init_seeds(config.training.data.seed, deterministic=True)
        torch.use_deterministic_algorithms(True)
        if checkpoint_info(checkpoint) != {k: inputs["checkpoint"][k] for k in ("bytes", "sha256")}:
            raise EvaluationError("Checkpoint copy SHA-256 mismatch before model loading")
        model = YOLO(str(checkpoint), task="detect", verbose=False)
        if model.model.yaml.get("scale") != "n" or model.model.yaml.get("nc") != 4:
            raise EvaluationError("Checkpoint architecture is not the four-class smoke YOLO11n")
        _names(model.names)
        model.add_callback("on_val_start", start)
        model.add_callback("on_val_end", end)
        result = model.val(**kwargs)
        if "images_seen" not in observed:
            raise EvaluationError("Missing proof of the actual evaluation cohort")
    return {"result": result, **observed}


def run(config, *, check_only=False):
    inputs, environment = preflight(config)
    if check_only:
        return {"status": "ready", "profile": "smoke", "check_only": True, "evaluation_executed": False,
                "statistics": inputs["statistics"]["val"], "versions": environment["versions"]}
    dc = config.training.data
    output = dc.output
    destination = data.safe_path(dc.root, OUTPUT)
    workspace = Path(tempfile.mkdtemp(prefix=".evaluation-", dir=output))
    try:
        work_dataset = workspace / "dataset"
        shutil.copytree(data.safe_path(dc.root, train.DATASET), work_dataset, copy_function=shutil.copy2)
        actual, _ = data.inspect_dataset(work_dataset)
        if not _same(actual, inputs["records"]):
            raise EvaluationError("Working dataset copy failed SHA-256 verification")
        for rows in actual.values():
            for row in rows:
                for key in ("image", "label"):
                    if os.path.samefile(work_dataset / row[key], data.safe_path(dc.root, train.DATASET) / row[key]):
                        raise EvaluationError("Working dataset must use independent copies")
        (work_dataset / "data.yaml").write_text(yaml.safe_dump({"path": str(work_dataset), "train": "images/train",
            "val": "images/val", "names": list(data.CLASSES)}), encoding="utf-8")
        checkpoint = workspace / "run/weights/best.pt"
        checkpoint.parent.mkdir(parents=True)
        original = data.safe_path(dc.root, CHECKPOINT)
        shutil.copy2(original, checkpoint)
        if os.path.samefile(original, checkpoint) or checkpoint_info(checkpoint) != {k: inputs["checkpoint"][k] for k in ("bytes", "sha256")}:
            raise EvaluationError("Checkpoint copy failed independent SHA-256 verification")
        with train.offline_environment(workspace, dc.seed):
            evaluated = _run_engine(config, workspace, environment, inputs)
        expected = inputs["statistics"]["val"]
        if (type(evaluated["images_seen"]) is not int or evaluated["images_seen"] != expected["images"]
                or evaluated["instances_per_class"] != [expected["per_class"][c]["instances"] for c in data.CLASSES]):
            raise EvaluationError("Actual evaluated image/annotation counts differ from prepared val")
        metrics, per_class = extract_metrics(evaluated["result"])
        if verify_inputs(config) != inputs or checkpoint_info(checkpoint) != {k: inputs["checkpoint"][k] for k in ("bytes", "sha256")}:
            raise EvaluationError("Immutable inputs/checkpoint changed during evaluation")
        parameters = {**config.evaluate, **SAFETY, "seed": dc.seed, "deterministic": True,
                      "data": "dataset/data.yaml", "project": ".", "name": "validation"}
        report = {"status": "completed", "profile": "smoke", "evaluation_executed": True,
                  "evaluator": {"name": "Ultralytics native detection validation", "version": environment["versions"]["ultralytics"]},
                  "versions": environment["versions"], "parameters_used": parameters,
                  "parameter_paths_relative_to": "disposable evaluation workspace", "split": "val",
                  "statistics": expected, "images_seen": evaluated["images_seen"], "classes": list(data.CLASSES),
                  "metrics": metrics, "per_class": per_class, "checkpoint": inputs["checkpoint"],
                  "provenance": {**inputs["provenance"], "image_order_sha256": evaluated["image_order_sha256"],
                                 "evaluation_module_sha256": data._sha(data._read(Path(__file__)))},
                  "conventions": {"range": "normalized [0,1], not percentages", "map50_95": "mean AP over IoU 0.50:0.05:0.95",
                                  "map75": "native box.map75; per-class AP column 5 when available",
                                  "precision_recall": "native box.mp/mr operating point; conf is the candidate filter, not a fixed P/R operating threshold",
                                  "per_class": "only explicit ap_class_index rows; absent classes are not filled with mean AP",
                                  "F1": "not calculated", "COCOeval": "not used"},
                  "limitations": ["Smoke val subset only; no scientific or historical performance comparison",
                                  "Seeds do not establish bitwise reproducibility",
                                  "Historical full-YAML hashes are distinct from consumed parameter scopes",
                                  "Checkpoint preflight checks SHA-256/ZIP/CRC, not accuracy or numerical parity"],
                  "scientific_comparison": False, "promote_model": False}
        publish = workspace / "publish"
        publish.mkdir()
        for filename, payload in (("metrics.json", metrics), ("evaluation_report.json", report)):
            (publish / filename).write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        if destination.exists() or data._linked(destination):
            raise EvaluationError("Evaluation output appeared; refusing overwrite")
        os.rename(publish, destination)  # Windows refuses an existing destination.
        return {"status": "completed", "output": OUTPUT, "metrics": metrics}
    except (EvaluationError, data.DataError, train.TrainError):
        raise
    except Exception as exc:
        raise EvaluationError(f"Smoke evaluation failed ({type(exc).__name__}); output was not published") from exc
    finally:
        if workspace.exists():
            if (data._linked(workspace) or workspace.resolve().parent != output.resolve()
                    or not workspace.name.startswith(".evaluation-")):
                raise EvaluationError("Unsafe temporary cleanup refused")
            shutil.rmtree(workspace)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args(argv)
    try:
        print(json.dumps(run(load_config(args.params), check_only=args.check_only), indent=2, allow_nan=False))
        return 0
    except (EvaluationError, data.DataError, train.TrainError, OSError) as exc:
        message = str(exc) if isinstance(exc, ValueError) else "Unable to access smoke evaluation inputs"
        print(f"Smoke evaluation error: {message}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
