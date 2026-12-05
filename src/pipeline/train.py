"""Isolated, offline YOLO11n smoke training (no training on import/check-only).

Run in a fresh CLI process. Only a private copy of M2.4.A's prepared train/val
is given to Ultralytics; its label/image caches cannot alter DVC inputs. The
audited runtime is Ultralytics 8.4.218, distinct from historical experiments.
Only successful runs are published, without overwriting a manual output.

Retained: weights/best.pt, weights/last.pt, results.csv, train_report.json and,
if generated, the ORIGINAL args.yaml. Upstream args.yaml/checkpoints can contain
absolute temporary paths: they are preserved verbatim, not sanitized. Our JSON
report uses relative paths only. No MLflow, export or external evaluation.
"""

import argparse
from collections.abc import Mapping
from contextlib import contextmanager, ExitStack
import csv
from dataclasses import dataclass
import importlib.metadata as metadata
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import platform
import re
import shutil
import socket
import sys
import tempfile
import zipfile

import yaml

from . import data


ULTRALYTICS_VERSION = "8.4.218"
TRAINING = data.OUTPUT + "/training"
DATASET = data.OUTPUT + "/dataset"
REPORT = data.OUTPUT + "/data_validation.json"
TRAIN_KEYS = {"architecture", "pretrained", "epochs", "imgsz", "batch", "device", "workers",
              "seed", "optimizer", "lr0", "deterministic", "amp", "plots"}
METRICS = ("metrics/precision(B)", "metrics/recall(B)", "metrics/mAP50(B)", "metrics/mAP50-95(B)")
LOSSES = tuple(f"{split}/{kind}_loss" for split in ("train", "val") for kind in ("box", "cls", "dfl"))
SAFETY = {"resume": False, "cache": False, "val": True, "split": "val", "save": True,
          "save_period": -1, "save_json": False, "exist_ok": False, "verbose": False,
          "fraction": 1.0}


class TrainError(ValueError):
    """Fail closed without exposing personal absolute paths in our messages."""


@dataclass(frozen=True)
class Config:
    data: data.Config
    train: dict


def load_config(params="params.yaml", *, root=None):
    config = data.load_config(params, root=root)
    if config.train_images > 32 or config.val_images > 16:
        raise TrainError("Prepared selection exceeds the current 32 train / 16 val smoke budget")
    content = data._read(data.safe_path(config.root, config.params_path))
    if data._sha(content) != config.params_sha256:
        raise TrainError("Parameters changed while loading")
    values = data._yaml(content, "params").get("train")
    if not isinstance(values, dict) or set(values) != TRAIN_KEYS:
        raise TrainError("Explicit train parameters required; unknown keys refused")
    if values["architecture"] != "yolo11n.yaml" or values["device"] != "cpu" or values["optimizer"] != "AdamW":
        raise TrainError("Smoke requires local YOLO11n, CPU and AdamW")
    for key, required in (("pretrained", False), ("deterministic", True), ("amp", False), ("plots", False)):
        if values[key] is not required:
            raise TrainError(f"Unsafe train.{key}")
    for key, lower, upper in (("epochs", 1, 1), ("imgsz", 32, 320), ("batch", 1, 4), ("workers", 0, 0)):
        if type(values[key]) is not int or not lower <= values[key] <= upper:
            raise TrainError(f"train.{key} outside the current CPU smoke budget")
    if values["imgsz"] % 32:
        raise TrainError("train.imgsz must be a multiple of 32")
    if type(values["seed"]) is not int or values["seed"] != config.seed:
        raise TrainError("Training and data seeds must agree")
    lr = values["lr0"]
    if type(lr) not in (int, float) or not math.isfinite(lr) or not 0 < lr <= 0.01:
        raise TrainError("train.lr0 must be finite in (0, 0.01]")
    data.safe_path(config.root, TRAINING)
    return Config(config, dict(values))


def _summaries(groups):
    return {**{s: data.statistics(rows) for s, rows in groups.items()},
            "total": data.statistics(groups["train"] + groups["val"])}


def _tree(base, permitted):
    """Reject unexpected paths/links before reading their contents."""
    allowed_dirs = set()
    for relative in permitted:
        allowed_dirs.update(p.as_posix() for p in PurePosixPath(relative).parents if str(p) != ".")
    found = set()

    def inaccessible(error):
        raise TrainError("Unable to enumerate prepared dataset") from error

    for current, dirs, files in os.walk(base, onerror=inaccessible, followlinks=False):
        for name in sorted(dirs + files):
            path = Path(current) / name
            rel = path.relative_to(base).as_posix()
            data.safe_path(base, rel)
            if name in dirs:
                if rel not in allowed_dirs:
                    raise TrainError("Unexpected directory in prepared dataset")
            else:
                if rel not in permitted:
                    raise TrainError("Unexpected file in prepared dataset")
                data._regular(path)
                found.add(rel)
    if found != permitted:
        raise TrainError("Incomplete prepared dataset")


def verify_inputs(config):
    """Validate M2.4.A's contract without re-reading the full B0 source dataset."""
    dc = config.data
    dataset = data.safe_path(dc.root, DATASET)
    report_path = data.safe_path(dc.root, REPORT)
    absent = [name for name, path in ((REPORT, report_path), (DATASET, dataset)) if not path.exists()]
    if absent:
        raise TrainError("Missing prepared inputs: " + ", ".join(absent) + "; run the future data stages first")
    try:
        content = data._read(report_path)
        report = json.loads(content.decode("utf-8"))
        configuration = {"source": data.SOURCE, "output_dir": data.OUTPUT, "seed": dc.seed,
                         "train_images": dc.train_images, "val_images": dc.val_images,
                         "classes": list(data.CLASSES), "scientific_comparison": False, "promote_model": False}
        if (report["schema_version"] != 1 or report["profile"] != "smoke"
                or report["configuration"] != configuration or report["params_file"] != dc.params_path
                or not re.fullmatch(r"[0-9a-f]{64}", report["params_sha256"])
                or report["parameters"] != data.parameter_provenance(dc, ("pipeline", "data"))
                or data._sha(data._read(data.safe_path(dc.root, dc.params_path))) != dc.params_sha256
                or not re.fullmatch(r"[0-9a-f]{64}", report["source_data_yaml_sha256"])):
            raise TrainError("Inconsistent data validation report/configuration")
        inventory = report["source_inventory"]
        if set(inventory) != {"train", "val"}:
            raise TrainError("Only train/val inventories are permitted")
        for split, rows in inventory.items():
            if not isinstance(rows, list):
                raise TrainError("Invalid source inventory")
            names = set()
            for row in rows:
                if set(row) != {"image", "label", "image_bytes", "label_bytes", "image_sha256", "label_sha256", "class_counts"}:
                    raise TrainError("Invalid source inventory record")
                for key, kind in (("image", "images"), ("label", "labels")):
                    relative = row[key]
                    data.safe_path(dc.root, relative)  # syntax/link checks, no source reads
                    if not relative.startswith(f"{kind}/{split}/"):
                        raise TrainError("Inventory contains an unexpected partition")
                    if not re.fullmatch(r"[0-9a-f]{64}", row[key + "_sha256"]):
                        raise TrainError("Invalid input SHA-256")
                    size = row[key + "_bytes"]
                    if type(size) is not int or size < (1 if key == "image" else 0):
                        raise TrainError("Invalid inventory size")
                stem = PurePosixPath(row["image"]).stem.casefold()
                if stem in names:
                    raise TrainError("Ambiguous inventory image names")
                names.add(stem)
                counts = row["class_counts"]
                if not isinstance(counts, list) or len(counts) != 4 or any(type(n) is not int or n < 0 for n in counts):
                    raise TrainError("Invalid class counts")
        chosen = {s: data.select_records(inventory[s], n, dc.seed)
                  for s, n in (("train", dc.train_images), ("val", dc.val_images))}
        if (chosen != report["selected_files"] or report["source"] != _summaries(inventory)
                or report["selection"] != _summaries(chosen)):
            raise TrainError("Inconsistent selection or statistics in data report")
        permitted = {"data.yaml"} | {r[k] for rows in chosen.values() for r in rows for k in ("image", "label")}
        _tree(dataset, permitted)
        actual, yaml_sha = data.inspect_dataset(dataset)
        if actual != chosen:
            raise TrainError("Prepared dataset differs from validated SHA-256/selection")
    except (KeyError, TypeError, UnicodeError, json.JSONDecodeError) as exc:
        raise TrainError("Invalid data validation report") from exc
    return {"records": actual, "statistics": _summaries(actual),
            "provenance": {"params": {"path": dc.params_path, "sha256": dc.params_sha256},
                           "data_params_file": {"path": dc.params_path, "sha256": report["params_sha256"]},
                           "data_parameters": report["parameters"],
                           "training_parameters": data.parameter_provenance(dc, ("pipeline", "data", "train")),
                           "validation_report": {"path": REPORT, "sha256": data._sha(content)},
                           "prepared_dataset": {"path": DATASET, "data_yaml_sha256": yaml_sha,
                                                "inventory_sha256": data._sha(json.dumps(actual, sort_keys=True).encode())}}}


def prerequisites():
    """Read installed metadata/resources only; never import torch/Ultralytics here."""
    versions, problems = {"python": platform.python_version()}, []
    for name in ("ultralytics", "torch", "torchvision", "PyYAML", "numpy", "Pillow", "matplotlib",
                 "opencv-python", "requests", "psutil", "polars", "ultralytics-thop"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            problems.append(f"Missing installed dependency: {name}")
    if versions.get("ultralytics") != ULTRALYTICS_VERSION:
        problems.append("Only the inspected Ultralytics 8.4.218 runtime is supported")
    try:
        architecture = Path(metadata.distribution("ultralytics").locate_file("ultralytics/cfg/models/11/yolo11.yaml"))
        spec = data._yaml(data._read(architecture), "installed YOLO11 architecture")
        if "n" not in spec.get("scales", {}) or not spec.get("backbone") or not spec.get("head"):
            problems.append("Local YOLO11 architecture lacks scale n/backbone/head")
    except (metadata.PackageNotFoundError, OSError, data.DataError):
        architecture = None
        problems.append("Missing readable local YOLO11 architecture")
    # Use the installed Matplotlib font: Windows Arial can be a WinSxS hardlink.
    # All class names are ASCII, and plots are disabled for this smoke stage.
    font = None
    try:
        font = Path(metadata.distribution("matplotlib").locate_file("matplotlib/mpl-data/fonts/ttf/DejaVuSans.ttf"))
        if not data._read(font):
            raise data.DataError("Empty font")
    except (metadata.PackageNotFoundError, OSError, data.DataError):
        problems.append("Missing local Matplotlib font; automatic download is forbidden")
    return {"versions": versions, "architecture": architecture, "font": font, "problems": problems}


def preflight(config):
    environment = prerequisites()
    problems = list(environment["problems"])
    if any(name == "ultralytics" or name.startswith("ultralytics.") for name in sys.modules):
        problems.append("Use a fresh CLI process: Ultralytics was already imported")
    destination = data.safe_path(config.data.root, TRAINING)
    if destination.exists():
        problems.append("Refusing to overwrite existing smoke/training output")
    try:
        inputs = verify_inputs(config)
    except (TrainError, data.DataError, OSError) as exc:
        problems.append(str(exc) if isinstance(exc, ValueError) else "Unreadable prepared inputs")
        inputs = None
    if problems:
        raise TrainError("; ".join(problems))
    return inputs, environment


@contextmanager
def _attribute(obj, name, value):
    previous = getattr(obj, name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        setattr(obj, name, previous)


@contextmanager
def offline_environment(workspace, seed):
    """Process-local offline guards; configuration/caches are disposable."""
    settings = {"YOLO_OFFLINE": "true", "YOLO_AUTOINSTALL": "false", "YOLO_VERBOSE": "false",
                "YOLO_CONFIG_DIR": str(workspace / "config"), "MPLCONFIGDIR": str(workspace / "mpl"),
                "TORCH_HOME": str(workspace / "torch"), "XDG_CACHE_HOME": str(workspace / "cache"),
                "ULTRALYTICS_API_KEY": "", "WANDB_MODE": "disabled", "WANDB_DISABLED": "true",
                "COMET_MODE": "DISABLED", "WORLD_SIZE": "1", "RANK": "-1", "LOCAL_RANK": "-1",
                "CUBLAS_WORKSPACE_CONFIG": ":4096:8", "PYTHONHASHSEED": str(seed)}
    previous = {k: os.environ.get(k) for k in settings}

    def forbidden_network(*args, **kwargs):
        raise OSError("Network access disabled for smoke training")

    os.environ.update(settings)
    try:
        with ExitStack() as stack:
            for obj, name in ((socket, "create_connection"), (socket, "getaddrinfo"),
                              (socket.socket, "connect"), (socket.socket, "connect_ex")):
                stack.enter_context(_attribute(obj, name, forbidden_network))
            yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _local_weight(file, workspace):
    """Upstream also uses its download helper to READ best/last after training."""
    path = Path(file)
    try:
        relative = path.relative_to(workspace).as_posix()
    except ValueError as exc:
        raise TrainError("Checkpoint outside the private run is forbidden") from exc
    if path.suffix != ".pt" or not relative.startswith("run/weights/"):
        raise TrainError("Only this run's generated local checkpoints may be loaded")
    local = data.safe_path(workspace, relative)
    if not data._read(local):
        raise TrainError("Local checkpoint is empty; automatic download is forbidden")
    return str(local)


def _loader_statistics(trainer, workspace):
    """Do not report planned counts if Ultralytics discarded images/labels."""
    groups = {}
    for split, loader in (("train", trainer.train_loader), ("val", trainer.test_loader)):
        dataset = loader.dataset
        expected = data._files(workspace / "dataset", f"images/{split}", {".jpg", ".jpeg", ".png"})
        paths = [Path(p) for p in dataset.im_files]
        if (len(dataset) != len(expected) or len(dataset.labels) != len(expected)
                or len(paths) != len(expected)
                or set(paths) != {workspace / "dataset" / p for p in expected.values()}):
            raise TrainError("Engine discarded or changed prepared split membership")
        rows = []
        for label in dataset.labels:
            counts = [0] * 4
            for item in label["cls"].tolist():
                if len(item) != 1 or item[0] not in (0, 1, 2, 3):
                    raise TrainError("Engine returned an unexpected annotation class")
                counts[int(item[0])] += 1
            rows.append({"class_counts": counts})
        groups[split] = rows
    return _summaries(groups)


def _run_engine(config, workspace, environment):
    """The only genuine engine entry point; replaced by a fake ONLY in tests."""
    import torch
    import ultralytics
    from ultralytics import YOLO
    from ultralytics import utils
    from ultralytics.data import utils as data_utils
    from ultralytics.utils import checks, downloads, callbacks
    from ultralytics.utils import plotting
    from ultralytics.utils.torch_utils import init_seeds

    if ultralytics.__version__ != ULTRALYTICS_VERSION or utils.ONLINE or utils.AUTOINSTALL:
        raise TrainError("Ultralytics did not enter the required offline mode")
    if utils.USER_CONFIG_DIR.resolve() != (workspace / "config/Ultralytics").resolve():
        raise TrainError("Ultralytics configuration escaped the private workspace")
    disabled = {k: False for k in ("sync", "clearml", "comet", "dvc", "mlflow", "raytune", "tensorboard", "wandb",
                                  "vscode_msg", "openvino_msg")}
    utils.SETTINGS.update({**disabled, "api_key": "", "openai_api_key": "",
                           "datasets_dir": str(workspace / "dataset"), "weights_dir": str(workspace / "weights"),
                           "runs_dir": str(workspace / "runs")})

    def no_download(*args, **kwargs):
        raise TrainError("Missing local resource: automatic downloading is forbidden")

    def local_font(font="Arial.ttf"):
        if Path(str(font)).name.lower() != "arial.ttf":
            raise TrainError("Requested font is not locally provisioned")
        data._regular(environment["font"])
        return environment["font"]

    with ExitStack() as stack:
        for module in (checks, data_utils, plotting):
            stack.enter_context(_attribute(module, "check_font", local_font))
        for name in ("safe_download", "download"):
            stack.enter_context(_attribute(downloads, name, no_download))
        stack.enter_context(_attribute(downloads, "attempt_download_asset",
                                      lambda file, *args, **kwargs: _local_weight(file, workspace)))
        stack.enter_context(_attribute(checks, "check_pip_update_available", lambda: None))
        stack.enter_context(_attribute(callbacks, "add_integration_callbacks", lambda instance: None))
        init_seeds(config.train["seed"], deterministic=config.train["deterministic"])
        torch.use_deterministic_algorithms(True)  # stronger than init_seeds(warn_only=True)
        model = YOLO(str(workspace / config.train["architecture"]), task="detect", verbose=False)
        if model.model.yaml.get("scale") != "n" or model.ckpt or model.ckpt_path:
            raise TrainError("Expected an untrained scale-n model initialized from local YAML")
        kwargs = {k: v for k, v in config.train.items() if k != "architecture"}
        kwargs.update(SAFETY, data=str(workspace / "dataset/data.yaml"), project=str(workspace), name="run")
        result = model.train(**kwargs)
        trainer = model.trainer
        if trainer.save_dir.resolve() != (workspace / "run").resolve():
            raise TrainError("Trainer output escaped its private workspace")
        for key, expected in kwargs.items():
            if getattr(trainer.args, key, None) != expected:
                raise TrainError(f"Trainer changed required argument: {key}")
        if model.model.yaml.get("scale") != "n" or model.model.yaml.get("nc") != 4:
            raise TrainError("Effective trained architecture/classes differ from YOLO11n")
        if [model.names.get(i) for i in range(4)] != list(data.CLASSES):
            raise TrainError("Effective model class order differs from D00 D10 D20 D40")
        metrics = result if isinstance(result, Mapping) else getattr(result, "results_dict", {})
        if not isinstance(metrics, Mapping):
            raise TrainError("Invalid validation metrics returned by Ultralytics")
        available = {}
        for key, value in metrics.items():
            number = float(value)
            if not math.isfinite(number):
                raise TrainError("Non-finite returned validation metric")
            available[str(key)] = number
        used_statistics = _loader_statistics(trainer, workspace)
    return {"architecture": "YOLO11n", "scale": "n", "returned_metrics": available,
            "used_statistics": used_statistics}


def inspect_artifacts(run, epochs):
    artifacts = {}
    for relative in ("weights/best.pt", "weights/last.pt", "results.csv"):
        try:
            content = data._read(data.safe_path(run, relative))
        except (data.DataError, OSError) as exc:
            raise TrainError(f"Missing/unreadable required training artifact: {relative}") from exc
        if not content:
            raise TrainError(f"Empty required training artifact: {relative}")
        artifacts[relative] = {"bytes": len(content), "sha256": data._sha(content)}
        if relative.endswith(".pt"):
            try:
                with zipfile.ZipFile(io.BytesIO(content)) as archive:
                    names = archive.namelist()
                    if (len(names) != len(set(names)) or not any(n.endswith("/data.pkl") for n in names)
                            or not any(n.endswith("/version") for n in names)):
                        raise TrainError("Invalid PyTorch checkpoint ZIP structure")
                    for name in names:
                        p = PurePosixPath(name)
                        if p.is_absolute() or ".." in p.parts or "\\" in name or ":" in name:
                            raise TrainError("Unsafe checkpoint archive path")
                    if archive.testzip() is not None:
                        raise TrainError("Checkpoint CRC verification failed")
            except (zipfile.BadZipFile, RuntimeError) as exc:
                raise TrainError("Corrupt PyTorch checkpoint archive") from exc
    try:
        text = data._read(run / "results.csv").decode("utf-8-sig")
        parsed = list(csv.reader(io.StringIO(text), strict=True))
        header = [h.strip() for h in parsed[0]]
        if len(header) != len(set(header)) or not set(("epoch",) + METRICS + LOSSES).issubset(header):
            raise TrainError("Invalid results.csv columns")
        rows = []
        for values in parsed[1:]:
            if len(values) != len(header):
                raise TrainError("Invalid results.csv row width")
            row = dict(zip(header, map(float, values)))
            if not all(math.isfinite(v) for v in row.values()) or row["epoch"] != len(rows) + 1:
                raise TrainError("Invalid/non-finite results.csv values or epoch sequence")
            if any(not 0 <= row[k] <= 1 for k in METRICS):
                raise TrainError("Validation metrics outside [0,1]")
            rows.append(row)
        if len(rows) != epochs:
            raise TrainError("Incomplete smoke training epoch history")
    except (UnicodeError, ValueError, IndexError, csv.Error) as exc:
        if isinstance(exc, TrainError):
            raise
        raise TrainError("Invalid results.csv") from exc
    return artifacts, rows


def run(config, *, check_only=False):
    inputs, environment = preflight(config)
    if check_only:
        return {"status": "ready", "profile": "smoke", "check_only": True,
                "statistics": inputs["statistics"], "versions": environment["versions"], "training_executed": False}
    dc = config.data
    output = dc.output
    destination = data.safe_path(dc.root, TRAINING)
    workspace = Path(tempfile.mkdtemp(prefix=".training-", dir=output))
    try:
        work_dataset = workspace / "dataset"
        shutil.copytree(data.safe_path(dc.root, DATASET), work_dataset, copy_function=shutil.copy2)
        copied, _ = data.inspect_dataset(work_dataset)
        if copied != inputs["records"]:
            raise TrainError("Working dataset copy failed integrity checks")
        for rows in copied.values():
            for row in rows:
                for key in ("image", "label"):
                    if os.path.samefile(work_dataset / row[key], data.safe_path(dc.root, DATASET) / row[key]):
                        raise TrainError("Working dataset must contain independent copies")
        # Runtime-only YAML: an absolute root avoids Ultralytics DATASETS_DIR resolution.
        (work_dataset / "data.yaml").write_text(yaml.safe_dump({"path": str(work_dataset),
            "train": "images/train", "val": "images/val", "names": list(data.CLASSES)}), encoding="utf-8")
        architecture_bytes = data._read(environment["architecture"])
        (workspace / config.train["architecture"]).write_bytes(architecture_bytes)
        with offline_environment(workspace, dc.seed):
            effective = _run_engine(config, workspace, environment)
        if effective.get("architecture") != "YOLO11n" or effective.get("scale") != "n":
            raise TrainError("Unexpected effective engine architecture")
        if effective.get("used_statistics") != inputs["statistics"]:
            raise TrainError("Engine used different image/annotation counts than the prepared inputs")
        # Re-check immutable prepared inputs after the engine, including YAML and report.
        if verify_inputs(config) != inputs:
            raise TrainError("Prepared inputs changed during training")
        engine_run = data.safe_path(workspace, "run")
        artifacts, history = inspect_artifacts(engine_run, config.train["epochs"])
        # Publish a whitelist, preserving upstream bytes and excluding caches/runtime settings.
        publish = workspace / "publish"
        (publish / "weights").mkdir(parents=True)
        retained = list(artifacts)
        if (engine_run / "args.yaml").exists():
            retained.append("args.yaml")
        for relative in retained:
            original = data.safe_path(engine_run, relative)
            payload = data._read(original)
            (publish / relative).write_bytes(payload)
            artifacts[relative] = {"bytes": len(payload), "sha256": data._sha(payload)}
        inspect_artifacts(publish, config.train["epochs"])
        used = {k: v for k, v in config.train.items() if k != "architecture"}
        used.update(SAFETY, data="dataset/data.yaml", project=".", name="run")
        report = {"status": "completed", "profile": "smoke", "training_executed": True,
                  "architecture": effective["architecture"], "scale": effective["scale"], "initialization": "random",
                  "configured_train_parameters": config.train, "parameters_used": used,
                  "parameter_paths_relative_to": "disposable training workspace",
                  "statistics": effective["used_statistics"], "epochs_completed": len(history),
                  "versions": environment["versions"], "last_epoch_csv": history[-1],
                  "returned_validation_metrics": effective["returned_metrics"], "artifacts": artifacts,
                  "provenance": {**inputs["provenance"],
                                 "architecture_yaml_sha256": data._sha(architecture_bytes),
                                 "local_font_sha256": data._sha(data._read(environment["font"])),
                                 "training_module_sha256": data._sha(data._read(Path(__file__))),
                                 "data_module_sha256": data._sha(data._read(Path(data.__file__)))},
                  "limitations": ["Smoke only, not comparable with historical scientific checkpoints",
                                  "Seeds/deterministic algorithms do not demonstrate bitwise reproducibility",
                                  "PYTHONHASHSEED set at runtime cannot reset this interpreter's hash seed",
                                  "Image decoding is performed by the actual engine, not the input preflight",
                                  "PT integrity checks cover SHA-256 and ZIP/CRC, not inference accuracy"],
                  "upstream_provenance": "args.yaml retained verbatim if present; upstream PT/YAML can contain absolute temporary paths",
                  "scientific_comparison": False, "promote_model": False}
        (publish / "train_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False,
                                                            allow_nan=False) + "\n", encoding="utf-8")
        if destination.exists() or data._linked(destination):
            raise TrainError("Training destination appeared; refusing overwrite")
        os.rename(publish, destination)  # Windows refuses any existing destination.
        return {"status": "completed", "output": TRAINING, "epochs_completed": len(history), "artifacts": artifacts}
    except (TrainError, data.DataError):
        raise
    except Exception as exc:
        raise TrainError(f"Smoke training failed ({type(exc).__name__}); output was not published") from exc
    finally:
        if workspace.exists():
            if (data._linked(workspace) or workspace.resolve().parent != output.resolve()
                    or not workspace.name.startswith(".training-")):
                raise TrainError("Unsafe temporary cleanup refused")
            shutil.rmtree(workspace)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args(argv)
    try:
        result = run(load_config(args.params), check_only=args.check_only)
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    except (TrainError, data.DataError, OSError) as exc:
        message = str(exc) if isinstance(exc, ValueError) else "Unable to access smoke training inputs"
        print(f"Smoke training error: {message}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
