"""Frozen paired test evaluation. Standard-library preflight; Kaggle-only execution.

Reuses the existing test-package integrity helpers and E4 real DetMetrics reader.
Importing this module never loads Torch, a checkpoint or a GPU.
"""

import argparse
from collections import Counter
import csv
import gc
import inspect
import json
import math
import os
from pathlib import Path, PurePosixPath
import platform
import time

if __package__:
    from src.data.kaggle_test_runtime import CLASSES, VERSION, digest, label_counts, safe_path, config
    from src.analysis.e4_validate import FIXED as E4_FIXED, extract_metrics, read_csv, write_json
else:
    from kaggle_test_runtime import CLASSES, VERSION, digest, label_counts, safe_path, config
    from e4_validate import FIXED as E4_FIXED, extract_metrics, read_csv, write_json

CHECKPOINTS = {
    "B2": "ba69e6f703a7a3bf4b08019ea6870bb6c2a9ddf500f0859f8723dc5f66819731",
    "B4": "b3aabd54eeb8f3be46f5d69a3009a7d7657b6d82c72801d52a7a413ad7c2483a",
}
MANIFESTS = {
    "test_id": "f9dccfd39f2c032343fd58609968369068f38bc43e9060e0c2c07a25239acb44",
    "test_ood": "72e99b9752bee1cb0465255e4e6871cc9c930d5b2593ad9068ab6c7b4e58de90",
}
EXPECTED = {
    "test_id": {"images": 1582, "countries": {"India": 713, "Japan": 869}, "empty_labels": 472,
                "instances": {"D00": 540, "D10": 410, "D20": 815, "D40": 537}},
    "test_ood": {"images": 2829, "countries": {"Czech": 2829}, "empty_labels": 1757,
                 "instances": {"D00": 988, "D10": 399, "D20": 161, "D40": 197}},
}
FIXED = {**E4_FIXED, "split": "test", "imgsz": 640, "batch": 16}
HISTORICAL_ID = 0.222287166346195
HISTORICAL_TOLERANCE = 0.005  # Sanity check reused from E4, not statistical uncertainty.
SCHEMA = "roadguard_B2_B4_test_pair_v1"


def load_protocol(toolkit):
    toolkit = Path(toolkit)
    p = json.loads((toolkit / "comparison_protocol.json").read_text())
    if p["schema"] != SCHEMA or p["checkpoints"] != CHECKPOINTS or p["manifests"] != MANIFESTS or p["fixed"] != FIXED or p["expected"] != EXPECTED:
        raise ValueError("Frozen paired evaluation protocol differs")
    for name, expected in p["files_sha256"].items():
        if digest(safe_path(toolkit, name)) != expected:
            raise ValueError(f"Toolkit/provenance SHA mismatch: {name}")
    return p


def verify_dataset(toolkit, root, split):
    """Only the requested frozen cohort; no raw XML, re-splitting or decoding."""
    if split not in EXPECTED:
        raise ValueError("Only frozen test_id/test_ood are allowed")
    toolkit, root = Path(toolkit), Path(root)
    manifest = toolkit / f"{split}.csv"
    if digest(manifest) != MANIFESTS[split]:
        raise ValueError("Historical cohort manifest SHA differs")
    rows = read_csv(manifest)
    stats = {"images": len(rows), "countries": dict(Counter(r["country"] for r in rows)),
             "empty_labels": 0, "instances": dict.fromkeys(CLASSES, 0)}
    paths = set()
    for row in rows:
        image = PurePosixPath(row["image_path"])
        if row["split"] != split or len(image.parts) != 3 or image.parts[:2] != ("images", split) or row["country"] not in EXPECTED[split]["countries"]:
            raise ValueError("Country/path/split contamination")
        label = image.with_suffix(".txt").as_posix().replace("images/", "labels/", 1)
        if row["label_path"] != label:
            raise ValueError("Image/label association differs")
        for key in ("image", "label"):
            name = row[key + "_path"]
            if name.casefold() in paths or digest(safe_path(root, name)) != row[key + "_sha256"]:
                raise ValueError(f"Duplicate/changed source file: {name}")
            paths.add(name.casefold())
        counts = label_counts(safe_path(root, label).read_text(encoding="utf-8"))
        if counts != {c: int(row[c]) for c in CLASSES}:
            raise ValueError("Frozen class counts differ")
        stats["empty_labels"] += not sum(counts.values())
        for c in CLASSES:
            stats["instances"][c] += counts[c]
    for folder, key in (("images", "image_path"), ("labels", "label_path")):
        actual = {f.relative_to(root).as_posix() for f in safe_path(root, f"{folder}/{split}").rglob("*") if f.is_file()}
        if actual != {r[key] for r in rows}:
            raise ValueError("Missing/extra files in the frozen test directory")
    if stats != EXPECTED[split]:
        raise ValueError("Historical cohort statistics differ")
    return rows, stats


def verify(toolkit, root, checkpoints, split="test_id"):
    p = load_protocol(toolkit)
    if set(checkpoints) != set(CHECKPOINTS):
        raise ValueError("Both exact checkpoints are required")
    for name, file in checkpoints.items():
        if digest(file) != CHECKPOINTS[name]:
            raise ValueError(f"Wrong best.pt: {name}")
    rows, stats = verify_dataset(toolkit, root, split)
    return p, rows, stats


def validate_effective(args):
    for key, value in FIXED.items():
        if key == "quantize":
            if args.get(key) not in (None, 32):
                raise ValueError("Evaluation precision differs from FP32")
        elif args.get(key) != value:
            raise ValueError(f"Effective evaluation argument differs: {key}")


def gains(a, b):
    if not all(math.isfinite(x) for x in (a, b)):
        raise ValueError("Non-finite comparison value")
    return {"B2": a, "B4": b, "delta_B4_minus_B2": b - a,
            "relative_change_percent": 100 * (b - a) / a if a != 0 else None}


def compare_receipts(a, b):
    for model, receipt in (("B2", a), ("B4", b)):
        if receipt.get("schema") != SCHEMA or receipt.get("complete") is not True or receipt.get("model") != model or receipt.get("checkpoint_sha256") != CHECKPOINTS[model]:
            raise ValueError("Incomplete/wrong model evaluation receipt")
        validate_effective(receipt["effective_args"])
        metrics = receipt["metrics"]
        for metric in ("map50", "map50_95"):
            values = metrics["per_class_" + metric]
            if set(values) != set(CLASSES) or abs(sum(values.values()) / 4 - metrics[metric]) > 1e-8:
                raise ValueError("Missing class AP or inconsistent global AP")
    for key in ("split", "manifest_sha256", "protocol_sha256", "versions", "gpu", "evaluator_sources_sha256", "image_order_sha256", "cohort", "script_sha256", "precision"):
        if a.get(key) is None or a[key] != b.get(key):
            raise ValueError(f"Unmatched evaluation conditions: {key}")
    split = a["split"]
    if split not in EXPECTED or a["manifest_sha256"] != MANIFESTS[split] or a["cohort"] != EXPECTED[split]:
        raise ValueError("Wrong frozen test cohort")
    table = []
    values = [(k, a["metrics"][k], b["metrics"][k], True) for k in ("precision", "recall", "map50", "map50_95")]
    for c in CLASSES:
        for metric in ("map50", "map50_95"):
            values.append((f"{c}_{metric}", a["metrics"]["per_class_" + metric][c], b["metrics"]["per_class_" + metric][c], True))
    values.append(("inference_ms_per_image", a["speed_ms_per_image"]["inference"], b["speed_ms_per_image"]["inference"], False))
    for key, x, y, probability in values:
        if probability and not (0 <= x <= 1 and 0 <= y <= 1):
            raise ValueError("Metric outside [0,1]")
        if not probability and min(x, y) < 0:
            raise ValueError("Negative timing")
        table.append({"metric": key, **gains(x, y), "delta_percentage_points": 100 * (y - x) if probability else None,
                      "better_direction": "higher" if probability else "lower"})
    return {"schema": SCHEMA, "complete": True, "split": split, "protocol_sha256": a["protocol_sha256"],
            "checkpoints": CHECKPOINTS, "comparison": table, "automatic_promotion": False,
            "interpretation": "paired descriptive comparison; no significance claim; OOD never selects a model"}


def export_matrix(matrix, folder):
    if matrix is None:
        return {"available": False, "reason": "native evaluator supplied no matrix"}
    rows = [[float(x) for x in row] for row in matrix]
    if len(rows) != 5 or any(len(r) != 5 for r in rows) or any(not math.isfinite(x) or x < 0 or not x.is_integer() for r in rows for x in r):
        raise ValueError("Invalid native confusion matrix")
    with (Path(folder) / "confusion_matrix_counts.csv").open("x", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["predicted_vs_true", *CLASSES, "background"])
        writer.writerows([name, *row] for name, row in zip((*CLASSES, "background"), rows))
    return {"available": True, "matrix": rows, "rows": "predicted", "columns": "true",
            "note": "native confusion matrix; not the AP computation or fixed-confidence deployment P/R"}


def check_id_evidence(toolkit, path):
    if path is None:
        raise ValueError("Complete ID comparison evidence required before diagnostic Czech")
    path = Path(path)
    a, b = (json.loads((path / f"{m}_test_id/metrics.json").read_text()) for m in CHECKPOINTS)
    comparison = compare_receipts(a, b)
    if comparison["split"] != "test_id" or comparison["protocol_sha256"] != digest(Path(toolkit) / "comparison_protocol.json"):
        raise ValueError("ID evidence protocol differs")
    # No condition on ID gains: this guard checks provenance, never OOD selection.
    return comparison


def run_pair(toolkit, root, checkpoints, output, split="test_id", approved=False, id_evidence=None):
    if not approved:
        raise ValueError("Explicit human approval required; preparation never executes evaluation")
    if os.name == "nt" or not Path("/kaggle/input").is_dir():
        raise ValueError("Evaluation is restricted to Kaggle, never the Windows API environment")
    toolkit, root, output = map(lambda p: Path(p).resolve(), (toolkit, root, output))
    checkpoints = {k: Path(v).resolve() for k, v in checkpoints.items()}
    if not root.is_relative_to(Path("/kaggle/input")) or any(not p.is_relative_to(Path("/kaggle/input")) for p in checkpoints.values()):
        raise ValueError("Use attached read-only dataset/checkpoints")
    if output.exists() or not output.is_relative_to(Path("/kaggle/working")):
        raise ValueError("Choose a NEW Kaggle working directory")
    p, rows, stats = verify(toolkit, root, checkpoints, split)
    if split == "test_ood":
        check_id_evidence(toolkit, id_evidence)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import ultralytics
    if ultralytics.__version__ != VERSION:
        raise ValueError(f"Ultralytics {VERSION} required")
    import torch
    from ultralytics import YOLO
    from ultralytics.utils.torch_utils import init_seeds
    from ultralytics.models.yolo.detect.val import DetectionValidator
    from ultralytics.engine.validator import BaseValidator
    from ultralytics.utils.metrics import ConfusionMatrix
    if not torch.cuda.is_available() or "T4" not in torch.cuda.get_device_name(0):
        raise ValueError("Select Kaggle Tesla T4 device 0; keep the common batch 16")
    versions = {"python": platform.python_version(), "ultralytics": ultralytics.__version__,
                "torch": torch.__version__, "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version()}
    gpu = {"name": torch.cuda.get_device_name(0), "device": 0,
           "total_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
           "capability": list(torch.cuda.get_device_capability(0))}
    evaluator_sources = {cls.__name__: digest(inspect.getsourcefile(cls)) for cls in (DetectionValidator, BaseValidator, ConfusionMatrix)}
    output.mkdir(parents=True, exist_ok=False)
    data = output / f"{split}.yaml"
    write_json(data, {**config(split), "path": root.as_posix()})
    write_json(output / "execution_protocol.json", {**p, "chosen_split": split, "gpu": gpu, "versions": versions})
    completed = {}
    try:
        for model_name in ("B2", "B4"):
            checkpoint = checkpoints[model_name]
            init_seeds(42, deterministic=True)
            torch.cuda.empty_cache()
            model = YOLO(str(checkpoint), task="detect")
            expected_scale = {"B2": "n", "B4": "s"}[model_name]
            if model.task != "detect" or model.names != dict(enumerate(CLASSES)) or model.model.yaml.get("scale") != expected_scale or int(model.model.stride.max()) != 32:
                raise ValueError("Checkpoint architecture/classes/stride differs")
            metadata = {"scale": expected_scale, "epoch_field": model.ckpt.get("epoch"),
                        "train_metrics": model.ckpt.get("train_metrics"), "version": model.ckpt.get("version")}
            if metadata["version"] != VERSION:
                raise ValueError("Checkpoint training library version differs")
            checkpoint_map = (metadata["train_metrics"] or {}).get("metrics/mAP50-95(B)")
            metadata["validation_maximum_agreement"] = None
            if checkpoint_map is not None:
                metadata["validation_maximum_agreement"] = abs(float(checkpoint_map) - p["validation_maxima"][model_name]) <= 1e-5
                if not metadata["validation_maximum_agreement"]:
                    raise ValueError("Checkpoint native validation metric disagrees with the archived CSV maximum")
            observed = {}

            def capture_start(validator):
                files = [Path(f).resolve().relative_to(root).as_posix() for f in validator.dataloader.dataset.im_files]
                if len(files) != len(rows) or set(files) != {r["image_path"] for r in rows} or validator.dataloader.batch_size != 16:
                    raise ValueError("Actual evaluator cohort/batch differs")
                dtypes = sorted({str(t.dtype) for t in validator.model.parameters()})
                if dtypes != ["torch.float32"]:
                    raise ValueError("Native evaluator is not FP32")
                import hashlib
                observed.update(image_order_sha256=hashlib.sha256(json.dumps(files).encode()).hexdigest(), precision=dtypes)
                validate_effective(vars(validator.args))

            def capture_end(validator):
                observed.update(images_seen=int(validator.seen), instances=[int(n) for n in validator.metrics.nt_per_class],
                                effective_args=dict(vars(validator.args)))

            model.add_callback("on_val_start", capture_start)
            model.add_callback("on_val_end", capture_end)
            torch.cuda.reset_peak_memory_stats(0)
            torch.cuda.synchronize(0)
            started = time.perf_counter()
            name = f"{model_name}_{split}"
            result = model.val(data=str(data), project=str(output), name=name, save_dir=str(output / name), exist_ok=False, **FIXED)
            torch.cuda.synchronize(0)
            elapsed = time.perf_counter() - started
            folder = output / name
            if Path(result.save_dir).resolve() != folder or observed["images_seen"] != stats["images"] or observed["instances"] != [stats["instances"][c] for c in CLASSES]:
                raise ValueError("Evaluator output path/cohort GT differs")
            validate_effective(observed["effective_args"])
            metrics = extract_metrics(result)
            speeds = {k: float(v) for k, v in result.speed.items()}
            if any(not math.isfinite(v) or v < 0 for v in speeds.values()):
                raise ValueError("Invalid native timing")
            cm = getattr(result, "confusion_matrix", None)
            confusion = export_matrix(getattr(cm, "matrix", None), folder)
            if confusion["available"] and [sum(row[j] for row in confusion["matrix"]) for j in range(4)] != observed["instances"]:
                raise ValueError("Native confusion matrix GT totals differ")
            confusion["native_method_signature"] = str(inspect.signature(ConfusionMatrix.process_batch))
            verify(toolkit, root, checkpoints, split)  # Same bytes after evaluation.
            receipt = {"schema": SCHEMA, "complete": True, "model": model_name, "split": split,
                       "checkpoint_sha256": digest(checkpoint), "checkpoint_metadata": metadata,
                       "manifest_sha256": MANIFESTS[split], "protocol_sha256": digest(toolkit / "comparison_protocol.json"),
                       "script_sha256": digest(__file__), "versions": versions, "gpu": gpu,
                       "evaluator_sources_sha256": evaluator_sources, "cohort": stats, **observed,
                       "metrics": metrics, "speed_ms_per_image": speeds, "wall_seconds": elapsed,
                       "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(0),
                       "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(0), "confusion": confusion,
                       "native_results_dict": result.results_dict,
                       "historical_B2_map50_95_delta": metrics["map50_95"] - p["historical_B2"][split]["map50_95"] if model_name == "B2" else None}
            receipt["artifacts_sha256"] = {f.relative_to(folder).as_posix(): digest(f) for f in folder.rglob("*") if f.is_file()}
            write_json(folder / "metrics.json", receipt)
            completed[model_name] = receipt
            del result, model
            gc.collect()
            torch.cuda.empty_cache()
            if model_name == "B2" and split == "test_id" and abs(metrics["map50_95"] - HISTORICAL_ID) > HISTORICAL_TOLERANCE:
                raise ValueError("B2 ID baseline discrepancy >0.005: investigate before B4; no automatic retuning")
        comparison = compare_receipts(completed["B2"], completed["B4"])
        write_json(output / "comparison.json", comparison)
        with (output / "comparison.csv").open("x", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(comparison["comparison"][0]))
            writer.writeheader()
            writer.writerows(comparison["comparison"])
    except Exception as error:
        write_json(output / "failure.json", {"completed_models": list(completed), "type": type(error).__name__,
                   "error": str(error), "policy": "stop; preserve partial outputs; no automatic batch/threshold/model change"})
        raise
    return comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("toolkit", "root", "b2", "b4"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--split", choices=tuple(EXPECTED), default="test_id")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--id-evidence", type=Path)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    checkpoints = {"B2": args.b2, "B4": args.b4}
    if args.execute:
        if args.output is None:
            parser.error("--execute requires a NEW --output")
        print(json.dumps(run_pair(args.toolkit, args.root, checkpoints, args.output, args.split, True, args.id_evidence), indent=2))
    else:
        _, _, stats = verify(args.toolkit, args.root, checkpoints, args.split)
        print(json.dumps({"verified": stats, "evaluation_executed": False}, indent=2))


if __name__ == "__main__":
    main()
