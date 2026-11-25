"""E4: exactly two ID validations, 640 then 896; Kaggle only after approval.

--verify-only imports no Torch/Ultralytics. Existing shared integrity helpers
are reused; ship kaggle_test_runtime.py alongside this file on Kaggle.
"""

import argparse
from collections import Counter
import csv
import gc
import json
import math
import os
from pathlib import Path, PurePosixPath
import platform
import time

if __package__:
    from src.data.kaggle_test_runtime import CLASSES, VERSION, digest, label_counts, safe_path
else:
    from kaggle_test_runtime import CLASSES, VERSION, digest, label_counts, safe_path


B2_SHA = "ba69e6f703a7a3bf4b08019ea6870bb6c2a9ddf500f0859f8723dc5f66819731"
VAL_SHA = "d01701c526d1277ccbfaccf70c83186d762ce5539d2b6e6430572c0dd87655e7"
EXPECTED = {"images": 1583, "countries": {"India": 713, "Japan": 870},
            "instances": {"D00": 529, "D10": 428, "D20": 825, "D40": 571}, "empty_labels": 472}
RESOLUTIONS = (640, 896)
FIXED = dict(split="val", conf=0.001, iou=0.7, max_det=300, augment=False,
             seed=42, device=0, agnostic_nms=False, classes=None, single_cls=False,
             rect=True, quantize=32, deterministic=True, workers=2, fraction=1.0,
             cache=False, compile=False, tile=False, plots=True,
             save=True, save_json=True, save_txt=True, save_conf=True, verbose=True)
HISTORY = {"epoch": 49, "map50": 0.48208, "map50_95": 0.21214,
           "results_csv_sha256": "3da3e7edb50552f8ba63e05f028a2d614095b65ee5da24bb0aa3232868bf2c88"}
TOLERANCE = {"map50": 0.01, "map50_95": 0.005}
CRITERIA = {"global_map50_95_gain": 0.015, "D20_or_D40_map50_95_gain": 0.01,
            "max_class_map50_95_drop": 0.01, "max_target_cpu_latency_ratio": 2.0}


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, default=str) + "\n")


def protocol(scripts):
    return {"schema": "roadguard_E4_v1", "checkpoint_sha256": B2_SHA,
            "manifest_sha256": VAL_SHA, "ultralytics_version": VERSION,
            "classes": list(CLASSES), "expected_validation": EXPECTED,
            "resolutions": list(RESOLUTIONS), "fixed_options": FIXED,
            "default_batch": 16, "historical_validation": HISTORY,
            "baseline_absolute_tolerances": TOLERANCE, "criteria": CRITERIA,
            "scripts_sha256": scripts}


def verify(toolkit, root, checkpoint):
    """Read only the 1583 frozen validation pairs, never train/test assets."""
    toolkit, root, checkpoint = map(lambda p: Path(p).resolve(), (toolkit, root, checkpoint))
    frozen = json.loads((toolkit / "e4_protocol.json").read_text(encoding="utf-8"))
    scripts = frozen.get("scripts_sha256", {})
    if set(scripts) != {"e4_validate.py", "e4_compare.py", "kaggle_test_runtime.py"} or frozen != protocol(scripts):
        raise ValueError("E4 frozen protocol changed")
    for name, expected in scripts.items():
        if digest(safe_path(toolkit, name)) != expected:
            raise ValueError(f"Toolkit script SHA mismatch: {name}")
    if digest(checkpoint) != B2_SHA or digest(toolkit / "val_id.csv") != VAL_SHA:
        raise ValueError("B2 checkpoint or frozen validation manifest SHA mismatch")
    rows = read_csv(toolkit / "val_id.csv")
    stats = {"images": len(rows), "countries": dict(Counter(r["country"] for r in rows)),
             "instances": dict.fromkeys(CLASSES, 0), "empty_labels": 0}
    if len({r["image_path"] for r in rows}) != len(rows):
        raise ValueError("Duplicate validation image")
    for row in rows:
        image = PurePosixPath(row["image_path"])
        if row["split"] != "val_id" or row["country"] not in {"India", "Japan"} or image.parts[:2] != ("images", "val") or len(image.parts) != 3:
            raise ValueError("Only existing India/Japan validation images are allowed")
        if row["label_path"] != image.with_suffix(".txt").as_posix().replace("images/", "labels/", 1):
            raise ValueError("Invalid image/label association")
        for key in ("image", "label"):
            if digest(safe_path(root, row[key+"_path"])) != row[key+"_sha256"]:
                raise ValueError(f"Validation source SHA mismatch: {row[key+'_path']}")
        counts = label_counts(safe_path(root, row["label_path"]).read_text(encoding="utf-8"))
        if counts != {c: int(row[c]) for c in CLASSES}:
            raise ValueError("Frozen validation class counts changed")
        for c in CLASSES:
            stats["instances"][c] += counts[c]
        stats["empty_labels"] += int(not sum(counts.values()))
    for folder, key in (("images/val", "image_path"), ("labels/val", "label_path")):
        actual = {p.relative_to(root).as_posix() for p in safe_path(root, folder).rglob("*") if p.is_file()}
        if actual != {r[key] for r in rows}:
            raise ValueError("Missing/extra files in validation directory")
    if stats != EXPECTED:
        raise ValueError("Frozen validation cardinality/statistics mismatch")
    return frozen, stats


def baseline_check(metrics):
    gaps = {k: metrics[k]-HISTORY[k] for k in TOLERANCE}
    ok = all(abs(gaps[k]) <= value+1e-12 for k, value in TOLERANCE.items())
    return {"ok": ok, "historical": HISTORY, "absolute_tolerances": TOLERANCE,
            "signed_differences": gaps, "status": "compatible" if ok else "investigate_before_896",
            "note": "Tolerance is a predeclared sanity check, not an uncertainty interval or causal explanation."}


def extract_metrics(result):
    """Use real DetMetrics.box class-indexed AP, never fallback result.maps."""
    box = result.box
    indices = [int(x) for x in box.ap_class_index]
    if len(indices) != 4 or set(indices) != set(range(4)):
        raise ValueError("Expected all four evaluated classes; no mean-AP substitution")
    values = {"precision": float(box.mp), "recall": float(box.mr),
              "map50": float(box.map50), "map50_95": float(box.map),
              "per_class_map50": {CLASSES[c]: float(box.ap50[i]) for i, c in enumerate(indices)},
              "per_class_map50_95": {CLASSES[c]: float(box.ap[i]) for i, c in enumerate(indices)}}
    numbers = [values[k] for k in ("precision", "recall", "map50", "map50_95")]
    numbers += list(values["per_class_map50"].values()) + list(values["per_class_map50_95"].values())
    if not all(math.isfinite(x) and 0 <= x <= 1 for x in numbers):
        raise ValueError("Invalid evaluator metric")
    if any(abs(values[k]-sum(values["per_class_"+k].values())/4) > 1e-8 for k in ("map50", "map50_95")):
        raise ValueError("Global and class AP means disagree")
    return values


def validate_effective(args, batch, imgsz):
    expected = {**FIXED, "batch": batch, "imgsz": imgsz}
    # Validator 8.4.211 canonicalizes requested quantize=32 to None for FP32.
    if args.get("quantize") not in (None, 32):
        raise ValueError("Evaluator did not use FP32")
    for key, value in expected.items():
        if key != "quantize" and args.get(key) != value:
            raise ValueError(f"Effective evaluator option changed: {key}")


def run(toolkit, root, checkpoint, output, batch=16, approved=False):
    if not approved:
        raise ValueError("Human approval required before E4; use --approved only after validation")
    if os.name == "nt" or not Path("/kaggle/input").is_dir():
        raise ValueError("E4 execution is restricted to Kaggle, never local Windows")
    toolkit, root, checkpoint, output = (Path(p).resolve() for p in (toolkit, root, checkpoint, output))
    if not root.is_relative_to(Path("/kaggle/input")) or not checkpoint.is_relative_to(Path("/kaggle/input")):
        raise ValueError("Use read-only attached Kaggle dataset/model inputs")
    if output.exists() or not output.is_relative_to(Path("/kaggle/working")):
        raise ValueError("Choose a NEW Kaggle working output directory")
    if type(batch) is not int or batch <= 0:
        raise ValueError("Choose one positive integer batch for both runs")
    frozen, stats = verify(toolkit, root, checkpoint)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import ultralytics
    if ultralytics.__version__ != VERSION:
        raise ValueError(f"Ultralytics {VERSION} required")
    import torch
    from ultralytics import YOLO
    from ultralytics.utils.torch_utils import init_seeds
    if not torch.cuda.is_available():
        raise ValueError("Kaggle GPU device 0 required")
    output.mkdir(parents=True)
    data_path = output / "validation_only.yaml"
    write_json(data_path, {"path": root.as_posix(), "train": "", "val": "images/val", "names": list(CLASSES)})
    write_json(output / "execution_protocol.json", {**frozen, "chosen_batch": batch})
    versions = {"ultralytics": ultralytics.__version__, "torch": torch.__version__,
                "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(), "python": platform.python_version()}
    completed = []
    try:
        for imgsz in RESOLUTIONS:
            init_seeds(42, deterministic=True)
            torch.cuda.empty_cache()
            model = YOLO(str(checkpoint), task="detect")
            if model.task != "detect" or model.names != dict(enumerate(CLASSES)):
                raise ValueError("Checkpoint task/class mapping mismatch")
            observed = {}
            def capture(validator):
                observed.update(images_seen=int(validator.seen), effective_args=dict(vars(validator.args)),
                                instances=[int(n) for n in validator.metrics.nt_per_class])
            model.add_callback("on_val_end", capture)
            torch.cuda.synchronize(0)
            torch.cuda.reset_peak_memory_stats(0)
            started = time.perf_counter()
            result = model.val(data=str(data_path), project=str(output), name=f"E4_B2_{imgsz}",
                               exist_ok=False, imgsz=imgsz, batch=batch, **FIXED)
            torch.cuda.synchronize(0)
            elapsed = time.perf_counter()-started
            if observed.get("images_seen") != EXPECTED["images"] or observed.get("instances") != [EXPECTED["instances"][c] for c in CLASSES]:
                raise ValueError("Evaluator did not process exactly the frozen validation cohort/GT")
            validate_effective(observed["effective_args"], batch, imgsz)
            metrics = extract_metrics(result)
            verify(toolkit, root, checkpoint)
            folder = output / f"E4_B2_{imgsz}"
            if Path(result.save_dir).resolve() != folder:
                raise ValueError("Unexpected Ultralytics output path")
            receipt = {"schema": "roadguard_E4_metrics_v1", "complete": True, "imgsz": imgsz,
                       "batch": batch, "split": "val", "checkpoint_sha256": B2_SHA, "manifest_sha256": VAL_SHA,
                       "protocol_sha256": digest(toolkit / "e4_protocol.json"),
                       "script_sha256": digest(__file__), "versions": versions,
                       "gpu": torch.cuda.get_device_name(0), "validation": stats, **observed, "metrics": metrics,
                       "speed_ms_per_image": {k: float(v) for k, v in result.speed.items()},
                       "validation_wall_seconds": elapsed, "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(0),
                       "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(0),
                       "native_results_dict": result.results_dict,
                       "baseline_check": baseline_check(metrics) if imgsz == 640 else None}
            receipt["native_artifacts_sha256"] = {p.relative_to(folder).as_posix(): digest(p) for p in folder.rglob("*") if p.is_file()}
            write_json(folder / "e4_metrics.json", receipt)
            completed.append(imgsz)
            del result, model
            gc.collect()
            torch.cuda.empty_cache()
            if imgsz == 640 and not receipt["baseline_check"]["ok"]:
                raise ValueError("640 differs from historical validation: investigate precision, preprocessing, checkpoint selection and evaluator before concluding; 896 NOT run")
    except Exception as exc:
        write_json(output / "E4_failure.json", {"completed_resolutions": completed, "error_type": type(exc).__name__,
                   "error": str(exc), "action": "No automatic retry/tuning. If OOM, preserve partial outputs and choose one smaller batch for BOTH resolutions in a new output."})
        raise
    return {"completed_resolutions": completed, "output": str(output), "deployment_resolution": "640_pending_comparison_and_target_CPU_ONNX"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--toolkit", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--approved", action="store_true")
    args = parser.parse_args()
    if args.verify_only:
        _, stats = verify(args.toolkit, args.root, args.checkpoint)
        print(json.dumps({"verification": stats, "validation_executed": False}, indent=2))
    else:
        if args.output is None:
            parser.error("--output is required")
        print(json.dumps(run(args.toolkit, args.root, args.checkpoint, args.output, args.batch, args.approved), indent=2))


if __name__ == "__main__":
    main()
