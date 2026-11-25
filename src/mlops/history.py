"""Read archived evidence without loading checkpoints or changing scientific files.

The parsers use only the standard library, so API tests need no MLflow dependency.
Missing measurements are reported as missing, never represented as zero.
"""

import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT = "RoadGuard-OOD-YOLO11n"
MODEL_NAME = "RoadGuard-OOD-Detector"
CLASSES = ("D00", "D10", "D20", "D40")
ONNX_SHA = "741b6d5de32119a7b34110948e933671e186bfb89d1d3b3bb211dff0104cefc3"
B2_SHA = "ba69e6f703a7a3bf4b08019ea6870bb6c2a9ddf500f0859f8723dc5f66819731"
BASES = {
    "B0": "artifacts/B0_5k_yolo11n_seed42/roadguard_B0_5k_artifacts",
    "B1": "artifacts/roadguard_B1_5k_artifacts",
    "B2": "artifacts/roadguard_B2_fulltrain_artifacts",
    "B3": "artifacts/RoadGuard_B3_Final_Results",
}
HISTORY_KEYS = {
    "time": "history.elapsed_seconds",
    "metrics/precision(B)": "history.val_id.precision",
    "metrics/recall(B)": "history.val_id.recall",
    "metrics/mAP50(B)": "history.val_id.map50",
    "metrics/mAP50-95(B)": "history.val_id.map50_95",
    **{f"{phase}/{loss}_loss": f"history.{domain}.{loss}_loss"
       for phase, domain in (("train", "train"), ("val", "val_id"))
       for loss in ("box", "cls", "dfl")},
    **{f"lr/pg{i}": f"history.optimizer.lr_pg{i}" for i in range(3)},
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def read_args(path):
    """Read the flat scalar subset actually used by saved Ultralytics args.yaml.

    Fail on nested YAML instead of guessing its meaning; no general YAML loader.
    """
    args = {}
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        if line[0].isspace() or ":" not in line:
            raise ValueError("Expected flat scalar args.yaml")
        key, value = (part.strip() for part in line.split(":", 1))
        if not key or key in args or not value or value[0] in "[{@&*!|>":
            raise ValueError(f"Unsupported or duplicate YAML argument: {key}")
        try:
            args[key] = json.loads(value)
        except json.JSONDecodeError:
            if value.startswith("'") and value.endswith("'"):
                args[key] = value[1:-1].replace("''", "'")
            elif value.startswith(('"', "'")) or " #" in value:
                raise ValueError(f"Unsupported YAML scalar: {key}")
            else:
                args[key] = value
        if isinstance(args[key], float) and not math.isfinite(args[key]):
            raise ValueError(f"Non-finite parameter: {key}")
    return args


def read_history(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, skipinitialspace=True)
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError("Missing or duplicate CSV columns")
        if set(reader.fieldnames) != {"epoch", *HISTORY_KEYS}:
            raise ValueError("Unexpected training CSV schema")
        rows = []
        for row in reader:
            values = {key: float(value) for key, value in row.items()}
            epoch = values.pop("epoch")
            if not all(math.isfinite(x) for x in [epoch, *values.values()]):
                raise ValueError("Non-finite training metric")
            if epoch != int(epoch) or epoch < 1 or (rows and epoch <= rows[-1]["epoch"]):
                raise ValueError("Epochs must be increasing positive integers")
            rows.append({"epoch": int(epoch), **{HISTORY_KEYS[k]: v for k, v in values.items()}})
    if not rows:
        raise ValueError("Empty history")
    return rows


def best_logged(rows):
    """First maximum if tied; this is not a claim about best.pt selection."""
    return max(rows, key=lambda row: row["history.val_id.map50_95"])


def evaluation_metrics(data, prefix):
    metrics = {}
    for key in ("precision", "recall", "map50", "map50_95"):
        if key in data:
            value = data[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"Invalid evaluation metric: {key}")
            metrics[f"{prefix}.{key}"] = value
    for key in ("map50", "map50_95"):
        for cls, value in data.get(f"per_class_{key}", {}).items():
            if cls not in CLASSES:
                raise ValueError(f"Unknown evaluation class {cls}")
            metrics.update(evaluation_metrics({key: value}, f"{prefix}.class.{cls}"))
    return metrics


def manifest_stats(path):
    """Validate archived manifest metadata, not the underlying dataset bytes."""
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    stats = {}
    seen = set()
    for row in rows:
        if row["image_path"] in seen:
            raise ValueError("Duplicate manifest image path")
        seen.add(row["image_path"])
        if row["split"] not in {"train_id", "val_id"} or row["country"] == "Czech":
            raise ValueError("Unexpected test data in train/val manifest")
        split = stats.setdefault(row["split"], {"images": 0, "countries": {}})
        split["images"] += 1
        country = row["country"]
        split["countries"][country] = split["countries"].get(country, 0) + 1
    fields = ("source_image", "image_path", "label_path", "image_sha256", "label_sha256",
              "group_id", "country", *CLASSES)
    val = sorted(tuple(row[k] for k in fields) for row in rows if row["split"] == "val_id")
    return stats, fingerprint(val)


def build_catalog(root=ROOT):
    root = Path(root)
    catalog = {"schema": 1, "experiments": {}, "limitations": [
        "Historical import times are not original training timestamps.",
        "Original training Git commits are not established by the archived results.",
        "B0/B1/B2 initialization binary SHA is not independently archived; yolo11n.pt is configured.",
        "Training Python/Torch versions for B1/B3 are unavailable in the inspected final bundles.",
        "B0/B1 per-class test ID metrics and all B3 test ID/OOD metrics are absent.",
        "Common validation is verified from archived manifests, not historical Kaggle mount bytes.",
        "Czech was consulted before B2; it is post hoc diagnostic evidence, not a blind selection set.",
        "ONNX export provenance records PT/ONNX numerical parity as not yet performed.",
    ]}
    manifest_paths = {
        "B0": "reports/b0_5k/manifest.csv", "B1": "reports/b0_5k/manifest.csv",
        "B2": "reports/b2_fulltrain/manifest.csv",
        "B3": "reports/experiments/B3_multisource/manifest_B3.csv",
    }
    summary_paths = {
        "B0": "reports/b0_5k/summary.json", "B1": "reports/b0_5k/summary.json",
        "B2": "reports/b2_fulltrain/summary.json",
        "B3": "reports/experiments/B3_multisource/dataset_summary_B3.json",
    }
    version_source = "reports/mlflow_step4/training_version_evidence.json"
    version_evidence = read_json(root / version_source)
    for code, base in BASES.items():
        folder = root / base
        args = read_args(folder / "args.yaml")
        rows = read_history(folder / "results.csv")
        if len(rows) != args["epochs"]:
            raise ValueError(f"{code}: history does not match declared completed epochs")
        files = [f"{base}/args.yaml", f"{base}/results.csv", manifest_paths[code], summary_paths[code]]
        dataset, val_digest = manifest_stats(root / manifest_paths[code])
        summary = read_json(root / summary_paths[code])
        expected = ({"train_id": summary["selected_train"], "val_id": summary["validation_id"]}
                    if code in {"B0", "B1"} else summary["splits"])
        for split, stat in dataset.items():
            if any(stat[k] != expected[split][k] for k in ("images", "countries")):
                raise ValueError(f"{code}: dataset manifest/summary mismatch")
        declared = summary.get("artifact_sha256", summary.get("metadata_sha256", {})).get("manifest.csv")
        if declared and declared != sha256(root / manifest_paths[code]):
            raise ValueError(f"{code}: manifest SHA mismatch")
        best = best_logged(rows)
        metrics = {"val_id.best_logged_map50_95": best["history.val_id.map50_95"],
                   "val_id.map50_at_best_logged_map50_95": best["history.val_id.map50"],
                   "val_id.best_logged_epoch": best["epoch"],
                   "val_id.final_map50_95": rows[-1]["history.val_id.map50_95"],
                   "val_id.final_map50": rows[-1]["history.val_id.map50"]}
        params = {f"train.{key}": str(value) for key, value in args.items()}
        params.update({"architecture": "YOLO11n", "data.train_images": str(dataset["train_id"]["images"]),
                       "data.val_id_images": str(dataset["val_id"]["images"]),
                       "data.train_countries": ",".join(sorted(dataset["train_id"]["countries"])),
                       "data.val_id_countries": ",".join(sorted(dataset["val_id"]["countries"])),
                       "initialization.sha256_status": "not_independently_archived"})
        if code in version_evidence["experiments"]:
            versions = version_evidence["experiments"][code]
            for key in ("training_ultralytics", "training_python", "training_torch"):
                params[f"software.{key}"] = versions[key]
            params["software.version_evidence"] = "extracted_saved_notebook_output"
            files.append(version_source)
        for split, stat in dataset.items():
            for country, count in stat["countries"].items():
                params[f"data.{split}.{country}.images"] = str(count)
        checkpoints = {}
        for name in ("best", "last"):
            relative = f"{base}/weights/{name}.pt"
            if (root / relative).is_file():
                files.append(relative)
                checkpoints[name] = sha256(root / relative)
                params[f"checkpoint.{name}.sha256"] = checkpoints[name]
        if code == "B2" and checkpoints.get("best") != B2_SHA:
            raise ValueError("B2 checkpoint SHA mismatch")
        for image in folder.rglob("*.png"):
            if image.name in {"results.png", "confusion_matrix.png", "confusion_matrix_normalized.png",
                              "BoxPR_curve.png", "BoxP_curve.png", "BoxR_curve.png", "BoxF1_curve.png"}:
                files.append(image.relative_to(root).as_posix())
        evaluations = []
        for split, prefix in (("test_id", "test_id"), ("test_ood", "ood_diagnostic.Czech")):
            candidates = sorted((root / "artifacts").glob(f"**/{code}_{split}/metrics_summary.json"))
            if len(candidates) > 1:
                raise ValueError(f"Ambiguous {code} {split} metrics")
            if candidates:
                p = candidates[0]
                data = read_json(p)
                if data.get("model") != code or data.get("split") != split:
                    raise ValueError(f"Evaluation identity mismatch: {p}")
                if "checkpoint_sha256" in data and data["checkpoint_sha256"] != checkpoints["best"]:
                    raise ValueError(f"Evaluation checkpoint mismatch: {p}")
                metrics.update(evaluation_metrics(data, prefix))
                params[f"{prefix}.ultralytics_version"] = data["ultralytics_version"]
                evaluations.append(p.relative_to(root).as_posix())
                files.append(evaluations[-1])
        if code == "B2":
            for size in (640, 896):
                p = root / f"artifacts/RoadGuard_E4_Results/roadguard_E4_resolution/E4_B2_{size}/e4_metrics.json"
                if p.is_file():
                    data = read_json(p)
                    if data["checkpoint_sha256"] != B2_SHA or data["split"] != "val" or data["images_seen"] != 1583:
                        raise ValueError("E4 identity mismatch")
                    metrics.update(evaluation_metrics(data["metrics"], f"validation_e4_{size}"))
                    files.append(p.relative_to(root).as_posix())
        if code == "B3":
            for name in ("provenance.json", "B3_final_metadata.json", "b3_train_args.json"):
                files.append(f"{base}/{name}")
            meta = read_json(folder / "B3_final_metadata.json")
            if (meta["best_checkpoint_sha256"] != checkpoints["best"] or
                    meta["best_logged_map50_95"] != metrics["val_id.best_logged_map50_95"]):
                raise ValueError("B3 final metadata mismatch")
            provenance = read_json(folder / "provenance.json")
            initial = root / "artifacts/B3_pretrained_bundle/yolo11n.pt"
            initial_sha = provenance["pretrained_separate"]["weight_sha256"]
            if sha256(initial) != initial_sha:
                raise ValueError("B3 pretrained SHA mismatch")
            params["initialization.sha256"] = initial_sha
            params["initialization.sha256_status"] = "archived_bundle_verified_not_proof_of_B2_byte_identity"
            files.append(initial.relative_to(root).as_posix())
            catalog["limitations"].append("B3 final args.yaml save_period=1 differs from packaged b3_train_args.json save_period=5; actual args.yaml is authoritative.")
        hashes = {name: sha256(root / name) for name in sorted(set(files))}
        entry = {"code": code, "run_name": args["name"], "params": params, "metrics": metrics,
                 "history": rows, "source_sha256": hashes, "dataset": dataset,
                 "validation_manifest_fingerprint": val_digest, "evaluations": evaluations}
        entry["fingerprint"] = fingerprint(entry)
        catalog["experiments"][code] = entry
    entries = catalog["experiments"]
    if len({e["validation_manifest_fingerprint"] for e in entries.values()}) != 1:
        raise ValueError("Validation ID manifests differ")
    delta = entries["B3"]["metrics"]["val_id.best_logged_map50_95"] - entries["B2"]["metrics"]["val_id.best_logged_map50_95"]
    catalog["comparison"] = {"basis": "maximum_logged_validation_ID_map50_95_not_checkpoint_reevaluation",
                             "common_archived_validation": True, "B3_minus_B2": delta,
                             "predeclared_threshold": 0.010, "threshold_met": delta >= 0.010,
                             "champion": "B2", "Czech_used_for_selection": False}
    return catalog
