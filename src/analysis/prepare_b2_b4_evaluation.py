"""Read-only provenance inspection and private paired-evaluation bundle builder."""

import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import zipfile

from src.analysis.compare_b2_b4 import (CHECKPOINTS, EXPECTED, FIXED, HISTORICAL_ID,
                                      MANIFESTS, SCHEMA, digest, gains, read_csv, verify, write_json)
from src.mlops.history import read_args

ROOT = Path(__file__).resolve().parents[2]


def inspect_archives(root=ROOT):
    root = Path(root)
    b2 = root / "artifacts/roadguard_B2_fulltrain_artifacts"
    b4 = root / "artifacts/RoadGuard_B4_YOLO11s_Final"
    manifest = json.loads((b4 / "archive_manifest.json").read_text())
    for name, expected in manifest["files_sha256"].items():
        if digest(b4 / name) != expected:
            raise ValueError(f"B4 archive manifest mismatch: {name}")
    args = {"B2": read_args(b2 / "args.yaml"), "B4": read_args(b4 / "args.yaml")}
    operational = {"model", "data", "project", "name", "save_dir", "save_period", "resume"}
    differences = {key: [args["B2"].get(key), args["B4"].get(key)] for key in args["B2"].keys() | args["B4"].keys() if args["B2"].get(key) != args["B4"].get(key)}
    if set(differences) - operational:
        raise ValueError("Unexpected scientific training-argument difference")
    logs = {}
    for code, folder in (("B2", b2), ("B4", b4)):
        checkpoint = folder / "weights/best.pt"
        if digest(checkpoint) != CHECKPOINTS[code]:
            raise ValueError("Pinned best.pt SHA differs")
        with zipfile.ZipFile(checkpoint) as z:
            if z.testzip() is not None:
                raise ValueError("Checkpoint container CRC error")
        rows = [{k.strip(): float(v) for k, v in r.items()} for r in read_csv(folder / "results.csv")]
        if len(rows) != 50 or [r["epoch"] for r in rows] != list(range(1, 51)):
            raise ValueError("Expected exactly epochs 1 through 50")
        best = max(rows, key=lambda r: r["metrics/mAP50-95(B)"])
        logs[code] = {"checkpoint": str(checkpoint.resolve()), "checkpoint_sha256": digest(checkpoint),
                      "bytes": checkpoint.stat().st_size, "checkpoint_ZIP_CRC": "passed; no unpickle",
                      "results_csv_sha256": digest(folder / "results.csv"), "epochs": len(rows),
                      "best_logged_epoch": int(best["epoch"]), "map50_95": best["metrics/mAP50-95(B)"],
                      "map50_at_same_epoch": best["metrics/mAP50(B)"]}
    historical = {split: json.loads((root / f"artifacts/roadguard_B2_final_evaluations/B2_{split}/metrics_summary.json").read_text()) for split in EXPECTED}
    if historical["test_id"]["map50_95"] != HISTORICAL_ID or any(r["checkpoint_sha256"] != CHECKPOINTS["B2"] for r in historical.values()):
        raise ValueError("Historical B2 checkpoint/metric differs")
    preflight = json.loads((b4 / "input_provenance/preflight.json").read_text())
    if preflight["stats"]["countries"] != {"train_id": {"India": 5718, "Japan": 6955}, "val_id": {"India": 713, "Japan": 870}}:
        raise ValueError("B4 training/validation cohort provenance differs")
    protocol = json.loads((b4 / "scientific_protocol.json").read_text())
    if preflight["protocol_sha256"] != digest(b4 / "scientific_protocol.json") or protocol["pretrained_sha256"] != preflight["pretrained_sha256"]:
        raise ValueError("B4 pretrained/protocol provenance differs")
    return {"models": logs, "validation_gain": gains(logs["B2"]["map50_95"], logs["B4"]["map50_95"]),
            "training_argument_differences": differences, "historical_B2": historical,
            "B4_archive_reported_best_epoch": manifest["best_epoch"],
            "B4_epoch_conflict": manifest["best_epoch"] != logs["B4"]["best_logged_epoch"],
            "B4_resume_observed": bool(args["B4"]["resume"]),
            "B4_environment": json.loads((b4 / "environment.json").read_text()),
            "limitations": ["Checkpoint architecture and serialized metadata require trusted Torch loading on Kaggle, not performed locally",
                            "B4 archive says epoch 49; CSV maximum is epoch 48 on an explicit 1..50 axis",
                            "B4 local last.pt is not the full backup last.pt; evaluation uses only pinned best.pt",
                            "B2 historical test JSON omits GPU, precision, rect, evaluator source hashes and image-order proof",
                            "Single training seed and previously consulted tests do not support blind-test or significance claims"]}


def prepare(output, root=ROOT):
    output, root = Path(output), Path(root)
    if (output / "toolkit").exists():
        raise FileExistsError("Refuse to overwrite an existing evaluation toolkit")
    output.mkdir(parents=True, exist_ok=True)
    inspected = inspect_archives(root)
    toolkit = output / "toolkit"
    toolkit.mkdir()
    sources = {"compare_b2_b4.py": "src/analysis/compare_b2_b4.py", "e4_validate.py": "src/analysis/e4_validate.py",
               "kaggle_test_runtime.py": "src/data/kaggle_test_runtime.py",
               "test_id.csv": "reports/data_preparation/test_id.csv", "test_ood.csv": "reports/data_preparation/test_ood.csv",
               "weights/B2_best.pt": "artifacts/roadguard_B2_fulltrain_artifacts/weights/best.pt",
               "weights/B4_best.pt": "artifacts/RoadGuard_B4_YOLO11s_Final/weights/best.pt"}
    for model, folder in (("B2", "artifacts/roadguard_B2_fulltrain_artifacts"), ("B4", "artifacts/RoadGuard_B4_YOLO11s_Final")):
        for name in ("args.yaml", "results.csv"):
            sources[f"provenance/{model}/{name}"] = folder + "/" + name
    for name in ("archive_manifest.json", "status.json", "scientific_protocol.json", "environment.json", "pretrained_provenance.json"):
        sources[f"provenance/B4/{name}"] = "artifacts/RoadGuard_B4_YOLO11s_Final/" + name
    for split in EXPECTED:
        sources[f"provenance/B2/{split}_historical.json"] = f"artifacts/roadguard_B2_final_evaluations/B2_{split}/metrics_summary.json"
    for target, source in sources.items():
        dest = toolkit / target
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / source, dest)
        if digest(dest) != digest(root / source) or os.path.samefile(dest, root / source):
            raise ValueError("Bundle copy is not independent/identical")
    protocol = {"schema": SCHEMA, "checkpoints": CHECKPOINTS, "manifests": MANIFESTS,
                "expected": EXPECTED, "fixed": FIXED, "ultralytics": "8.4.211", "model_order": ["B2", "B4"],
                "historical_B2": inspected["historical_B2"], "B4_epoch_conflict": inspected["B4_epoch_conflict"],
                "validation_maxima": {m: inspected["models"][m]["map50_95"] for m in CHECKPOINTS},
                "automatic_promotion": False, "Czech": "separate post-hoc diagnostic after complete paired ID; never selection",
                "files_sha256": {name: digest(toolkit / name) for name in sorted(sources)}}
    write_json(toolkit / "comparison_protocol.json", protocol)
    verification = {}
    for split in EXPECTED:
        _, _, verification[split] = verify(toolkit, root / "data/processed/roadguard_tests_v1",
                                          {m: toolkit / f"weights/{m}_best.pt" for m in CHECKPOINTS}, split)
    # Check canonical v1 test-ID identities as well, without rebuilding the split.
    from src.analysis.compare_b2_b4 import verify_dataset
    verify_dataset(toolkit, root / "data/processed/roadguard_v1", "test_id")
    archive = output / "B2_B4_evaluation_toolkit.zip"
    with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED) as z:
        for file in sorted(toolkit.rglob("*")):
            if file.is_file():
                name = "B2_B4_evaluation_toolkit/" + file.relative_to(toolkit).as_posix()
                info = zipfile.ZipInfo(name, (2020, 1, 1, 0, 0, 0))
                info.compress_type, info.external_attr = zipfile.ZIP_DEFLATED, 0o100644 << 16
                z.writestr(info, file.read_bytes())
    with zipfile.ZipFile(archive) as z:
        if z.testzip() is not None or len(z.namelist()) != len(set(z.namelist())):
            raise ValueError("Evaluation ZIP CRC/duplicate error")
    inspected.update(verification=verification, archive=str(archive.resolve()), archive_bytes=archive.stat().st_size,
                     archive_sha256=digest(archive), protocol_sha256=digest(toolkit / "comparison_protocol.json"),
                     files_sha256={f.relative_to(toolkit).as_posix(): digest(f) for f in toolkit.rglob("*") if f.is_file()},
                     evaluation_executed=False, training_executed=False)
    write_json(output / "inspection.json", inspected)
    with (output / "test_comparison_pending.csv").open("x", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["domain", "model", "new_map50", "new_map50_95", "new_precision", "new_recall", "status"])
        writer.writerows([split, model, "", "", "", "", "not_executed"] for split in EXPECTED for model in CHECKPOINTS)
    return inspected


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.output), indent=2))
