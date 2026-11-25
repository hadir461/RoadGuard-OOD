"""Refresh only the embedded B4 evidence, without any MLflow/API writes or model load.

Run from the repository root: .venv/Scripts/python.exe frontend/scripts/add_b4_history.py
Use --check to verify the existing JSON instead of updating it.
"""

import argparse
import copy
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.mlops.b4_history import B4_BASE, B4_SHA, EVALUATIONS, build_b4_catalog
from src.mlops.history import B2_SHA, read_json, sha256


def prepare():
    output = ROOT / "frontend/src/data"
    existing = read_json(output / "experiments.json")
    learning = read_json(output / "learning-history.json")
    original = [e for e in existing["experiments"] if e["code"] != "B4"]
    if [e["code"] for e in original] != ["B0", "B1", "B2", "B3"] or existing["champion"] != "B2":
        raise ValueError("Expected the preserved B0-B3 snapshot and champion B2")
    for entry in original:
        if sha256(ROOT / entry["source_csv"]) != entry["source_csv_sha256"]:
            raise ValueError(f"Historical CSV changed: {entry['code']}")
    catalog = build_b4_catalog(ROOT)  # Verify every declared source and evaluation identity.
    b4 = catalog["experiments"]["B4"]
    migration_path = "reports/mlflow_B4/migration_idempotence_verified.json"
    migration = read_json(ROOT / migration_path)
    if (migration["source_fingerprint"] != b4["fingerprint"] or migration["checkpoint_sha256"] != B4_SHA
            or migration["registry"]["champion"] != "B2" or not migration["protected_state_unchanged"]):
        raise ValueError("B4 migration evidence does not match the archived catalogue")
    # Compare named validation membership; do not infer historical training bytes.
    manifest_path = ROOT / "reports/b2_fulltrain/manifest.csv"
    with manifest_path.open(encoding="utf-8-sig", newline="") as stream:
        expected = sorted(Path(r["image_path"]).name for r in csv.DictReader(stream) if r["split"] == "val_id")
    names = sorted(Path(p).name for p in (ROOT / B4_BASE / "input_provenance/val_id.txt").read_text(encoding="utf-8").splitlines() if p)
    if names != expected or len(names) != 1583 or len(set(names)) != 1583:
        raise ValueError("Archived B4 validation membership differs from B2")
    csv_path = f"{B4_BASE}/results.csv"
    b4_ui = {
        "code": "B4", "run_name": b4["run_name"], "architecture": "YOLO11s", "role": "challenger",
        "epochs": len(b4["history"]), "best_logged_epoch": b4["metrics"]["val_id.best_logged_epoch"],
        "best_logged_validation_map50_95": b4["metrics"]["val_id.best_logged_map50_95"],
        "map50_at_best_logged_epoch": b4["metrics"]["val_id.map50_at_best_logged_map50_95"],
        "train_images": b4["dataset"]["train_id"]["images"],
        "train_countries": {c: int(b4["params"][f"data.train_id.{c}.images"]) for c in ["India", "Japan"]},
        "validation_images": len(names), "hsv_v": float(b4["params"]["train.hsv_v"]),
        "seed": int(b4["params"]["train.seed"]), "source_csv": csv_path,
        "source_csv_sha256": b4["source_sha256"][csv_path], "configuration_source": f"{B4_BASE}/args.yaml",
        "checkpoint_sha256": B4_SHA, "epoch_provenance": b4["epoch_provenance"],
        "validation_evidence": "archived_named_membership_and_preflight_not_reexecution",
        "mlflow": {"experiment": migration["experiment"], "run_id": migration["run_id"],
                   "run_url": migration["runs_page"] + "/runs/" + migration["run_id"],
                   "evidence_source": migration_path, "evidence_sha256": sha256(ROOT / migration_path)},
    }
    result = copy.deepcopy(existing)
    result["experiments"] = [*original, b4_ui]
    comparisons = {}
    for code, checkpoint in [("B2", B2_SHA), ("B4", B4_SHA)]:
        model = next(e for e in result["experiments"] if e["code"] == code)
        comparisons[code] = {"architecture": "YOLO11n" if code == "B2" else "YOLO11s",
                             "validation_id": {"map50_95": model["best_logged_validation_map50_95"], "images": 1583,
                                               "source": model["source_csv"], "source_sha256": model["source_csv_sha256"]}}
        for split, base in EVALUATIONS.items():
            path = f"{base}/evaluation/{code}_{split}/metrics.json"
            evaluation = read_json(ROOT / path)
            if evaluation["checkpoint_sha256"] != checkpoint or not evaluation["complete"]:
                raise ValueError(f"Evaluation checkpoint/identity mismatch: {code}/{split}")
            if sha256(ROOT / path) != b4["source_sha256"][path]:
                raise ValueError("Evaluation source changed during export")
            key = "test_id" if split == "test_id" else "czech_ood_diagnostic"
            comparisons[code][key] = {"images": evaluation["images_seen"], "metrics": evaluation["metrics"],
                                      "source": path, "source_sha256": b4["source_sha256"][path]}
    result["model_comparison"] = comparisons
    result["generated_at_utc"] = existing["generated_at_utc"]
    if result != existing:
        result["generated_at_utc"] = datetime.now(timezone.utc).isoformat()

    fields = learning["fields"]
    with (ROOT / csv_path).open(encoding="utf-8-sig", newline="") as stream:
        parsed = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(stream, skipinitialspace=True)]
    if [r["epoch"] for r in parsed] != list(range(1, 51)):
        raise ValueError("Expected the 50 observed B4 epochs")
    records = [{k: int(r[k]) if k == "epoch" else r[k] for k in fields} for r in parsed]
    learned = copy.deepcopy(learning)
    old_runs = [r for r in learned["runs"] if r["code"] != "B4"]
    if [r["code"] for r in old_runs] != ["B0", "B1", "B2", "B3"]:
        raise ValueError("Unexpected learning histories")
    learned["runs"] = [*old_runs, {"code": "B4", "source_csv": csv_path,
                                  "source_csv_sha256": b4_ui["source_csv_sha256"], "rows": records}]
    return [(output / "experiments.json", result), (output / "learning-history.json", learned)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    prepared = prepare()  # Validate all inputs before either output is changed.
    for path, data in prepared:
        if read_json(path) == data:
            continue
        if args.check:
            raise ValueError(f"Embedded data needs refresh: {path.name}")
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print("B0-B3 preserved; B4 challenger and 50 real epochs verified; no MLflow writes.")


if __name__ == "__main__":
    main()
