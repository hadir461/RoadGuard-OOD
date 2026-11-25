"""Read-only local B4 feasibility verification and small Kaggle toolkit builder."""

import argparse
import csv
import json
from pathlib import Path
import shutil
import zipfile

from src.analysis.b4_runtime import (B2_SHA, S_SHA, BACKUP, NAME, OPERATIONAL, digest, read_csv,
                                     select_reference, verify_rows, training_args, write_json, toolkit_protocol)
from src.data.build_b2_fulltrain import read_b0_args

ROOT = Path(__file__).resolve().parents[2]


def write_toolkit_archive(toolkit, archive):
    with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(Path(toolkit).iterdir()):
            if not p.is_file():
                continue
            member = zipfile.ZipInfo("B4_yolo11s_toolkit/" + p.name, (2020, 1, 1, 0, 0, 0))
            member.compress_type = zipfile.ZIP_DEFLATED
            member.external_attr = 0o100644 << 16
            z.writestr(member, p.read_bytes())
    with zipfile.ZipFile(archive) as z:
        if z.testzip() is not None:
            raise ValueError("Toolkit ZIP CRC error")


def prepare(root=ROOT, output=None):
    root = Path(root).resolve()
    output = Path(output or root / "reports/experiments/B4_yolo11s")
    toolkit = output / "kaggle_toolkit"
    if toolkit.exists():
        raise FileExistsError("B4 toolkit already exists; do not overwrite")
    output.mkdir(parents=True, exist_ok=True)
    args_path = root / "artifacts/roadguard_B2_fulltrain_artifacts/args.yaml"
    args = read_b0_args(args_path)
    packaged = json.loads((root / "reports/b2_fulltrain/b2_train_args.json").read_text())
    if any(args[k] != v for k, v in packaged.items() if k not in {"data", "project", "name"}):
        raise ValueError("Actual B2 args disagree with packaged scientific configuration")
    b2 = root / "data/processed/roadguard_b2_fulltrain"
    b3 = root / "data/processed/roadguard_b3_china_no_repair_v1"
    reference = read_csv(root / "reports/b2_fulltrain/manifest.csv")
    b2_summary = json.loads((root / "reports/b2_fulltrain/summary.json").read_text())
    if digest(b2 / "manifest.csv") != b2_summary["artifact_sha256"]["manifest.csv"]:
        raise ValueError("B2 manifest differs")
    select_reference(reference, read_csv(b2 / "manifest.csv"))
    selected = select_reference(reference, read_csv(b3 / "manifest.csv"))
    protected = [{k: r[k] for k in ("group_id", "image_sha256")} for r in read_csv(root / "reports/data_preparation/test_id.csv")]
    print("Verify canonical B2 train/val", flush=True)
    b2_checks = verify_rows(b2, reference, protected, progress=True)
    print("Verify identical India/Japan assets in B3", flush=True)
    b3_checks = verify_rows(b3, selected, protected, progress=True)
    if b2_checks != b3_checks:
        raise ValueError("Source domain/class counts differ")
    source_zip = root / "artifacts/roadguard_B3_china/roadguard_B3_china_train_val.zip"
    receipt = json.loads(source_zip.with_suffix(".json").read_text())
    if digest(source_zip) != receipt["sha256"]:
        raise ValueError("B3 package SHA differs")
    with zipfile.ZipFile(source_zip) as z:
        if z.testzip() is not None or len(z.namelist()) != len(set(n.casefold() for n in z.namelist())):
            raise ValueError("B3 ZIP CRC/duplicate error")
        prefix = "roadguard_b3_china_no_repair_v1/"
        provenance = json.loads(z.read(prefix + "provenance.json"))
        if digest(b3 / "manifest.csv") != provenance["metadata_sha256"]["manifest.csv"]:
            raise ValueError("B3 packaged manifest differs from local source")
        for name in provenance["metadata_sha256"]:
            import hashlib
            if hashlib.sha256(z.read(prefix + name)).hexdigest() != provenance["metadata_sha256"][name]:
                raise ValueError("B3 ZIP metadata differs")
    best = root / "artifacts/roadguard_B2_fulltrain_artifacts/weights/best.pt"
    if digest(best) != B2_SHA:
        raise ValueError("B2 final checkpoint differs")
    results = read_csv(root / "artifacts/roadguard_B2_fulltrain_artifacts/results.csv")
    normalized = [{k.strip(): float(v) for k, v in row.items()} for row in results]
    logged = max(normalized, key=lambda r: r["metrics/mAP50-95(B)"])
    if len(normalized) != 50 or logged["metrics/mAP50-95(B)"] != .21214:
        raise ValueError("Historical B2 log differs")
    pretrained = json.loads((output / "pretrained_official_metadata.json").read_text())
    if pretrained["digest"] != "sha256:" + S_SHA:
        raise ValueError("Official YOLO11s release digest differs")
    toolkit.mkdir()
    shutil.copy2(root / "reports/b2_fulltrain/manifest.csv", toolkit / "b2_manifest.csv")
    write_json(toolkit / "protected_id.json", protected)
    write_json(toolkit / "b2_args.json", args)
    write_json(toolkit / "pretrained.json", pretrained)
    for source in ("src/analysis/b4_runtime.py", "src/analysis/e4_validate.py",
                   "src/analysis/b4_backup.py", "src/data/kaggle_test_runtime.py", "src/data/kaggle_b3_inputs.py"):
        shutil.copy2(root / source, toolkit / Path(source).name)
    frozen = training_args(args, "yolo11s.pt", "runtime_verified.yaml", "roadguard_runs/" + NAME)
    write_json(toolkit / "b4_args_reference.json", frozen)
    changes = {k: {"B2": args.get(k), "B4": frozen.get(k)} for k in args if args.get(k) != frozen.get(k)}
    if set(changes) - OPERATIONAL:
        raise ValueError("Unexpected scientific change")
    protocol = {"experiment": NAME, "ultralytics": "8.4.211", "kaggle": "2.2.5", "backup_dataset": BACKUP,
                "architecture": "YOLO11s", "scientific_change": "YOLO11n to YOLO11s official COCO pretrained",
                "operational_changes": changes, "pretrained_sha256": S_SHA,
                "allowed_dataset_manifests": [digest(b2 / "manifest.csv"), digest(b3 / "manifest.csv")],
                "frozen_validation_manifest_sha256": digest(root / "reports/data_preparation/val_id.csv"),
                "historical_B2_maximum": {"epoch": int(logged["epoch"]), "map50_95": .21214,
                                           "map50": logged["metrics/mAP50(B)"]},
                "validation_selection_only": True, "test_ood_selection": False,
                "promotion": {"global_map50_95_gain": .010, "per_class_major_drop": "human threshold not yet specified",
                              "target_CPU_latency": "human acceptance threshold and measurement required",
                              "automatic_registry_promotion": False},
                "toolkit_sha256": {p.name: digest(p) for p in sorted(toolkit.iterdir())}}
    write_json(toolkit / "protocol.json", protocol)
    archive = output / "B4_yolo11s_toolkit.zip"
    write_toolkit_archive(toolkit, archive)
    baseline = json.loads((root / "artifacts/RoadGuard_E4_Results/roadguard_E4_resolution/E4_B2_640/e4_metrics.json").read_text())
    evidence_paths = [args_path, best, root / "artifacts/roadguard_B2_fulltrain_artifacts/results.csv",
                      b2 / "manifest.csv", b3 / "manifest.csv", b2 / "data.yaml", b3 / "data.yaml",
                      root / "reports/data_preparation/train_id.csv", root / "reports/data_preparation/val_id.csv",
                      root / "reports/data_preparation/test_id.csv", root / "artifacts/RoadGuard_B3_Final_Results/args.yaml"]
    inventory = {"experiment": NAME, "training_executed": False, "inference_executed": False,
                 "local_data_ready": True, "Kaggle_session_verified": False, "Kaggle_credentials_available": False,
                 "B2_local_checks": b2_checks, "B3_ID_subset_checks": b3_checks, "China_train_rows_excluded": 1754,
                 "B3_archive": {"path": str(source_zip), "sha256": digest(source_zip), "CRC": "passed", "entries": 32026},
                 "historical_B2": {"best_logged_epoch": int(logged["epoch"]), "maximum_logged_map50_95": .21214,
                                   "last_elapsed_seconds": normalized[-1]["time"], "checkpoint_sha256": digest(best)},
                 "saved_B2_E4_revalidation": {k: baseline[k] for k in ("metrics", "versions", "speed_ms_per_image", "checkpoint_sha256")},
                 "dataset_paths": {"B2": str(b2), "B3_reusable": str(b3)},
                 "source_sha256": {p.relative_to(root).as_posix(): digest(p) for p in evidence_paths},
                 "pretrained": pretrained, "toolkit": {"path": str(archive.resolve()), "bytes": archive.stat().st_size,
                                                           "sha256": digest(archive), "images_included": 0},
                 "blockers_before_GPU": ["Official yolo11s.pt bytes must be downloaded/attached and SHA verified on Kaggle",
                       "Inputs and GPU Tesla T4 availability must be verified in the actual Kaggle session",
                       "Distinct private backup dataset and authenticated upload/readback must succeed",
                       "Human validation before executing the final training cell"],
                 "limitations": ["Original successful B3 backup notebook was not found locally; backup transport is newly prepared, not remotely tested",
                                 "Original B2 initial yolo11n.pt binary identity was not independently archived",
                                 "Same seed does not remove initialization/environment noise; no statistical significance from one run",
                                 "No detected historical group/hash overlap is not proof of complete trajectory independence"]}
    write_json(output / "inspection.json", inventory)
    return inventory


def verify_existing(output, root=ROOT):
    output, root = Path(output), Path(root)
    saved = json.loads((output / "inspection.json").read_text())
    toolkit_protocol(output / "kaggle_toolkit")
    if digest(saved["toolkit"]["path"]) != saved["toolkit"]["sha256"]:
        raise ValueError("Toolkit archive changed")
    for name, expected in saved["source_sha256"].items():
        if digest(root / name) != expected:
            raise ValueError(f"Historical source changed: {name}")
    rows = read_csv(output / "kaggle_toolkit/b2_manifest.csv")
    protected = json.loads((output / "kaggle_toolkit/protected_id.json").read_text())
    checked = {}
    for name, path in saved["dataset_paths"].items():
        checked[name] = verify_rows(path, select_reference(rows, read_csv(Path(path) / "manifest.csv")), protected, progress=True)
    return checked


def build_runtime_fix(previous, output, root=ROOT):
    """Reuse authenticated historical metadata; never rebuild datasets/old toolkit."""
    previous, output, root = map(Path, (previous, output, root))
    original = previous / "kaggle_toolkit"
    protocol = toolkit_protocol(original)
    inventory = json.loads((previous / "inspection.json").read_text())
    old_archive = previous / "B4_yolo11s_toolkit.zip"
    if digest(old_archive) != inventory["toolkit"]["sha256"]:
        raise ValueError("Original toolkit archive changed")
    with zipfile.ZipFile(old_archive) as z:
        for file in original.iterdir():
            if file.is_file() and z.read("B4_yolo11s_toolkit/" + file.name) != file.read_bytes():
                raise ValueError("Original extracted toolkit differs from frozen ZIP")
    for name, expected in inventory["source_sha256"].items():
        if digest(root / name) != expected:
            raise ValueError(f"Historical source differs: {name}")
    # Recheck reference metadata identity, not 21,041 decoded images.
    for dataset in inventory["dataset_paths"].values():
        selected = select_reference(read_csv(original / "b2_manifest.csv"), read_csv(Path(dataset) / "manifest.csv"))
        if len(selected) != 14256 or any(r["country"] not in {"India", "Japan"} for r in selected):
            raise ValueError("Historical India/Japan manifest differs")
    toolkit = output / "kaggle_toolkit"
    toolkit.mkdir(parents=True, exist_ok=False)
    for file in original.iterdir():
        if file.is_file() and file.name not in {"protocol.json", "b4_runtime.py", "b4_args_reference.json"}:
            shutil.copy2(file, toolkit / file.name)
    for name in ("b4_runtime.py", "b4_backup.py"):
        shutil.copy2(root / "src/analysis" / name, toolkit / name)
    b2 = json.loads((toolkit / "b2_args.json").read_text())
    # Portable placeholder. Runtime creates the absolute save_dir in /kaggle/working.
    frozen = training_args(b2, "yolo11s.pt", "runtime_verified.yaml", "/kaggle/working/B4_session/runs/" + NAME)
    frozen.update(project="/kaggle/working/B4_session/runs", save_dir="/kaggle/working/B4_session/runs/" + NAME)
    write_json(toolkit / "b4_args_reference.json", frozen)
    protocol = {**protocol, "runtime_revision": "opaque-version-pinned-v2", "previous_protocol_sha256": digest(original / "protocol.json"),
                "transport": {"format": "ZIP bytes under .rgckpt", "real_Kaggle_probe_required": True,
                              "versions": "owner/slug/N; delete_old_versions=False; fail closed on unavailable history"},
                "operational_changes": {k: {"B2": b2.get(k), "B4": frozen.get(k)} for k in b2.keys() | frozen.keys() if b2.get(k) != frozen.get(k)},
                "toolkit_sha256": {p.name: digest(p) for p in sorted(toolkit.iterdir())}}
    if set(protocol["operational_changes"]) - OPERATIONAL:
        raise ValueError("Runtime fix changed scientific parameters")
    write_json(toolkit / "protocol.json", protocol)
    toolkit_protocol(toolkit)
    archive = output / "B4_yolo11s_toolkit_v2.zip"
    write_toolkit_archive(toolkit, archive)
    result = {"toolkit_files_sha256": {p.name: digest(p) for p in sorted(toolkit.iterdir())},
              "archive": str(archive.resolve()), "archive_bytes": archive.stat().st_size, "archive_sha256": digest(archive),
              "old_archive_sha256": digest(old_archive), "protocol_sha256": digest(toolkit / "protocol.json"),
              "scientific_args_equal_B2": True, "historical_metadata_unchanged": True,
              "remote_transport_test_executed_locally": False, "training_executed": False}
    write_json(output / "toolkit_inventory.json", result)
    return result


def build_kaggle_v3(previous, output, root=ROOT):
    """V3 replaces only the Kaggle interface, using the immutable V2 toolkit."""
    previous, output, root = map(Path, (previous, output, root))
    inventory = json.loads((previous / "toolkit_inventory.json").read_text())
    original = previous / "kaggle_toolkit"
    archive_v2 = previous / "B4_yolo11s_toolkit_v2.zip"
    if digest(archive_v2) != inventory["archive_sha256"]:
        raise ValueError("V2 archive SHA differs")
    with zipfile.ZipFile(archive_v2) as z:
        if z.testzip() is not None:
            raise ValueError("V2 archive CRC differs")
        for name, sha in inventory["toolkit_files_sha256"].items():
            if digest(original / name) != sha or z.read("B4_yolo11s_toolkit/" + name) != (original / name).read_bytes():
                raise ValueError("V2 toolkit metadata/source differs")
    protocol = toolkit_protocol(original)
    if digest(root / "src/analysis/b4_runtime.py") != inventory["toolkit_files_sha256"]["b4_runtime.py"]:
        raise ValueError("V3 must preserve the V2 scientific/trainer runtime")
    toolkit = output / "kaggle_toolkit"
    toolkit.mkdir(parents=True, exist_ok=False)
    for file in original.iterdir():
        if file.is_file() and file.name not in {"protocol.json", "b4_backup.py"}:
            shutil.copy2(file, toolkit / file.name)
    shutil.copy2(root / "src/analysis/b4_backup.py", toolkit / "b4_backup.py")
    shutil.copy2(root / "tests/test_b4_kaggle_v3.py", toolkit / "test_b4_kaggle_v3.py")
    protocol = {**protocol, "runtime_revision": "kaggle-225-cli-v3",
                "previous_protocol_sha256": digest(original / "protocol.json"),
                "kaggle_interface": {"status": "absolute Kaggle CLI datasets status --format json",
                                     "historical_reads": "SDK owner/dataset/positive-version, no latest fallback",
                                     "unsupported_kwargs_removed": ["dataset_status.format", "dataset_download_file.unzip"],
                                     "remote_validation_pending": True},
                "toolkit_sha256": {p.name: digest(p) for p in sorted(toolkit.iterdir())}}
    write_json(toolkit / "protocol.json", protocol)
    toolkit_protocol(toolkit)
    archive = output / "B4_yolo11s_toolkit_v3.zip"
    write_toolkit_archive(toolkit, archive)
    result = {"toolkit_files_sha256": {p.name: digest(p) for p in sorted(toolkit.iterdir())},
              "archive": str(archive.resolve()), "archive_bytes": archive.stat().st_size, "archive_sha256": digest(archive),
              "previous_archive_sha256": digest(archive_v2), "protocol_sha256": digest(toolkit / "protocol.json"),
              "scientific_and_trainer_runtime_identical_to_V2": True, "remote_upload_executed": False,
              "remote_transport_test_executed": False, "training_executed": False}
    write_json(output / "toolkit_inventory.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--runtime-fix", action="store_true")
    parser.add_argument("--kaggle-v3", action="store_true")
    args = parser.parse_args()
    if args.kaggle_v3:
        if not args.output or args.runtime_fix or args.verify_only:
            parser.error("--kaggle-v3 requires a NEW --output and no other mode")
        print(json.dumps(build_kaggle_v3(ROOT / "reports/experiments/B4_yolo11s/runtime_fix_v2", args.output), indent=2))
    elif args.runtime_fix:
        if not args.output:
            parser.error("--runtime-fix requires a NEW --output")
        print(json.dumps(build_runtime_fix(ROOT / "reports/experiments/B4_yolo11s", args.output), indent=2))
    elif args.verify_only:
        print(json.dumps(verify_existing(args.output or ROOT / "reports/experiments/B4_yolo11s"), indent=2))
    else:
        result = prepare(output=args.output)
        print(json.dumps({"toolkit": result["toolkit"], "checks": result["B2_local_checks"], "training_executed": False}, indent=2))
