"""Plan a non-destructive seven-run MLflow copy; real apply needs a reviewed plan.

Default command is READ-ONLY for MLflow. Never calls delete/rename/registry writes.
Public MLflow APIs copy the evidence; SQLite is opened read-only for online backup.
"""

import argparse
from contextlib import closing
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sqlite3
import tempfile
from urllib.parse import urlparse
from uuid import uuid4

from .b4_history import _pages
from .history import EXPERIMENT, MODEL_NAME, ONNX_SHA, ROOT, fingerprint, sha256
from .migrate_b4 import copy_missing, snapshot_run
from .tracking import _same, client_for

TARGET = "RoadGuard-OOD"
B5_SOURCE = "RoadGuard-OOD-YOLO11s-B5-OOD"
SOURCES = {EXPERIMENT: {code: code for code in ["B0", "B1", "B2", "B3", "B4"]},
           B5_SOURCE: {"B5_Control": "B5-Control", "B5_DG": "B5-DG"}}
PHASES = dict(zip(["B0", "B1", "B2", "B3", "B4", "B5-Control", "B5-DG"],
                  ["baseline", "augmentation", "full_training", "multisource", "architecture", "control", "domain_generalization"]))
ROLES = {"B0": "baseline", "B1": "research_experiment", "B2": "application_champion_reference",
         "B3": "research_experiment", "B4": "challenger",
         "B5-Control": "selected_on_Norway_DEV", "B5-DG": "research_challenger"}


def registry_snapshot(client):
    from google.protobuf.json_format import MessageToDict
    def data(entity):
        return MessageToDict(entity.to_proto(), preserving_proto_field_name=True)
    champion = client.get_model_version_by_alias(MODEL_NAME, "champion")
    _same(champion.tags.get("onnx_sha256"), ONNX_SHA, "Champion ONNX SHA tag differs")
    _same(client.get_run(champion.run_id).data.tags.get("roadguard.experiment"), "B2", "Champion parent is not B2")
    return {"models": sorted([data(m) for m in _pages(client.search_registered_models)], key=lambda m: m["name"]),
            "versions": sorted([data(v) for v in _pages(client.search_model_versions)], key=lambda v: (v["name"], str(v["version"]))),
            "champion": data(champion)}


def professional_tags(code, run):
    architecture = run.data.params.get("architecture")
    expected = "YOLO11n" if code in {"B0", "B1", "B2", "B3"} else "YOLO11s"
    _same(architecture, expected, f"Unexpected archived architecture for {code}")
    domains = [run.data.params.get(k) for k in ["data.train_countries", "data.train_id_countries", "train.domain"]
               if run.data.params.get(k)]
    if not domains or len({tuple(sorted(v.split(","))) for v in domains}) != 1:
        raise ValueError(f"Missing/ambiguous training domains: {code}")
    tags = {"roadguard.project": TARGET, "roadguard.experiment_code": code,
            "roadguard.architecture": architecture, "roadguard.phase": PHASES[code],
            "roadguard.dataset_domain": ",".join(sorted(domains[0].split(","))),
            "roadguard.model_role": ROLES[code], "roadguard.provenance": "historical_import",
            "roadguard.source_run_id": run.info.run_id,
            "roadguard.source_experiment_id": run.info.experiment_id,
            "roadguard.copy_kind": "logical_copy"}
    if run.data.tags.get("selection_domain"):
        tags["roadguard.selection_domain"] = run.data.tags["selection_domain"]
    if code.startswith("B5-"):
        _same(run.data.params.get("evaluation.selection_domain"), "Norway_DEV", "B5 selection must be Norway DEV")
        _same(run.data.params.get("evaluation.selected_model"), "B5_Control", "B5 selection freeze differs")
        _same(run.data.params.get("evaluation.imgsz_final"), "960", "B5 frozen resolution differs")
        tags["roadguard.selection_resolution"] = "960"
    for key, value in tags.items():
        if key in run.data.tags and run.data.tags[key] != value:
            raise ValueError(f"Professional tag conflicts with historical tag: {code}/{key}")
    if "roadguard.migration" in run.data.tags:
        raise ValueError("Source already has a migration tag; review before nesting copies")
    return tags


def discover_sources(client):
    from google.protobuf.json_format import MessageToDict
    from mlflow.entities import ViewType
    found = {}
    experiments = {}
    for name, mapping in SOURCES.items():
        experiment = client.get_experiment_by_name(name)
        if experiment is None or experiment.lifecycle_stage != "active":
            raise ValueError(f"Active source experiment missing: {name}")
        experiments[name] = MessageToDict(experiment.to_proto(), preserving_proto_field_name=True)
        runs = list(_pages(client.search_runs, experiment_ids=[experiment.experiment_id], run_view_type=ViewType.ALL))
        if len(runs) != len(mapping):
            raise ValueError(f"Unexpected source run count, including deleted runs: {name}")
        for run in runs:
            raw_code = run.data.tags.get("roadguard.experiment")
            if raw_code not in mapping:
                raise ValueError(f"Unknown source variant: {raw_code}")
            code = mapping[raw_code]
            if code in found or run.info.lifecycle_stage != "active" or run.info.status != "FINISHED":
                raise ValueError(f"Duplicate, deleted or unfinished source: {code}")
            if run.data.tags.get("historical_import") != "true" or run.data.tags.get("import_complete") != "true":
                raise ValueError(f"Incomplete historical source: {code}")
            found[code] = run
    return experiments, found


def capture_sources(client, directory):
    experiments, runs = discover_sources(client)
    result, downloads = {}, {}
    for code in PHASES:
        run = runs[code]
        files = {}
        snapshot = snapshot_run(client, run.info.run_id, directory / code, files)
        # Linked-model/dataset metric entities require a separate migration, not a silent loss.
        for points in snapshot["history"].values():
            if any(any(p.get(k) for k in ["model_id", "dataset_name", "dataset_digest"]) for p in points):
                raise ValueError(f"Associated metric entities are unsupported; source preserved: {code}")
        if snapshot["info"]["user_id"] != snapshot["tags"].get("mlflow.user", "unknown"):
            raise ValueError(f"User identity cannot be preserved via create_run: {code}")
        epochs = snapshot["history"].get("history.val_id.map50_95", [])
        if sorted(p["step"] for p in epochs) != list(range(1, 51)):
            raise ValueError(f"Expected 50 observed validation epochs: {code}")
        result[code] = {"source_run_id": run.info.run_id, "source_experiment_id": run.info.experiment_id,
                        "artifact_uri": run.info.artifact_uri,
                        "source_experiment_name": next(name for name in SOURCES if run.data.tags["roadguard.experiment"] in SOURCES[name]),
                        "snapshot": snapshot, "professional_tags": professional_tags(code, run),
                        "artifact_bytes": sum(p.stat().st_size for p in files.values())}
        downloads[code] = files
    registry = registry_snapshot(client)
    _same(registry["champion"]["run_id"], result["B2"]["source_run_id"], "Registry must reference ORIGINAL B2")
    _same(result["B2"]["snapshot"]["artifact_sha256"].get("onnx_model/model.onnx"), ONNX_SHA,
          "Original registered ONNX bytes differ from expected SHA")
    return {"source_experiments": experiments, "sources": result, "registry": registry}, downloads


def target_runs(client, sources):
    from mlflow.entities import ViewType
    experiment = client.get_experiment_by_name(TARGET)
    if experiment is None:
        return None, {}
    if experiment.lifecycle_stage != "active":
        raise ValueError("Target experiment is deleted; never silently recreate it")
    runs = list(_pages(client.search_runs, experiment_ids=[experiment.experiment_id], run_view_type=ViewType.ALL))
    found = {}
    for run in runs:
        code = run.data.tags.get("roadguard.experiment_code")
        if code not in sources or code in found or run.info.lifecycle_stage != "active":
            raise ValueError("Foreign, duplicate or deleted target run; no writes allowed")
        expected = sources[code]["professional_tags"]
        for key, value in expected.items():
            _same(run.data.tags.get(key), value, f"Target copy identity differs: {code}/{key}")
        if run.data.tags.get("roadguard.migration") not in {"pending_copy", "verified_copy"}:
            raise ValueError("Target has no explicit copy status")
        found[code] = run
    return experiment, found


def create_plan(client):
    import mlflow
    _same(mlflow.__version__, "3.18.0", "Review compatibility before using another MLflow version")
    with tempfile.TemporaryDirectory(prefix="roadguard_unification_plan_") as temp:
        evidence, _ = capture_sources(client, Path(temp))
    _, copies = target_runs(client, evidence["sources"])
    core = {"schema": 1, "target_experiment": TARGET, "mlflow_version": mlflow.__version__, **evidence}
    return {"created_at_utc": datetime.now(timezone.utc).isoformat(), "mode": "read_only_plan",
            "plan_sha256": fingerprint(core), "core": core,
            "target_copies_already_present": {code: run.info.run_id for code, run in copies.items()},
            "real_migration_executed": False}


def tree_manifest(root):
    root = Path(root).resolve()
    files = {}
    for path in root.rglob("*"):
        if path.is_symlink() or not path.resolve().is_relative_to(root):
            raise ValueError("Artifact backup contains an unsupported external link")
        if path.is_file():
            files[path.relative_to(root).as_posix()] = sha256(path)
    return files


def coherent_backup(root, evidence):
    """Online SQLite backup + independent full artifact copy, while MLflow is idle.

    Any concurrent DB commit or changed artifact bytes invalidates this backup.
    The backup remains on disk for inspection; it is never overwritten or deleted.
    """
    root = Path(root).resolve()
    database, artifacts = root / ".local/mlflow/tracking.db", root / ".local/mlflow/artifacts"
    if not database.is_file() or not artifacts.is_dir():
        raise ValueError("Configured local database/artifact store unavailable")
    backup = root / ".local/mlflow/unification_backups" / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid4().hex)
    backup.mkdir(parents=True, exist_ok=False)
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True, timeout=30)) as source:
        source.execute("PRAGMA query_only=ON")
        version = source.execute("PRAGMA data_version").fetchone()[0]
        # Verify this local DB really contains the reviewed live sources and champion.
        for row in evidence["sources"].values():
            actual = source.execute("SELECT experiment_id, status, lifecycle_stage FROM runs WHERE run_uuid=?",
                                    (row["source_run_id"],)).fetchone()
            if actual is not None:
                actual = (str(actual[0]), actual[1], actual[2])
            _same(actual, (row["source_experiment_id"], "FINISHED", "active"), "Local DB does not match live MLflow sources")
        champion = evidence["registry"]["champion"]
        parent = source.execute("SELECT run_id, source FROM model_versions WHERE name=? AND version=?",
                                (MODEL_NAME, int(champion["version"]))).fetchone()
        _same(parent, (champion["run_id"], champion["source"]), "Local registry does not match live MLflow")
        with closing(sqlite3.connect(str(backup / "tracking.db"))) as target:
            source.backup(target)
            _same(target.execute("PRAGMA quick_check").fetchone()[0], "ok", "Backup SQLite check failed")
        before = tree_manifest(artifacts)
        # A coherent copy of the wrong artifact directory is not a valid backup.
        from urllib.request import url2pathname
        for item in evidence["sources"].values():
            uri = urlparse(item["artifact_uri"])
            if uri.scheme == "mlflow-artifacts" and not uri.netloc:
                run_root = artifacts / uri.path.lstrip("/")
            elif uri.scheme == "file" and not uri.netloc:
                run_root = Path(url2pathname(uri.path)).resolve()
            else:
                raise ValueError("Cannot bind reviewed artifacts to the local backup store")
            if not run_root.resolve().is_relative_to(artifacts.resolve()):
                raise ValueError("Reviewed artifacts are outside the local backup store")
            for name, digest in item["snapshot"]["artifact_sha256"].items():
                relative = (run_root / name).relative_to(artifacts).as_posix()
                _same(before.get(relative), digest, "Local artifact store differs from reviewed MLflow artifacts")
        shutil.copytree(artifacts, backup / "artifacts")
        _same(tree_manifest(backup / "artifacts"), before, "Backup artifact SHA mismatch")
        _same(tree_manifest(artifacts), before, "Artifacts changed during backup")
        _same(source.execute("PRAGMA data_version").fetchone()[0], version, "Concurrent database write; backup must be reviewed")
    manifest = {"database_sha256": sha256(backup / "tracking.db"), "artifact_sha256": before,
                "source_evidence_sha256": fingerprint(evidence)}
    with (backup / "backup_manifest.json").open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2)
    return {"directory": str(backup), "database_sha256": manifest["database_sha256"],
            "artifact_files": len(before), "manifest_sha256": sha256(backup / "backup_manifest.json")}


def verify_payload(original, copied, tags):
    expected_tags = {**original["tags"], **tags}
    for key in original.keys() - {"tags"}:
        _same(copied[key], original[key], f"Logical copy differs: {key}")
    actual_tags = dict(copied["tags"])
    status = actual_tags.pop("roadguard.migration", None)
    if status not in {"pending_copy", "verified_copy"}:
        raise ValueError("Logical copy status is missing")
    _same(actual_tags, expected_tags, "Logical copy tags differ from original + reviewed convention")


def apply_plan(client, plan, approval_sha256, root=ROOT):
    """Future execution only after explicit human approval; never run during preparation."""
    _same(approval_sha256, plan.get("plan_sha256"), "Explicit reviewed plan SHA required")
    core = plan["core"]
    _same(fingerprint(core), approval_sha256, "Plan was changed since review")
    _same(core["target_experiment"], TARGET, "Wrong target experiment")
    uri = urlparse(client.tracking_uri)
    if uri.scheme in {"http", "https"}:
        if uri.hostname not in {"127.0.0.1", "localhost"}:
            raise ValueError("Apply supports only the reviewed local MLflow server")
    elif uri.scheme == "sqlite":
        from urllib.request import url2pathname
        if Path(url2pathname(uri.path.lstrip("/"))).resolve() != (Path(root) / ".local/mlflow/tracking.db").resolve():
            raise ValueError("Apply SQLite URI differs from the reviewed local database")
    else:
        raise ValueError("Unsupported tracking backend for a coherent local backup")
    import mlflow
    _same(mlflow.__version__, core["mlflow_version"], "MLflow environment changed")
    with tempfile.TemporaryDirectory(prefix="roadguard_unification_apply_") as temp:
        base = Path(temp)
        fresh, files = capture_sources(client, base / "sources")
        reviewed = {key: core[key] for key in ["source_experiments", "sources", "registry"]}
        _same(fresh, reviewed, "Sources or Registry changed after review; create a new plan")
        experiment, copies = target_runs(client, fresh["sources"])
        needs_write = experiment is None or any(code not in copies or copies[code].data.tags.get("roadguard.migration") != "verified_copy" for code in PHASES)
        backup = None
        if needs_write:
            # Reject unsupported storage before any write or backup against a remote server.
            artifact_roots = [item["artifact_location"] for item in fresh["source_experiments"].values()]
            if any(urlparse(uri).scheme not in {"file", "mlflow-artifacts"} for uri in artifact_roots):
                raise ValueError("Only reviewed local artifact storage is supported")
            backup = coherent_backup(root, fresh)
            checked, _ = capture_sources(client, base / "after_backup")
            _same(checked, fresh, "Sources/Registry changed during backup; no target write permitted")
        if experiment is None:
            eid = client.create_experiment(TARGET, tags={"roadguard.project": TARGET,
                                              "roadguard.organization": "non_destructive_historical_copies"})
        else:
            eid = experiment.experiment_id
        mapping = {}
        for code in PHASES:
            source = fresh["sources"][code]
            original = source["snapshot"]
            tags = source["professional_tags"]
            destination = copies.get(code)
            if destination is None:
                destination = client.create_run(eid, start_time=original["info"]["start_time"],
                                 tags={**original["tags"], **tags, "roadguard.migration": "pending_copy"},
                                 run_name=original["info"]["run_name"])
            rid = destination.info.run_id
            if destination.data.tags.get("roadguard.migration") != "verified_copy":
                copy_missing(client, original, client.get_run(source["source_run_id"]), destination, files[code])
            copied = snapshot_run(client, rid, base / "copies" / code)
            verify_payload(original, copied, tags)
            if destination.data.tags.get("roadguard.migration") != "verified_copy":
                client.set_tag(rid, "roadguard.migration", "verified_copy")
            mapping[code] = {"source_run_id": source["source_run_id"], "target_run_id": rid,
                             "source_experiment_id": source["source_experiment_id"], "target_experiment_id": eid}
        final, _ = capture_sources(client, base / "final_sources")
        _same(final, fresh, "Original sources/Registry changed during copy; investigate without deleting anything")
        _, final_copies = target_runs(client, fresh["sources"])
        _same(set(final_copies), set(PHASES), "Expected all seven target copies")
    return {"verified": True, "target_experiment": TARGET, "target_experiment_id": eid,
            "plan_sha256": approval_sha256, "mapping": mapping, "backup": backup,
            "sources_unchanged": True, "registry_unchanged": True,
            "champion_original_run_id": fresh["registry"]["champion"]["run_id"],
            "originals_deleted": False, "metrics_harmonized": False}


def main():
    import os
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", nargs="?", choices=["plan", "apply"], default="plan")
    parser.add_argument("--tracking-uri", default="http://127.0.0.1:5000")
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--approve-plan-sha256")
    parser.add_argument("--output", type=Path, required=True, help="New evidence file; never overwritten")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output exists; choose another filename")
    if args.action == "apply" and (not args.plan or not args.approve_plan_sha256):
        parser.error("Apply requires a reviewed --plan and explicit --approve-plan-sha256; no writes performed")
    client = client_for(args.tracking_uri)
    if args.action == "plan":
        result = create_plan(client)
    else:
        with args.plan.open(encoding="utf-8") as stream:
            plan = json.load(stream)
        result = apply_plan(client, plan, args.approve_plan_sha256)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    print(json.dumps({key: value for key, value in result.items() if key != "core"}, indent=2))


if __name__ == "__main__":
    main()
