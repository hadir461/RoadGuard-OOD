"""B4 historical evidence only: no checkpoint deserialization or model registry writes."""

import math
from pathlib import Path, PurePosixPath
import re
import tempfile

from .history import (B2_SHA, EXPERIMENT, MODEL_NAME, ONNX_SHA, ROOT,
                      best_logged, evaluation_metrics, fingerprint, read_args,
                      read_history, read_json, sha256)

B4_EXPERIMENT = EXPERIMENT
SEPARATE_B4_EXPERIMENT = "RoadGuard-OOD-YOLO11s"
B4_SHA = "b3aabd54eeb8f3be46f5d69a3009a7d7657b6d82c72801d52a7a413ad7c2483a"
B4_BASE = "artifacts/RoadGuard_B4_YOLO11s_Final"
EVALUATIONS = {
    "test_id": "artifacts/RoadGuard_B2_B4_TestID_Final_Results",
    "test_ood": "artifacts/RoadGuard_B2_B4_Czech_OOD_Final_Results",
}
PLOT_NAMES = {"results.png", "confusion_matrix.png", "confusion_matrix_normalized.png",
              "BoxPR_curve.png", "BoxP_curve.png", "BoxR_curve.png", "BoxF1_curve.png"}
LIMITATIONS = [
    "Historical import timestamps are not original training timestamps.",
    "CSV epoch and manifest best_epoch disagree; the cause is not established.",
    "Validation metrics are the logged maximum, not a new checkpoint evaluation.",
    "Per-class validation AP is absent from the archived training CSV.",
    "Czech is a post-hoc OOD diagnostic, never a model selection criterion.",
    "B4 has no verified application ONNX artifact; B2 remains deployed champion.",
    "Pretrained identity is recorded by archived preflight, not independently re-executed here.",
    "One local importer at a time; this CLI does not provide distributed locking.",
]


def _source(root, relative, expected=None):
    """Restrict provenance reads to regular paths inside the repository."""
    rel = PurePosixPath(relative)
    if rel.is_absolute() or ".." in rel.parts or "\\" in relative or ":" in relative:
        raise ValueError(f"Unsafe source path: {relative}")
    path = root / relative
    if not path.resolve().is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError(f"Missing or external source: {relative}")
    digest = sha256(path)
    if expected is not None and digest != expected:
        raise ValueError(f"Source SHA mismatch: {relative}")
    return digest


def build_b4_catalog(root=ROOT):
    root = Path(root)
    folder = root / B4_BASE
    manifest = read_json(folder / "archive_manifest.json")
    sources = {}

    def add(relative, expected=None):
        sources[relative] = _source(root, relative, expected)

    for name, digest in manifest["files_sha256"].items():
        add(f"{B4_BASE}/{name}", digest)
    add(f"{B4_BASE}/archive_manifest.json")
    for path in folder.glob("*.png"):
        if path.name in PLOT_NAMES:
            add(path.relative_to(root).as_posix())
    if sources.get(f"{B4_BASE}/weights/best.pt") != B4_SHA:
        raise ValueError("B4 checkpoint SHA mismatch")
    args = read_args(folder / "args.yaml")
    rows = read_history(folder / "results.csv")
    best = best_logged(rows)
    protocol = read_json(folder / "scientific_protocol.json")
    preflight = read_json(folder / "input_provenance/preflight.json")
    if (len(rows) != args["epochs"] or len(rows) != manifest["epochs_completed"]
            or manifest["architecture"] != "YOLO11s"
            or best["history.val_id.map50_95"] != manifest["best_validation_map50_95"]):
        raise ValueError("B4 training evidence mismatch")
    if preflight["protocol_sha256"] != sources[f"{B4_BASE}/scientific_protocol.json"]:
        raise ValueError("B4 preflight protocol SHA mismatch")
    if protocol["pretrained_sha256"] != preflight["pretrained_sha256"]:
        raise ValueError("B4 initialization provenance mismatch")
    dataset = preflight["stats"]["splits"]
    countries = preflight["stats"]["countries"]
    if (countries != {"train_id": {"India": 5718, "Japan": 6955},
                      "val_id": {"India": 713, "Japan": 870}}
            or dataset["train_id"]["images"] != 12673 or dataset["val_id"]["images"] != 1583):
        raise ValueError("Unexpected B4 training/validation cohort")
    metrics = {
        "val_id.best_logged_map50_95": best["history.val_id.map50_95"],
        "val_id.map50_at_best_logged_map50_95": best["history.val_id.map50"],
        "val_id.precision_at_best_logged_map50_95": best["history.val_id.precision"],
        "val_id.recall_at_best_logged_map50_95": best["history.val_id.recall"],
        "val_id.best_logged_epoch": best["epoch"],
        "val_id.final_map50_95": rows[-1]["history.val_id.map50_95"],
        "val_id.final_map50": rows[-1]["history.val_id.map50"],
    }
    params = {f"train.{key}": str(value) for key, value in args.items()}
    params.update({"architecture": "YOLO11s", "checkpoint.best.sha256": B4_SHA,
                   "initialization.sha256": protocol["pretrained_sha256"],
                   "initialization.sha256_status": "archived_preflight_record",
                   "provenance.manifest_best_epoch": str(manifest["best_epoch"]),
                   "provenance.csv_best_epoch": str(best["epoch"]),
                   "provenance.epoch_disagreement_explanation": "unknown_not_inferred",
                   "data.train_images": "12673", "data.val_id_images": "1583",
                   "data.validation_manifest_sha256": protocol["frozen_validation_manifest_sha256"]})
    for split, counts in countries.items():
        params[f"data.{split}_countries"] = ",".join(sorted(counts))
        for country, count in counts.items():
            params[f"data.{split}.{country}.images"] = str(count)
    for name, value in read_json(folder / "environment.json").items():
        params[f"software.training.{name}"] = str(value)
    evaluations = []
    for split, base in EVALUATIONS.items():
        evidence = read_json(root / base / "evidence_manifest.json")

        def add_evaluation(name):
            if name not in evidence["files_sha256"]:
                raise ValueError(f"Evaluation provenance missing: {name}")
            add(f"{base}/{name}", evidence["files_sha256"][name])

        add(f"{base}/evidence_manifest.json")
        b4_name = f"evaluation/B4_{split}/metrics.json"
        b2_name = f"evaluation/B2_{split}/metrics.json"
        for name in [b4_name, b2_name, "evaluation/comparison.json", "evaluation/execution_protocol.json",
                     "code/patch_provenance.json", "code/compare_b2_b4.py"]:
            add_evaluation(name)
        data = read_json(root / base / b4_name)
        reference = read_json(root / base / b2_name)
        if (data["model"] != "B4" or data["split"] != split or data["complete"] is not True
                or data["checkpoint_sha256"] != B4_SHA or reference["checkpoint_sha256"] != B2_SHA
                or reference["model"] != "B2" or reference["split"] != split or reference["complete"] is not True
                or data["images_seen"] != {"test_id": 1582, "test_ood": 2829}[split]):
            raise ValueError(f"B4 evaluation identity mismatch: {split}")
        if data["checkpoint_metadata"]["train_metrics"]["metrics/mAP50-95(B)"] != best["history.val_id.map50_95"]:
            raise ValueError("B4 saved checkpoint metrics disagree with CSV maximum")
        if data["script_sha256"] != sources[f"{base}/code/compare_b2_b4.py"]:
            raise ValueError("B4 evaluation script SHA mismatch")
        for key in ["manifest_sha256", "image_order_sha256", "protocol_sha256",
                    "evaluator_sources_sha256", "versions", "gpu", "images_seen", "instances"]:
            if data[key] != reference[key]:
                raise ValueError(f"Unpaired evaluation {split}: {key}")
        expected_args = {"imgsz": 640, "batch": 16, "conf": 0.001, "iou": 0.7,
                         "max_det": 300, "augment": False, "agnostic_nms": False,
                         "seed": 42, "rect": True, "quantize": None, "split": "test"}
        for evaluated in [data, reference]:
            if (evaluated["versions"]["ultralytics"] != "8.4.211"
                    or evaluated["precision"] != ["torch.float32"]
                    or any(evaluated["effective_args"].get(k) != v for k, v in expected_args.items())):
                raise ValueError(f"Unexpected evaluation protocol: {split}")
        target_manifest = f"reports/data_preparation/{split}.csv"
        add(target_manifest, data["manifest_sha256"])
        prefix = "test_id" if split == "test_id" else "ood_diagnostic.Czech"
        metrics.update(evaluation_metrics(data["metrics"], prefix))
        for phase, value in data.get("speed_ms_per_image", {}).items():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError("Invalid saved latency")
            metrics[f"{prefix}.speed_ms_per_image.{phase}"] = value
        params[f"{prefix}.images"] = str(data["images_seen"])
        for key, value in expected_args.items():
            params[f"{prefix}.evaluation.{key}"] = str(value)
        for key, value in data["versions"].items():
            params[f"{prefix}.software.{key}"] = str(value)
        for name, digest in data["artifacts_sha256"].items():
            if name in PLOT_NAMES:
                add_evaluation(f"evaluation/B4_{split}/{name}")
                if sources[f"{base}/evaluation/B4_{split}/{name}"] != digest:
                    raise ValueError("Evaluation plot SHA disagreement")
        evaluations.append(f"{base}/{b4_name}")
    discrepancy = {"csv_epoch_column": best["epoch"], "archive_manifest_best_epoch": manifest["best_epoch"],
                   "disagreement": best["epoch"] != manifest["best_epoch"],
                   "explanation": "Not established. No index-offset or resume explanation is assumed."}
    entry = {"code": "B4", "run_name": args["name"], "params": params, "metrics": metrics,
             "history": rows, "source_sha256": dict(sorted(sources.items())),
             "dataset": dataset, "evaluations": evaluations, "epoch_provenance": discrepancy,
             "tags": {"model_role": "challenger", "deployment_status": "not_deployed",
                      "architecture": "YOLO11s", "checkpoint.best.sha256": B4_SHA,
                      "provenance.epoch_disagreement": str(discrepancy["disagreement"]).lower()}}
    entry["fingerprint"] = fingerprint(entry)
    return {"schema": 1, "experiments": {"B4": entry}, "limitations": LIMITATIONS,
            "comparison": {"champion": "B2", "B4_role": "challenger", "automatic_promotion": False,
                           "Czech_used_for_selection": False}}


def _pages(method, **kwargs):
    token = None
    while True:
        result = method(**kwargs, **({"page_token": token} if token else {}))
        yield from result
        token = result.token
        if not token:
            break


def all_b4_runs(client):
    """Return every B4, including deleted runs and experiments."""
    from mlflow.entities import ViewType
    found = []
    for experiment in _pages(client.search_experiments, view_type=ViewType.ALL):
        for run in _pages(client.search_runs, experiment_ids=[experiment.experiment_id],
                          run_view_type=ViewType.ALL):
            tags = run.data.tags
            if (tags.get("roadguard.experiment") == "B4"
                    or re.search(r"(^|[^a-z0-9])B4($|[^a-z0-9])", tags.get("mlflow.runName", ""), re.I)):
                found.append((experiment, run))
    # Unified logical copies are references to the original, not new historical
    # imports. Keep the legacy importer/verification scoped to its original B4.
    originals = {run.info.run_id: (experiment, run) for experiment, run in found}
    historical = []
    for experiment, run in found:
        tags = run.data.tags
        source = originals.get(tags.get("roadguard.source_run_id"))
        if (experiment.name == "RoadGuard-OOD" and tags.get("roadguard.copy_kind") == "logical_copy"
                and tags.get("roadguard.provenance") == "historical_import"
                and tags.get("roadguard.migration") in {"pending_copy", "verified_copy"}
                and source is not None and source[0].name == B4_EXPERIMENT
                and tags.get("roadguard.source_experiment_id") == source[1].info.experiment_id
                and tags.get("source_fingerprint") == source[1].data.tags.get("source_fingerprint")):
            continue
        historical.append((experiment, run))
    return historical


def find_b4(client):
    """Accept the shared experiment, plus only its verified migration tombstone."""
    records = all_b4_runs(client)
    found = [run for experiment, run in records
             if experiment.name == B4_EXPERIMENT and experiment.lifecycle_stage == "active"]
    if len(found) > 1:
        raise ValueError("Duplicate B4 runs; review required")
    for experiment, run in records:
        if run in found:
            continue
        if (experiment.name == SEPARATE_B4_EXPERIMENT and run.info.lifecycle_stage == "deleted"
                and len(found) == 1 and found[0].info.lifecycle_stage == "active"
                and found[0].data.tags.get("migration.source_run_id") == run.info.run_id
                and found[0].data.tags.get("migration.verified") == "true"):
            continue
        raise ValueError("B4 exists outside the shared experiment; run migrate-b4 before import")
    return found


def protected_state(client):
    """Snapshot B0-B3 metadata, every metric point, artifact bytes and registry metadata."""
    from mlflow.entities import ViewType
    from google.protobuf.json_format import MessageToDict
    from .tracking import _download
    experiment = client.get_experiment_by_name(EXPERIMENT)
    if experiment is None:
        raise ValueError("Historical B0-B3 experiment missing")
    all_runs = list(_pages(client.search_runs, experiment_ids=[experiment.experiment_id], run_view_type=ViewType.ALL))
    runs = [r for r in all_runs if r.data.tags.get("roadguard.experiment") in {"B0", "B1", "B2", "B3"}]
    if any(r.data.tags.get("roadguard.experiment") not in {"B0", "B1", "B2", "B3", "B4"} for r in all_runs):
        raise ValueError("Unexpected run in shared historical experiment")
    if len(runs) != 4 or {r.data.tags.get("roadguard.experiment") for r in runs} != {"B0", "B1", "B2", "B3"}:
        raise ValueError("Expected the four protected B0-B3 runs")
    state = {"runs": {}}
    with tempfile.TemporaryDirectory() as temp:
        for run in runs:
            artifacts = {}

            def visit(path=None):
                for item in client.list_artifacts(run.info.run_id, path):
                    if item.is_dir:
                        visit(item.path)
                    else:
                        artifacts[item.path] = sha256(_download(client, run.info.run_id, item.path, Path(temp)))

            visit()
            history = {key: sorted((m.step, m.value, m.timestamp) for m in client.get_metric_history(run.info.run_id, key))
                       for key in run.data.metrics}
            state["runs"][run.info.run_id] = {"run": run.to_dictionary(), "history": history,
                                             "artifact_sha256": artifacts}
    models = list(_pages(client.search_registered_models))
    versions = list(_pages(client.search_model_versions))
    state["models"] = sorted([MessageToDict(m.to_proto(), preserving_proto_field_name=True) for m in models],
                              key=lambda m: m["name"])
    state["versions"] = sorted([MessageToDict(v.to_proto(), preserving_proto_field_name=True) for v in versions],
                                key=lambda v: (v["name"], str(v["version"])))
    champion = client.get_model_version_by_alias(MODEL_NAME, "champion")
    b2 = next(r for r in runs if r.data.tags["roadguard.experiment"] == "B2")
    if champion.run_id != b2.info.run_id or champion.tags.get("onnx_sha256") != ONNX_SHA:
        raise ValueError("Champion is not the protected B2 ONNX")
    state["champion"] = {"name": MODEL_NAME, "version": str(champion.version), "run_id": champion.run_id,
                         "model": "B2", "onnx_sha256": ONNX_SHA}
    return state


def verify_b4(uri, root=ROOT, catalog=None):
    from .tracking import _verify_entry, client_for
    import mlflow
    catalog = build_b4_catalog(root) if catalog is None else catalog
    client = client_for(uri)
    matches = find_b4(client)
    if not matches or matches[0].info.lifecycle_stage != "active":
        raise ValueError("Active B4 historical run missing")
    run = matches[0]
    if run.data.tags.get("import_complete") != "true":
        raise ValueError("B4 import incomplete")
    entry = catalog["experiments"]["B4"]
    _verify_entry(client, run, entry)
    champion = client.get_model_version_by_alias(MODEL_NAME, "champion")
    b2 = client.get_run(champion.run_id)
    if b2.data.tags.get("roadguard.experiment") != "B2" or champion.tags.get("onnx_sha256") != ONNX_SHA:
        raise ValueError("Champion must remain B2 ONNX")
    return {"verified": True, "mlflow_version": mlflow.__version__, "tracking_uri": uri,
            "experiment": B4_EXPERIMENT, "run_id": run.info.run_id, "historical_import": True,
            "role": "challenger", "status": run.info.status, "epochs": len(entry["history"]),
            "checkpoint_sha256": B4_SHA, "metrics": entry["metrics"],
            "epoch_provenance": entry["epoch_provenance"], "source_fingerprint": entry["fingerprint"],
            "source_artifacts_verified": len(entry["source_sha256"]),
            "registry": {"name": MODEL_NAME, "champion": "B2", "version": str(champion.version),
                         "run_id": champion.run_id}, "limitations": catalog["limitations"]}


def import_b4(uri, root=ROOT):
    from .tracking import client_for, import_history
    catalog = build_b4_catalog(root)  # Validate everything before any remote write.
    client = client_for(uri)
    find_b4(client)
    before = protected_state(client)
    imported = import_history(uri, root, catalog=catalog, experiment_name=B4_EXPERIMENT,
                              preserve_codes={"B0", "B1", "B2", "B3"})
    verified = verify_b4(uri, root, catalog)
    after = protected_state(client)
    if before != after:
        raise ValueError("Protected B0-B3/registry state changed during import; review required")
    return {**verified, "runs": imported["runs"], "protected_state_unchanged": True,
            "protected_state_sha256": fingerprint(before), "protected_state": before}
