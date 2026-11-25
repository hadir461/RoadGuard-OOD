"""Explicit historical imports and a native ONNX registry, separate from FastAPI.

Use one importer at a time with the local SQLite server. Existing completed runs
are verified, never appended to. Interrupted runs can resume without adding a run.
"""

import json
from pathlib import Path
import tempfile
import time

from .history import (B2_SHA, CLASSES, EXPERIMENT, MODEL_NAME, ONNX_SHA, ROOT,
                      build_catalog, fingerprint, read_json, sha256)


def client_for(uri):
    import mlflow
    from mlflow import MlflowClient
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    return MlflowClient(tracking_uri=uri, registry_uri=uri)


def artifact_path(source):
    return "sources/" + source


def _same(actual, expected, message):
    if actual != expected:
        raise ValueError(message)


def _download(client, run_id, path, target):
    return Path(client.download_artifacts(run_id, path, str(target)))


def _verify_entry(client, run, entry):
    _same(run.info.status, "FINISHED", "Historical run is incomplete")
    _same(run.data.tags.get("historical_import"), "true", "Missing historical import tag")
    _same(run.data.tags.get("source_fingerprint"), entry["fingerprint"], "Sources changed since import")
    _same(run.data.tags.get("mlflow.runName"), entry["run_name"], "Run name mismatch")
    for key, value in entry.get("tags", {}).items():
        _same(run.data.tags.get(key), value, f"Tag mismatch: {key}")
    for key, value in entry["params"].items():
        _same(run.data.params.get(key), value, f"Parameter mismatch: {key}")
    for key, value in entry["metrics"].items():
        _same(run.data.metrics.get(key), value, f"Metric mismatch: {key}")
        _same(len(client.get_metric_history(run.info.run_id, key)), 1, f"Duplicate scalar: {key}")
    for key in entry["history"][0].keys() - {"epoch"}:
        expected = [(row["epoch"], row[key]) for row in entry["history"]]
        actual = sorted((m.step, m.value) for m in client.get_metric_history(run.info.run_id, key))
        _same(actual, expected, f"History mismatch: {key}")
    with tempfile.TemporaryDirectory() as temp:
        target = Path(temp)
        for source, digest in entry["source_sha256"].items():
            stored = _download(client, run.info.run_id, artifact_path(source), target)
            _same(sha256(stored), digest, f"Artifact SHA mismatch: {source}")
        evidence = read_json(_download(client, run.info.run_id, "historical_evidence.json", target))
        _same(evidence, entry, "Historical evidence mismatch")


def import_history(uri, root=ROOT, *, catalog=None, experiment_name=EXPERIMENT, preserve_codes=()):
    """Preflight all sources before writing. Reexecution retains IDs and histories."""
    from mlflow.entities import Metric, Param, ViewType
    legacy_catalog = catalog is None
    catalog = build_catalog(root) if legacy_catalog else catalog
    preserved = {"B4"} if legacy_catalog and experiment_name == EXPERIMENT else set(preserve_codes)
    client = client_for(uri)
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        # Server controls local artifact location; no Windows paths embedded in scripts.
        experiment_id = client.create_experiment(experiment_name)
    else:
        if experiment.lifecycle_stage != "active":
            raise ValueError("Experiment was deleted; manual review required")
        experiment_id = experiment.experiment_id
    all_runs = client.search_runs([experiment_id], run_view_type=ViewType.ALL, max_results=1000)
    known_codes = set(catalog["experiments"])
    for run in all_runs:
        if run.data.tags.get("roadguard.experiment") not in known_codes:
            if (run.data.tags.get("roadguard.experiment") not in preserved
                    or run.data.tags.get("historical_import") != "true"):
                raise ValueError("Unexpected run in historical experiment; manual review required")
    all_runs = [r for r in all_runs if r.data.tags.get("roadguard.experiment") in known_codes]
    ids = {}
    # Validate all existing identities before any further writes.
    for code, entry in catalog["experiments"].items():
        matches = [r for r in all_runs if r.data.tags.get("roadguard.experiment") == code]
        if len(matches) > 1:
            raise ValueError(f"Duplicate historical runs for {code}")
        if matches:
            run = matches[0]
            if run.info.lifecycle_stage != "active":
                raise ValueError("Deleted run retained; do not silently recreate")
            _same(run.data.tags.get("source_fingerprint"), entry["fingerprint"], f"{code} sources changed")
            for key, value in entry.get("tags", {}).items():
                _same(run.data.tags.get(key), value, f"Tag mismatch: {key}")
    for code, entry in catalog["experiments"].items():
        matches = [r for r in all_runs if r.data.tags.get("roadguard.experiment") == code]
        if (matches and matches[0].data.tags.get("import_complete") == "true"
                and matches[0].info.status == "FINISHED"):
            _verify_entry(client, matches[0], entry)
            ids[code] = matches[0].info.run_id
            continue
        run = matches[0] if matches else client.create_run(experiment_id, tags={
            "mlflow.runName": entry["run_name"], "historical_import": "true",
            "roadguard.experiment": code, "source_fingerprint": entry["fingerprint"],
            "import_complete": "false", "timestamps": "import_wall_clock_not_training_date",
            "selection_domain": "validation_ID_India_Japan_only",
            "Czech_status": "post_hoc_diagnostic_not_blind_test",
            **entry.get("tags", {}),
        })
        run_id = run.info.run_id
        existing = client.get_run(run_id)
        params = []
        for key, value in entry["params"].items():
            if key in existing.data.params:
                _same(existing.data.params[key], value, f"Conflicting partial parameter {key}")
            else:
                params.append(Param(key, value))
        now = int(time.time() * 1000)
        # Each key/step is written once, even after interruption mid-import.
        wanted = {key: [(0, value)] for key, value in entry["metrics"].items()}
        for key in entry["history"][0].keys() - {"epoch"}:
            wanted[key] = [(row["epoch"], row[key]) for row in entry["history"]]
        metrics = []
        for key, points in wanted.items():
            old = client.get_metric_history(run_id, key)
            if len({m.step for m in old}) != len(old):
                raise ValueError(f"Duplicate partial history for {key}")
            expected = dict(points)
            for metric in old:
                _same(expected.get(metric.step), metric.value, f"Conflicting partial metric {key}")
            steps = {m.step for m in old}
            metrics.extend(Metric(key, value, now, step) for step, value in points if step not in steps)
        client.log_batch(run_id, params=params)
        for start in range(0, len(metrics), 500):
            client.log_batch(run_id, metrics=metrics[start:start+500])
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp)
            for source, digest in entry["source_sha256"].items():
                source_path = Path(root) / source
                _same(sha256(source_path), digest, f"Source changed during import: {source}")
                remote = artifact_path(source)
                # Preserve any artifact from an interrupted import; verify before reusing.
                found = client.list_artifacts(run_id, str(Path(remote).parent).replace("\\", "/"))
                if any(item.path == remote for item in found):
                    _same(sha256(_download(client, run_id, remote, target)), digest, "Partial artifact changed")
                else:
                    client.log_artifact(run_id, str(source_path), remote.rsplit("/", 1)[0])
            client.log_dict(run_id, entry, "historical_evidence.json")
            client.log_dict(run_id, {"limitations": catalog["limitations"], "comparison": catalog["comparison"]},
                            "scientific_context.json")
        client.set_terminated(run_id, "FINISHED")
        client.set_tag(run_id, "import_complete", "true")
        _verify_entry(client, client.get_run(run_id), entry)
        ids[code] = run_id
    return {"runs": ids, "catalog": catalog}


def registry_config():
    # Import only stdlib configuration, never application startup or an ONNX session.
    from src.api.config import Settings
    settings = Settings()
    return {"model_version": "B2", "classes": dict(enumerate(CLASSES)),
            "imgsz": 640, "batch": 1, "precision": "FP32", "dynamic": False,
            "input": "RGB float32 NCHW /255, letterbox 640 pad114; EXIF orientation applied",
            "resize": "NumPy half-pixel bilinear; rounded dimensions; actual x/y gains on inverse transform",
            "output": "[1,8,8400] cxcywh pixels + four class scores; no embedded NMS",
            "confidence_threshold": settings.confidence_threshold,
            "nms_iou_threshold": settings.nms_iou_threshold,
            "max_detections": settings.max_detections,
            "nms": "class-aware deterministic; boxes clipped to original image",
            "onnx_intra_op_threads": settings.onnx_intra_op_threads,
            "runtime": "CPUExecutionProvider", "parity_test": "not_yet_performed",
            "source_checkpoint_sha256": B2_SHA, "onnx_sha256": ONNX_SHA}


def register_b2(uri, b2_run_id, root=ROOT):
    import mlflow.onnx
    import numpy as np
    import onnx
    from mlflow.models import ModelSignature
    from mlflow.types import Schema, TensorSpec
    from mlflow.exceptions import MlflowException
    client = client_for(uri)
    run = client.get_run(b2_run_id)
    _same(run.data.tags.get("roadguard.experiment"), "B2", "Registry parent must be imported B2")
    model = Path(root) / "artifacts/roadguard_B2_onnx/B2_best.onnx"
    sidecar = model.with_name("B2_ONNX_provenance.json")
    provenance = read_json(sidecar)
    _same(sha256(model), ONNX_SHA, "Original ONNX SHA mismatch")
    _same(provenance["onnx_sha256"], ONNX_SHA, "Provenance ONNX mismatch")
    _same(provenance["source_checkpoint_sha256"], B2_SHA, "Provenance checkpoint mismatch")
    _same(provenance["classes"], list(CLASSES), "Provenance classes mismatch")
    config = registry_config()
    config_digest = fingerprint(config)
    try:
        client.get_registered_model(MODEL_NAME)
    except MlflowException as exc:
        if exc.error_code != "RESOURCE_DOES_NOT_EXIST":
            raise
        client.create_registered_model(MODEL_NAME, description="RoadGuard experimental detector. B2 champion; OOD robustness not validated.")
    versions = list(client.search_model_versions(f"name = '{MODEL_NAME}'"))
    matches = [v for v in versions if v.tags.get("onnx_sha256") == ONNX_SHA]
    if len(matches) > 1:
        raise ValueError("Duplicate ONNX registry versions require review")
    if matches:
        version = matches[0]
        _same(version.run_id, b2_run_id, "Registry parent run mismatch")
        _same(version.tags.get("inference_config_fingerprint"), config_digest, "Registry inference config changed")
    else:
        if versions:
            raise ValueError("Registry already contains another model; manual review required")
        with tempfile.TemporaryDirectory() as temp:
            temp_path = Path(temp)
            config_path = temp_path / "inference_config.json"
            config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
            graph = onnx.load(str(model))
            onnx.checker.check_model(graph)
            path = temp_path / "onnx_model"
            mlflow.onnx.save_model(
                graph, str(path), save_as_external_data=False,
                signature=ModelSignature(inputs=Schema([TensorSpec(np.dtype("float32"), (1, 3, 640, 640), "images")]),
                                         outputs=Schema([TensorSpec(np.dtype("float32"), (1, 8, 8400), "output0")])),
                pip_requirements=["onnx==1.23.2", "onnxruntime==1.32.0", "numpy==2.5.5"],
                onnx_execution_providers=["CPUExecutionProvider"],
                metadata={"experiment": "B2", "onnx_sha256": ONNX_SHA, "classes": list(CLASSES)},
                extra_files=[str(sidecar), str(config_path)],
            )
            _same(sha256(path / "model.onnx"), ONNX_SHA, "ONNX flavor serialization changed original bytes")
            client.log_artifacts(b2_run_id, str(path), "onnx_model")
        version = client.create_model_version(
            MODEL_NAME, source=run.info.artifact_uri.rstrip("/") + "/onnx_model", run_id=b2_run_id,
            tags={"experiment": "B2", "onnx_sha256": ONNX_SHA, "checkpoint_sha256": B2_SHA,
                  "provenance_sha256": sha256(sidecar), "inference_config_fingerprint": config_digest,
                  "historical_import": "true", "ood_robustness": "not_validated"},
            description="B2 FP32 ONNX 640. Experimental prototype only. Native ONNX flavor; preprocessing/NMS implemented by API.")
    aliases = client.get_registered_model(MODEL_NAME).aliases
    if "champion" in aliases and str(aliases["champion"]) != str(version.version):
        raise ValueError("Existing champion differs: preserved, human promotion required")
    if "champion" not in aliases:
        client.set_registered_model_alias(MODEL_NAME, "champion", version.version)
    return {"name": MODEL_NAME, "version": str(version.version), "alias": "champion", "run_id": b2_run_id}


def verify(uri, root=ROOT):
    """Read back every scalar, every epoch and every source artifact, plus champion."""
    import mlflow
    from mlflow.entities import ViewType
    from mlflow.models import Model
    client = client_for(uri)
    catalog = build_catalog(root)
    experiment = client.get_experiment_by_name(EXPERIMENT)
    if experiment is None:
        raise ValueError("Historical experiment missing")
    runs = client.search_runs([experiment.experiment_id], run_view_type=ViewType.ALL, max_results=1000)
    for run in runs:
        if run.data.tags.get("roadguard.experiment") not in {"B0", "B1", "B2", "B3"}:
            _same(run.data.tags.get("roadguard.experiment"), "B4", "Unexpected historical run")
            _same(run.data.tags.get("historical_import"), "true", "Unexpected non-historical B4")
    runs = [r for r in runs if r.data.tags.get("roadguard.experiment") in {"B0", "B1", "B2", "B3"}]
    _same(len(runs), 4, "Expected exactly four historical runs including deleted entries")
    ids = {}
    for code, entry in catalog["experiments"].items():
        matches = [r for r in runs if r.data.tags.get("roadguard.experiment") == code]
        _same(len(matches), 1, f"Expected exactly one {code}")
        _same(matches[0].info.lifecycle_stage, "active", "Historical run deleted")
        _verify_entry(client, matches[0], entry)
        ids[code] = matches[0].info.run_id
    champion = client.get_model_version_by_alias(MODEL_NAME, "champion")
    _same(champion.run_id, ids["B2"], "Champion must reference imported B2")
    _same(champion.tags.get("onnx_sha256"), ONNX_SHA, "Registry SHA tag mismatch")
    original_provenance = Path(root) / "artifacts/roadguard_B2_onnx/B2_ONNX_provenance.json"
    _same(champion.tags.get("provenance_sha256"), sha256(original_provenance), "Registry provenance tag mismatch")
    with tempfile.TemporaryDirectory() as temp:
        downloaded = Path(mlflow.artifacts.download_artifacts(
            artifact_uri=f"models:/{MODEL_NAME}@champion", dst_path=temp, tracking_uri=uri, registry_uri=uri))
        flavor = Model.load(str(downloaded / "MLmodel")).flavors["onnx"]
        _same(sha256(downloaded / flavor["data"]), ONNX_SHA, "Downloaded champion ONNX changed")
        _same(sha256(downloaded / "extra_files/B2_ONNX_provenance.json"), sha256(original_provenance), "Downloaded provenance mismatch")
        _same(read_json(downloaded / "extra_files/inference_config.json"),
              json.loads(json.dumps(registry_config())), "Downloaded inference config mismatch")
    return {"verified": True, "mlflow_version": mlflow.__version__, "tracking_uri": uri,
            "runs": ids, "epochs_per_run": {k: len(v["history"]) for k, v in catalog["experiments"].items()},
            "all_source_artifact_sha256_verified": True, "all_metrics_and_histories_verified": True,
            "registry": {"name": MODEL_NAME, "champion_version": champion.version, "champion": "B2",
                         "run_id": champion.run_id, "onnx_sha256": ONNX_SHA, "download_verified": True,
                         "native_flavor": "onnx", "versions": len(list(client.search_model_versions(f"name = '{MODEL_NAME}'")))},
            "comparison": catalog["comparison"], "limitations": catalog["limitations"]}
