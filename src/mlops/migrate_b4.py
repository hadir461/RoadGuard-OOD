"""Copy B4 with exact evidence, verify, then soft-delete its separate original.

No SQL updates, Registry writes or permanent artifact deletion. One importer at a time.
"""

from collections import Counter
from pathlib import Path
import tempfile
from urllib.parse import urlparse
from urllib.request import url2pathname

from . import b4_history as b4
from .history import ROOT, fingerprint, sha256
from .tracking import _download, _same, _verify_entry, client_for


def snapshot_run(client, run_id, target, downloaded=None):
    """All artifact bytes, params, tags and metric points including timestamps."""
    run = client.get_run(run_id)
    payload = run.to_dictionary()
    for key in ("inputs", "outputs"):
        if any(payload.get(key, {}).values()):
            raise ValueError(f"Associated {key} need explicit migration; source preserved")
    artifacts = {}

    def visit(path=None):
        for item in client.list_artifacts(run_id, path):
            if item.is_dir:
                visit(item.path)
            else:
                # Some MLflow repositories flatten a single-file download. Give each
                # artifact its own cache folder, including equal basenames in different paths.
                cache = target / fingerprint(item.path)
                cache.mkdir(parents=True, exist_ok=True)
                local = _download(client, run_id, item.path, cache)
                artifacts[item.path] = sha256(local)
                if downloaded is not None:
                    downloaded[item.path] = local

    visit()
    history = {}
    for key in run.data.metrics:
        points = []
        for metric in client.get_metric_history(run_id, key):
            point = metric.to_dictionary()
            point.pop("run_id", None)  # The destination necessarily has a new run ID.
            points.append(point)
        history[key] = sorted(points, key=lambda p: (p["step"], p["timestamp"], p["value"]))
    return {"info": {key: getattr(run.info, key) for key in
                     ("status", "start_time", "end_time", "user_id", "run_name")},
            "params": dict(run.data.params), "tags": dict(run.data.tags),
            "metrics": dict(run.data.metrics), "history": history, "artifact_sha256": artifacts}


def verify_copy(source, destination):
    """The only additional tags allowed are an explicit migration receipt."""
    tags = destination["tags"]
    for key, value in source["tags"].items():
        _same(tags.get(key), value, f"Copied tag differs: {key}")
    extra = set(tags) - set(source["tags"])
    if extra - {"migration.source_run_id", "migration.source_experiment_id", "migration.verified"}:
        raise ValueError("Unexpected additional migration tags")
    for key in source.keys() - {"tags"}:
        _same(destination[key], source[key], f"B4 migration differs: {key}")


def copy_missing(client, source, source_run, destination_run, files):
    """Resume only missing values, preserving original metric timestamps."""
    from mlflow.entities import Metric, Param
    params = []
    for key, value in source["params"].items():
        if key in destination_run.data.params:
            _same(destination_run.data.params[key], value, "Conflicting destination parameter")
        else:
            params.append(Param(key, value))
    if set(destination_run.data.params) - set(source["params"]):
        raise ValueError("Unexpected destination parameter")
    for key, value in source["tags"].items():
        _same(destination_run.data.tags.get(key), value, f"Conflicting destination tag: {key}")
    if set(destination_run.data.metrics) - set(source["history"]):
        raise ValueError("Unexpected destination metric")
    metrics = []
    for key, expected in source["history"].items():
        old = []
        for point in client.get_metric_history(destination_run.info.run_id, key):
            d = point.to_dictionary()
            d.pop("run_id", None)
            old.append(d)
        wanted = Counter(fingerprint(p) for p in expected)
        present = Counter(fingerprint(p) for p in old)
        if present - wanted:
            raise ValueError("Conflicting or duplicate destination metric point")
        remaining = wanted - present
        for point in expected:
            digest = fingerprint(point)
            if remaining[digest]:
                metrics.append(Metric(**point))
                remaining[digest] -= 1
    if params:
        client.log_batch(destination_run.info.run_id, params=params)
    for offset in range(0, len(metrics), 500):
        client.log_batch(destination_run.info.run_id, metrics=metrics[offset:offset+500])
    for path, digest in source["artifact_sha256"].items():
        parent = path.rsplit("/", 1)[0] if "/" in path else None
        existing = client.list_artifacts(destination_run.info.run_id, parent)
        if any(item.path == path for item in existing):
            with tempfile.TemporaryDirectory() as temp:
                _same(sha256(_download(client, destination_run.info.run_id, path, Path(temp))), digest,
                      "Conflicting destination artifact")
        else:
            client.log_artifact(destination_run.info.run_id, str(files[path]), parent)
    if (destination_run.info.status != source_run.info.status
            or destination_run.info.end_time != source_run.info.end_time):
        client.set_terminated(destination_run.info.run_id, status=source_run.info.status,
                              end_time=source_run.info.end_time)


def _has_extra_storage(experiment, source_id, root, uri):
    location = urlparse(experiment.artifact_location)
    if location.scheme == "file" and not location.netloc:
        path = Path(url2pathname(location.path))
    elif location.scheme == "mlflow-artifacts" and uri.rstrip("/") == "http://127.0.0.1:5000":
        path = Path(root) / ".local/mlflow/artifacts" / experiment.experiment_id
    else:
        return True  # Unknown storage: preserve the experiment rather than guess.
    return path.exists() and any(p.name != source_id for p in path.iterdir())


def migrate_b4(uri, root=ROOT):
    from mlflow.entities import ViewType
    client = client_for(uri)
    catalog = b4.build_b4_catalog(root)
    entry = catalog["experiments"]["B4"]
    shared = client.get_experiment_by_name(b4.B4_EXPERIMENT)
    if shared is None or shared.lifecycle_stage != "active":
        raise ValueError("Active shared B0-B3 experiment missing")
    records = b4.all_b4_runs(client)
    originals = [(e, r) for e, r in records if e.name == b4.SEPARATE_B4_EXPERIMENT]
    copies = [(e, r) for e, r in records if e.name == b4.B4_EXPERIMENT]
    if len(originals) != 1 or len(copies) > 1 or len(records) != len(originals) + len(copies):
        raise ValueError("Expected one original B4 and at most one migration target; source preserved")
    old_experiment, original = originals[0]
    if original.info.status != "FINISHED" or original.data.tags.get("import_complete") != "true":
        raise ValueError("Original B4 is not a complete historical run")
    _verify_entry(client, original, entry)
    before = b4.protected_state(client)
    with tempfile.TemporaryDirectory() as temp:
        files = {}
        source = snapshot_run(client, original.info.run_id, Path(temp), files)
        receipt = {"migration.source_run_id": original.info.run_id,
                   "migration.source_experiment_id": old_experiment.experiment_id}
        if copies:
            destination = copies[0][1]
            if destination.info.lifecycle_stage != "active":
                raise ValueError("Migration destination deleted; source preserved")
            for key, value in receipt.items():
                _same(destination.data.tags.get(key), value, "Migration target identity mismatch")
        else:
            if original.info.lifecycle_stage != "active":
                raise ValueError("Original deleted before migration; source preserved")
            destination = client.create_run(shared.experiment_id, start_time=original.info.start_time,
                                            tags={**source["tags"], **receipt}, run_name=original.info.run_name)
        destination_id = destination.info.run_id
        already_verified = destination.data.tags.get("migration.verified") == "true"
        if not already_verified:
            copy_missing(client, source, original, destination, files)
        with tempfile.TemporaryDirectory() as verified_temp:
            copied = snapshot_run(client, destination_id, Path(verified_temp))
        verify_copy(source, copied)
        _verify_entry(client, client.get_run(destination_id), entry)
        # No destructive action before the exact copy AND protected state are verified.
        _same(b4.protected_state(client), before, "Protected B0-B3/Registry changed before retirement")
        if not already_verified:
            client.set_tag(destination_id, "migration.verified", "true")
        if original.info.lifecycle_stage != "deleted":
            client.delete_run(original.info.run_id)  # Reversible MLflow soft deletion only.
        old_runs = list(b4._pages(client.search_runs, experiment_ids=[old_experiment.experiment_id],
                                 run_view_type=ViewType.ALL))
        useful = (any(r.info.run_id != original.info.run_id for r in old_runs)
                  or bool(old_experiment.tags)
                  or bool(client.search_logged_models(experiment_ids=[old_experiment.experiment_id], max_results=1))
                  or _has_extra_storage(old_experiment, original.info.run_id, root, uri))
        if not useful and old_experiment.lifecycle_stage != "deleted":
            client.delete_experiment(old_experiment.experiment_id)
        _same(b4.protected_state(client), before, "Protected B0-B3/Registry changed after migration")
    active = list(b4._pages(client.search_runs, experiment_ids=[shared.experiment_id], run_view_type=ViewType.ACTIVE_ONLY))
    _same({r.data.tags.get("roadguard.experiment") for r in active}, {"B0", "B1", "B2", "B3", "B4"},
          "Expected B0-B4 together in shared experiment")
    _same(len(active), 5, "Expected exactly five shared active runs")
    verified = b4.verify_b4(uri, root, catalog)
    return {**verified, "source_run_id": original.info.run_id, "source_run_soft_deleted": True,
            "source_experiment_soft_deleted": client.get_experiment(old_experiment.experiment_id).lifecycle_stage == "deleted",
            "source_experiment_preserved_for_other_evidence": bool(useful),
            "copy_verified_before_source_deletion": True, "all_original_tags_preserved": True,
            "all_metric_timestamps_preserved": True, "all_artifact_bytes_preserved": True,
            "all_artifacts_count": len(source["artifact_sha256"]),
            "source_snapshot": source, "source_snapshot_sha256": fingerprint(source),
            "protected_state_unchanged": True, "protected_state_sha256": fingerprint(before),
            "runs": {r.data.tags["roadguard.experiment"]: r.info.run_id for r in active},
            "runs_page": uri.rstrip("/") + f"/#/experiments/{shared.experiment_id}"}
