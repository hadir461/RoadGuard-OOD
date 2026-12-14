from pathlib import Path
import argparse
import hashlib
import json
import math
import subprocess
import tempfile

import mlflow
import yaml
from mlflow import MlflowClient

ROOT = Path(__file__).resolve().parents[1]
SMOKE = ROOT / "pipeline_runs/smoke"

TRACKING_URI = "http://127.0.0.1:5000"
EXPERIMENT = "RoadGuard-DVC-Smoke"
REGISTRY = "RoadGuard-OOD-Detector"


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_json(name):
    return json.loads(
        (SMOKE / name).read_text(encoding="utf-8")
    )


def main(flow_run_id):
    params = yaml.safe_load(
        (ROOT / "params.yaml").read_text(encoding="utf-8")
    )

    train = read_json("training/train_report.json")
    evaluation = read_json("evaluation/evaluation_report.json")
    metrics = read_json("evaluation/metrics.json")
    export = read_json("export/export_report.json")
    validation = read_json(
        "export_validation/validation_report.json"
    )

    require(
        train["training_executed"] is True
        and train["epochs_completed"] == 1,
        "Invalid training evidence"
    )

    require(
        evaluation["evaluation_executed"] is True
        and evaluation["metrics"] == metrics,
        "Invalid evaluation evidence"
    )

    require(
        export["export_executed"] is True
        and validation["validation_executed"] is True
        and validation["passed"] is True,
        "ONNX validation failed"
    )

    for report in (train, evaluation, export, validation):
        require(
            report["status"] == "completed"
            and report["profile"] == "smoke"
            and report["promote_model"] is False
            and report["scientific_comparison"] is False,
            "Unexpected report scope"
        )

    require(
        params["pipeline"]["promote_model"] is False
        and params["pipeline"]["scientific_comparison"] is False,
        "Unexpected promotion configuration"
    )

    checkpoint = SMOKE / "training/weights/best.pt"
    onnx = SMOKE / "export/model.onnx"

    require(
        sha(checkpoint)
        == train["artifacts"]["weights/best.pt"]["sha256"],
        "Checkpoint SHA mismatch"
    )

    require(
        sha(onnx) == export["onnx"]["sha256"]
        == validation["onnx"]["sha256"],
        "ONNX SHA mismatch"
    )

    keys = (
        "map50_95", "map50", "map75",
        "precision", "recall"
    )

    numeric = {key: float(metrics[key]) for key in keys}

    require(
        all(math.isfinite(v) and 0 <= v <= 1
            for v in numeric.values()),
        "Invalid metrics"
    )

    print("TRAINING AND ARTIFACT AUDIT: PASS")

    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient()

    def aliases():
        return {
            name: str(client.get_model_version_by_alias(
                REGISTRY, name
            ).version)
            for name in ("champion", "rollback")
        }

    before = aliases()

    require(
        before == {"champion": "2", "rollback": "1"},
        "Unexpected registry aliases"
    )

    experiment = mlflow.set_experiment(EXPERIMENT)

    existing = client.search_runs(
        [experiment.experiment_id],
        filter_string=(
            f"tags.`roadguard.prefect_flow_run_id` = "
            f"'{flow_run_id}'"
        )
    )

    lock_hash = sha(ROOT / "dvc.lock")

    files = [
        "data_validation.json",
        "training/train_report.json",
        "training/results.csv",
        "training/weights/best.pt",
        "evaluation/metrics.json",
        "evaluation/evaluation_report.json",
        "export/model.onnx",
        "export/export_report.json",
        "export_validation/validation_report.json",
    ]

    for name in files:
        require((SMOKE / name).is_file(),
                f"Missing artifact: {name}")

    if existing:
        require(len(existing) == 1,
                "Duplicate MLflow runs")

        run = existing[0]

        require(
            run.info.status == "FINISHED"
            and run.data.tags.get(
                "roadguard.publication_complete"
            ) == "true"
            and run.data.tags.get(
                "roadguard.dvc_lock_sha256"
            ) == lock_hash,
            "Existing run requires inspection"
        )

        run_id = run.info.run_id
        print("EXISTING RUN: REUSED")

    else:
        with mlflow.start_run(
            run_name="YOLO11n_DVC_smoke_seed42"
        ) as run:

            run_id = run.info.run_id

            mlflow.set_tags({
                "roadguard.profile": "smoke",
                "roadguard.historical_import": "false",
                "roadguard.retraining_executed": "true",
                "roadguard.scientific_comparison": "false",
                "roadguard.promote_model": "false",
                "roadguard.prefect_flow_run_id": flow_run_id,
                "roadguard.dvc_lock_sha256": lock_hash,
                "roadguard.checkpoint_sha256": sha(checkpoint),
                "roadguard.onnx_sha256": sha(onnx),
                "roadguard.git_base_commit":
                    subprocess.check_output(
                        ["git", "rev-parse", "HEAD"],
                        cwd=ROOT,
                        text=True
                    ).strip(),
            })

            for section, values in params.items():
                for key, value in values.items():
                    mlflow.log_param(
                        f"{section}.{key}",
                        str(value)
                    )

            mlflow.log_metrics(numeric)

            for name in files:
                relative = Path(name)

                mlflow.log_artifact(
                    str(SMOKE / relative),
                    artifact_path=(
                        "smoke/" + relative.parent.as_posix()
                        if relative.parent != Path(".")
                        else "smoke"
                    )
                )

            for name in (
                "params.yaml", "dvc.yaml", "dvc.lock"
            ):
                mlflow.log_artifact(
                    str(ROOT / name),
                    artifact_path="pipeline"
                )

            mlflow.set_tag(
                "roadguard.publication_complete", "true"
            )

    stored = client.get_run(run_id)

    require(
        stored.info.status == "FINISHED",
        "MLflow run not finished"
    )

    for key, value in numeric.items():
        require(
            stored.data.metrics[key] == value,
            f"Stored metric mismatch: {key}"
        )

    with tempfile.TemporaryDirectory() as folder:
        for name in (
            "training/weights/best.pt",
            "export/model.onnx"
        ):
            downloaded = client.download_artifacts(
                run_id, "smoke/" + name, folder
            )

            require(
                sha(Path(downloaded)) == sha(SMOKE / name),
                f"MLflow artifact mismatch: {name}"
            )

    require(aliases() == before,
            "Registry aliases changed")

    print("MLFLOW METRICS: PASS")
    print("MLFLOW ARTIFACT INTEGRITY: PASS")
    print("REGISTRY UNCHANGED:", before)
    print("MODEL PROMOTION: DISABLED")
    print("MLFLOW SMOKE PUBLICATION: PASS")

    print(
        f"Run URL: {TRACKING_URI}/#/experiments/"
        f"{experiment.experiment_id}/runs/{run_id}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--flow-run-id", required=True)
    args = parser.parse_args()
    main(args.flow_run_id)
