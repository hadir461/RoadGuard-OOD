
"""RoadGuard-OOD: verified registry-driven ONNX deployment."""

import argparse
import hashlib
import json
import os
import subprocess
import tempfile

from datetime import datetime, timezone
from pathlib import Path

from mlflow.tracking import MlflowClient


ROOT = Path(__file__).resolve().parents[1]

CLIENT = MlflowClient(
    tracking_uri="http://127.0.0.1:5000"
)

REGISTRY = "RoadGuard-OOD-Detector"

API_PYTHON = ROOT / ".venv/Scripts/python.exe"

MODELS = {
    "2": {
        "name": "B5_DG",
        "run_id": "2e9fd3bcd1a1446a84855a5dfdaebfdb",
        "artifact_path": "deployment/b5_dg_onnx_v1",
        "onnx_sha256":
            "3b07ebae47fd1df0fb8d9cf5825b267d2daabb3868019548f49a40a684510d4a",
        "checkpoint_sha256":
            "d12171a48c9509c8d2e3e7f78f81322f4f8b070565b7f63a68ec6db0d0314977",
        "provenance_sha256":
            "49eb3bd240cf1c72f32b31fed2af95bbd93162236de0e9570b0fdde5080df9b7"
    },
    "3": {
        "name": "B2",
        "run_id": "3b9d9d341a4549249f03976af61a3a62",
        "artifact_path": "deployment/b2_onnx_v1",
        "onnx_sha256":
            "741b6d5de32119a7b34110948e933671e186bfb89d1d3b3bb211dff0104cefc3",
        "checkpoint_sha256":
            "ba69e6f703a7a3bf4b08019ea6870bb6c2a9ddf500f0859f8723dc5f66819731",
        "provenance_sha256":
            "23723c26b8ad44430936804d072dffba37d744b4b6fcea7acd9df294966bd239"
    }
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(
            stream, "sha256"
        ).hexdigest()


def aliases():
    return dict(
        CLIENT.get_registered_model(REGISTRY).aliases
    )


def verify_version(number):

    number = str(number)

    require(
        number in MODELS,
        f"Unapproved registry version: {number}"
    )

    expected = MODELS[number]

    version = CLIENT.get_model_version(
        REGISTRY, number
    )

    require(
        version.status == "READY",
        "Registry version not READY"
    )

    require(
        version.run_id == expected["run_id"],
        "Registry run mismatch"
    )

    require(
        version.tags.get("experiment") == expected["name"],
        "Registry model identity mismatch"
    )

    for key in (
        "onnx_sha256",
        "checkpoint_sha256",
        "provenance_sha256"
    ):
        require(
            version.tags.get(key) == expected[key],
            f"Registry tag mismatch: {key}"
        )

    run = CLIENT.get_run(version.run_id)

    require(
        run.info.experiment_id == "4",
        "Model must belong to experiment 4"
    )

    require(
        run.info.status == "FINISHED",
        "Unexpected training run status"
    )

    require(
        run.data.params["checkpoint.best.sha256"]
        == expected["checkpoint_sha256"],
        "Training checkpoint identity mismatch"
    )

    final_metrics = {
        key: value
        for key, value in run.data.metrics.items()
        if key.startswith("final_v1.")
    }

    require(
        len(final_metrics) == 292,
        "Final scientific metrics incomplete"
    )

    expected_source = (
        run.info.artifact_uri.rstrip("/")
        + "/" + expected["artifact_path"]
    )

    require(
        version.source.rstrip("/") == expected_source,
        "Registered artifact source mismatch"
    )

    return expected


def download_environment(number, destination):

    model = verify_version(number)

    destination = Path(destination)

    destination.mkdir(
        parents=True,
        exist_ok=False
    )

    downloaded = Path(
        CLIENT.download_artifacts(
            model["run_id"],
            model["artifact_path"],
            str(destination)
        )
    )

    name = model["name"]

    require(
        downloaded.is_dir(),
        "Downloaded artifact directory missing"
    )

    all_files = sorted(
        path for path in downloaded.rglob("*")
        if path.is_file()
    )

    require(
        bool(all_files),
        "Downloaded artifact directory is empty"
    )

    print(
        f"\n=== REGISTRY VERSION {number} ARTIFACTS ===",
        flush=True
    )

    for path in all_files:

        print(
            path.relative_to(downloaded).as_posix(),
            flush=True
        )

    # Identify the actual ONNX by its trusted SHA256.
    # Do not assume that historical filenames are identical.

    onnx_candidates = [
        path for path in all_files
        if path.suffix.lower() == ".onnx"
    ]

    onnx_matches = [
        path for path in onnx_candidates
        if digest(path) == model["onnx_sha256"]
    ]

    require(
        len(onnx_matches) == 1,
        (
            f"Version {number}: expected exactly one "
            "ONNX artifact matching the trusted SHA256. "
            f"Candidates: {len(onnx_candidates)}, "
            f"matches: {len(onnx_matches)}"
        )
    )

    onnx = onnx_matches[0]

    # Identify provenance by its independently trusted SHA256.

    json_candidates = [
        path for path in all_files
        if path.suffix.lower() == ".json"
    ]

    provenance_matches = [
        path for path in json_candidates
        if digest(path) == model["provenance_sha256"]
    ]

    require(
        len(provenance_matches) == 1,
        (
            f"Version {number}: expected exactly one "
            "provenance artifact matching the trusted SHA256. "
            f"Matches: {len(provenance_matches)}"
        )
    )

    provenance = provenance_matches[0]

    provenance_data = json.loads(
        provenance.read_text(encoding="utf-8-sig")
    )

    require(
        provenance_data["selected_model"] == name,
        "Provenance model identity mismatch"
    )

    require(
        provenance_data["onnx_sha256"]
        == model["onnx_sha256"],
        "Provenance ONNX identity mismatch"
    )

    require(
        provenance_data["source_checkpoint_sha256"]
        == model["checkpoint_sha256"],
        "Provenance checkpoint identity mismatch"
    )

    # Recheck both artifact hashes before configuration.

    require(
        digest(onnx) == model["onnx_sha256"],
        "Downloaded ONNX SHA256 mismatch"
    )

    require(
        digest(provenance) == model["provenance_sha256"],
        "Downloaded provenance SHA256 mismatch"
    )

    env = os.environ.copy()

    env.update({
        "MODEL_VERSION": name,
        "MODEL_PATH": str(onnx.resolve()),
        "MODEL_PROVENANCE_PATH": str(provenance.resolve()),
        "MODEL_SHA256": model["onnx_sha256"],
        "MODEL_SOURCE_CHECKPOINT_SHA256":
            model["checkpoint_sha256"],
        "CONFIDENCE_THRESHOLD": "0.25",
        "NMS_IOU_THRESHOLD": "0.7",
        "MAX_DETECTIONS": "300",
        "ONNX_INTRA_OP_THREADS": "1"
    })

    print(
        f"Verified ONNX filename: {onnx.name}",
        flush=True
    )

    print(
        f"Verified provenance filename: {provenance.name}",
        flush=True
    )

    print(
        f"PASS : downloaded registry version {number}"
        f" -> {name}, SHA256 verified.",
        flush=True
    )

    return env



def resolve_alias(alias):

    version = CLIENT.get_model_version_by_alias(
        REGISTRY, alias
    )

    return str(version.version)


SMOKE = r"""
import hashlib
import json
import os

from io import BytesIO
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from src.api.main import app
from src.api.schemas import PredictionResponse

name = os.environ["MODEL_VERSION"]
expected_sha = os.environ["MODEL_SHA256"]

image = Path(
    "data/processed/roadguard_v1/images/val/"
    "India__India_007789__8c35d4f88528.jpg"
)

content = image.read_bytes()

assert hashlib.sha256(content).hexdigest() == (
    "25f7931ade8e600ca6c6063552e147b674a4a8c8e5a4ac836c84a5df394e4add"
)

files = {
    "file": (image.name, content, "image/jpeg")
}

with TestClient(app) as client:

    health = client.get("/health")
    metadata = client.get("/model/metadata")

    prediction = client.post(
        "/predict", files=files
    )

    visualization = client.post(
        "/predict/visualize", files=files
    )

    status = {
        "health": health.status_code,
        "metadata": metadata.status_code,
        "prediction": prediction.status_code,
        "visualization": visualization.status_code
    }

    assert all(v == 200 for v in status.values())

    assert health.json()["model_ready"] is True
    assert health.json()["model_version"] == name

    details = metadata.json()

    assert details["ready"] is True
    assert details["model_version"] == name
    assert details["backend"] == "onnxruntime"
    assert details["artifact_sha256"] == expected_sha

    result = PredictionResponse.model_validate(
        prediction.json()
    )

    assert result.model_version == name
    assert result.backend == "onnxruntime"

    assert visualization.headers[
        "x-model-version"
    ] == name

    assert visualization.headers[
        "x-inference-backend"
    ] == "onnxruntime"

    assert int(
        visualization.headers["x-detection-count"]
    ) == len(result.detections)

    with Image.open(
        BytesIO(visualization.content)
    ) as rendered:

        assert rendered.format == "PNG"
        assert rendered.size == (
            result.image.width,
            result.image.height
        )

    assert image.read_bytes() == content

    print(json.dumps({
        "model": name,
        "backend": result.backend,
        "onnx_sha256": expected_sha,
        "status_codes": status,
        "detections": len(result.detections),
        "observed_pipeline_ms": result.inference_ms,
        "passed": True
    }))
"""


def smoke_test(env):

    result = subprocess.run(
        [str(API_PYTHON), "-c", SMOKE],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True
    )

    if result.returncode != 0:

        print(result.stdout)
        print(result.stderr)

        raise RuntimeError(
            "Real API inference validation failed"
        )

    report = json.loads(
        result.stdout.strip().splitlines()[-1]
    )

    require(
        report["passed"] is True,
        "Smoke test failed"
    )

    print(json.dumps(report, indent=2))

    return report


def set_alias(alias, number):

    CLIENT.set_registered_model_alias(
        REGISTRY, alias, str(number)
    )

    require(
        resolve_alias(alias) == str(number),
        f"Alias assignment failed: {alias}"
    )


def restore_aliases(previous):

    current = aliases()

    for alias in (
        "champion",
        "challenger",
        "rollback"
    ):

        if alias in previous:

            set_alias(alias, previous[alias])

        elif alias in current:

            CLIENT.delete_registered_model_alias(
                REGISTRY, alias
            )

    require(
        aliases() == previous,
        "Alias restoration incomplete"
    )


def promote():

    before = aliases()

    require(
        before == {
            "champion": "1",
            "challenger": "2"
        },
        f"Unexpected initial aliases: {before}"
    )

    runs_before = CLIENT.search_runs(
        ["4"], max_results=100
    )

    require(
        len(runs_before) == 7,
        "Unexpected experiment inventory"
    )

    results = {}

    stamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%dT%H%M%S_%fZ")

    report_dir = (
        ROOT / "reports/application"
        / "registry_promotion_v2" / stamp
    )

    report_dir.mkdir(
        parents=True,
        exist_ok=False
    )

    with (
        report_dir / "aliases_before.json"
    ).open("x", encoding="utf-8") as stream:

        json.dump(before, stream, indent=2)

    with tempfile.TemporaryDirectory() as temp:

        temp = Path(temp)

        print("\n=== PRE-PROMOTION VALIDATION ===")

        environments = {
            number: download_environment(
                number, temp / number
            )
            for number in ("2", "3")
        }

        results["b2_preflight"] = smoke_test(
            environments["3"]
        )

        results["b5_dg_preflight"] = smoke_test(
            environments["2"]
        )

        try:

            print("\n=== OFFICIAL B5 DG PROMOTION ===")

            set_alias("rollback", "3")
            set_alias("champion", "2")

            number = resolve_alias("champion")

            require(
                number == "2",
                "Incorrect promoted version"
            )

            results["b5_dg_promoted"] = smoke_test(
                environments[number]
            )

            print("\n=== REAL B2 ROLLBACK TEST ===")

            rollback = resolve_alias("rollback")

            require(
                rollback == "3",
                "Incorrect rollback version"
            )

            set_alias("champion", rollback)

            number = resolve_alias("champion")

            require(
                number == "3",
                "Rollback did not select B2"
            )

            results["b2_rollback"] = smoke_test(
                environments[number]
            )

            print("\n=== RESTORE FINAL B5 DG CHAMPION ===")

            set_alias("champion", "2")

            number = resolve_alias("champion")

            require(
                number == "2",
                "Champion restoration failed"
            )

            results["b5_dg_final"] = smoke_test(
                environments[number]
            )

            CLIENT.delete_registered_model_alias(
                REGISTRY, "challenger"
            )

            after = aliases()

            require(
                after == {
                    "champion": "2",
                    "rollback": "3"
                },
                f"Incorrect final aliases: {after}"
            )

            runs_after = CLIENT.search_runs(
                ["4"], max_results=100
            )

            require(
                len(runs_after) == 7,
                "Run inventory changed"
            )

            old = {
                run.info.run_id: run
                for run in runs_before
            }

            require(
                set(old) == {
                    run.info.run_id
                    for run in runs_after
                },
                "Run identity changed"
            )

            for run in runs_after:

                previous = old[run.info.run_id]

                require(
                    run.data.metrics == previous.data.metrics
                    and run.data.params == previous.data.params
                    and run.data.tags == previous.data.tags,
                    "Historical run data changed"
                )

            historical = CLIENT.get_model_version(
                REGISTRY, "1"
            )

            require(
                historical.status == "READY"
                and historical.run_id
                == "35512ce34e7e47c9b997f623549c65c6",
                "Historical B2 version not preserved"
            )

            for number, env in environments.items():

                expected = MODELS[number]

                require(
                    digest(env["MODEL_PATH"])
                    == expected["onnx_sha256"],
                    "Downloaded ONNX model changed"
                )

                require(
                    digest(env["MODEL_PROVENANCE_PATH"])
                    == expected["provenance_sha256"],
                    "Downloaded provenance changed"
                )

            report = {
                "project": "RoadGuard-OOD",
                "created_at_utc":
                    datetime.now(timezone.utc).isoformat(),
                "experiment_id": "4",
                "registry": REGISTRY,
                "aliases_before": before,
                "aliases_after": after,
                "champion_model": "B5_DG",
                "champion_version": "2",
                "rollback_model": "B2",
                "rollback_version": "3",
                "historical_b2_version": "1",
                "promotion_verified": True,
                "rollback_verified": True,
                "champion_restored": True,
                "registry_artifacts_downloaded": True,
                "historical_runs_preserved": True,
                "live_server_restarted": False,
                "validation_method": "FastAPI TestClient",
                "tests": results,
                "retraining_executed": False
            }

            with (
                report_dir / "promotion_report.json"
            ).open("x", encoding="utf-8") as stream:

                json.dump(
                    report,
                    stream,
                    indent=2,
                    allow_nan=False
                )

        except BaseException:

            print(
                "FAIL : restoring original aliases",
                flush=True
            )

            restore_aliases(before)

            print("PASS : original aliases restored.")

            raise

    print("\n=== FINAL PROMOTION SUMMARY ===")

    print("Experiment ID : 4")
    print("Historical runs preserved : 7")
    print("Historical B2 preserved : version 1")
    print("Champion : B5_DG version 2")
    print("Rollback : B2 version 3")
    print("Final aliases :", aliases())
    print("Registry ONNX SHA256 verified : True")
    print("Official promotion verified : True")
    print("Real API rollback verified : True")
    print("B5 DG champion restored : True")
    print("Live API server restarted : False")
    print("Retraining executed : False")
    print("Evidence directory :", report_dir)

    print(
        "\nPASS : M4.1.B REGISTRY PROMOTION "
        "AND ROLLBACK COMPLETE."
    )


def serve():

    number = resolve_alias("champion")

    with tempfile.TemporaryDirectory() as temp:

        env = download_environment(
            number,
            Path(temp) / "champion"
        )

        smoke_test(env)

        require(
            resolve_alias("champion") == number,
            "Champion changed during startup"
        )

        print(
            f"Serving {env['MODEL_VERSION']} "
            f"from MLflow version {number}",
            flush=True
        )

        subprocess.run(
            [
                str(API_PYTHON),
                "-m", "uvicorn",
                "src.api.main:app",
                "--host", "127.0.0.1",
                "--port", "8000"
            ],
            cwd=ROOT,
            env=env,
            check=True
        )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "action",
        choices=["promote", "serve"]
    )

    args = parser.parse_args()

    if args.action == "promote":
        promote()

    else:
        serve()


if __name__ == "__main__":
    main()
