from pathlib import Path
import json
import os
import subprocess
import yaml

from prefect import flow, task
from prefect.cache_policies import NO_CACHE

ROOT = Path(__file__).resolve().parents[1]
DVC = ROOT / ".venv-dvc/Scripts/python.exe"
EXPORT = ROOT / ".venv-export/Scripts/python.exe"

STAGES = (
    "validate_data",
    "prepare_data",
    "train",
    "evaluate",
    "export_onnx",
    "validate_export",
)

OUTPUTS = {
    "validate_data": "data_validation.json",
    "prepare_data": "dataset",
    "train": "training/weights/best.pt",
    "evaluate": "evaluation/metrics.json",
    "export_onnx": "export/model.onnx",
    "validate_export": "export_validation",
}

SMOKE = ROOT / "pipeline_runs/smoke"


@task(
    task_run_name="{stage}",
    retries=0,
    log_prints=True,
    cache_policy=NO_CACHE,
    persist_result=False,
)
def run_stage(stage):
    if stage not in STAGES:
        raise ValueError("Unknown stage")

    command = [
        str(DVC),
        "-B",
        "-m",
        "dvc",
        "repro",
        "--single-item",
        "--no-run-cache",
        stage,
    ]

    print("STAGE:", stage)
    print("COMMAND:", subprocess.list2cmdline(command))

    with subprocess.Popen(
        command,
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=os.environ.copy(),
    ) as process:

        for line in process.stdout:
            line = line.rstrip()
            if line:
                print(line)

        code = process.wait()

    if code != 0:
        raise RuntimeError(
            f"DVC stage {stage} failed: exit {code}"
        )

    output = SMOKE / OUTPUTS[stage]

    if not output.exists():
        raise RuntimeError(f"Missing output: {output}")

    print(f"STAGE PASS: {stage}")
    return stage


@flow(
    name="RoadGuard-Training-Smoke",
    log_prints=True,
    retries=0,
)
def training_smoke():

    for interpreter in (DVC, EXPORT):
        if not interpreter.is_file():
            raise RuntimeError(
                f"Missing interpreter: {interpreter}"
            )

    params = yaml.safe_load(
        (ROOT / "params.yaml").read_text(encoding="utf-8")
    )

    if (
        params["pipeline"]["profile"] != "smoke"
        or params["pipeline"]["output_dir"] != "pipeline_runs/smoke"
        or params["pipeline"]["promote_model"] is not False
        or params["pipeline"]["scientific_comparison"] is not False
        or params["train"]["epochs"] != 1
        or params["train"]["device"] != "cpu"
        or params["train"]["pretrained"] is not False
        or params["data"]["train_images"] != 32
        or params["data"]["val_images"] != 16
    ):
        raise RuntimeError("Unexpected smoke configuration")

    status = subprocess.check_output(
        [
            str(DVC), "-m", "dvc", "status", "--json",
            "data/processed/roadguard_b0_5k.dvc"
        ],
        cwd=ROOT,
        text=True,
        encoding="utf-8",
    )

    if json.loads(status):
        raise RuntimeError("B0 dataset is not DVC-clean")

    print("B0 DVC STATUS: PASS")

    previous = None

    for stage in STAGES:
        future = run_stage.submit(
            stage,
            wait_for=[previous] if previous is not None else [],
        )

        future.result()
        previous = future

    status = subprocess.check_output(
        [
            str(DVC), "-m", "dvc", "status", "--json",
            *STAGES
        ],
        cwd=ROOT,
        text=True,
        encoding="utf-8",
    )

    if json.loads(status):
        raise RuntimeError(
            f"Smoke pipeline not DVC-clean: {status}"
        )

    print("ALL SIX DVC STAGES: PASS")
    print("MODEL PROMOTION: DISABLED")
    print("ROADGUARD TRAINING SMOKE: PASS")


if __name__ == "__main__":
    training_smoke()
