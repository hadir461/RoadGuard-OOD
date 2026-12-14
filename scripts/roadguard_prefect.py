"""Local Prefect orchestration: registry QA, DVC smoke and explicit retry demonstration."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile
from urllib.request import urlopen

from prefect import flow, task, get_run_logger
from prefect.cache_policies import NO_CACHE

ROOT = Path(__file__).resolve().parents[1]
DVC = ROOT / '.venv-dvc/Scripts/python.exe'
MLFLOW = ROOT / '.venv-mlflow/Scripts/python.exe'
EXPORT = ROOT / '.venv-export/Scripts/python.exe'
STAGES = ('validate_data', 'prepare_data', 'train', 'evaluate', 'export_onnx', 'validate_export')


def command(args):
    logger = get_run_logger()
    env = dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONUNBUFFERED='1')
    logger.info('Command: %s', ' '.join(map(str, args)))
    with subprocess.Popen(list(map(str, args)), cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace') as p:
        for line in p.stdout:
            if line.strip(): logger.info(line.rstrip())
        rc = p.wait()
    if rc: raise RuntimeError(f'Command failed with exit code {rc}')


@task(name='Verify MLflow and both registered ONNX models', retries=1, retry_delay_seconds=5, cache_policy=NO_CACHE)
def registry_check():
    command([MLFLOW, '-B', ROOT/'scripts/roadguard_registry.py', 'verify'])


@task(name='Check local B0 and training environment', cache_policy=NO_CACHE)
def training_preflight():
    if not (ROOT/'data/processed/roadguard_b0_5k').is_dir():
        raise RuntimeError('B0 absent: complete dvc pull first')
    if not EXPORT.is_file(): raise RuntimeError('Missing .venv-export; install training dependencies first')
    command([EXPORT, '-B', '-c', 'import torch, ultralytics, onnx, onnxruntime; print(torch.__version__)'])
    command([DVC, '-m', 'dvc', 'status', 'data/processed/roadguard_b0_5k.dvc'])


@task(name='DVC stage', task_run_name='DVC-{stage}', retries=1, retry_delay_seconds=5, cache_policy=NO_CACHE)
def dvc_stage(stage):
    if stage not in STAGES: raise ValueError('Unapproved stage')
    # DVC owns dependencies, output integrity and run-cache; no --force or promotion.
    command([DVC, '-m', 'dvc', 'repro', '--single-item', stage])


@task(name='Verify smoke outputs', cache_policy=NO_CACHE)
def verify_outputs():
    files = ('data_validation.json', 'training/weights/best.pt', 'training/train_report.json', 'evaluation/metrics.json', 'export/model.onnx', 'export/export_report.json')
    for name in files:
        if not (ROOT/'pipeline_runs/smoke'/name).is_file(): raise RuntimeError(f'Missing output: {name}')
    command([DVC, '-m', 'dvc', 'status', 'validate_export'])
    get_run_logger().info('SMOKE OUTPUTS PRESENT; no scientific model promotion')


@task(name='Controlled transient failure (demo only)', retries=1, retry_delay_seconds=3, cache_policy=NO_CACHE)
def retry_demo(marker):
    path = Path(marker)
    if not path.exists():
        path.touch(exist_ok=False)
        raise RuntimeError('Intentional first-attempt failure for retry demonstration; no data changed')
    get_run_logger().info('RETRY DEMO PASS: second attempt succeeded')


@flow(name='RoadGuard-Registry-QA', log_prints=True)
def registry_flow():
    registry_check()


@flow(name='RoadGuard-DVC-Smoke', log_prints=True)
def smoke_flow():
    training_preflight()
    for stage in STAGES:
        dvc_stage(stage)
    verify_outputs()


@flow(name='RoadGuard-Retry-Demo', log_prints=True)
def demo_flow():
    with tempfile.TemporaryDirectory() as tmp:
        retry_demo(str(Path(tmp)/'attempt'))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=('registry','smoke','retry-demo'))
    args = p.parse_args()
    if os.environ.get('PREFECT_API_URL','').rstrip('/') != 'http://127.0.0.1:4200/api':
        raise RuntimeError('Set PREFECT_API_URL to http://127.0.0.1:4200/api')
    with urlopen('http://127.0.0.1:4200/api/health', timeout=5) as response:
        if response.status != 200: raise RuntimeError('Prefect server not healthy')
    {'registry':registry_flow, 'smoke':smoke_flow, 'retry-demo':demo_flow}[args.mode]()
