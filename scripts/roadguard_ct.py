"""RoadGuard on-demand smoke CT. No scientific training or model promotion."""
from pathlib import Path
import argparse
import json
import os
import shutil
import subprocess
import sys
from contextlib import contextmanager
from urllib.request import urlopen

from prefect import flow, task, get_run_logger
from prefect.context import get_run_context

ROOT = Path(__file__).resolve().parents[1]
DVC = ROOT / '.venv-dvc/Scripts/python.exe'
MLFLOW = ROOT / '.venv-mlflow/Scripts/python.exe'
PUBLISH = ROOT / 'scripts/publish_smoke_mlflow.py'
STAGES = ('validate_data', 'prepare_data', 'train', 'evaluate',
          'export_onnx', 'validate_export')
DATA = 'data/processed/roadguard_b0_5k.dvc'
DVC_CMD = [str(DVC), '-B', '-m', 'dvc']


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def capture(command):
    result = subprocess.run(command, cwd=ROOT, capture_output=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(f'Command failed ({result.returncode}): '
                           + result.stderr.decode('utf-8', errors='replace')[-4000:])
    return result.stdout


def stream(command):
    logger = get_run_logger()
    logger.info('COMMAND: %s', subprocess.list2cmdline(command))
    env = dict(os.environ, PYTHONUTF8='1', PYTHONUNBUFFERED='1')
    with subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, encoding='utf-8',
                          errors='replace', env=env, bufsize=1) as proc:
        try:
            for line in proc.stdout:
                logger.info('%s', line.rstrip())
            code = proc.wait()
        except BaseException:
            # Do not silently leave the immediate child running on interruption.
            if proc.poll() is None:
                proc.terminate()
                proc.wait()
            raise
    require(code == 0, f'Command failed with exit code {code}')


def clean_status(*targets):
    status = json.loads(capture(DVC_CMD + ['status', '--json', *targets]))
    require(status == {}, f'DVC status not clean: {status}')


@contextmanager
def local_lock():
    # Windows advisory lock: released by the OS even if this process exits.
    import msvcrt
    path = ROOT / '.local/roadguard_ct.lock'
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as handle:
        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            handle.write(b'0')
            handle.flush()
        handle.seek(0)
        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise RuntimeError('Another CT workflow holds the local lock') from exc
        try:
            yield
        finally:
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)


@task(name='CT preflight', retries=0)
def preflight():
    logger = get_run_logger()
    for path in (DVC, MLFLOW, PUBLISH, ROOT / '.venv-export/Scripts/python.exe'):
        require(path.is_file(), f'Missing prerequisite: {path}')
    require(shutil.disk_usage(ROOT).free >= 5 * 1024**3,
            'Less than 5 GiB of free disk space')
    for name in ('params.yaml', 'dvc.yaml'):
        actual = (ROOT / name).read_bytes().replace(b'\r\n', b'\n')
        expected = capture(['git', 'show', f'HEAD:{name}']).replace(b'\r\n', b'\n')
        require(actual == expected, f'{name} differs from Git HEAD; refusing training')
    # Check the exact smoke scope using the DVC interpreter's installed PyYAML.
    check_params = """import yaml
from pathlib import Path
p=yaml.safe_load(Path('params.yaml').read_text(encoding='utf-8'))
assert p['pipeline']=={'profile':'smoke','output_dir':'pipeline_runs/smoke','scientific_comparison':False,'promote_model':False}
assert p['data']['source']=='data/processed/roadguard_b0_5k'
assert (p['data']['train_images'],p['data']['val_images'],p['data']['seed'])==(32,16,42)
assert p['train']['epochs']==1 and p['train']['device']=='cpu' and p['train']['pretrained'] is False
assert p['train']['architecture']=='yolo11n.yaml'
"""
    capture([str(DVC), '-B', '-c', check_params])
    clean_status(DATA)
    with urlopen('http://127.0.0.1:5000/health', timeout=10) as response:
        require(response.status == 200, 'MLflow unavailable')
    check_aliases = """from mlflow import MlflowClient
c=MlflowClient(tracking_uri='http://127.0.0.1:5000')
assert {a:str(c.get_model_version_by_alias('RoadGuard-OOD-Detector',a).version) for a in ('champion','rollback')}=={'champion':'2','rollback':'1'}
"""
    capture([str(MLFLOW), '-B', '-c', check_aliases])
    logger.info('CT PREFLIGHT: PASS')


def execute_stage(stage):
    require(stage in STAGES, 'Unknown stage')
    stream(DVC_CMD + ['repro', '--single-item', '--no-run-cache', '--force', stage])
    get_run_logger().info('CT STAGE PASS: %s', stage)


@task(name='Publish verified smoke to MLflow', retries=0)
def publish(flow_id):
    clean_status(*STAGES)
    stream([str(MLFLOW), '-B', str(PUBLISH), '--flow-run-id', flow_id])
    get_run_logger().info('CT MLFLOW PUBLICATION: PASS')


@flow(name='RoadGuard-CT-Smoke', retries=0)
def continuous_training():
    logger = get_run_logger()
    flow_id = str(get_run_context().flow_run.id)
    with local_lock():
        preflight()
        for stage in STAGES:
            task(name=stage, retries=0)(execute_stage)(stage)
        publish(flow_id)
    logger.info('ROADGUARD CT SMOKE: PASS | flow=%s', flow_id)
    logger.info('MODEL PROMOTION: DISABLED')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['serve', 'run'])
    args = parser.parse_args()
    require(os.environ.get('PREFECT_API_URL') == 'http://127.0.0.1:4200/api',
            'Set PREFECT_API_URL to the local RoadGuard server')
    if args.mode == 'serve':
        continuous_training.serve(name='smoke-on-demand', limit=1,
                                  description='CPU smoke training, DVC and MLflow; no promotion')
    else:
        continuous_training()
