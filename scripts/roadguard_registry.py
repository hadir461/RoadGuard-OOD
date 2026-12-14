"""Resolve verified registry artifacts and exercise or serve the real RoadGuard API.
Run with .venv-mlflow; API is isolated in .venv. No registry mutations.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = 'RoadGuard-OOD-Detector'
URI = 'http://127.0.0.1:5000'
EXPECTED = {
    'B2': ('741b6d5de32119a7b34110948e933671e186bfb89d1d3b3bb211dff0104cefc3', 'ba69e6f703a7a3bf4b08019ea6870bb6c2a9ddf500f0859f8723dc5f66819731', '23723c26b8ad44430936804d072dffba37d744b4b6fcea7acd9df294966bd239'),
    'B5_DG': ('3b07ebae47fd1df0fb8d9cf5825b267d2daabb3868019548f49a40a684510d4a', 'd12171a48c9509c8d2e3e7f78f81322f4f8b070565b7f63a68ec6db0d0314977', '49eb3bd240cf1c72f32b31fed2af95bbd93162236de0e9570b0fdde5080df9b7'),
}
ALIAS_MODELS = {'champion': 'B5_DG', 'rollback': 'B2'}
API_PYTHON = ROOT / '.venv/Scripts/python.exe'


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def resolve(client, alias, destination):
    model = ALIAS_MODELS[alias]
    onnx_sha, checkpoint_sha, prov_sha = EXPECTED[model]
    version = client.get_model_version_by_alias(REGISTRY, alias)
    require(version.status == 'READY', 'Registry version not READY')
    tags = version.tags
    for key, value in {'experiment': model, 'onnx_sha256': onnx_sha, 'checkpoint_sha256': checkpoint_sha, 'provenance_sha256': prov_sha, 'roadguard.import_schema': 'roadguard.final_benchmarks.v1'}.items():
        require(tags.get(key) == value, f'{alias}: tag mismatch {key}')
    run = client.get_run(version.run_id)
    require(run.info.status == 'FINISHED', 'Run not FINISHED')
    require(run.data.tags.get('roadguard.model') == model and run.data.tags.get('roadguard.import_complete') == 'true', 'Unexpected run identity or incomplete import')
    require(client.get_experiment(run.info.experiment_id).name == 'RoadGuard-OOD', 'Unexpected experiment')
    require(version.source.rstrip('/') == run.info.artifact_uri.rstrip('/') + '/onnx_model', 'Registry source mismatch')
    destination.mkdir(parents=True, exist_ok=False)
    from mlflow.models import Model
    folder = Path(client.download_artifacts(version.run_id, 'onnx_model', str(destination)))
    require('onnx' in Model.load(str(folder / 'MLmodel')).flavors, 'Native ONNX flavor missing')
    graph = folder / 'model.onnx'
    sidecar = folder / f'{model}_ONNX_provenance.json'
    require(digest(graph) == onnx_sha and digest(sidecar) == prov_sha, 'Downloaded artifact hash mismatch')
    data = json.loads(sidecar.read_text(encoding='utf-8-sig'))
    require(data['selected_model'] == model and data['source_checkpoint_sha256'] == checkpoint_sha and data['onnx_sha256'] == onnx_sha, 'Provenance mismatch')
    env = os.environ.copy()
    env.update(MODEL_VERSION=model, MODEL_PATH=str(graph.resolve()), MODEL_PROVENANCE_PATH=str(sidecar.resolve()), MODEL_SHA256=onnx_sha, MODEL_SOURCE_CHECKPOINT_SHA256=checkpoint_sha, CONFIDENCE_THRESHOLD='0.25', NMS_IOU_THRESHOLD='0.7', MAX_DETECTIONS='300', ONNX_INTRA_OP_THREADS='1')
    print(f'REGISTRY DOWNLOAD PASS: {alias} -> {model} (v{version.version})', flush=True)
    return env, {'alias': alias, 'model': model, 'version': str(version.version), 'run_id': version.run_id, 'onnx_sha256': onnx_sha}


SMOKE = r'''
import os, json, math
from io import BytesIO
from pathlib import Path
from fastapi.testclient import TestClient
from PIL import Image
from src.api.main import app
name = os.environ['MODEL_VERSION']
image = Path(os.environ['ROADGUARD_SMOKE_IMAGE'])
content = image.read_bytes()
files = {'file': (image.name, content, 'image/jpeg')}
with TestClient(app) as client:
    health = client.get('/health')
    meta = client.get('/model/metadata')
    pred = client.post('/predict', files=files)
    vis = client.post('/predict/visualize', files=files)
    statuses = dict(health=health.status_code, metadata=meta.status_code, predict=pred.status_code, visualize=vis.status_code)
    if not all(v == 200 for v in statuses.values()): raise RuntimeError(str(statuses))
    h, m, p = health.json(), meta.json(), pred.json()
    assert h['model_ready'] and h['model_version'] == name
    assert m['ready'] and m['artifact_sha256'] == os.environ['MODEL_SHA256']
    assert p['model_version'] == name and p['backend'] == 'onnxruntime'
    assert math.isfinite(p['inference_ms']) and p['inference_ms'] >= 0
    assert isinstance(p['detections'], list)
    assert vis.headers['x-model-version'] == name
    assert vis.headers['x-inference-backend'] == 'onnxruntime'
    assert int(vis.headers['x-detection-count']) == len(p['detections'])
    with Image.open(BytesIO(vis.content)) as rendered:
        assert rendered.format == 'PNG'
        assert rendered.size == (p['image']['width'], p['image']['height'])
    assert image.read_bytes() == content
    print(json.dumps({'statuses': statuses, 'image': image.name, 'detections': len(p['detections']), 'inference_ms': p['inference_ms'], 'passed': True}))
'''


def smoke(env, image):
    require(API_PYTHON.is_file(), 'Missing API virtual environment')
    env = dict(env, ROADGUARD_SMOKE_IMAGE=str(image.resolve()))
    result = subprocess.run([str(API_PYTHON), '-B', '-c', SMOKE], cwd=ROOT, env=env, capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=180)
    require(result.returncode == 0, 'API smoke failed:\n' + result.stdout + '\n' + result.stderr)
    data = json.loads(result.stdout.strip().splitlines()[-1])
    require(data['passed'], 'API smoke failed')
    print(json.dumps(data), flush=True)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['verify', 'serve'])
    parser.add_argument('--alias', choices=ALIAS_MODELS, default='champion')
    parser.add_argument('--port', type=int, default=8001)
    parser.add_argument('--image', type=Path, default=ROOT/'data/processed/roadguard_b5_norway_dev_v1/images/val/Norway__norway_000009.jpg')
    args = parser.parse_args()
    from mlflow.tracking import MlflowClient
    client = MlflowClient(tracking_uri=URI, registry_uri=URI)
    require(args.image.is_file(), f'Smoke image missing: {args.image}')
    with tempfile.TemporaryDirectory(prefix='roadguard-registry-') as tmp:
        base = Path(tmp)
        if args.action == 'serve':
            env, _ = resolve(client, args.alias, base / args.alias)
            smoke(env, args.image)
            return subprocess.call([str(API_PYTHON), '-B', '-m', 'uvicorn', 'src.api.main:app', '--host', '127.0.0.1', '--port', str(args.port)], cwd=ROOT, env=env)
        before = dict(client.get_registered_model(REGISTRY).aliases)
        results = []
        for alias in ALIAS_MODELS:
            env, info = resolve(client, alias, base / alias)
            results.append(dict(info, **smoke(env, args.image)))
        require(dict(client.get_registered_model(REGISTRY).aliases) == before, 'Registry aliases changed during test')
        report = dict(created_at_utc=datetime.now(timezone.utc).isoformat(), mode='registry_download_and_isolated_api_smoke', aliases_preserved=True, live_alias_switch_tested=False, results=results)
        out = ROOT / '.local/mlflow' / ('registry_smoke_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ') + '.json')
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open('x', encoding='utf-8') as f: json.dump(report, f, indent=2)
        print('REGISTRY API SMOKE: PASS', flush=True)
        print('Evidence:', out, flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
