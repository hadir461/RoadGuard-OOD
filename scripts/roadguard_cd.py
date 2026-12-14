"""Local delivery/rollback drill: registry-verified B2, then restore B5_DG."""
import hashlib
import json
import math
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen

from roadguard_registry import ROOT, URI, REGISTRY, EXPECTED, resolve, digest

BASE = ROOT / 'deploy/roadguard-demo/compose.yaml'
DOCKER = ['docker', 'compose', '-p', 'roadguard-demo', '-f', str(BASE)]
API = 'http://127.0.0.1:8002'
IMAGE = ROOT / 'data/processed/roadguard_b5_norway_dev_v1/images/val/Norway__norway_000009.jpg'


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def compose(args, override=None, capture=False):
    command = DOCKER + (['-f', str(override)] if override else []) + args
    return subprocess.run(command, cwd=ROOT, check=True, text=True,
                          encoding='utf-8', errors='replace', capture_output=capture, timeout=240)


def fetch(path, request=None):
    with urlopen(request or API + path, timeout=120) as response:
        require(response.status == 200, f'HTTP {response.status}: {path}')
        return json.load(response)


def check_model(model, predict=True):
    health = fetch('/health')
    meta = fetch('/model/metadata')
    require(health.get('model_ready') is True and health.get('model_version') == model
            and health.get('backend') == 'onnxruntime', 'Health/model mismatch')
    require(meta.get('ready') is True and meta.get('model_version') == model
            and meta.get('artifact_sha256') == EXPECTED[model][0], 'Metadata/SHA256 mismatch')
    result = {'model': model, 'sha256': meta['artifact_sha256'], 'health': 200, 'metadata': 200}
    if predict:
        boundary = uuid.uuid4().hex
        body = (f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{IMAGE.name}"\r\n'
                'Content-Type: image/jpeg\r\n\r\n').encode() + IMAGE.read_bytes() + f'\r\n--{boundary}--\r\n'.encode()
        request = Request(API + '/predict', data=body, headers={'Content-Type': f'multipart/form-data; boundary={boundary}'}, method='POST')
        pred = fetch('/predict', request)
        require(pred.get('model_version') == model and pred.get('backend') == 'onnxruntime', 'Prediction model mismatch')
        require(isinstance(pred.get('detections'), list), 'Missing detections list')
        latency = pred['inference_ms']
        require(math.isfinite(latency) and latency >= 0, 'Invalid latency')
        result.update(predict=200, detections=len(pred['detections']), inference_ms=latency)
    print('API CHECK PASS:', json.dumps(result), flush=True)
    return result


def make_override(env, output):
    graph = Path(env['MODEL_PATH'])
    sidecar = Path(env['MODEL_PROVENANCE_PATH'])
    require(graph.parent == sidecar.parent, 'Unexpected registry artifact layout')
    check = ('import json,os,urllib.request; '
             'x=json.load(urllib.request.urlopen("http://127.0.0.1:8000/health",timeout=5)); '
             'assert x["model_ready"] and x["model_version"]==os.environ["MODEL_VERSION"] and x["backend"]=="onnxruntime"')
    settings = {k: env[k] for k in ('MODEL_VERSION','MODEL_SHA256','MODEL_SOURCE_CHECKPOINT_SHA256',
                                    'CONFIDENCE_THRESHOLD','NMS_IOU_THRESHOLD','MAX_DETECTIONS','ONNX_INTRA_OP_THREADS')}
    settings.update(MODEL_PATH='/models/' + graph.name, MODEL_PROVENANCE_PATH='/models/' + sidecar.name)
    document = {'services': {'api': {'environment': settings,
                'volumes': [{'type':'bind','source':graph.parent.as_posix(),'target':'/models','read_only':True,'bind':{'create_host_path':False}}],
                'healthcheck': {'test':['CMD','python','-c',check]}}}}
    with output.open('x', encoding='utf-8') as f:
        json.dump(document, f, indent=2)
    return settings


def main():
    from mlflow.tracking import MlflowClient
    client = MlflowClient(tracking_uri=URI, registry_uri=URI)
    require(BASE.is_file() and IMAGE.is_file(), 'Compose or smoke image missing')
    original = json.loads(compose(['config','--format','json'], capture=True).stdout)
    require(original['services']['api']['environment']['MODEL_VERSION']=='B5_DG','Base Compose must select B5_DG')
    aliases = dict(client.get_registered_model(REGISTRY).aliases)
    require(str(aliases.get('champion'))=='2' and str(aliases.get('rollback'))=='1','Unexpected aliases')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    folder = ROOT / '.local' / 'delivery' / stamp
    folder.mkdir(parents=True, exist_ok=False)
    report = {'started_utc':stamp,'mode':'controlled_local_delivery_drill','aliases_before':aliases,'registry':{},'checks':{}}
    # Resolve and verify both registered artifacts before modifying any service.
    for alias in ('champion','rollback'):
        env, info = resolve(client, alias, folder / alias)
        report['registry'][alias] = info
        if alias=='rollback':
            rollback_env = env
    # Verify the existing champion files used by the unmodified base Compose.
    base_env = original['services']['api']['environment']
    mounts = [v for v in original['services']['api']['volumes'] if v['target']=='/models']
    require(len(mounts)==1 and mounts[0].get('read_only') is True,'Unexpected base mount')
    base_dir = Path(mounts[0]['source'])
    require(digest(base_dir / Path(base_env['MODEL_PATH']).name)==EXPECTED['B5_DG'][0], 'Base champion graph hash mismatch')
    raw = (base_dir / Path(base_env['MODEL_PROVENANCE_PATH']).name).read_bytes()
    require(any(hashlib.sha256(b).hexdigest()==EXPECTED['B5_DG'][2]
                for b in (raw, raw.replace(b'\r\n', b'\n'))), 'Base champion provenance hash mismatch')
    report['checks']['initial'] = check_model('B5_DG')
    override = folder / 'rollback.compose.json'
    settings = make_override(rollback_env, override)
    merged = json.loads(compose(['config','--format','json'], override, capture=True).stdout)
    api = merged['services']['api']
    require(all(api['environment'].get(k)==v for k,v in settings.items()),'Merged environment mismatch')
    mount = [v for v in api['volumes'] if v['target']=='/models']
    require(len(mount)==1 and Path(mount[0]['source']).resolve()==Path(rollback_env['MODEL_PATH']).parent.resolve()
            and mount[0].get('read_only') is True,'Merged mount mismatch')
    require(str(merged.get('name'))=='roadguard-demo','Unexpected Compose project')
    print('CD PREFLIGHT: PASS', flush=True)
    try:
        print('DEPLOY ROLLBACK B2', flush=True)
        compose(['up','-d','--no-deps','--no-build','--force-recreate','--wait','--wait-timeout','150','api'],override)
        report['checks']['rollback'] = check_model('B2')
        print('ROLLBACK DEPLOYMENT: PASS', flush=True)
    finally:
        # Always try to return to the original, registry-verified champion.
        print('RESTORE ORIGINAL CHAMPION B5_DG', flush=True)
        try:
            compose(['up','-d','--no-deps','--no-build','--force-recreate','--wait','--wait-timeout','150','api'])
            report['checks']['restored'] = check_model('B5_DG')
            print('CHAMPION RESTORATION: PASS', flush=True)
        finally:
            report['aliases_after'] = dict(client.get_registered_model(REGISTRY).aliases)
            report['passed'] = ('rollback' in report['checks'] and 'restored' in report['checks']
                                and report['aliases_before']==report['aliases_after'])
            evidence=folder/'delivery-report.json'
            with evidence.open('x', encoding='utf-8') as f:
                json.dump(report,f,indent=2)
            print('Evidence:',evidence,flush=True)
    require(report['passed'],'CD checks incomplete or aliases changed')
    print('LOCAL CONTINUOUS DELIVERY / ROLLBACK: PASS',flush=True)


if __name__=='__main__':
    main()
