r"""RoadGuard-OOD: preflight and historical MLflow import of B5-Control/B5-DG.

Usage from repository root (Windows PowerShell):
    & .\.venv-mlflow\Scripts\python.exe .\scripts\import_b5_mlflow.py check
    & .\.venv-mlflow\Scripts\python.exe .\scripts\import_b5_mlflow.py import
    & .\.venv-mlflow\Scripts\python.exe .\scripts\import_b5_mlflow.py verify

Safety:
- Never launches training or inference or deserializes any .pt file.
- Writes only to the separate 'RoadGuard-OOD-YOLO11s-B5-OOD' experiment.
- Does not create/modify any registered model or any alias.
- Refuses changed evidence, duplicate runs, incomplete runs, or non-B2 champion.
- Imports historical evidence with original training timestamps marked unknown.
"""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import shutil
import sqlite3
import sys
import tempfile
import time
from zipfile import ZipFile

EXPERIMENT = 'RoadGuard-OOD-YOLO11s-B5-OOD'
REGISTRY = 'RoadGuard-OOD-Detector'
EXPECTED_ONNX_SHA = '741b6d5de32119a7b34110948e933671e186bfb89d1d3b3bb211dff0104cefc3'
EXPECTED_CONTROL_SHA = '713926c82c8a30ffe543f8ab0decf14d91591ee0273c30f209d38d3c8cac6fcd'
EXPECTED_CZECH_SHA = 'ac2b56e60457445a42579b767d65ccda44d5b85ca9657fcc42a7c783b2f479bd'
CLASSES = ('D00', 'D10', 'D20', 'D40')
BASE_METRICS = ('precision', 'recall', 'mAP50', 'mAP50_95')
PARAMS = ('batch', 'device', 'workers', 'conf', 'max_det', 'rect', 'augment')
HISTORY_KEYS = {
    'train/box_loss': 'train.box_loss',
    'train/cls_loss': 'train.cls_loss',
    'train/dfl_loss': 'train.dfl_loss',
    'val/box_loss': 'val.box_loss',
    'val/cls_loss': 'val.cls_loss',
    'val/dfl_loss': 'val.dfl_loss',
    'metrics/precision(B)': 'val_id.precision',
    'metrics/recall(B)': 'val_id.recall',
    'metrics/mAP50(B)': 'val_id.map50',
    'metrics/mAP50-95(B)': 'val_id.map50_95',
    'lr/pg0': 'optimizer.lr_pg0',
    'lr/pg1': 'optimizer.lr_pg1',
    'lr/pg2': 'optimizer.lr_pg2',
}


def die(message):
    raise ValueError(message)


def ensure(condition, message):
    if not condition:
        die(message)


def sha_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def sha_zip_member(archive, member):
    h = hashlib.sha256()
    with ZipFile(archive) as zip_file:
        with zip_file.open(member) as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def float_metric(value, label):
    ensure(not isinstance(value, bool) and isinstance(value, (int, float)), f'{label}: not a number')
    ensure(math.isfinite(value) and 0 <= value <= 1, f'{label}: invalid metric {value}')
    return float(value)


def read_training_csv_text(text, label):
    rows = list(csv.DictReader(io.StringIO(text), skipinitialspace=True))
    ensure(len(rows) == 50, f'{label}: expected 50 epoch rows, got {len(rows)}')
    ensure(all('epoch' in row for row in rows), f'{label}: missing epoch column')
    ensure(all('metrics/mAP50-95(B)' in row for row in rows), f'{label}: missing val ID mAP column')
    history = []
    for i, row in enumerate(rows, start=1):
        epoch = int(float(row['epoch']))
        ensure(epoch == i, f'{label}: unexpected epoch {epoch}, expected {i}')
        points = {}
        for key, name in HISTORY_KEYS.items():
            value = row.get(key)
            if value is None or not value.strip():
                continue
            number = float(value)
            ensure(math.isfinite(number), f'{label}: invalid {key} at epoch {i}')
            points[name] = number
        history.append({'epoch': i, 'metrics': points})
    best = max(history, key=lambda x: x['metrics']['val_id.map50_95'])
    return history, best


def read_flat_yaml_scalars(text):
    """Only literal, top-level YAML-like scalar strings; this is NOT a general YAML parser."""
    params = {}
    for line in text.splitlines():
        if not line or line[0].isspace() or line.lstrip().startswith('#') or ':' not in line:
            continue
        key, value = line.split(':', 1)
        key = key.strip()
        if key in ('epochs', 'batch', 'imgsz', 'seed', 'device', 'optimizer', 'lr0', 'lrf',
                   'hsv_h', 'hsv_s', 'hsv_v', 'mosaic', 'mixup', 'erasing', 'patience',
                   'weight_decay', 'cos_lr', 'close_mosaic', 'fliplr', 'flipud', 'degrees',
                   'translate', 'scale', 'shear', 'perspective'):
            params['train.' + key] = value.strip().strip('"')[:240]
    return params


def canonical_hash(data):
    return hashlib.sha256(json.dumps(data, ensure_ascii=False, sort_keys=True,
                                     separators=(',', ':'), allow_nan=False).encode('utf-8')).hexdigest()


def prepare(root):
    root = root.resolve()
    ev = root / 'artifacts/Evaluations/B5_OOD_Final/extracted'
    norway = ev / 'B5_Norway_Evaluation_v1'
    czech = ev / 'B5_Czech_Final_Evaluation_v1'
    freeze_path = norway / 'Norway_selection_freeze_v1.json'
    comparison_path = ev / 'B5_OOD_comparison_final.csv'
    final_zip = root / 'artifacts/Evaluations/B5_OOD_Final/RoadGuard_B5_OOD_Final_Results.zip'
    ctrl_zip = root / 'artifacts/ZIP/B5_Control/B5_Control_FINAL_50_epochs.zip'
    dg_dir = root / 'artifacts/B5_DG_final/final_exports'
    dg_weights = dg_dir / 'B5_DG_best.pt'
    dg_csv = dg_dir / 'B5_DG_results_50.csv'
    dg_yaml = dg_dir / 'B5_DG_data.yaml'
    dg_manifest = dg_dir / 'B5_DG_final_manifest.json'
    required = (freeze_path, comparison_path, final_zip, ctrl_zip, dg_weights,
                dg_csv, dg_yaml, dg_manifest)
    for path in required:
        ensure(path.is_file(), f'Missing required file: {path}')

    freeze = read_json(freeze_path)
    ensure(freeze['selected_model'] == 'B5_Control' and freeze['selected_imgsz'] == 960,
           'Norway selection must be B5_Control at 960')
    frozen = freeze['frozen_parameters']
    ensure(frozen['split'] == 'val', 'Norway freeze split mismatch')
    ensure(frozen['imgsz'] == 960 and frozen['conf'] == 0.001
           and frozen['iou_nms'] == 0.7 and frozen['max_det'] == 300,
           'Norway freeze inference mismatch')
    ensure(frozen['batch'] == 1 and frozen['device'] == 'cpu'
           and frozen['workers'] == 0 and frozen['rect'] is True
           and frozen['augment'] is False, 'Norway freeze execution mismatch')

    with ZipFile(final_zip) as z:
        zip_names = [name for name in z.namelist() if not name.endswith('/')]
        ensure(len(zip_names) == 16, f'Expected 16 exported files, got {len(zip_names)}')
        ensure(z.testzip() is None, 'Final OOD ZIP damaged')

    manifest = read_json(dg_manifest)
    ensure(manifest['epochs_completed'] == 50, 'B5_DG: expected 50 epochs')
    ensure(manifest['train_images'] == 17476 and manifest['val_id_images'] == 1583,
           'B5_DG train/val counts mismatch')
    ensure(sha_file(dg_weights) == manifest['best_weights_sha256'], 'B5_DG: best.pt SHA mismatch')
    ensure(sha_file(dg_csv) == manifest['results_csv_sha256'], 'B5_DG: results CSV SHA mismatch')
    ensure(manifest.get('ood_evaluation_completed') is False,
           'B5_DG final training manifest differs: review required')

    control_sha = sha_zip_member(ctrl_zip, 'weights/best.pt')
    ensure(control_sha == EXPECTED_CONTROL_SHA, 'B5_Control: best.pt SHA mismatch')
    with ZipFile(ctrl_zip) as z:
        control_csv_text = z.read('results.csv').decode('utf-8-sig')
        control_args_text = z.read('args.yaml').decode('utf-8-sig')
    dg_csv_text = dg_csv.read_text(encoding='utf-8-sig')
    histories = {}
    bests = {}
    histories['B5_Control'], bests['B5_Control'] = read_training_csv_text(control_csv_text, 'B5_Control')
    histories['B5_DG'], bests['B5_DG'] = read_training_csv_text(dg_csv_text, 'B5_DG')
    ensure(bests['B5_DG']['epoch'] == int(manifest['best_logged_epoch']),
           'B5_DG best epoch mismatch')
    ensure(abs(bests['B5_DG']['metrics']['val_id.map50_95']
               - manifest['best_logged_val_id_map50_95']) < 1e-6,
           'B5_DG best logged val mAP mismatch')

    reports = {}
    report_files = {}
    for model in ('B5_Control', 'B5_DG'):
        for size in (640, 960):
            key = (model, 'Norway_DEV', size)
            p = norway / f'{model}_{size}/norway_metrics.json'
            report_files[key] = p
        key = (model, 'Czech_FINAL', 960)
        p = czech / f'{model}_960/czech_metrics.json'
        report_files[key] = p

    for key, p in report_files.items():
        ensure(p.is_file(), f'Missing evaluation report: {p}')
        report = read_json(p)
        model, domain, size = key
        ensure(report['model'] == model, f'{p}: model mismatch')
        ensure(report['dataset'] == domain, f'{p}: dataset mismatch')
        ensure(report['ultralytics_version'] == '8.4.218', f'{p}: ultralytics version mismatch')
        ensure(report['parameters']['imgsz'] == size, f'{p}: resolution mismatch')
        ensure(report['parameters']['split'] == ('val' if domain == 'Norway_DEV' else 'test'),
               f'{p}: split mismatch')
        for param in PARAMS:
            ensure(report['parameters'][param] == frozen[param], f'{p}: {param} mismatch')
        ensure(report['parameters'].get('iou_nms', report['parameters'].get('iou')) == frozen['iou_nms'],
               f'{p}: NMS IoU mismatch')
        expected_images, expected_gt, expected_bg = ((1600, 2307, None) if domain == 'Norway_DEV'
                                                      else (2829, 1745, 1757))
        ensure(report['images'] == expected_images and report['ground_truth_objects'] == expected_gt,
               f'{p}: data counts mismatch')
        if domain == 'Czech_FINAL':
            ensure(report['background_images'] == expected_bg, f'{p}: background count mismatch')
            ensure(report['source_zip_sha256'] == EXPECTED_CZECH_SHA, f'{p}: dataset SHA mismatch')
            ensure(report['norway_freeze_sha256'] == sha_file(freeze_path),
                   f'{p}: freeze hash mismatch')
        expected_sha = control_sha if model == 'B5_Control' else sha_file(dg_weights)
        ensure(report['weights_sha256'] == expected_sha, f'{p}: weights differ')
        for field in BASE_METRICS:
            float_metric(report['metrics'][field], f'{key}.{field}')
        ap = report['metrics']['AP50_95_per_class']
        ensure(set(ap) == set(CLASSES), f'{p}: unexpected classes')
        for cls, val in ap.items():
            float_metric(val, f'{key}.{cls}')
        reports[key] = report

    # Verify that selection was based on Norway, not Czech.
    ensure(reports[('B5_Control', 'Norway_DEV', 960)]['metrics']['mAP50_95'] >
           reports[('B5_DG', 'Norway_DEV', 960)]['metrics']['mAP50_95'],
           'Norway selection inconsistent with scores')
    ensure(reports[('B5_DG', 'Czech_FINAL', 960)]['metrics']['mAP50_95'] >
           reports[('B5_Control', 'Czech_FINAL', 960)]['metrics']['mAP50_95'],
           'Czech comparison inconsistent with scores')

    raw_files = {
        'B5_Control': {
            'training/control_original_zip': sha_file(ctrl_zip),
            'evaluation/ood_final_zip': sha_file(final_zip),
        },
        'B5_DG': {
            'training/dg_best_pt': sha_file(dg_weights),
            'training/dg_history': sha_file(dg_csv),
            'training/dg_manifest': sha_file(dg_manifest),
            'evaluation/ood_final_zip': sha_file(final_zip),
        },
    }
    items = []
    for model in ('B5_Control', 'B5_DG'):
        source_digests = dict(raw_files[model])
        source_digests['selection/norway_freeze'] = sha_file(freeze_path)
        source_digests['evaluation/comparison_csv'] = sha_file(comparison_path)
        for domain, size in (('Norway_DEV', 640), ('Norway_DEV', 960), ('Czech_FINAL', 960)):
            source_digests[f'evaluation/{domain}/{size}'] = sha_file(report_files[(model, domain, size)])
        source_fingerprint = canonical_hash(source_digests)
        metrics = {
            'train.val_id.best_logged_map50_95': bests[model]['metrics']['val_id.map50_95'],
            'train.val_id.best_logged_epoch': float(bests[model]['epoch']),
            'train.val_id.last_logged_map50_95': histories[model][-1]['metrics']['val_id.map50_95'],
        }
        for domain, size, prefix in (('Norway_DEV', 640, 'ood_dev.Norway_640'),
                                     ('Norway_DEV', 960, 'ood_dev.Norway_960'),
                                     ('Czech_FINAL', 960, 'ood_final.Czech_960')):
            obj = reports[(model, domain, size)]['metrics']
            for metric_name in BASE_METRICS:
                metrics[f'{prefix}.{metric_name}'] = obj[metric_name]
            for cls in CLASSES:
                metrics[f'{prefix}.class.{cls}.AP50_95'] = obj['AP50_95_per_class'][cls]
        params = {
            'architecture': 'YOLO11s',
            'train.epochs': '50',
            'train.images': '17476',
            'train.val_id_images': '1583',
            'train.domain': 'India,Japan,USA',
            'train.historical_import': 'true',
            'evaluation.dataset_Norway': 'Kaggle hadirfelli/roadguard-ood-b5-dg-data v1',
            'evaluation.dataset_Czech_zip_sha256': EXPECTED_CZECH_SHA,
            'evaluation.selection_domain': 'Norway_DEV',
            'evaluation.final_domain': 'Czech_FINAL',
            'evaluation.selected_model': 'B5_Control',
            'evaluation.imgsz_final': '960',
            'evaluation.iou_nms': '0.7',
            'evaluation.conf': '0.001',
            'evaluation.augment': 'false',
            'checkpoint.best.sha256': control_sha if model == 'B5_Control' else sha_file(dg_weights),
        }
        if model == 'B5_Control':
            params.update(read_flat_yaml_scalars(control_args_text))
            ensure(params.get('train.epochs') == '50', 'B5_Control args.yaml epochs mismatch')
        else:
            params['train.domain_generalization'] = 'additional_photometric_augmentations'
            params['train.best_logged_epoch_manifest'] = str(manifest['best_logged_epoch'])
        fingerprint_info = {
            'experiment_code': model,
            'experiment_name': EXPERIMENT,
            'provenance': 'historical_import; training was on Kaggle/Colab, not MLflow live',
            'original_training_timestamps': 'not_available',
            'checkpoint_sha256': params['checkpoint.best.sha256'],
            'source_sha256': source_digests,
            'training_best_logged_epoch': bests[model]['epoch'],
            'selection_policy': 'Norway_DEV mAP50-95; no Czech-driven promotion',
            'Czech_caveat': 'Czech previously consulted by B0-B4; not fully blind',
        }
        items.append({'code': model, 'history': histories[model], 'params': params,
                      'metrics': metrics, 'source_fingerprint': source_fingerprint,
                      'provenance': fingerprint_info})

    return {
        'root': root, 'evaluation_root': ev, 'norway': norway, 'czech': czech,
        'control_zip': ctrl_zip, 'dg_weights': dg_weights, 'dg_dir': dg_dir,
        'final_zip': final_zip, 'freeze_path': freeze_path, 'items': items,
        'scores': {
            'Norway_Control_960': reports[('B5_Control','Norway_DEV',960)]['metrics']['mAP50_95'],
            'Norway_DG_960': reports[('B5_DG','Norway_DEV',960)]['metrics']['mAP50_95'],
            'Czech_Control_960': reports[('B5_Control','Czech_FINAL',960)]['metrics']['mAP50_95'],
            'Czech_DG_960': reports[('B5_DG','Czech_FINAL',960)]['metrics']['mAP50_95'],
        },
    }


def mlflow_client(tracking_uri):
    try:
        import mlflow
        from mlflow import MlflowClient
    except ImportError as exc:
        raise RuntimeError('Use the existing .venv-mlflow environment') from exc
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_registry_uri(tracking_uri)
    return MlflowClient(tracking_uri=tracking_uri, registry_uri=tracking_uri)


def champion_identity(client):
    v = client.get_model_version_by_alias(REGISTRY, 'champion')
    run = client.get_run(v.run_id)
    ensure(run.data.tags.get('roadguard.experiment') == 'B2',
           'The registry champion no longer points to a B2 run')
    ensure(v.tags.get('onnx_sha256') == EXPECTED_ONNX_SHA,
           'B2 ONNX SHA differs from verified champion')
    return {'version': str(v.version), 'run_id': v.run_id,
            'onnx_sha256': v.tags['onnx_sha256']}


def current_runs(client, experiment_id):
    from mlflow.entities import ViewType
    runs = client.search_runs([experiment_id], run_view_type=ViewType.ALL, max_results=1000)
    bad = [r for r in runs if r.data.tags.get('roadguard.experiment') not in ('B5_Control', 'B5_DG')]
    ensure(not bad, f'Unexpected runs in {EXPERIMENT}; refusing write')
    return runs


def verify_run(client, run, item):
    code = item['code']
    ensure(run.info.lifecycle_stage == 'active' and run.info.status == 'FINISHED',
           f'{code}: MLflow run not finished/active')
    ensure(run.data.tags.get('import_complete') == 'true', f'{code}: import not complete')
    ensure(run.data.tags.get('source_fingerprint') == item['source_fingerprint'],
           f'{code}: evidence changed')
    for key, value in item['params'].items():
        ensure(run.data.params.get(key) == value, f'{code}: param {key} mismatch')
    for key, value in item['metrics'].items():
        actual = run.data.metrics.get(key)
        ensure(actual is not None and abs(actual - value) < 1e-12,
               f'{code}: metric {key} mismatch')
    sample = client.get_metric_history(run.info.run_id, 'history.val_id.map50_95')
    ensure(len(sample) == 50, f'{code}: epoch history missing/duplicate')
    for record, logged in zip(item['history'], sorted(sample, key=lambda p: p.step)):
        ensure(logged.step == record['epoch'] and abs(logged.value - record['metrics']['val_id.map50_95']) < 1e-12,
               f'{code}: val ID epoch history mismatch')
    return run.info.run_id


def create_run(client, exp_id, item, p):
    """Create one historical run. Any partial failure stops; never silently duplicates."""
    from mlflow.entities import Metric, Param
    code = item['code']
    run = client.create_run(exp_id, tags={
        'mlflow.runName': code + '_50epochs_historical',
        'roadguard.experiment': code,
        'historical_import': 'true',
        'timestamps': 'import_time_not_original_training_time',
        'source_fingerprint': item['source_fingerprint'],
        'import_complete': 'false',
        'selection_domain': 'Norway_DEV',
        'Czech_status': 'post_hoc_not_fully_blind',
        'model_registry': 'unchanged_B2_champion',
    })
    run_id = run.info.run_id
    now = int(time.time() * 1000)
    parameters = [Param(k, str(v)) for k, v in item['params'].items()]
    measurements = [Metric(k, float(v), now, 0) for k, v in item['metrics'].items()]
    for row in item['history']:
        measurements += [Metric('history.' + key, float(val), now, row['epoch'])
                         for key, val in row['metrics'].items()]
    # Small batches: protects MLflow REST batch limits.
    client.log_batch(run_id, params=parameters)
    for start in range(0, len(measurements), 200):
        client.log_batch(run_id, metrics=measurements[start:start+200])
    with tempfile.TemporaryDirectory(prefix='roadguard_b5_') as temp:
        tmp = Path(temp)
        evidence_file = tmp / 'historical_evidence.json'
        evidence_file.write_text(json.dumps(item['provenance'], indent=2, ensure_ascii=False), encoding='utf-8')
        client.log_artifact(run_id, str(evidence_file), 'evidence')

        if code == 'B5_Control':
            with ZipFile(p['control_zip']) as z:
                for member in ('results.csv', 'args.yaml', 'weights/best.pt'):
                    out = tmp / member
                    out.parent.mkdir(parents=True, exist_ok=True)
                    out.write_bytes(z.read(member))
            client.log_artifact(run_id, str(tmp / 'results.csv'), 'training')
            client.log_artifact(run_id, str(tmp / 'args.yaml'), 'training')
            client.log_artifact(run_id, str(tmp / 'weights/best.pt'), 'checkpoint')
        else:
            for name in ('B5_DG_results_50.csv', 'B5_DG_data.yaml', 'B5_DG_final_manifest.json'):
                client.log_artifact(run_id, str(p['dg_dir'] / name), 'training')
            client.log_artifact(run_id, str(p['dg_weights']), 'checkpoint')
        client.log_artifact(run_id, str(p['final_zip']), 'evidence')
        client.log_artifact(run_id, str(p['freeze_path']), 'evidence')
    # Mark completed only after all uploads and epoch metrics succeed.
    client.set_terminated(run_id, status='FINISHED')
    client.set_tag(run_id, 'import_complete', 'true')
    print(f'{code}: IMPORTED run_id={run_id}')
    return run_id


def run_action(args, p):
    if args.action == 'check':
        print('B5 PREFLIGHT OK (no MLflow connection, no writes)')
        print('Experiment planned:', EXPERIMENT)
        for item in p['items']:
            print(' ', item['code'], '- 50 epochs; metrics:', len(item['metrics']),
                  'checkpoint SHA:', item['params']['checkpoint.best.sha256'])
        print('Norway / Czech scores:', json.dumps(p['scores'], indent=2))
        return
    client = mlflow_client(args.tracking_uri)
    before = champion_identity(client)
    experiment = client.get_experiment_by_name(EXPERIMENT)
    if args.action == 'verify':
        ensure(experiment is not None, 'B5 experiment not yet created')
        runs = current_runs(client, experiment.experiment_id)
        ensure(len(runs) == 2, f'Expected 2 runs, found {len(runs)}')
        for item in p['items']:
            matches = [r for r in runs if r.data.tags.get('roadguard.experiment') == item['code']]
            ensure(len(matches) == 1, f'{item["code"]}: expected unique run')
            run_id = verify_run(client, matches[0], item)
            print(item['code'], ': VERIFIED', run_id)
        ensure(champion_identity(client) == before, 'Registry champion changed')
        print('MLFLOW B5 VERIFIED, B2 CHAMPION INTACT', before)
        return

    ensure(args.action == 'import', 'Unexpected action')
    if experiment is not None:
        ensure(experiment.lifecycle_stage == 'active', 'B5 experiment is deleted')
        existing = current_runs(client, experiment.experiment_id)
        for item in p['items']:
            matches = [r for r in existing if r.data.tags.get('roadguard.experiment') == item['code']]
            ensure(len(matches) <= 1, f'{item["code"]}: duplicate runs exist')
            if matches:
                # Stop before writing if a run is partial or contradictory.
                verify_run(client, matches[0], item)
    # Existing SQLite database backup is done using SQLite online backup to a NEW path.
    db_path = p['root'] / '.local/mlflow/tracking.db'
    ensure(db_path.is_file(), f'Missing MLflow database {db_path}')
    backup_dir = p['root'] / '.local/mlflow/backups'
    backup_dir.mkdir(parents=True, exist_ok=True)
    backup = backup_dir / ('tracking_pre_B5_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '.db')
    ensure(not backup.exists(), 'Backup timestamp collision; retry')
    with sqlite3.connect(str(db_path), timeout=30) as src:
        with sqlite3.connect(str(backup)) as dest:
            src.backup(dest)
    print('SQLite backup:', backup)
    if experiment is None:
        exp_id = client.create_experiment(EXPERIMENT, tags={
            'roadguard.phase': 'B5', 'source': 'historical evidence',
            'registry_policy': 'do_not_modify_existing_champion',
        })
    else:
        exp_id = experiment.experiment_id
    existing = current_runs(client, exp_id)
    for item in p['items']:
        matches = [r for r in existing if r.data.tags.get('roadguard.experiment') == item['code']]
        if matches:
            print(item['code'], ': already imported & verified', matches[0].info.run_id)
            continue
        create_run(client, exp_id, item, p)
    ensure(champion_identity(client) == before, 'Registry champion changed')
    print('B5 IMPORT FINISHED; B2 CHAMPION UNCHANGED:', before)
    print('Recommended next command: --verify')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('check', 'import', 'verify'), nargs='?', default='check')
    parser.add_argument('--tracking-uri', default='http://127.0.0.1:5000')
    args = parser.parse_args()
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='backslashreplace')
    p = prepare(Path.cwd())
    run_action(args, p)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        print('ERROR:', type(exc).__name__, str(exc), file=sys.stderr)
        raise SystemExit(1)
