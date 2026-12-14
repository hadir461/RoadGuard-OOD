"""RoadGuard-OOD: audited historical benchmark import and ONNX registration.
Run from the repository root with .venv-mlflow. No training or DVC changes.
Only one writer at a time. Existing unrelated runs/versions are not modified.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone

MODELS = ('B0','B1','B2','B3','B4','B5_Control','B5_DG')
DOMAINS = {'val_id':1583,'test_id':1582,'norway_dev':1600,'czech_ood':2829}
ENGINES = {'ultralytics':'ultralytics_final_v1','coco':'coco_final_v1'}
EXPERIMENT = 'RoadGuard-OOD'
REGISTRY = 'RoadGuard-OOD-Detector'
IMPORT_TAG = 'roadguard.final_benchmarks.v1'
ONNX = {
    'B2': ('741b6d5de32119a7b34110948e933671e186bfb89d1d3b3bb211dff0104cefc3', '23723c26b8ad44430936804d072dffba37d744b4b6fcea7acd9df294966bd239'),
    'B5_DG': ('3b07ebae47fd1df0fb8d9cf5825b267d2daabb3868019548f49a40a684510d4a', '49eb3bd240cf1c72f32b31fed2af95bbd93162236de0e9570b0fdde5080df9b7'),
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def verified_text(path, expected):
    raw = path.read_bytes()
    # Git for Windows may have converted the tracked text to CRLF.
    for candidate in (raw, raw.replace(b'\r\n', b'\n')):
        if sha_bytes(candidate) == expected:
            return candidate
    raise RuntimeError(f'Archive SHA256 mismatch: {path}')


def scalar_metrics(record, prefix=''):
    """Keep actual numeric measurements, not bools or numeric strings."""
    result = {}
    for k, v in record.items():
        key = prefix + k
        if type(v) in (int, float):
            require(math.isfinite(v), f'Non-finite metric: {key}')
            result[key] = float(v)
        elif isinstance(v, dict) and k in ('class_counts','native_speed_ms_per_image'):
            result.update(scalar_metrics(v, key + '.'))
    return result


def audit(root):
    import yaml
    base = root / 'artifacts/benchmarks'
    weights = root / 'artifacts/RoadGuard_Final_Benchmark_v1/weights'
    manifests = {e:load(base / folder / 'archive_manifest.json') for e,folder in ENGINES.items()}
    entries = {}
    hashes = {}
    for engine, manifest in manifests.items():
        require(manifest['project']=='RoadGuard-OOD', f'Wrong project: {engine}')
        require(manifest['evaluations_completed']==28, f'Incomplete manifest: {engine}')
        rows = {(x['model'],x['split']):x for x in manifest['evaluations']}
        require(len(rows)==28 and len(manifest['evaluations'])==28, f'Unexpected manifest rows: {engine}')
        require(set(rows)=={(m,d) for m in MODELS for d in DOMAINS}, f'Unexpected model/domain matrix: {engine}')
        entries[engine]=rows
    result={}
    for model in MODELS:
        checkpoint=weights / f'{model}_best.pt'
        digest=sha(checkpoint)
        require(all(m['checkpoint_hashes'][model]==digest for m in manifests.values()), f'Checkpoint SHA256 mismatch: {model}')
        hashes[model]=digest
        result[model]={'checkpoint':checkpoint,'sha':digest,'metrics':{},'params':{
            'model':model,'checkpoint.best.sha256':digest,
            'source_kind':'historical_final_benchmarks','evaluation_domains':4,'evaluation_engines':2,
            'scientific_candidate':str(model=='B5_DG').lower(),
        },'files':{},'evaluations':[]}
        item=result[model]
        for engine,folder in ENGINES.items():
            manifest=manifests[engine]
            for domain, images in DOMAINS.items():
                rel=f'benchmarks/{domain}/{model}/metrics.json'
                path=base / folder / rel
                entry=entries[engine][model,domain]
                expected=manifest['files'][rel]['sha256']
                require(entry.get('metrics_sha256',expected)==expected, f'Manifest metrics SHA mismatch: {rel}')
                raw=verified_text(path,expected)
                data=json.loads(raw.decode('utf-8-sig'))
                require(data['model']==model and data['split']==domain and data['status']=='COMPLETE', f'Metrics identity mismatch: {path}')
                require(data['images']==images==entry['images'], f'Image count mismatch: {path}')
                require(entry['checkpoint_sha256']==digest and data.get('checkpoint_sha256',digest)==digest, f'Metrics checkpoint mismatch: {path}')
                require(data['protocol_sha256']==entry['protocol_sha256'], f'Protocol mismatch: {path}')
                require(all(type(data[k]) in (int,float) and 0<=data[k]<=1 for k in ('mAP50','mAP50_95','mAP75')), f'Invalid AP: {path}')
                prefix=f'{engine}.{domain}.'
                item['metrics'].update(scalar_metrics(data,prefix))
                item['params'][prefix+'method']=data['method']
                item['params'][prefix+'protocol_sha256']=data['protocol_sha256']
                item['files'][f'benchmarks/{engine}/{domain}/metrics.json']=raw
                item['evaluations'].append({'engine':engine,'domain':domain,'source':path.relative_to(root).as_posix(),'sha256':expected,'images':images})
            # Keep the archive index to establish provenance, not a claim that
            # every other file in the archive has been validated here.
            mp=base / folder / 'archive_manifest.json'
            item['files'][f'manifests/{engine}/archive_manifest.json']=mp.read_bytes()
        # Only log training parameters supported by the available source files.
        training=root / 'reports/experiments/B2_B4_evaluation/toolkit/provenance' / model
        args=training / 'args.yaml'
        if model in ('B2','B4') and args.is_file():
            config=yaml.safe_load(args.read_text(encoding='utf-8-sig'))
            for key,value in config.items():
                if type(value) in (str,int,float,bool) or value is None:
                    item['params']['train.'+key]=str(value)
            for name in ('args.yaml','results.csv','archive_manifest.json','scientific_protocol.json','environment.json','pretrained_provenance.json','status.json'):
                p=training/name
                if p.is_file():
                    item['files']['training_sources/'+name]=p.read_bytes()
        item['params']['training_args_available']=str(model in ('B2','B4') and args.is_file()).lower()
        item['files']['source_index.json']=json.dumps({'model':model,'checkpoint_sha256':digest,'evaluations':item['evaluations'],'training_parameters_scope':'available archived args only'},indent=2).encode()
        print(f'AUDIT PASS {model}: 8 evaluations, {len(item["metrics"])} numeric metrics',flush=True)
    for model,(expected_onnx,expected_prov) in ONNX.items():
        folder=root / f'artifacts/roadguard_{model}_onnx'
        model_path=folder / f'{model}_best.onnx'
        prov_path=folder / f'{model}_ONNX_provenance.json'
        require(sha(model_path)==expected_onnx,f'ONNX SHA256 mismatch: {model}')
        raw=verified_text(prov_path,expected_prov)
        p=json.loads(raw.decode('utf-8-sig'))
        require(p['selected_model']==model and p['onnx_sha256']==expected_onnx and p['source_checkpoint_sha256']==hashes[model],f'ONNX provenance mismatch: {model}')
        result[model]['onnx']=(model_path,prov_path.name,raw)
        result[model]['params']['onnx_sha256']=expected_onnx
        result[model]['params']['onnx_parity_source']=p.get('parity_test','not_documented')
        print(f'ONNX SOURCE PASS {model}',flush=True)
    for model,item in result.items():
        # Fingerprint all imported sources. Do not silently merge a changed archive.
        fingerprint={'checkpoint':item['sha'],'params':item['params'],'files':{k:sha_bytes(v) for k,v in item['files'].items()}}
        if model in ONNX:
            fingerprint['onnx']=ONNX[model]
        item['key']=sha_bytes(json.dumps(fingerprint,sort_keys=True).encode())
    print('SOURCE AUDIT: PASS (7 checkpoints, 56 evaluations, 2 ONNX)',flush=True)
    return result


def matching_metrics(actual, expected):
    return all(k in actual and math.isclose(actual[k],v,rel_tol=1e-12,abs_tol=1e-12) for k,v in expected.items())


def prepare_flavor(item, model, directory):
    import mlflow.onnx
    import numpy as np
    import onnx
    from mlflow.models import ModelSignature
    from mlflow.types import Schema, TensorSpec
    source,name,raw=item['onnx']
    provenance=directory/name
    provenance.write_bytes(raw)
    graph=onnx.load(str(source))
    onnx.checker.check_model(graph)
    folder=directory/'onnx_model'
    mlflow.onnx.save_model(
        graph,str(folder),save_as_external_data=False,
        signature=ModelSignature(inputs=Schema([TensorSpec(np.dtype('float32'),(1,3,640,640),'images')]),outputs=Schema([TensorSpec(np.dtype('float32'),(1,8,8400),'output0')])),
        pip_requirements=['onnx==1.23.2','onnxruntime==1.32.0','numpy==2.5.5'],
        onnx_execution_providers=['CPUExecutionProvider'],
        metadata={'experiment':model,'onnx_sha256':ONNX[model][0],'classes':['D00','D10','D20','D40']},
        extra_files=[str(provenance)],
    )
    require(sha(folder/'model.onnx')==ONNX[model][0],f'ONNX serialization changed the bytes: {model}')
    # Explicit stable sidecar for future API deployment.
    shutil.copyfile(provenance,folder/name)
    return folder


def verify_artifacts(client, run_id, expected):
    with tempfile.TemporaryDirectory() as tmp:
        for path,digest in expected.items():
            # Download to unique subdirectories: metrics.json appears 8 times.
            dst=Path(tmp)/hashlib.sha256(path.encode()).hexdigest()[:16]
            dst.mkdir()
            got=Path(client.download_artifacts(run_id,path,str(dst)))
            require(sha(got)==digest,f'MLflow artifact mismatch: {path}')


def import_runs(client, catalog, temp):
    from mlflow.entities import Metric, Param
    exp=client.get_experiment_by_name(EXPERIMENT)
    exp_id=exp.experiment_id if exp else client.create_experiment(EXPERIMENT)
    existing=list(client.search_runs([exp_id],max_results=1000))
    known={}
    for run in existing:
        tags=run.data.tags
        # Do not overwrite or duplicate an unrelated historic run.
        require(tags.get('roadguard.import_schema')==IMPORT_TAG,'Existing non-import run in experiment; preserve and review before import')
        model=tags.get('roadguard.model')
        require(model in catalog and model not in known and tags.get('roadguard.import_key')==catalog[model]['key'],'Existing run has incompatible or duplicate import identity')
        known[model]=run
    runs={}
    for model,item in catalog.items():
        run=known.get(model)
        if not run:
            run=client.create_run(exp_id,tags={'mlflow.runName':model,'roadguard.import_schema':IMPORT_TAG,'roadguard.model':model,'roadguard.import_key':item['key'],'roadguard.historical_import':'true','roadguard.retraining_executed':'false','roadguard.import_complete':'false'},run_name=model)
        run_id=run.info.run_id
        params={k:str(v) for k,v in item['params'].items()}
        desired=item['metrics']
        expected={k:sha_bytes(v) for k,v in item['files'].items()}
        checkpoint_rel='weights/'+item['checkpoint'].name
        expected[checkpoint_rel]=item['sha']
        if model in ONNX:
            expected['onnx_model/model.onnx']=ONNX[model][0]
            expected['onnx_model/'+item['onnx'][1]]=ONNX[model][1]
            # Check presence of MLmodel and its native flavor on import below.
        try:
            for k,v in run.data.params.items():
                require(k not in params or params[k]==v,f'Existing parameter mismatch: {model}/{k}')
            for k,v in run.data.metrics.items():
                require(k not in desired or math.isclose(v,desired[k],rel_tol=1e-12,abs_tol=1e-12),f'Existing metric mismatch: {model}/{k}')
            if run.data.tags.get('roadguard.import_complete')!='true' or run.info.status!='FINISHED':
                missing_params=[Param(k,v) for k,v in params.items() if k not in run.data.params]
                now=int(datetime.now(timezone.utc).timestamp()*1000)
                missing_metrics=[Metric(k,v,now,0) for k,v in desired.items() if k not in run.data.metrics]
                for i in range(0,len(missing_params),50):
                    client.log_batch(run_id,params=missing_params[i:i+50])
                for i in range(0,len(missing_metrics),100):
                    client.log_batch(run_id,metrics=missing_metrics[i:i+100])
                local=temp/model
                local.mkdir()
                payload=local/'payload'
                payload.mkdir()
                for rel,raw in item['files'].items():
                    p=payload/rel
                    p.parent.mkdir(parents=True,exist_ok=True)
                    p.write_bytes(raw)
                client.log_artifacts(run_id,str(payload))
                client.log_artifact(run_id,str(item['checkpoint']),'weights')
                if model in ONNX:
                    flavor=prepare_flavor(item,model,local)
                    client.log_artifacts(run_id,str(flavor),'onnx_model')
                verify_artifacts(client,run_id,expected)
                readback=client.get_run(run_id)
                require(all(readback.data.params.get(k)==v for k,v in params.items()),f'Parameter readback mismatch: {model}')
                require(matching_metrics(readback.data.metrics,desired),f'Metric readback mismatch: {model}')
                client.set_tag(run_id,'roadguard.import_complete','true')
                client.set_terminated(run_id,'FINISHED')
                print(f'IMPORTED {model} | {run_id} | {len(desired)} metrics',flush=True)
            else:
                require(all(run.data.params.get(k)==v for k,v in params.items()) and matching_metrics(run.data.metrics,desired),f'Completed run mismatch: {model}')
                verify_artifacts(client,run_id,expected)
                print(f'REUSED {model} | {run_id}',flush=True)
        except Exception:
            # Don't mark a previously verified finished run failed on a read error.
            if run.data.tags.get('roadguard.import_complete')!='true':
                client.set_terminated(run_id,'FAILED')
            raise
        runs[model]=client.get_run(run_id)
    require(len(client.search_runs([exp_id],max_results=1000))==7,'Unexpected experiment run count')
    return exp_id,runs


def register(client,runs,catalog):
    from mlflow.exceptions import MlflowException
    from mlflow.models import Model
    try:
        registered=client.get_registered_model(REGISTRY)
    except MlflowException as exc:
        if exc.error_code!='RESOURCE_DOES_NOT_EXIST':
            raise
        registered=client.create_registered_model(REGISTRY,description='RoadGuard-OOD historical benchmark reconstruction; ONNX artifacts, API handles preprocessing and NMS.')
    versions=list(client.search_model_versions(f"name = '{REGISTRY}'"))
    selected={}
    for version in versions:
        tags=version.tags
        name=tags.get('experiment')
        require(tags.get('roadguard.import_schema')==IMPORT_TAG and name in ONNX and name not in selected,'Registry contains unrelated or duplicate version; manual review required')
        selected[name]=version
    for model in ('B2','B5_DG'):
        run=runs[model]
        tags={'experiment':model,'roadguard.import_schema':IMPORT_TAG,'onnx_sha256':ONNX[model][0],'checkpoint_sha256':catalog[model]['sha'],'provenance_sha256':ONNX[model][1],'historical_import':'true'}
        source=run.info.artifact_uri.rstrip('/')+'/onnx_model'
        # Ensure the registered directory is a real ONNX flavor, not just an arbitrary file.
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(client.download_artifacts(run.info.run_id,'onnx_model/MLmodel',tmp))
            require('onnx' in Model.load(str(p)).flavors,f'Native ONNX flavor missing: {model}')
        v=selected.get(model)
        if not v:
            v=client.create_model_version(REGISTRY,source=source,run_id=run.info.run_id,tags=tags,description=f'{model} verified ONNX from archived checkpoint; reconstructed registry, not original run ID.')
        v=client.get_model_version(REGISTRY,v.version)
        require(v.status=='READY' and v.run_id==run.info.run_id and v.source.rstrip('/')==source and all(v.tags.get(k)==val for k,val in tags.items()),f'Registry identity mismatch: {model}')
        selected[model]=v
        print(f'REGISTRY READY {model}: version {v.version}',flush=True)
    # Restore the previously selected deployment policy, not reselect on OOD tests.
    # Refuse to overwrite aliases that have been independently changed.
    desired={'champion':str(selected['B5_DG'].version),'rollback':str(selected['B2'].version)}
    before=dict(client.get_registered_model(REGISTRY).aliases)
    require(all(k in desired and str(v)==desired[k] for k,v in before.items()),'Unexpected existing alias; no alias overwritten')
    for alias,version in desired.items():
        if alias not in before:
            client.set_registered_model_alias(REGISTRY,alias,version)
    for alias,version in desired.items():
        require(str(client.get_model_version_by_alias(REGISTRY,alias).version)==version,f'Alias readback failed: {alias}')
    return desired


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit',action='store_true',help='Read-only source audit; no MLflow writes')
    parser.add_argument('--tracking-uri',default='http://127.0.0.1:5000')
    args=parser.parse_args()
    root=Path.cwd()
    require((root/'dvc.yaml').is_file() and (root/'src/api/main.py').is_file(),'Run from RoadGuard-OOD root')
    catalog=audit(root)
    if args.audit:
        return
    os.environ.setdefault('MLFLOW_DISABLE_AGENT_HINT','1')
    os.environ.setdefault('MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR','false')
    from mlflow.tracking import MlflowClient
    client=MlflowClient(tracking_uri=args.tracking_uri,registry_uri=args.tracking_uri)
    client.search_experiments(max_results=1)
    print('MLFLOW SERVER: PASS',flush=True)
    # Validate sources and the ONNX model formats before creating runs.
    import onnx
    for model in ONNX:
        onnx.checker.check_model(str(catalog[model]['onnx'][0]))
    with tempfile.TemporaryDirectory(prefix='roadguard-import-') as tmp:
        exp_id,runs=import_runs(client,catalog,Path(tmp))
        aliases=register(client,runs,catalog)
    report={'created_at_utc':datetime.now(timezone.utc).isoformat(),'kind':'historical_benchmark_reconstruction','git_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),'tracking_uri':args.tracking_uri,'experiment':EXPERIMENT,'experiment_id':exp_id,'runs':{m:{'run_id':r.info.run_id,'metrics':len(catalog[m]['metrics']),'checkpoint_sha256':catalog[m]['sha'],'evaluations':8} for m,r in runs.items()},'evaluations':56,'registry':REGISTRY,'aliases':aliases,'live_deployment_tested':False,'retraining_executed':False}
    out=root/'.local/mlflow'/('final_import_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'.json')
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2),flush=True)
    print('MLFLOW TRACKING AND REGISTRY: PASS',flush=True)
    print('Evidence:',out,flush=True)

if __name__=='__main__':
    main()
