"""Offline, exploratory input drift audit. Does not change datasets or models."""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import random
import subprocess

import numpy as np
from PIL import Image, ImageOps

FEATURES = {
    'log2_pixels': np.array([0, 16, 18, 20, 22, 24, 26, 64]),
    'aspect_ratio': np.array([0, .75, 1, 1.25, 1.5, 1.75, 2, 2.5, 4, np.inf]),
    'brightness': np.linspace(0, 256, 9),
    'contrast': np.linspace(0, 128, 9),
}


def select(folder, count, seed):
    files = sorted(p for p in folder.rglob('*') if p.is_file() and p.suffix.lower() in {'.jpg', '.jpeg', '.png'})
    if len(files) < count:
        raise RuntimeError(f'Only {len(files)} images in {folder}; need {count}')
    return len(files), random.Random(seed).sample(files, count)


def extract(path):
    with Image.open(path) as original:
        image = ImageOps.exif_transpose(original)
        w, h = image.size
        gray = np.asarray(image.convert('L').resize((128, 128), Image.Resampling.BILINEAR), dtype=np.float64)
    return [np.log2(w*h), w/h, float(gray.mean()), float(gray.std())]


def histogram(values, edges):
    counts = np.histogram(values, bins=edges)[0]
    if counts.sum() != len(values):
        raise RuntimeError('Values outside fixed histogram bins')
    return counts / len(values)


def compare(a, b, edges, rng, permutations):
    # Total variation distance: half the L1 distance between histograms.
    p, q = histogram(a, edges), histogram(b, edges)
    tv = float(np.abs(p-q).sum()/2)
    combined = np.concatenate([a,b])
    exceed = 0
    for _ in range(permutations):
        shuffled = rng.permutation(combined)
        left = histogram(shuffled[:len(a)], edges)
        right = histogram(shuffled[len(a):], edges)
        exceed += int(np.abs(left-right).sum()/2 >= tv - 1e-12)
    return {'reference_mean':float(a.mean()), 'comparison_mean':float(b.mean()),
            'reference_histogram':p.tolist(), 'comparison_histogram':q.tolist(),
            'bin_edges':[float(x) if np.isfinite(x) else None for x in edges],
            'tv_distance':tv, 'permutation_p':(exceed+1)/(permutations+1)}


def holm(records):
    ordered = sorted(records, key=lambda k:records[k]['permutation_p'])
    running = 0.0
    for i, k in enumerate(ordered):
        running = max(running, min(1.0, (len(ordered)-i)*records[k]['permutation_p']))
        records[k]['holm_adjusted_p'] = running
        records[k]['exploratory_signal'] = running <= .05


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, default=Path('data/processed/roadguard_b0_5k/images/val'))
    parser.add_argument('--comparison', type=Path, default=Path('data/processed/roadguard_b5_norway_dev_v1/images/val'))
    parser.add_argument('--output', type=Path, default=Path('.local/monitoring'))
    parser.add_argument('--sample', type=int, default=200)
    parser.add_argument('--permutations', type=int, default=999)
    args = parser.parse_args()
    if args.sample < 2 or args.permutations < 1:
        raise ValueError('Invalid sample or permutation count')
    for folder in (args.reference, args.comparison):
        if not folder.is_dir():
            raise RuntimeError(f'Missing input folder: {folder}')
    if args.reference.resolve() == args.comparison.resolve():
        raise RuntimeError('The two domains must be different')
    report = {'kind':'offline_exploratory_input_drift', 'seed':42, 'sample_per_domain':args.sample,
              'permutations':args.permutations, 'alpha':.05, 'features':{}, 'domains':{},
              'limitations':['Permutation test assumes exchangeable independent observations under the null; road images may be correlated.', 'No ground-truth performance or concept drift measured.', 'Not a live drift alert or an automatic retraining trigger.', 'Only selected low-level image features are compared.']}
    git = subprocess.run(['git','rev-parse','HEAD'], capture_output=True, text=True)
    report['git_commit'] = git.stdout.strip() if git.returncode == 0 else None
    arrays = []
    for name, folder in [('reference',args.reference),('comparison',args.comparison)]:
        total, files = select(folder,args.sample,42)
        print(f'{name}: {total} available; {len(files)} selected', flush=True)
        values = []
        samples = []
        for i, path in enumerate(files, 1):
            values.append(extract(path))
            with path.open('rb') as f:
                samples.append({'file':path.relative_to(folder).as_posix(), 'sha256':hashlib.file_digest(f,'sha256').hexdigest()})
            if i % 50 == 0:
                print(f'  {i}/{len(files)} decoded', flush=True)
        arrays.append(np.asarray(values,dtype=np.float64))
        report['domains'][name] = {'folder':folder.as_posix(),'available':total,'samples':samples}
    rng = np.random.default_rng(42)
    for j,(name,edges) in enumerate(FEATURES.items()):
        report['features'][name] = compare(arrays[0][:,j],arrays[1][:,j],edges,rng,args.permutations)
    holm(report['features'])
    for name,r in report['features'].items():
        print(f"{name}: ref={r['reference_mean']:.4f} comparison={r['comparison_mean']:.4f} TV={r['tv_distance']:.4f} p_adj={r['holm_adjusted_p']:.4f} signal={r['exploratory_signal']}")
    report['exploratory_signal_detected'] = any(r['exploratory_signal'] for r in report['features'].values())
    report['created_at_utc'] = datetime.now(timezone.utc).isoformat()
    args.output.mkdir(parents=True,exist_ok=True)
    target = args.output / ('data-drift-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')+'.json')
    with target.open('x',encoding='utf-8') as f:
        json.dump(report,f,indent=2,allow_nan=False)
    print('Exploratory signal detected:',report['exploratory_signal_detected'])
    print('Evidence:',target)
    print('OFFLINE DATA DRIFT AUDIT: PASS')


if __name__ == '__main__':
    main()
