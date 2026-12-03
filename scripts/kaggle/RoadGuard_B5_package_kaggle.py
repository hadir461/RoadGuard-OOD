"""Build an immutable Kaggle upload ZIP from previously audited RoadGuard B5 exports.

Run from the local RoadGuard-OOD repository. Does NOT alter input directories.
Kaggle normally unpacks uploaded Dataset ZIP files into /kaggle/input.
Only image/label pairs from the US train and Norway development validation
are packaged; Windows-absolute data_b5_local.yaml files are excluded.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from pathlib import Path
import shutil
import sys
from zipfile import ZipFile, ZIP_STORED
import json

EXTENSIONS = {'.jpg', '.jpeg', '.png'}
SOURCES = (
    ('roadguard_b5_us_v1', 'train', 4803),
    ('roadguard_b5_norway_dev_v1', 'val', 1600),
)

def inventory(base: Path, name: str, split: str, expected: int):
    data_root = base / name
    img_dir = data_root / 'images' / split
    lab_dir = data_root / 'labels' / split
    if not img_dir.is_dir() or not lab_dir.is_dir():
        raise ValueError(f'Dossier images/labels manquant : {data_root} (split={split})')
    imgs = sorted((p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS), key=lambda x: x.name.casefold())
    labs = sorted((p for p in lab_dir.iterdir() if p.is_file() and p.suffix.lower() == '.txt'), key=lambda x: x.name.casefold())
    if len(imgs) != expected or len(labs) != expected:
        raise ValueError(f'{name}: effectifs incorrects images={len(imgs)} labels={len(labs)}, attendu={expected}')
    img_stems = [p.stem.casefold() for p in imgs]
    lab_stems = [p.stem.casefold() for p in labs]
    if len(set(img_stems)) != expected or len(set(lab_stems)) != expected or set(img_stems) != set(lab_stems):
        raise ValueError(f'{name}: doublons de noms ou associations image/label non conformes')
    if any(p.stat().st_size <= 0 for p in imgs):
        raise ValueError(f'{name}: au moins une image vide')
    files = []
    for p in imgs + labs:
        rel = p.relative_to(data_root).as_posix()
        files.append((p, f'{name}/{rel}'))
    bytes_total = sum(p.stat().st_size for p in imgs + labs)
    print(f'{name} : {expected} images, {expected} labels, {bytes_total/1024**3:.2f} Gio', flush=True)
    return files, {'images': expected, 'labels': expected, 'role': 'training' if split == 'train' else 'development-validation', 'bytes': bytes_total}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=Path('.'), help='Racine RoadGuard-OOD')
    parser.add_argument('--output', type=Path, default=Path(r'C:\RoadGuard-Datasets\RoadGuard_B5_Kaggle_Data_v1.zip'))
    args = parser.parse_args()
    base = args.project.resolve() / 'data' / 'processed'
    if not base.is_dir():
        parser.error(f'Dossier processed absent : {base}')
    output = args.output.resolve()
    tmp = output.with_name(output.name + '.partial')
    if output.exists() or tmp.exists():
        parser.error(f'Archive cible ou partielle existe déjà : {output} / {tmp}. Ne rien écraser.')
    if not output.parent.is_dir():
        parser.error(f'Dossier destination absent : {output.parent}')

    files = []
    meta = {'project': 'RoadGuard-OOD', 'dataset_version': 'B5_US_Norway_DEV_v1', 'regions': {},
            'notes': ['US = training only; Norway = development validation only',
                      'India/Japan existing Kaggle inputs are NOT duplicated',
                      'Czech remains excluded; Windows-path YAML files are deliberately omitted']}
    for name, split, expected in SOURCES:
        f, summary = inventory(base, name, split, expected)
        files.extend(f)
        meta['regions'][name] = summary
    if len({arc.casefold() for _, arc in files}) != len(files):
        raise ValueError('Collision de chemins ZIP')
    required = sum(p.stat().st_size for p, _ in files)
    free = shutil.disk_usage(output.parent).free
    print(f'ZIP non compressé prévu : ~{required/1024**3:.2f} Gio; espace libre : {free/1024**3:.2f} Gio', flush=True)
    if free < required + 256 * 1024**2:
        parser.error('Espace disque insuffisant pour le ZIP et la marge de sécurité')
    meta['total_images'] = sum(s['images'] for s in meta['regions'].values())
    meta['total_labels'] = sum(s['labels'] for s in meta['regions'].values())
    try:
        with ZipFile(tmp, 'w', compression=ZIP_STORED, allowZip64=True) as z:
            for i, (file, member) in enumerate(files, 1):
                z.write(file, member)
                if i % 1000 == 0:
                    print(f'  fichiers archivés : {i}/{len(files)}', flush=True)
            z.writestr('B5_PACKAGE_MANIFEST.json', json.dumps(meta, indent=2, ensure_ascii=False), compress_type=ZIP_STORED)
        with ZipFile(tmp) as z:
            if len(z.namelist()) != len(files) + 1:
                raise ValueError('Nombre de fichiers ZIP incohérent')
            corrupted = z.testzip()
            if corrupted is not None:
                raise ValueError(f'Fichier ZIP corrompu : {corrupted}')
        tmp.rename(output)
    except Exception:
        print(f'Echec : archive partielle possible dans {tmp}. Les données sources restent inchangées.', file=sys.stderr)
        raise
    h = hashlib.sha256()
    with output.open('rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    print('\n=== PACKAGE KAGGLE PRET ===')
    print('ZIP :', output)
    print('Taille (Gio) :', round(output.stat().st_size / 1024**3, 3))
    print('SHA256 :', h.hexdigest())
    print('Images totales :', meta['total_images'])
    print('Labels totaux :', meta['total_labels'])
    print('Originals B0-B4, USA, Norway inchangés. Aucun entraînement.')

if __name__ == '__main__':
    main()
