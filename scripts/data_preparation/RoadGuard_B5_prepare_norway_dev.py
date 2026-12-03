#!/usr/bin/env python3
"""RoadGuard B5: create a reproducible Norway development-validation subset.

Read Norway TRAIN annotated pairs directly from original ZIP; do not extract Norway
TEST (unlabeled) or change existing B0-B4 and US data. Select a fixed-seed
UNIFORM sample by image ID (not by labels) to preserve domain proportions.

Preflight on selected images: verify image decoding, XML geometry, dimensions,
SHA256 internal duplicates, SHA256 matches against source inventory + US export,
and dHash<=4 potential matches against ALL historical data. Reports are written
before export; ambiguous cross-source similarities block export for review.

When explicitly requested, the --exclude-internal-duplicate-groups option removes
all selected copies of any identical-content Norway group; original ZIP unchanged.
The exported images are referenced as a separate *validation* dataset only.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path, PurePosixPath
import random
import re
import shutil
from zipfile import ZipFile
import xml.etree.ElementTree as ET
from PIL import Image

CLASSES = ("D00", "D10", "D20", "D40")
CLASS_IDS = {c: i for i,c in enumerate(CLASSES)}
IMAGES_PREFIX = "norway/train/images/"
XML_PREFIX = "norway/train/annotations/"
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")


def hexsha(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def dhash(img: Image.Image) -> int:
    gray = img.convert("L")
    try:
        small = gray.resize((9,8), Image.Resampling.LANCZOS)
        try:
            pixels = list(small.get_flattened_data() if hasattr(small, "get_flattened_data") else small.getdata())
        finally:
            small.close()
    finally:
        gray.close()
    bits = 0
    for y in range(8):
        for x in range(8):
            bits = (bits << 1) | int(pixels[y*9+x] > pixels[y*9+x+1])
    return bits


def bands(value: int):
    # For Hamming <= 4 among 5 disjoint bands, at least one band is identical.
    width, extra = divmod(64, 5)
    offset = 0
    for i in range(5):
        size = width + (i < extra)
        yield i, (value >> offset) & ((1 << size)-1)
        offset += size


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def save_csv(path, columns, records):
    with path.open("x", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        writer.writerows(records)


def get_history(manifest):
    rows = csv_rows(manifest)
    if not rows or not {"image_path", "sha256", "dhash64", "country"} <= set(rows[0]):
        raise ValueError("Colonnes image_path, sha256, dhash64, country attendues dans manifest.csv")
    sha_idx = defaultdict(list)
    near_hashes = defaultdict(list)
    near_idx = defaultdict(set)
    for row in rows:
        sha = row["sha256"].lower()
        dh = row["dhash64"].lower()
        if not re.fullmatch(r"[a-f0-9]{64}", sha) or not re.fullmatch(r"[a-f0-9]{16}", dh):
            raise ValueError("Empreinte historique invalide dans manifest.csv")
        sha_idx[sha].append((row["image_path"], row["country"]))
        val = int(dh, 16)
        near_hashes[val].append((row["image_path"], row["country"]))
    for val in near_hashes:
        for band in bands(val):
            near_idx[band].add(val)
    return sha_idx, near_hashes, near_idx, len(rows)


def verify_us(us_dataset, us_manifest):
    data_yaml = us_dataset / "data_b5_local.yaml"
    if not data_yaml.is_file():
        raise ValueError(f"Configuration US absente : {data_yaml}")
    cfg = json.loads(data_yaml.read_text(encoding="utf-8"))
    if cfg.get("names") != list(CLASSES) or not isinstance(cfg.get("train"), list) or len(cfg["train"]) != 2:
        raise ValueError("Configuration B5 US inattendue, vérifier data_b5_local.yaml")
    for split, paths in (("train", cfg["train"]), ("val", [cfg["val"]]), ("test", [cfg["test"]])):
        for p in paths:
            if not Path(p).is_dir():
                raise ValueError(f"Chemin {split} inexistant : {p}")
    if Path(cfg["train"][1]).resolve() != (us_dataset / "images" / "train").resolve():
        raise ValueError("Second dossier d'entraînement n'est pas celui de l'export US")
    rows = csv_rows(us_manifest)
    kept = [r for r in rows if r.get("status") == "included"]
    if not kept or len({r["sha256"] for r in kept}) != len(kept):
        raise ValueError("Manifeste US vide ou SHA de doublons présents")
    for row in kept:
        im = us_dataset / row["image_path"]
        lab = us_dataset / row["label_path"]
        if not im.is_file() or not lab.is_file():
            raise ValueError(f"Fichier export US absent : {row['source_image']}")
    return cfg, {r["sha256"].lower(): r["source_image"] for r in kept}, len(kept)


def read_norway_pairs(z):
    images, xmls = {}, {}
    for item in z.infolist():
        if item.is_dir():
            continue
        path = PurePosixPath(item.filename)
        if ".." in path.parts:
            raise ValueError(f"Chemin ZIP non autorisé : {item.filename}")
        low = item.filename.lower()
        stem = path.stem.casefold()
        if low.startswith(IMAGES_PREFIX) and path.suffix.lower() in IMAGE_SUFFIXES:
            if stem in images:
                raise ValueError(f"Image Norway ambiguë : {stem}")
            images[stem] = item.filename
        elif low.startswith(XML_PREFIX) and path.suffix.lower() == ".xml":
            if stem in xmls:
                raise ValueError(f"XML Norway ambigu : {stem}")
            xmls[stem] = item.filename
    if not images or set(images) != set(xmls):
        raise ValueError(f"Paires Norway invalides : images={len(images)} XML={len(xmls)}, "
                         f"sans XML={len(set(images)-set(xmls))}, XML sans image={len(set(xmls)-set(images))}")
    return images, xmls


def parse_xml(blob, name):
    root = ET.fromstring(blob)
    if root.tag != "annotation":
        raise ValueError(f"Racine XML inattendue : {name}")
    w = int(root.findtext("size/width", "0"))
    h = int(root.findtext("size/height", "0"))
    if w <= 0 or h <= 0:
        raise ValueError(f"Dimensions XML invalides : {name}")
    classes, labels = Counter(), []
    for obj in root.findall("object"):
        cls = (obj.findtext("name") or "").strip()
        if cls not in CLASS_IDS:
            raise ValueError(f"Classe hors taxonomie ({cls}) dans {name}")
        try:
            x1,y1,x2,y2 = [float(obj.findtext(f"bndbox/{coord}", "nan"))
                           for coord in ("xmin", "ymin", "xmax", "ymax")]
        except (TypeError, ValueError) as ex:
            raise ValueError(f"Boîte non numérique dans {name}") from ex
        if not (all(map(math.isfinite, (x1,y1,x2,y2))) and
                0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
            raise ValueError(f"Boîte hors image / dégénérée dans {name}")
        cx, cy = (x1+x2)/(2*w), (y1+y2)/(2*h)
        bw, bh = (x2-x1)/w, (y2-y1)/h
        labels.append(f"{CLASS_IDS[cls]} {cx:.12f} {cy:.12f} {bw:.12f} {bh:.12f}\n")
        classes[cls] += 1
    return (w,h), "".join(labels), classes


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archive", type=Path, required=True)
    ap.add_argument("--historical-manifest", type=Path, required=True)
    ap.add_argument("--us-dataset", type=Path, required=True)
    ap.add_argument("--us-manifest", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--sample-size", type=int, default=1600)
    ap.add_argument("--seed", type=int, default=20261123)
    ap.add_argument("--export", action="store_true", help="Écrire le nouveau dataset de validation Norway")
    ap.add_argument("--exclude-internal-duplicate-groups", action="store_true",
                    help="Exclure les deux copies de chaque groupe SHA Norway du sous-ensemble")
    args = ap.parse_args()
    if not (args.archive.is_file() and args.historical_manifest.is_file() and args.us_manifest.is_file()):
        ap.error("Archive Norway, manifeste historique ou manifeste US introuvable")
    if args.sample_size < 1:
        ap.error("--sample-size doit être strictement positif")
    if args.report.exists() or (args.export and args.output.exists()):
        ap.error("Rapport ou sortie existent déjà : utiliser un nouveau suffixe v2, ne rien écraser")
    cfg, us_hashes, us_count = verify_us(args.us_dataset, args.us_manifest)
    historic_shas, known_near, near_idx, nhist = get_history(args.historical_manifest)
    print(f"Historique : {nhist} entrées ; export US : {us_count} images", flush=True)
    print("Norway : vérification et sélection reproductible en cours...", flush=True)
    records, stats = [], Counter()
    with ZipFile(args.archive) as z:
        images, xmls = read_norway_pairs(z)
        if args.sample_size > len(images):
            ap.error(f"Taille demandée {args.sample_size} > {len(images)} images Norway")
        # Uniform image selection, never class-stratified, to preserve background prevalence.
        chosen = sorted(random.Random(args.seed).sample(sorted(images), args.sample_size))
        hist_matches, us_matches, near_matches = [], [], []
        sha_groups = defaultdict(list)
        for index, stem in enumerate(chosen, 1):
            img_name, xml_name = images[stem], xmls[stem]
            wh, label, classes = parse_xml(z.read(xml_name), xml_name)
            blob = z.read(img_name)
            digest = hexsha(blob)
            with Image.open(BytesIO(blob)) as image:
                image.load()
                if image.size != wh:
                    raise ValueError(f"Dimensions image/XML différentes : {stem}")
                if image.getexif().get(274,1) != 1:
                    raise ValueError(f"EXIF orientation non standard : {stem}")
                visual = dhash(image)
            sha_groups[digest].append(stem)
            for old_path, old_country in historic_shas.get(digest, []):
                hist_matches.append(dict(norway=stem, historical_path=old_path, historical_country=old_country))
            if digest in us_hashes:
                us_matches.append(dict(norway=stem, us_image=us_hashes[digest]))
            candidates = set()
            for band in bands(visual):
                candidates.update(near_idx.get(band, ()))
            for val in candidates:
                dist = (val ^ visual).bit_count()
                if dist <= 4:
                    for p, country in known_near[val]:
                        near_matches.append(dict(norway=stem, historical_path=p, historical_country=country, dhash_distance=dist))
            records.append(dict(stem=stem, image=img_name, xml=xml_name,
                                sha256=digest, width=wh[0], height=wh[1],
                                labels=label, objects=sum(classes.values()),
                                D00=classes['D00'], D10=classes['D10'], D20=classes['D20'], D40=classes['D40']))
            stats['empty_xml'] += not label
            for c in CLASSES:
                stats[c] += classes[c]
                stats[f'{c}_images'] += classes[c] > 0
            if index % 200 == 0:
                print(f"  images Norway vérifiées : {index}/{len(chosen)}", flush=True)
    duplicates = [(s, stems) for s, stems in sha_groups.items() if len(stems) > 1]
    excluded = {s for sha, stems in duplicates for s in stems}
    for r in records:
        r['status'] = ('excluded_internal_sha_group' if r['stem'] in excluded else 'included')
    summary = dict(country='Norway', origin_zip=str(args.archive), source_partition='Norway/train',
                   sample_scheme='simple_random_without_replacement_over_all_annotated_train_images',
                   random_seed=args.seed, sampled=len(records), total_source_images=len(images),
                   internal_duplicate_groups=len(duplicates), excluded_if_policy_selected=len(excluded),
                   exact_historical_pairs=len(hist_matches), exact_us_pairs=len(us_matches),
                   near_historical_candidate_pairs=len(near_matches),
                   country_counts_within_sample=dict(stats),
                   caution='Norway is a DEVELOPMENT validation source. Do not report it as a blind final test. Czech is excluded from training/tuning; earlier evaluations explored Czech.')
    args.report.mkdir(parents=True)
    (args.report / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    save_csv(args.report / 'sample_manifest.csv',
             ('stem','image','xml','sha256','width','height','objects','D00','D10','D20','D40','status'),
             [{k:v for k,v in row.items() if k != 'labels'} for row in records])
    save_csv(args.report / 'internal_duplicates.csv', ('sha256','stems'),
             [{'sha256':digest,'stems':';'.join(stems)} for digest,stems in duplicates])
    save_csv(args.report / 'exact_historical.csv', ('norway','historical_path','historical_country'), hist_matches)
    save_csv(args.report / 'exact_us.csv', ('norway','us_image'), us_matches)
    save_csv(args.report / 'near_historical_candidates.csv',
             ('norway','historical_path','historical_country','dhash_distance'), near_matches)
    print('Précontrôle Norway :', json.dumps({
        'sampled':len(records), 'empty_xml':stats['empty_xml'],
        'D00':stats['D00'], 'D10':stats['D10'], 'D20':stats['D20'], 'D40':stats['D40'],
        'internal_duplicate_groups':len(duplicates),
        'exact_historical_pairs':len(hist_matches), 'exact_us_pairs':len(us_matches),
        'near_historical_candidates':len(near_matches)}, ensure_ascii=False), flush=True)
    print('Rapports :', args.report, flush=True)
    if not args.export:
        print('MODE CONTROLE : aucun export Norway écrit')
        return
    if (hist_matches or us_matches or near_matches):
        raise ValueError('EXPORT BLOQUE : correspondances exactes/candidates avec historique ou USA; consulter les rapports')
    if duplicates and not args.exclude_internal_duplicate_groups:
        raise ValueError('EXPORT BLOQUE : doublons internes Norway; politique explicite d\'exclusion requise')
    kept = [r for r in records if r['stem'] not in excluded]
    if not kept:
        raise ValueError('Aucune image Norway conservée')
    # Use ZIP member lengths to check free space before any copy.
    with ZipFile(args.archive) as z:
        estimate = sum(z.getinfo(r['image']).file_size for r in kept)
    parent = args.output.resolve().parent
    base = parent
    while not base.exists():
        base = base.parent
    free = shutil.disk_usage(base).free
    if free < estimate * 1.2 + 100 * 1024 * 1024:
        raise ValueError(f'Espace disque insuffisant : ~{estimate/1e9:.2f} Go d\'images, libres ~{free/1e9:.2f} Go')
    if args.output.exists():
        raise ValueError('Destination Norway existe déjà')
    # Staging directory: destination is only published after complete verification.
    stage = args.output.with_name(args.output.name + '.staging')
    if stage.exists():
        raise ValueError(f'Dossier staging déjà présent : {stage}')
    imgdir = stage / 'images' / 'val'
    labdir = stage / 'labels' / 'val'
    imgdir.mkdir(parents=True)
    labdir.mkdir(parents=True)
    with ZipFile(args.archive) as z:
        for index, r in enumerate(kept, 1):
            ext = PurePosixPath(r['image']).suffix.lower()
            dest = f"Norway__{r['stem']}{ext}"
            data = z.read(r['image'])
            if hexsha(data) != r['sha256']:
                raise ValueError(f'ZIP Norway modifié depuis le contrôle : {r["stem"]}')
            target_image = imgdir / dest
            target_image.write_bytes(data)
            if hexsha(target_image.read_bytes()) != r['sha256']:
                raise ValueError(f'Copie Norway non identique : {r["stem"]}')
            (labdir / (Path(dest).stem+'.txt')).write_text(r['labels'], encoding='utf-8')
            if index % 200 == 0:
                print(f'  export Norway : {index}/{len(kept)}', flush=True)
    # YAML must point to final destination, not staging.
    cfg['val'] = (args.output.resolve() / 'images' / 'val').as_posix()
    (stage/'data_b5_norway_dev.yaml').write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding='utf-8')
    stage.rename(args.output)
    summary['export'] = dict(images=len(kept), objects=sum(r['objects'] for r in kept),
                             excluded_internal_duplicates=len(excluded),
                             root=str(args.output), yaml=str(args.output/'data_b5_norway_dev.yaml'))
    (args.report/'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'EXPORT NORWAY TERMINE : {len(kept)} images de VALIDATION uniquement ; {len(excluded)} copies internes exclues')
    print(f'YAML Norway : {args.output / "data_b5_norway_dev.yaml"}')
    print('Original ZIP, Czech et datasets B0-B4 inchangés ; aucun entraînement.')


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, ET.ParseError) as exc:
        raise SystemExit(f'ECHEC : {exc}')
