# B5 US PRE-FLIGHT V3: duplicate-aware audit and explicit exclusion of entire exact-duplicate groups.
"""RoadGuard-OOD B5: prepare United_States TRAIN, preserving every B0-B4 split.

The default check fully decodes all US train images from the ZIP, checks their
XML/boxes, and compares image SHA-256 + RDD dHash against the historical
manifest. Internal identical images are recorded in a CSV, never silently dropped. It writes a *new* preflight report (never into raw data).

--export executes the same checks, then writes a new, separate YOLO training
source with one independent copy per image and a JSON-compatible dataset YAML.
The YAML references the existing train/val/test_id directories without copying
or altering them. Czech/Norway are never opened as training sources.

Important: near-duplicate candidates are indicators for human review, not
verified duplicates. Export is always blocked on historical exact/near matches.
An explicitly selected conservative policy can exclude ALL images from EVERY
internal exact-duplicate group (even when annotations disagree). No originals
are changed. Every exclusion is logged. All reports are saved first.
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
import re
import shutil
from zipfile import ZipFile, BadZipFile
import xml.etree.ElementTree as ET

from PIL import Image, UnidentifiedImageError

CLASSES = ("D00", "D10", "D20", "D40")
CLASS_ID = {c: i for i, c in enumerate(CLASSES)}
SUFFIXES = (".jpg", ".jpeg", ".png")
XML_PREFIX = "united_states/train/annotations/"
IMG_PREFIX = "united_states/train/images/"
REPORT_FILES = ("summary.json", "near_heldout_candidates.csv", "exact_cross_matches.csv", "internal_us_exact_duplicates.csv", "b5_us_export_manifest.csv")


def sha(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def dhash(img: Image.Image) -> int:
    gray = img.convert("L")
    try:
        small = gray.resize((9, 8), Image.Resampling.LANCZOS)
        try:
            pixels = list(small.get_flattened_data())
        finally:
            small.close()
    finally:
        gray.close()
    bits = 0
    for y in range(8):
        for x in range(8):
            bits = (bits << 1) | int(pixels[y*9+x] > pixels[y*9+x+1])
    return bits


def bands(value: int, threshold=4):
    n = threshold + 1
    width, extra = divmod(64, n)
    offset = 0
    for band in range(n):
        size = width + (band < extra)
        yield (band, (value >> offset) & ((1 << size) - 1))
        offset += size


def read_csv(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, fields, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def load_history(manifest_path: Path, split_path: Path):
    manifest = read_csv(manifest_path)
    split = read_csv(split_path)
    if not manifest or not split:
        raise ValueError("Manifestes historiques vides")
    if not {"country", "image_path", "sha256", "dhash64"} <= set(manifest[0]):
        raise ValueError("Colonnes absentes dans manifest.csv")
    if not {"source_image", "split"} <= set(split[0]):
        raise ValueError("Colonnes absentes dans split_manifest.csv")
    by_source = {r["source_image"]: r["split"] for r in split}
    if len(by_source) != len(split):
        raise ValueError("Sources dupliquées dans le split_manifest")
    historical_sha = defaultdict(list)
    index = defaultdict(set)
    unique_hashes = defaultdict(list)
    for row in manifest:
        if not re.fullmatch(r"[0-9a-fA-F]{64}", row["sha256"]):
            raise ValueError("SHA-256 absent dans le manifeste historique")
        if not re.fullmatch(r"[0-9a-fA-F]{16}", row["dhash64"]):
            raise ValueError("dHash absent dans le manifeste historique")
        orig_path = row["image_path"]
        role = by_source.get(orig_path, "excluded")
        historical_sha[row["sha256"]].append((orig_path, role, row["country"]))
        # All historical images are checked: excluded original images may bridge splits.
        digest = int(row["dhash64"], 16)
        unique_hashes[digest].append((orig_path, role, row["country"]))
    for val in unique_hashes:
        for key in bands(val):
            index[key].add(val)
    return historical_sha, index, unique_hashes, len(manifest), len(split)


def load_pairs(z: ZipFile):
    images, xmls = {}, {}
    for info in z.infolist():
        if info.is_dir():
            continue
        path = PurePosixPath(info.filename)
        if len(path.parts) < 4 or ".." in path.parts:
            continue
        lowered = info.filename.lower()
        stem = path.stem.casefold()
        if lowered.startswith(IMG_PREFIX) and path.suffix.lower() in SUFFIXES:
            if stem in images:
                raise ValueError(f"Image ambigüe: {stem}")
            images[stem] = info.filename
        if lowered.startswith(XML_PREFIX) and path.suffix.lower() == ".xml":
            if stem in xmls:
                raise ValueError(f"XML ambigu: {stem}")
            xmls[stem] = info.filename
    if not images or set(images) != set(xmls):
        raise ValueError(f"Associations train non conformes: images={len(images)} XML={len(xmls)}, "
                         f"images sans XML={len(set(images)-set(xmls))}, "
                         f"XML sans images={len(set(xmls)-set(images))}")
    return images, xmls


def scan(args):
    archive = args.archive.resolve()
    if not archive.is_file():
        raise ValueError(f"ZIP introuvable: {archive}")
    historic_sha, idx, hashes, old_count, old_split_count = load_history(
        args.historical_manifest, args.split_manifest)
    if old_count < 1000 or old_split_count < 1000:
        raise ValueError("Inventaire historique anormalement petit")
    totals = Counter()
    sizes = defaultdict(Counter)
    exact, near = [], []
    sampled = Counter()
    us_sha = {}
    internal_duplicates = []
    export_rows = []
    with ZipFile(archive) as z:
        images, xmls = load_pairs(z)
        print(f"Source United_States TRAIN : {len(images)} images/XML", flush=True)
        for number, stem in enumerate(sorted(images), 1):
            img_name, xml_name = images[stem], xmls[stem]
            xml = ET.fromstring(z.read(xml_name))
            if xml.tag != "annotation":
                raise ValueError(f"Racine XML inattendue: {xml_name}")
            width = int(xml.findtext("size/width", "0"))
            height = int(xml.findtext("size/height", "0"))
            if min(width, height) <= 0:
                raise ValueError(f"Dimensions invalides: {xml_name}")
            blob = z.read(img_name)
            digest = sha(blob)
            with Image.open(BytesIO(blob)) as img:
                img.load()
                if img.size != (width, height):
                    raise ValueError(f"Dimensions XML/image incompatibles: {stem}")
                if img.getexif().get(274, 1) != 1:
                    raise ValueError(f"Orientation EXIF non standard: {stem}")
                perceptual = dhash(img)
            for previous in historic_sha.get(digest, []):
                exact.append({"us_image": img_name, "historical_image": previous[0],
                              "historical_split": previous[1], "historical_country": previous[2]})
            # Do not abort a full inventory at the first repeated image.
            # Retain a deterministic record, compare target annotations, and BLOCK export
            # until duplicate groups are reviewed and a deduplication policy is agreed.
            labels = []
            for obj in xml.findall("object"):
                cls = (obj.findtext("name") or "").strip()
                if cls not in CLASS_ID:
                    raise ValueError(f"Classe hors taxonomie '{cls}' dans {xml_name}")
                try:
                    x1, y1, x2, y2 = [float(obj.findtext(f"bndbox/{field}", "nan"))
                                         for field in ("xmin", "ymin", "xmax", "ymax")]
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"Boîte mal formée dans {xml_name}") from exc
                if not (all(map(math.isfinite, (x1, y1, x2, y2)))
                        and 0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                    raise ValueError(f"Boîte invalide: {xml_name}")
                xc, yc = (x1 + x2) / (2*width), (y1 + y2) / (2*height)
                bw, bh = (x2-x1)/width, (y2-y1)/height
                labels.append(f"{CLASS_ID[cls]} {xc:.12f} {yc:.12f} {bw:.12f} {bh:.12f}\n")
                totals[cls] += 1
                size = bw * bh
                sizes[cls]["tiny_lt_1pct" if size < .01 else "medium_1_5pct" if size < .05 else "large_ge_5pct"] += 1
            label_content = "".join(labels)
            label_signature = tuple(sorted(labels))
            previous = us_sha.get(digest)
            if previous is not None:
                original_stem, original_name, original_signature = previous
                internal_duplicates.append({
                    "sha256": digest,
                    "first_stem": original_stem,
                    "duplicate_stem": stem,
                    "first_image": original_name,
                    "duplicate_image": img_name,
                    "target_labels_equivalent": label_signature == original_signature,
                })
            else:
                us_sha[digest] = (stem, img_name, label_signature)
            totals["images"] += 1
            totals["empty_xml"] += int(not labels)
            matches = set()
            for key in bands(perceptual):
                matches.update(idx.get(key, ()))
            for other_hash in sorted(matches):
                dist = (other_hash ^ perceptual).bit_count()
                if dist > 4:
                    continue
                for path, split, country in hashes[other_hash]:
                    if split not in {"val_id", "test_id", "test_ood"}:
                        continue
                    sampled[split] += 1
                    # Retain every held-out candidate for review, not automatic deletion.
                    near.append({"us_image": img_name, "historical_image": path,
                                 "historical_split": split, "historical_country": country,
                                 "distance": dist})
            export_rows.append((img_name, stem, digest, label_content))
            if number % 500 == 0:
                print(f"  contrôlées : {number}/{len(images)}", flush=True)
    totals["near_heldout_candidates"] = len(near)
    totals["exact_historical_matches"] = len(exact)
    totals["internal_exact_duplicate_extra_images"] = len(internal_duplicates)
    totals["internal_duplicate_annotation_conflicts"] = sum(
        not r["target_labels_equivalent"] for r in internal_duplicates
    )
    return totals, sizes, exact, near, internal_duplicates, export_rows, old_count, old_split_count


def export(args, rows, totals, duplicates):
    """Export only validated, unique-image US examples. No source modifications.

    If explicitly requested, exclude every member of any duplicated SHA group,
    not simply the 'later' member, so a conflicting GT never enters training.
    """
    if args.output.exists():
        raise ValueError("Destination B5 déjà présente : export refusé pour ne rien écraser")
    excluded_shas = {d["sha256"] for d in duplicates}
    if excluded_shas and not args.exclude_internal_duplicate_groups:
        raise ValueError("Groupes de doublons internes non résolus : activer explicitement "
                         "--exclude-internal-duplicate-groups pour exclure tous leurs membres")
    # Calculate before touching disk. Avoid accidentally discarding the entire source.
    excluded = sum(digest in excluded_shas for _, _, digest, _ in rows)
    if totals["images"] - excluded < 1:
        raise ValueError("Aucune image éligible après exclusion")
    args.output.mkdir(parents=True)
    images = args.output / "images" / "train"
    labels = args.output / "labels" / "train"
    images.mkdir(parents=True)
    labels.mkdir(parents=True)
    paths = set()
    manifest = []
    with ZipFile(args.archive) as archive:
        for name, stem, digest, label_content in rows:
            if digest in excluded_shas:
                manifest.append({"source_image": name, "sha256": digest,
                                 "status": "excluded_exact_duplicate_group",
                                 "image_path": "", "label_path": "", "label_sha256": ""})
                continue
            dest = f"United_States__{stem}__{digest[:12]}{Path(name).suffix.lower()}"
            if dest.casefold() in paths:
                raise ValueError("Collision dans les noms de sortie")
            paths.add(dest.casefold())
            img_path = images / dest
            label_path = labels / f"{Path(dest).stem}.txt"
            # Re-open one image at a time to avoid keeping 4805 JPEGs in RAM.
            blob = archive.read(name)
            if sha(blob) != digest:
                raise ValueError(f"Image source différente du précontrôle : {name}")
            img_path.write_bytes(blob)
            with label_path.open("x", encoding="utf-8", newline="\n") as stream:
                stream.write(label_content)
            if hashlib.sha256(img_path.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Copie image non identique : {name}")
            if label_path.read_text(encoding="utf-8") != label_content:
                raise ValueError(f"Label différent de la conversion : {name}")
            manifest.append({"source_image": name, "sha256": digest, "status": "included",
                             "image_path": img_path.relative_to(args.output).as_posix(),
                             "label_path": label_path.relative_to(args.output).as_posix(),
                             "label_sha256": sha(label_content.encode("utf-8"))})
    kept = [r for r in manifest if r["status"] == "included"]
    if len(kept) + excluded != totals["images"]:
        raise ValueError("Bilan export incohérent")
    names = sorted(p.name for p in images.iterdir() if p.is_file())
    if len(names) != len(kept):
        raise ValueError("Nombre d'images exportées incorrect")
    if len({r["sha256"] for r in kept}) != len(kept):
        raise ValueError("Doublon exact subsistant dans l'export")
    old = args.legacy.resolve()
    paths_yaml = {"names": list(CLASSES),
                  "train": [(old / "images" / "train").as_posix(), images.resolve().as_posix()],
                  "val": (old / "images" / "val").as_posix(),
                  "test": (old / "images" / "test_id").as_posix()}
    (args.output / "data_b5_local.yaml").write_text(json.dumps(paths_yaml, indent=2), encoding="utf-8")
    write_csv(args.report / "b5_us_export_manifest.csv",
              ("source_image", "sha256", "status", "image_path", "label_path", "label_sha256"), manifest)
    print(f"Export USA terminé : {len(kept)} images conservées, {excluded} exclues "
          f"({len(excluded_shas)} groupe(s) SHA dupliqué(s)). Dataset B0–B4 inchangé.", flush=True)
    return {"images_retained": len(kept), "images_excluded_from_duplicate_groups": excluded,
            "exact_duplicate_groups_excluded": len(excluded_shas),
            "export_manifest": str(args.report / "b5_us_export_manifest.csv")}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--historical-manifest", type=Path, default=Path("reports/data_preparation/manifest.csv"))
    p.add_argument("--split-manifest", type=Path, default=Path("reports/data_preparation/split_manifest.csv"))
    p.add_argument("--legacy", type=Path, default=Path("data/processed/roadguard_tests_v1"))
    p.add_argument("--report", type=Path, default=Path("reports/data_preparation/b5_us_check_v1"))
    p.add_argument("--output", type=Path, default=Path("data/processed/roadguard_b5_us_v1"))
    p.add_argument("--export", action="store_true", help="Convert USA to new independent dataset after checks")
    p.add_argument("--exclude-internal-duplicate-groups", action="store_true",
                   help="Explicitly exclude all images in every internal exact-duplicate SHA group (conservative policy)")
    args = p.parse_args()
    if args.report.exists():
        p.error(f"Répertoire de rapport existant : {args.report}. Utiliser un nouveau nom/version.")
    for required in (args.historical_manifest, args.split_manifest):
        if not required.is_file():
            p.error(f"Historique absent : {required} (indiquer son chemin avec l'option correspondante)")
    if args.export:
        for d in (args.legacy / "images" / x for x in ("train", "val", "test_id")):
            if not d.is_dir():
                p.error(f"Split historique absent : {d}")
        if args.output.exists():
            p.error(f"Destination B5 existe déjà : {args.output}")
    try:
        totals, sizes, exact, near, duplicates, rows, historical_n, split_n = scan(args)
        print("Contrôle intégral terminé :", dict(totals))
        args.report.mkdir(parents=True)
        summary = {"source": str(args.archive), "historical_manifest": str(args.historical_manifest),
                   "historical_split_manifest": str(args.split_manifest),
                   "historical_images_in_inventory": historical_n, "historical_images_in_splits": split_n,
                   "US": dict(totals), "size_distributions": {k: dict(v) for k,v in sizes.items()},
                   "exact_matching_rows": len(exact), "near_heldout_candidate_pairs": len(near),
                   "internal_us_exact_duplicate_extra_images": len(duplicates),
                   "internal_us_annotation_conflicts": sum(not d["target_labels_equivalent"] for d in duplicates),
                   "note": "An explicit export option conservatively excludes ALL members of each internal exact-duplicate group. Originals remain unchanged. Near candidates are not confirmed duplicates. Czech/Norway excluded from B5 training."}
        (args.report / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        write_csv(args.report / "exact_cross_matches.csv",
                  ("us_image", "historical_image", "historical_split", "historical_country"), exact)
        write_csv(args.report / "near_heldout_candidates.csv",
                  ("us_image", "historical_image", "historical_split", "historical_country", "distance"), near)
        write_csv(args.report / "internal_us_exact_duplicates.csv",
                  ("sha256", "first_stem", "duplicate_stem", "first_image", "duplicate_image", "target_labels_equivalent"),
                  duplicates)
        # Report is written BEFORE any export decision, so no findings are lost.
        if args.export and (exact or near):
            raise ValueError("Export bloqué : correspondances historiques exactes ou candidats perceptuels "
                             f"à réviser. Consulter les CSV dans {args.report}.")
        if args.export:
            details = export(args, rows, totals, duplicates)
            summary["export"] = details
            (args.report / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Rapports : {args.report}")
        print("Czech/Norway non utilisés. Pas d'inférence ou d'entraînement.")
    except (OSError, ValueError, ET.ParseError, BadZipFile, UnidentifiedImageError) as exc:
        p.exit(1, f"ECHEC : {exc}\n")

if __name__ == "__main__":
    main()
