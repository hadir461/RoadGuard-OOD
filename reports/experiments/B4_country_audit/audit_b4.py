"""Read-only B4 country audit. All new evidence stays in a NEW report directory.

No model libraries, no split/YOLO export, no source extraction, no Norway label
reads and no Czech evidence. Uses the existing audited geometry/hash functions.
"""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import html
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import sys
import xml.etree.ElementTree as ET
import zipfile

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.data.audit import CLASSES, box_error, coordinates, dimensions
from src.data.build_manifest import classify, dhash, near_pairs
from src.data.prepare_yolo import similarity_components, sha
from src.analysis.domain_shift import geometry, quantile

COUNTRIES = ("India", "Japan", "China_MotorBike", "United_States")
ARCHIVES = Path("C:/RoadGuard-Datasets/RDD2022_released_through_CRDDC2022/RDD2022")
SEED = 42


def load_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows, fields=None):
    if fields is None:
        fields = list(dict.fromkeys(k for row in rows for k in row if not k.startswith("_")))
    with Path(path).open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False, sort_keys=True) if isinstance(v, (list, dict)) else v
                             for k, v in row.items() if k in fields})


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def parse_xml(content):
    """Same integer RDD bounds as B2/B3, no +1, clipping or relabelling."""
    root = ET.fromstring(content)
    if root.tag != "annotation" or dimensions(root) is None:
        raise ValueError("Invalid annotation root or dimensions")
    boxes = []
    for obj in root.findall("object"):
        name = obj.findtext("name", "").strip()
        boxes.append({"class": name, "xyxy": coordinates(obj),
                      "error": box_error(root, obj, "rdd2022"),
                      "truncated": obj.findtext("truncated", ""), "difficult": obj.findtext("difficult", "")})
    return dimensions(root), root.findtext("filename", "").strip(), boxes


def describe(rows):
    counts, presence = Counter(), Counter()
    for row in rows:
        counts.update(row["_valid"])
        presence.update({c: int(row["_valid"].get(c, 0) > 0) for c in CLASSES})
    return {"images": len(rows), "instances": {c: counts[c] for c in CLASSES},
            "objects_including_non_target_and_invalid": sum(r.get("objects", 0) for r in rows),
            "declared_target_objects_including_invalid": sum(r.get("declared_target_objects", sum(r["_valid"].values())) for r in rows),
            "presence": {c: presence[c] for c in CLASSES},
            "categories": dict(Counter(r["category"] for r in rows)),
            "without_valid_target": sum(not sum(r["_valid"].values()) for r in rows),
            "true_empty_xml": sum(r["category"] == "empty_xml" for r in rows),
            "invalid_boxes": sum(r["invalid_boxes"] for r in rows),
            "unknown_instances": dict(sum((Counter(r["_other"]) for r in rows), Counter())),
            "resolutions_xml": dict(Counter(f'{r["width"]}x{r["height"]}' for r in rows)),
            "class_combinations": dict(Counter("+".join(c for c in CLASSES if r["_valid"].get(c)) or "none" for r in rows)),
            "cooccurrence_image_counts": {f"{a}+{b}": sum(bool(r["_valid"].get(a) and r["_valid"].get(b)) for r in rows)
                                          for i, a in enumerate(CLASSES) for b in CLASSES[i+1:]}}


def attainable(weights, target):
    """Subset cardinality only: never materializes a selected-image list or split."""
    if target < 0:
        return False
    bits, mask = 1, (1 << (target + 1)) - 1
    for weight in weights:
        if weight <= 0:
            raise ValueError("Group sizes must be positive")
        bits = (bits | bits << weight) & mask
    return bool(bits & (1 << target))


def loose_bounds(rows, quota, key):
    """Conservative bounds relaxing groups; endpoints need not be jointly attainable.

    No random subset, no fabricated point estimate for an unchosen US quota.
    """
    if not 0 <= quota <= len(rows):
        raise ValueError("Impossible image quota")
    values = sorted(row["_valid"].get(key, 0) for row in rows)
    return [sum(values[:quota]), sum(values[-quota:]) if quota else 0]


def india_reduction(train, quota=3964):
    """Can all Indian positive images + all Japan coexist at the quota by groups?

    Uses ONLY frozen train metadata. Keeps complete historical groups including
    India/Japan bridges. No image list is selected or written.
    """
    groups = defaultdict(list)
    for row in train:
        groups[row["historical_group"]].append(row)
    forced, optional = [], []
    for members in groups.values():
        indian = [r for r in members if r["country"] == "India"]
        if not indian:
            continue
        if any(r["country"] == "Japan" for r in members) or any(sum(r["_valid"].values()) for r in indian):
            forced.extend(indian)
        else:
            optional.append(len(indian))
    indian = [r for r in train if r["country"] == "India"]
    positives = sum(bool(sum(r["_valid"].values())) for r in indian)
    return {"quota": quota, "positive_images": positives, "minimum_backbone_images": len(forced),
            "backbone_negative_images": len(forced) - positives, "optional_negative_groups": len(optional),
            "additional_negative_images_needed": quota - len(forced),
            "all_positive_instances_preservable_by_original_groups": attainable(optional, quota - len(forced)),
            "negative_images_at_quota_if_all_positives_kept": quota - positives,
            "negatives_removed": len(indian) - quota,
            "counts_if_all_positive_images_kept": describe(indian)["instances"],
            "no_subset_or_split_created": True}


def visual_scores(image):
    """Descriptive proxies on the unpadded content after fit into 640x640.

    Laplacian variance is sensitive to texture, noise, compression and resolution.
    It is not a standalone quality/blur label. No selection uses these scores.
    """
    w, h = image.size
    gain = min(640 / w, 640 / h)
    rgb = image.convert("RGB").resize((max(1, round(w*gain)), max(1, round(h*gain))), Image.Resampling.BILINEAR)
    gray = np.asarray(rgb.convert("L"), dtype=np.float32)
    core = gray[1:-1, 1:-1]
    lap = gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:] - 4*core
    height, width = gray.shape
    tiles = gray[:height//16*16, :width//16*16].reshape(height//16, 16, width//16, 16)
    histogram = np.bincount(gray.astype(np.uint8).ravel(), minlength=256).astype(float)
    probability = histogram[histogram > 0] / gray.size
    return {"laplacian_variance_640": float(lap.var()), "local_contrast_16px_640": float(tiles.std(axis=(1, 3)).mean()),
            "luminance_mean_640": float(gray.mean()), "luminance_std_640": float(gray.std()),
            "intensity_entropy_bits_640": float(-(probability*np.log2(probability)).sum())}, rgb


def sample_rows(rows, n=16):
    """Seeded hash ordering within label strata, before any visual score exists."""
    rank = lambda row: hashlib.sha256(f'{SEED}:{row["image_path"]}'.encode()).hexdigest()
    pool = sorted(rows, key=rank)
    selected, reasons = {}, defaultdict(list)

    def add(candidates, reason, number=1):
        for row in candidates[:number]:
            selected[row["image_path"]] = row
            reasons[row["image_path"]].append(reason)

    for cat in ("empty_xml", "mixed"):
        add([r for r in pool if r["category"] == cat], cat, 2)
    for cls in CLASSES:
        add([r for r in pool if r["_valid"].get(cls)], cls, 2)
    targets = [r for r in pool if r["_area"]]
    add(sorted(targets, key=lambda r: (min(r["_area"]), rank(r))), "small_target_box", 2)
    add(sorted(targets, key=lambda r: (-max(r["_area"]), rank(r))), "large_target_box", 2)
    add(sorted(pool, key=lambda r: (-sum(r["_valid"].values()), rank(r))), "dense_objects")
    # Quotas above may overlap. Fill by seeded ordering; retain every quota image.
    for row in pool:
        if len(selected) >= n:
            break
        if row["image_path"] not in selected:
            add([row], "seeded_fill")
    return [(selected[path], reasons[path]) for path in sorted(selected)]


def run(output, archives=ARCHIVES):
    output = Path(output).resolve()
    if output.exists() or not output.is_relative_to((ROOT / "reports").resolve()):
        raise ValueError("Use a new output directory under reports/, never datasets or existing reports")
    output.mkdir(parents=True)
    (output / "gallery").mkdir()
    sources = [ROOT / p for p in (
        "reports/data_preparation/manifest.csv", "reports/data_preparation/split_manifest.csv",
        "reports/b2_fulltrain/manifest.csv", "reports/b2_fulltrain/summary.json",
        "reports/experiments/B3_multisource/manifest_B3.csv",
        "reports/experiments/B3_multisource/dataset_summary_B3.json",
        "reports/experiments/B3_multisource/excluded_Repair_B3.csv",
        "reports/experiments/B3_multisource/groups_China_B3.csv",
        "reports/audit/china_motorbike_audit_01/manifest_China_MotorBike.csv",
        "artifacts/roadguard_B2_fulltrain_artifacts/results.csv",
        "artifacts/RoadGuard_B3_Final_Results/results.csv")]
    before = {p.relative_to(ROOT).as_posix(): sha(p) for p in sources}
    id_inventory = [r for r in load_csv(sources[0]) if r["country"] in {"India", "Japan"}]
    china_inventory = load_csv(sources[8])
    historic = {r["image_path"]: r for r in id_inventory + china_inventory}
    splits = {r["source_image"]: r for r in load_csv(sources[1]) if r["country"] in {"India", "Japan"}}
    train_manifest = [r for r in load_csv(sources[2]) if r["split"] == "train_id"]
    train_sources = {r["source_image"]: r for r in train_manifest}
    if len(train_sources) != 12673:
        raise ValueError("Historical B2 train cardinality mismatch")
    summary_b2 = json.loads(sources[3].read_text(encoding="utf-8"))
    if sha(sources[2]) != summary_b2["artifact_sha256"]["manifest.csv"]:
        raise ValueError("B2 manifest differs from archived SHA")
    summary_b3 = json.loads(sources[5].read_text(encoding="utf-8"))
    if sha(sources[4]) != summary_b3["metadata_sha256"]["manifest.csv"]:
        raise ValueError("B3 manifest differs from archived SHA")
    raw_rows, anomalies, boxes, archive_info = [], [], [], {}
    for country in (*COUNTRIES, "Norway"):
        path = Path(archives) / (country + ".zip")
        info = {"path": str(path), "present": path.is_file(), "labels_used_for_B4": country != "Norway"}
        archive_info[country] = info
        if not path.is_file():
            continue
        info["size_bytes"] = path.stat().st_size
        if country != "Norway":
            info["sha256_before"] = sha(path)
        with zipfile.ZipFile(path) as package:
            entries = [e for e in package.infolist() if not e.is_dir()]
            names = [e.filename for e in entries]
            if len(names) != len(set(n.casefold() for n in names)):
                raise ValueError("ZIP duplicate path/case ambiguity")
            if any(PurePosixPath(n).is_absolute() or ".." in PurePosixPath(n).parts or "\\" in n or ":" in n for n in names):
                raise ValueError("Unsafe ZIP member path")
            images, xmls = defaultdict(list), defaultdict(list)
            for entry in entries:
                p = PurePosixPath(entry.filename)
                if f"{country}/train/images/" in entry.filename and p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                    images[p.stem.casefold()].append(entry)
                elif f"{country}/train/annotations/xmls/" in entry.filename and p.suffix.lower() == ".xml":
                    xmls[p.stem.casefold()].append(entry)
            info.update(train_images=sum(map(len, images.values())), train_xml=sum(map(len, xmls.values())),
                        file_members=len(entries), annotation_read_scope="none" if country == "Norway" else "train_xml_only",
                        test_images=sum("/test/images/" in n for n in names),
                        full_archive_crc_test=False, full_image_decode=country == "United_States")
            if country == "Norway":
                continue  # Central directory only: never open a Norway XML or image.
            info.update(missing_xml=sum(k not in xmls for k in images), missing_image=sum(k not in images for k in xmls),
                        ambiguous_associations=sum(len(images[k]) != 1 or len(xmls[k]) != 1 for k in images.keys() & xmls.keys()))
            for key in sorted(images.keys() | xmls.keys()):
                if len(images[key]) != 1 or len(xmls[key]) != 1:
                    anomalies.append({"country": country, "image": key, "reason": "missing_or_ambiguous_association"})
                    continue
                image_entry, xml_entry = images[key][0], xmls[key][0]
                name = image_entry.filename
                content = package.read(xml_entry)  # Verifies CRC for this member.
                digest = hashlib.sha256(content).hexdigest()
                old = historic.get(name)
                if old and digest != old["xml_sha256"]:
                    raise ValueError(f"Historical XML changed: {name}")
                try:
                    (width, height), filename, objects = parse_xml(content)
                except (ValueError, ET.ParseError) as exc:
                    anomalies.append({"country": country, "image": name, "reason": "invalid_xml", "detail": str(exc)})
                    continue
                all_counts = Counter(o["class"] for o in objects)
                target = {c: all_counts[c] for c in CLASSES}
                other = {c: n for c, n in all_counts.items() if c not in CLASSES}
                valid = Counter(o["class"] for o in objects if not o["error"] and o["class"] in CLASSES)
                row = {"country": country, "image_path": name, "xml_path": xml_entry.filename,
                       "width": width, "height": height, "image_bytes": image_entry.file_size,
                       "xml_sha256": digest, "sha256": old["sha256"] if old else "",
                       "dhash64": old["dhash64"] if old else "", "category": classify(sum(target.values()), sum(other.values())),
                       "objects": len(objects), "declared_target_objects": sum(target.values()),
                       "invalid_boxes": sum(bool(o["error"]) for o in objects),
                       **{c: valid[c] for c in CLASSES}, "unknown_classes": other,
                       "historical_split": splits.get(name, {}).get("split", "unassigned"),
                       "historical_group": train_sources.get(name, {}).get("group_id", ""),
                       "_valid": dict(valid), "_other": other, "_boxes": objects, "_area": []}
                if filename != PurePosixPath(name).name:
                    anomalies.append({"country": country, "image": name, "reason": "xml_filename_mismatch"})
                decode_ok = True
                if country == "United_States":
                    image_bytes = package.read(image_entry)
                    row["sha256"] = hashlib.sha256(image_bytes).hexdigest()
                    try:
                        with Image.open(BytesIO(image_bytes)) as image:
                            image.load()
                            row["dhash64"] = f"{dhash(image):016x}"
                            if image.size != (width, height) or image.getexif().get(274, 1) != 1:
                                raise ValueError("Image/XML dimensions or EXIF orientation differ")
                    except (OSError, ValueError) as exc:
                        decode_ok = False
                        anomalies.append({"country": country, "image": name, "reason": "image_decode_or_dimensions", "detail": str(exc)})
                if image_entry.file_size == 0:
                    decode_ok = False
                    anomalies.append({"country": country, "image": name, "reason": "zero_byte_image"})
                for obj in objects:
                    if obj["error"]:
                        anomalies.append({"country": country, "image": name, "reason": "invalid_box", "class": obj["class"],
                                          "xyxy": obj["xyxy"], "detail": obj["error"]})
                    else:
                        x1, y1, x2, y2 = obj["xyxy"]
                        geo = geometry((x2-x1)/width, (y2-y1)/height)
                        boxes.append({"country": country, "image_path": name, "class": obj["class"], **geo})
                        if obj["class"] in CLASSES:
                            row["_area"].append(geo["relative_area"])
                row["eligible_annotation_policy"] = (decode_ok and filename == PurePosixPath(name).name
                    and row["category"] != "non_target_only" and not (country == "China_MotorBike" and all_counts["Repair"])
                    and not (country == "United_States" and other)
                    and (sum(valid.values()) > 0 or row["category"] == "empty_xml"))
                if name in train_sources:
                    archived = train_sources[name]
                    if any(int(archived[c]) != valid[c] for c in CLASSES) or archived["image_sha256"] != row["sha256"]:
                        raise ValueError("Raw XML differs from frozen train metadata")
                raw_rows.append(row)
            info["xml_read_crc_verified"] = len(images.keys() & xmls.keys())
            print(country, "XML parsed", sum(r["country"] == country for r in raw_rows), flush=True)
    chinese_excluded = {r["image_path"] for r in raw_rows if r["country"] == "China_MotorBike" and r["_other"].get("Repair")}
    if chinese_excluded != {r["source_image"] for r in load_csv(sources[6])} or len(chinese_excluded) != 223:
        raise ValueError("Repair policy differs from B3")
    id_rows = [r for r in raw_rows if r["country"] in {"India", "Japan"}]
    if {r["image_path"] for r in id_rows} != {r["image_path"] for r in id_inventory}:
        raise ValueError("Raw ID inventory no longer matches archived inventory")
    all_hash_rows = [r for r in raw_rows if r["sha256"]]
    pair_stats = {}
    pairs = list(near_pairs(all_hash_rows, 4, pair_stats))
    groups, membership = similarity_components(all_hash_rows, pairs, 4)
    protected = {name for name, row in splits.items() if row["split"] in {"val_id", "test_id"}}
    protected_groups = {membership[name] for name in protected}
    by_sha = defaultdict(list)
    for row in all_hash_rows:
        by_sha[row["sha256"]].append(row)
    exact = [{"sha256": digest, "images": [r["image_path"] for r in members]}
             for digest, members in by_sha.items() if len(members) > 1]
    for row in raw_rows:
        row["combined_group"] = membership.get(row["image_path"], "")
        row["protected_ID_component"] = row["combined_group"] in protected_groups
    usable_us = [r for r in raw_rows if r["country"] == "United_States" and r["eligible_annotation_policy"] and not r["protected_ID_component"]]
    china = [r for r in raw_rows if r["country"] == "China_MotorBike" and r["eligible_annotation_policy"]]
    train = [r for r in raw_rows if r["image_path"] in train_sources]
    if len(train) != 12673 or len(china) != 1754 or any(r["protected_ID_component"] for r in china):
        raise ValueError("Frozen B2/B3 candidate or anti-leakage differs")
    pools = {country: [r for r in train if r["country"] == country] for country in ("India", "Japan")}
    pools.update(China_MotorBike=china, United_States=usable_us)
    raw_stats = {c: describe([r for r in raw_rows if r["country"] == c]) for c in COUNTRIES}
    pool_stats = {c: describe(rows) for c, rows in pools.items()}
    us_weights = Counter(r["combined_group"] for r in usable_us)
    reduction = india_reduction(train)
    quota = min(1754, len(usable_us))
    us_bounds = {c: loose_bounds(usable_us, quota, c) for c in CLASSES}
    scenarios = {}
    for name, countries in {"A": ("India", "Japan"), "B": ("Japan", "China_MotorBike"), "C": ("India", "Japan", "China_MotorBike")}.items():
        fixed_counts = {c: sum(pool_stats[country]["instances"][c] for country in countries) for c in CLASSES}
        fixed_images = sum(pool_stats[country]["images"] for country in countries) - (1754 if name == "C" else 0)
        count = fixed_images + quota
        scenarios[name] = {"images_if_quota_attainable": count, "US_quota": quota,
            "US_quota_attainable_by_full_components": attainable(us_weights.values(), quota),
            "fixed_instances": fixed_counts, "total_instances_conservative_bounds": {c: [fixed_counts[c]+v for v in us_bounds[c]] for c in CLASSES},
            "C_condition": "keep all Indian positive images, complete original groups, remove 1754 empty-XML images" if name == "C" else "not_applicable",
            "estimated_50_epochs_seconds_from_B2": count/12673*5420.64,
            "estimated_50_epochs_seconds_from_B3": count/14427*6209.28,
            "measured_B4_GPU_seconds": None}
    class_geometry = []
    for scope in ("raw_train_archive", "candidate_pool"):
        names = None if scope == "raw_train_archive" else {r["image_path"] for rows in pools.values() for r in rows}
        for country in COUNTRIES:
            for cls in sorted({b["class"] for b in boxes if b["country"] == country}):
                selected = [b for b in boxes if b["country"] == country and b["class"] == cls and (names is None or b["image_path"] in names)]
                if not selected:
                    continue
                class_geometry.append({"scope": scope, "country": country, "class": cls, "valid_boxes": len(selected),
                    "relative_area_p10": quantile([b["relative_area"] for b in selected], .1),
                    "relative_area_median": quantile([b["relative_area"] for b in selected], .5),
                    "relative_area_p90": quantile([b["relative_area"] for b in selected], .9),
                    "aspect_ratio_median": quantile([b["aspect_ratio"] for b in selected], .5),
                    "small640_count": sum(b["small640"] for b in selected), "thin640_count": sum(b["thin640"] for b in selected)})
    sample, cards = [], []
    colors = {"D00": "#3694ff", "D10": "#ffae38", "D20": "#ef68c5", "D40": "#21e39a"}
    font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 15)
    for country, pool in pools.items():
        contact_items = []
        with zipfile.ZipFile(Path(archives)/(country+".zip")) as package:
            for index, (row, reasons) in enumerate(sample_rows(pool), 1):
                data = package.read(row["image_path"])
                if hashlib.sha256(data).hexdigest() != row["sha256"]:
                    raise ValueError("Sample image archive bytes differ from historical SHA")
                with Image.open(BytesIO(data)) as image:
                    image.load()
                    if image.size != (row["width"], row["height"]):
                        raise ValueError("Sample image/XML dimensions differ")
                    metrics, resized = visual_scores(image)
                    sample_id = f"{country}_{index:02}"
                    canvas = Image.new("RGB", (1280, 710), "#151f2c")
                    canvas.paste(resized, (0, 0)); canvas.paste(resized, (640, 0))
                    draw = ImageDraw.Draw(canvas)
                    for obj in row["_boxes"]:
                        if obj["error"]:
                            continue
                        x1, y1, x2, y2 = obj["xyxy"]
                        xy = (640+x1/row["width"]*resized.width, y1/row["height"]*resized.height,
                              640+x2/row["width"]*resized.width, y2/row["height"]*resized.height)
                        color = colors.get(obj["class"], "#ffffff")
                        draw.rectangle(xy, outline=color, width=2)
                        draw.text((xy[0], max(0, xy[1]-16)), obj["class"], fill=color, font=font, stroke_width=1, stroke_fill="black")
                    draw.text((8, 645), f'{sample_id} | {row["historical_split"]} | {row["width"]}x{row["height"]} | {row["category"]}', fill="white", font=font)
                    draw.text((8, 668), f'Original resized at left / all valid GT at right | classes {dict(row["_valid"])}', fill="white", font=font)
                    image_path = f"gallery/{sample_id}.jpg"
                    canvas.save(output/image_path, quality=90)
                    thumb = canvas.resize((640, 355), Image.Resampling.LANCZOS)
                    contact_items.append(thumb)
                    item = {"sample_id": sample_id, "country": country, "image_path": row["image_path"],
                            "source_sha256": row["sha256"], "xml_sha256": row["xml_sha256"], "gallery_image": image_path,
                            "historical_split": row["historical_split"], "category": row["category"], "strata": reasons,
                            "width": row["width"], "height": row["height"], **{c: row["_valid"].get(c, 0) for c in CLASSES},
                            "min_target_box_area640": min(row["_area"])*640**2 if row["_area"] else "",
                            "max_target_box_area640": max(row["_area"])*640**2 if row["_area"] else "", **metrics}
                    sample.append(item)
                    cards.append(f'<article data-country="{country}"><h2>{sample_id}</h2><a href="{image_path}"><img loading="lazy" src="{image_path}" alt="{html.escape(row["image_path"])} original and GT"></a><p>{html.escape(row["image_path"])} · {row["category"]} · {html.escape(str(reasons))}</p><p>Laplacian variance {metrics["laplacian_variance_640"]:.1f} · local contrast {metrics["local_contrast_16px_640"]:.1f} · luminance {metrics["luminance_mean_640"]:.1f}. Descriptors, not quality grades.</p></article>')
        if contact_items:
            columns = 2
            sheet = Image.new("RGB", (columns*640, ((len(contact_items)+columns-1)//columns)*355), "white")
            for i, image in enumerate(contact_items):
                sheet.paste(image, ((i % columns)*640, (i//columns)*355))
            sheet.save(output/f"contact_{country}.jpg", quality=90)
    gallery_html = '<!doctype html><html lang="fr"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>B4 — galerie GT sans modèle</title><style>body{font:16px system-ui;background:#edf1f5;color:#152235;margin:24px}article{background:white;padding:16px;margin:24px auto;max-width:1280px}img{width:100%;height:auto}p{overflow-wrap:anywhere}select{padding:8px}</style><h1>B4 — comparaison descriptive des sources train</h1><p>Seed 42. Aucun modèle. Original redimensionné à gauche, GT à droite. Une boîte représente son rectangle, pas la largeur physique de la fissure. Les scores ne sont pas des notes de qualité. Les classes hors cible sont blanches ; elles ne signifient pas absence de dégradation. Aucun Norway/Czech.</p><label>Pays <select id="country"><option value="all">Tous</option>'+''.join(f'<option>{c}</option>' for c in COUNTRIES)+'</select></label>'+''.join(cards)+'<script>document.querySelector("select").onchange=e=>document.querySelectorAll("article").forEach(a=>a.hidden=e.target.value!=="all"&&a.dataset.country!==e.target.value)</script></html>'
    (output/"gallery.html").write_text(gallery_html, encoding="utf-8")
    visual_summary = {c: {"images": sum(r["country"] == c for r in sample),
                        **{key: {"p10": quantile([r[key] for r in sample if r["country"] == c], .1),
                                 "median": quantile([r[key] for r in sample if r["country"] == c], .5),
                                 "p90": quantile([r[key] for r in sample if r["country"] == c], .9)}
                           for key in ("laplacian_variance_640", "local_contrast_16px_640", "luminance_mean_640", "intensity_entropy_bits_640")}}
                      for c in COUNTRIES}
    cross_pairs = Counter("/".join(sorted((p["country_a"], p["country_b"]))) for p in pairs)
    leakage = {"threshold": 4, "index": pair_stats, "pairs_by_country": dict(cross_pairs),
               "exact_duplicate_groups": len(exact), "protected_ID_images": len(protected),
               "US_images_in_protected_ID_components": sum(r["protected_ID_component"] for r in raw_rows if r["country"] == "United_States"),
               "US_usable_groups": len(us_weights), "US_largest_usable_group": max(us_weights.values(), default=0),
               "US_quota_group_feasibility_only_not_selection": attainable(us_weights.values(), quota),
               "US_cross_country_candidates": sum(p["country_a"] != p["country_b"] and "United_States" in {p["country_a"], p["country_b"]} for p in pairs),
               "Czech_and_Norway_in_index": False}
    for country in COUNTRIES:
        archive_info[country]["sha256_after"] = sha(Path(archives)/(country+".zip"))
        if archive_info[country]["sha256_before"] != archive_info[country]["sha256_after"]:
            raise ValueError("Source archive changed during audit")
    after = {p.relative_to(ROOT).as_posix(): sha(p) for p in sources}
    if before != after:
        raise ValueError("Existing scientific evidence changed")
    results = {"seed": SEED, "archives": archive_info, "raw_annotated_archive_scope": raw_stats,
               "candidate_pool_scope": pool_stats, "india_3964_feasibility": reduction,
               "US_quota": quota, "US_class_instance_bounds_relaxing_groups": us_bounds,
               "scenarios": scenarios, "leakage": leakage, "visual_sample": visual_summary,
               "historical_sources_sha256_before": before, "historical_sources_sha256_after": after,
               "source_files_unchanged": True, "new_dataset_or_split_created": False,
               "Norway_annotation_contents_read": False, "test_or_OOD_model_metrics_read": False,
               "image_validation_scope": "US entire annotated train decoded now; ID/China reuse historic hashes and decode sample only; no global ZIP CRC test"}
    write_json(output/"results.json", results)
    write_csv(output/"image_metadata.csv", raw_rows)
    write_csv(output/"box_geometry.csv", class_geometry)
    write_csv(output/"sample_manifest.csv", sample)
    write_csv(output/"anomalies.csv", anomalies, ("country", "image", "reason", "class", "xyxy", "detail"))
    write_csv(output/"near_duplicate_candidates.csv", pairs)
    write_json(output/"exact_duplicates.json", exact)
    write_csv(output/"similarity_components.csv", [{"image_path": r["image_path"], "country": r["country"],
                "group_id": r["combined_group"], "component_size": len(groups[r["combined_group"]]),
                "historical_split": r["historical_split"], "protected_ID_component": r["protected_ID_component"]} for r in all_hash_rows])
    print(json.dumps({"pools": pool_stats, "India3964": reduction, "USbounds": us_bounds,
                      "leakage": leakage, "visual": visual_summary}, indent=2), flush=True)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent/"evidence")
    parser.add_argument("--archives", type=Path, default=ARCHIVES)
    args = parser.parse_args()
    run(args.output, args.archives)
