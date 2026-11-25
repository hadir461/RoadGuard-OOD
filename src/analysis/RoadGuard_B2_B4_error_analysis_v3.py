#!/usr/bin/env python3
"""RoadGuard-OOD: analyse descriptive d'erreurs B2/B4 sans inférence ni entraînement.

Entrées: ZIP d'évaluation contrôlée, dataset roadguard_tests_v1 extrait.
Sorties: statistiques de détection @ conf>=0.25, IoU>=0.50, au niveau image,
classe et pays, faux positifs, faux négatifs et comparaison appariée B2/B4.

IMPORTANT: ce diagnostic ne recalcule pas les AP/mAP Ultralytics et n'est pas
une implémentation de TIDE. Czech reste une analyse descriptive post hoc ; ne
pas choisir de modèle, de seuil ou d'hyperparamètres à partir de Czech.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
import math
from pathlib import Path, PurePosixPath
import sys
import zipfile

try:
    from PIL import Image
except ImportError as exc:
    raise SystemExit("Pillow requis pour lire les dimensions: python -m pip install Pillow") from exc

CONFIDENCE = 0.25  # Seuil descriptif pré-déclaré, pas optimisé sur Czech.
IOU_MATCH = 0.50   # Appariement glouton par score, au sein de la même classe.
IOU_NEAR = 0.10    # Uniquement pour classifier des candidats d'erreur.
CLASSES = ("D00", "D10", "D20", "D40")
EXPECTED_IMAGES = {"test_id": 1582, "test_ood": 2829}
EXPECTED_COUNTRIES = {"test_id": {"India", "Japan"}, "test_ood": {"Czech"}}


def digest_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def bbox_iou(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = ix * iy
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def safe_input(root: Path, rel: str) -> Path:
    posix = PurePosixPath(rel.replace("\\", "/"))
    if posix.is_absolute() or ".." in posix.parts:
        raise ValueError(f"Chemin non sûr dans le manifeste : {rel!r}")
    resolved = (root / Path(*posix.parts)).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f"Chemin hors du dataset : {rel!r}")
    return resolved


def size_group(relative_area: float) -> str:
    # Catégories heuristiques relatives à l'image, PAS COCO small/medium/large.
    if relative_area < 0.01:
        return "tiny_lt_1pct"
    if relative_area < 0.05:
        return "medium_1_to_5pct"
    return "large_ge_5pct"


def load_manifest_and_gt(z: zipfile.ZipFile, root: Path, split: str):
    manifest_name = f"protocol/{split}.csv"
    if manifest_name not in z.namelist():
        raise ValueError(f"Manifeste absent : {manifest_name}")
    manifest_bytes = z.read(manifest_name)
    rows = list(csv.DictReader(io.StringIO(manifest_bytes.decode("utf-8-sig"))))
    if len(rows) != EXPECTED_IMAGES[split]:
        raise ValueError(f"Nombre d'images inattendu : {len(rows)}")

    data = {}
    instances = Counter()
    negatives = Counter()
    for row in rows:
        if row["split"] != split or row["country"] not in EXPECTED_COUNTRIES[split]:
            raise ValueError(f"Pays/split inattendu : {row['country']} / {row['split']}")
        image = safe_input(root, row["image_path"])
        label = safe_input(root, row["label_path"])
        if not image.is_file() or not label.is_file():
            raise FileNotFoundError(f"Image ou label manquant : {image} / {label}")
        content = label.read_bytes()
        if digest_bytes(content) != row["label_sha256"]:
            raise ValueError(f"SHA256 label incorrect : {label}")
        with Image.open(image) as img:
            width, height = img.size
        if width <= 0 or height <= 0:
            raise ValueError(f"Dimensions invalides : {image}")
        gts = []
        for line_no, text in enumerate(content.decode("utf-8-sig").splitlines(), 1):
            if not text.strip():
                continue
            parts = text.split()
            if len(parts) != 5:
                raise ValueError(f"Label malformé : {label}:{line_no}")
            c = int(parts[0])
            xc, yc, w, h = map(float, parts[1:])
            if c not in range(4) or not all(map(math.isfinite, (xc, yc, w, h))):
                raise ValueError(f"Classe/valeurs anormales : {label}:{line_no}")
            if min(xc, yc) < 0 or max(xc, yc, w, h) > 1.000001 or w <= 0 or h <= 0:
                raise ValueError(f"Boîte normalisée invalide : {label}:{line_no}")
            xyxy = ((xc-w/2)*width, (yc-h/2)*height,
                    (xc+w/2)*width, (yc+h/2)*height)
            gts.append({"class": c, "bbox": xyxy, "area": w*h,
                        "size": size_group(w*h), "index": len(gts)})
            instances[c] += 1
        for c, cls in enumerate(CLASSES):
            if sum(gt["class"] == c for gt in gts) != int(row[cls]):
                raise ValueError(f"Compte {cls} divergent dans {label}")
        empty_flag = row["empty_label"].strip().lower()
        if empty_flag not in ("true", "false", "1", "0"):
            raise ValueError(f"Format de empty_label invalide : {empty_flag!r} ({label})")
        expected_empty = empty_flag in ("true", "1")
        if (not gts) != expected_empty:
            raise ValueError(f"Flag empty_label incorrect : {label}")
        if not gts:
            negatives[row["country"]] += 1
        image_id = image.stem
        if image_id in data:
            raise ValueError(f"Identifiant d'image dupliqué : {image_id}")
        data[image_id] = {"country": row["country"], "image_path": row["image_path"],
                          "image_name": image.name, "label_path": row["label_path"],
                          "width": width, "height": height, "gts": gts}
    return data, instances, negatives, digest_bytes(manifest_bytes)


def predictions_by_image(z: zipfile.ZipFile, split: str, model: str, data: dict):
    entry = f"evaluation/{model}_{split}/predictions.json"
    raw = json.loads(z.read(entry))
    if not isinstance(raw, list):
        raise ValueError(f"Prédictions non-listes : {entry}")
    out = defaultdict(list)
    excluded_degenerate_low_conf = Counter()
    for i, p in enumerate(raw):
        img_id = str(p["image_id"])
        if img_id not in data:
            raise ValueError(f"Prédiction sans image manifeste : {img_id}")
        if p["file_name"] != data[img_id]["image_name"]:
            raise ValueError(f"file_name incohérent : {img_id}")
        c = int(p["category_id"]) - 1  # COCO 1..4 -> YOLO 0..3 (RDD classes)
        if c not in range(4):
            raise ValueError(f"Classe COCO inattendue : {p['category_id']}")
        x, y, w, h = map(float, p["bbox"])
        score = float(p["score"])
        if not all(map(math.isfinite, (x, y, w, h, score))) or not (0 <= score <= 1):
            raise ValueError(f"Valeur non finie ou confiance invalide ({entry}) position {i}")
        if w <= 0 or h <= 0:
            if score >= CONFIDENCE:
                raise ValueError(f"Boîte dégénérée au-dessus du seuil ({entry}) position {i}")
            # Impossible d'influencer les statistiques @ conf>=0.25 : exclusion tracée.
            excluded_degenerate_low_conf["total"] += 1
            if w <= 0:
                excluded_degenerate_low_conf["width_non_positive"] += 1
            if h <= 0:
                excluded_degenerate_low_conf["height_non_positive"] += 1
            continue
        if score >= CONFIDENCE:
            out[img_id].append({"class": c, "bbox": (x, y, x+w, y+h),
                                "score": score, "index": i})
    return out, len(raw), excluded_degenerate_low_conf


def classify_fp(pred, gts, matched_gt):
    same = [(bbox_iou(pred["bbox"], gt["bbox"]), gi) for gi, gt in enumerate(gts)
            if gt["class"] == pred["class"]]
    other = [(bbox_iou(pred["bbox"], gt["bbox"]), gi) for gi, gt in enumerate(gts)
             if gt["class"] != pred["class"]]
    best_same, same_i = max(same, default=(0.0, -1))
    best_other, other_i = max(other, default=(0.0, -1))
    if best_same >= IOU_MATCH and same_i in matched_gt:
        return "duplicate_candidate", best_same, CLASSES[gts[same_i]["class"]]
    if best_other >= IOU_MATCH and best_other > best_same:
        return "class_confusion_candidate", best_other, CLASSES[gts[other_i]["class"]]
    if best_same >= IOU_NEAR:
        return "localization_candidate", best_same, CLASSES[pred["class"]]
    return "unmatched_or_background", max(best_same, best_other), (
        CLASSES[gts[other_i]["class"]] if other_i >= 0 else "")


def classify_fn(gt, preds):
    same = max((bbox_iou(gt["bbox"], p["bbox"]) for p in preds
                if p["class"] == gt["class"]), default=0.0)
    other = max((bbox_iou(gt["bbox"], p["bbox"]) for p in preds
                 if p["class"] != gt["class"]), default=0.0)
    if other >= IOU_MATCH and other > same:
        return "class_confusion_candidate", other
    if same >= IOU_NEAR:
        return "localization_or_duplicate_candidate", same
    return "unmatched_or_low_confidence", max(same, other)


def evaluate_image(model: str, image_id: str, data: dict, preds: list):
    gts = data["gts"]
    country = data["country"]
    preds = sorted(preds, key=lambda x: (-x["score"], x["index"]))
    matched_gt = set()
    tp, fp, fn = Counter(), Counter(), Counter()
    matched_classes = set()
    error_rows = []
    for p in preds:
        candidate = (-1.0, -1)
        for gi, gt in enumerate(gts):
            if gi in matched_gt or gt["class"] != p["class"]:
                continue
            iou = bbox_iou(p["bbox"], gt["bbox"])
            if iou > candidate[0]:
                candidate = (iou, gi)
        if candidate[0] >= IOU_MATCH:
            matched_gt.add(candidate[1])
            matched_classes.add(candidate[1])
            tp[p["class"]] += 1
        else:
            fp[p["class"]] += 1
            kind, neighbor_iou, near_cls = classify_fp(p, gts, matched_gt)
            error_rows.append({"model": model, "country": country, "image_id": image_id,
                "image_path": data["image_path"], "error": "FP", "subtype_heuristic": kind,
                "class": CLASSES[p["class"]], "score": p["score"],
                "nearest_iou": round(neighbor_iou, 6), "nearest_gt_class": near_cls,
                "size_relative": "", "bbox_xyxy_px": json.dumps(p["bbox"]), "gt_index": ""})
    for gi, gt in enumerate(gts):
        if gi not in matched_gt:
            fn[gt["class"]] += 1
            kind, near = classify_fn(gt, preds)
            error_rows.append({"model": model, "country": country, "image_id": image_id,
                "image_path": data["image_path"], "error": "FN", "subtype_heuristic": kind,
                "class": CLASSES[gt["class"]], "score": "", "nearest_iou": round(near, 6),
                "nearest_gt_class": "", "size_relative": gt["size"],
                "bbox_xyxy_px": json.dumps(gt["bbox"]), "gt_index": gi})
    return tp, fp, fn, matched_classes, error_rows


def write_csv(path: Path, fieldnames: list[str], rows):
    with path.open("x", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def safe_ratio(n, d):
    return round(n / d, 6) if d else None


def run(args):
    root = args.dataset.resolve()
    archive = args.archive.resolve()
    out = args.output.resolve()
    if not root.is_dir() or not archive.is_file():
        raise FileNotFoundError("Dataset extrait ou ZIP de résultats absent")
    if out.exists():
        raise FileExistsError(f"Sortie déjà présente (aucun écrasement) : {out}")
    if args.split == "test_ood" and not args.ood_descriptive:
        raise ValueError("Czech OOD est descriptif uniquement : passer --ood-descriptive")
    with zipfile.ZipFile(archive) as z:
        comparison = json.loads(z.read("evaluation/comparison.json"))
        if not comparison.get("complete") or comparison.get("split") != args.split:
            raise ValueError("Archive non complète ou split incohérent")
        data, counts, negatives, manifest_hash = load_manifest_and_gt(z, root, args.split)
        model_predictions = {}
        n_predictions = {}
        excluded_degenerate = {}
        for model in ("B2", "B4"):
            model_predictions[model], n_predictions[model], exclusions = predictions_by_image(
                z, args.split, model, data)
            excluded_degenerate[model] = dict(exclusions)
        source_hash = digest_bytes(archive.read_bytes())

    model_stats = defaultdict(Counter)
    per_image = []
    errors = []
    matched = defaultdict(dict)
    names = sorted(data)
    for model in ("B2", "B4"):
        for image_id in names:
            d = data[image_id]
            predictions = model_predictions[model].get(image_id, [])
            tp, fp, fn, model_matched, detail = evaluate_image(model, image_id, d, predictions)
            errors.extend(detail)
            matched[model][image_id] = model_matched
            for c in range(4):
                s = model_stats[(model, d["country"], c)]
                s["gt"] += sum(g["class"] == c for g in d["gts"])
                s["tp"] += tp[c]
                s["fp"] += fp[c]
                s["fn"] += fn[c]
            s_all = model_stats[(model, d["country"], "all")]
            s_all["images"] += 1
            s_all["negative_images"] += int(not d["gts"])
            s_all["negative_images_with_fp"] += int(not d["gts"] and sum(fp.values()) > 0)
            s_all["gt"] += len(d["gts"])
            s_all["tp"] += sum(tp.values())
            s_all["fp"] += sum(fp.values())
            s_all["fn"] += sum(fn.values())
            per_image.append({"model": model, "country": d["country"], "image_id": image_id,
                "image_path": d["image_path"], "GT": len(d["gts"]),
                "predictions_ge_0_25": len(predictions), "TP": sum(tp.values()),
                "FP": sum(fp.values()), "FN": sum(fn.values()),
                "negative_image": int(not d["gts"])})

    per_country_class = []
    for (model, country, c), s in sorted(model_stats.items(), key=lambda item: str(item[0])):
        tp, fp, fn = s["tp"], s["fp"], s["fn"]
        precision, recall = safe_ratio(tp, tp+fp), safe_ratio(tp, tp+fn)
        per_country_class.append({"model": model, "country": country,
            "class": CLASSES[c] if isinstance(c, int) else "all", "GT": s["gt"],
            "TP": tp, "FP": fp, "FN": fn, "precision_at_fixed_conf": precision,
            "recall_at_fixed_conf": recall,
            "f1_at_fixed_conf": round(2*precision*recall/(precision+recall), 6)
               if precision is not None and recall is not None and precision+recall else None,
            "negative_images": s.get("negative_images", ""),
            "negative_images_with_FP": s.get("negative_images_with_fp", "")})

    paired = []
    for img_id in names:
        d = data[img_id]
        b2 = matched["B2"][img_id]
        b4 = matched["B4"][img_id]
        paired.append({"country": d["country"], "image_id": img_id,
            "image_path": d["image_path"], "GT": len(d["gts"]),
            "B2_TP": len(b2), "B4_TP": len(b4),
            "GT_recovered_by_B4": len(b4-b2), "GT_lost_by_B4": len(b2-b4),
            "same_GT_detected_by_both": len(b2 & b4)})

    error_counts = Counter((r["model"], r["country"], r["error"], r["subtype_heuristic"])
                           for r in errors)
    out.mkdir(parents=True, exist_ok=False)
    write_csv(out/"per_image.csv", list(per_image[0]), per_image)
    write_csv(out/"per_country_class.csv", list(per_country_class[0]), per_country_class)
    write_csv(out/"error_instances.csv", ["model", "country", "image_id", "image_path",
        "error", "subtype_heuristic", "class", "score", "nearest_iou",
        "nearest_gt_class", "size_relative", "bbox_xyxy_px", "gt_index"], errors)
    write_csv(out/"paired_images.csv", list(paired[0]), paired)
    summary = {"experiment": "RoadGuard_B2_B4_error_analysis_v1", "split": args.split,
        "country_use_policy": "Czech: diagnostic post hoc uniquement; ne pas choisir B5/hyperparamètres"
            if args.split == "test_ood" else "ID analysis for error hypotheses; no test-driven hyperparameter tuning",
        "method": "score-descending greedy one-to-one, same-class IoU matching",
        "confidence_threshold": CONFIDENCE, "match_iou_threshold": IOU_MATCH,
        "error_subtypes": "heuristiques de triage, PAS TIDE strict",
        "metrics_warning": "Precision/recall de cette analyse @ conf=0.25, IoU=0.5 ne sont ni les valeurs Ultralytics de synthèse ni les AP/mAP",
        "images": len(data), "gt_objects": sum(counts.values()),
        "GT_by_class": {CLASSES[c]: counts[c] for c in range(4)},
        "negative_images_by_country": dict(negatives),
        "raw_pred_counts": n_predictions,
        "excluded_degenerate_low_conf_predictions": excluded_degenerate,
        "exclusion_policy": "Uniquement boites width<=0 ou height<=0 avec score<0.25; comptees et exclues; rejet si score>=0.25",
        "archive_sha256": source_hash,
        "manifest_sha256": manifest_hash, "original_comparison": comparison["comparison"],
        "error_subtypes_count": [{"model": m, "country": co, "error": e, "subtype": subtype,
                "count": n} for (m,co,e,subtype), n in sorted(error_counts.items())],
        "fixed_threshold_summary": [r for r in per_country_class if r["class"] == "all"]}
    (out/"summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Split : {args.split} | images : {len(data)} | GT : {sum(counts.values())}")
    print(f"Prédictions archivées : B2={n_predictions['B2']:,} | B4={n_predictions['B4']:,}")
    print(f"Boîtes dégénérées exclues (score < {CONFIDENCE}) : "
          f"B2={excluded_degenerate['B2'].get('total', 0)} | "
          f"B4={excluded_degenerate['B4'].get('total', 0)}")
    print(f"Appariement fixe : conf >= {CONFIDENCE}, IoU >= {IOU_MATCH}")
    for r in per_country_class:
        if r["class"] == "all":
            print(f"{r['model']} {r['country']}: TP={r['TP']}, FP={r['FP']}, FN={r['FN']}; "
                  f"precision={r['precision_at_fixed_conf']} rappel={r['recall_at_fixed_conf']}")
    print(f"Sorties : {out}")
    print("AUCUNE INFERENCE / AUCUN ENTRAINEMENT / AUCUN PARAMETRE OPTIMISE")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=("test_id", "test_ood"), default="test_id")
    p.add_argument("--dataset", type=Path, default=Path("data/processed/roadguard_tests_v1"))
    p.add_argument("--archive", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--ood-descriptive", action="store_true")
    args = p.parse_args()
    run(args)

if __name__ == "__main__":
    main()
