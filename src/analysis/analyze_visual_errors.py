"""Standalone annotation-relative error analysis of the frozen B2 export.

No model imports or inference. Requires predictions_B2_32.csv plus the complete
inference_run.json provenance. Output directories must be new.
"""

import argparse
from collections import Counter
import json
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

if __package__:
    from . import infer_visual_review as common
else:
    import infer_visual_review as common


COLORS = {"GT": "#00A050", "TP": "#2474FF", "FP": "#E12626", "FN": "#F28C00"}
ERROR_FIELDS = ("sample_id", "country", "split", "status", "class_id", "class_name",
                "gt_index", "prediction_index", "score", "iou", "gt_xyxy", "prediction_xyxy",
                "possible_explanation", "related_index", "related_iou")


def iou(a, b):
    """Continuous xyxy IoU in original pixels; no inclusive +1 convention."""
    intersection = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - intersection
    return intersection / union if union > 0 else 0.0


def match(gt, predictions):
    """Fixed 0.25 diagnostic cutoff; score-ordered, class-aware greedy IoU>=.50.

    Ties: prediction index, then GT index. Explanations of unmatched detections
    are hypotheses only, never an additional match or change to TP/FP/FN.
    """
    active = sorted((p for p in predictions if p["score"] >= 0.25), key=lambda p: (-p["score"], p["index"]))
    if len({p["index"] for p in predictions}) != len(predictions) or len({g["index"] for g in gt}) != len(gt):
        raise ValueError("Duplicate matching index")
    free, results = {g["index"] for g in gt}, []
    for prediction in active:
        eligible = [g for g in gt if g["index"] in free and g["class_id"] == prediction["class_id"]]
        best = sorted(eligible, key=lambda g: (-iou(g["xyxy"], prediction["xyxy"]), g["index"]))
        chosen = best[0] if best and iou(best[0]["xyxy"], prediction["xyxy"]) >= 0.5 else None
        if chosen:
            free.remove(chosen["index"])
        results.append({"status": "TP" if chosen else "FP", "class_id": prediction["class_id"],
                        "gt": chosen, "prediction": prediction,
                        "iou": iou(chosen["xyxy"], prediction["xyxy"]) if chosen else None})
    results.extend({"status": "FN", "class_id": g["class_id"], "gt": g, "prediction": None, "iou": None}
                   for g in sorted(gt, key=lambda g: g["index"]) if g["index"] in free)
    for result in results:
        result.update(possible_explanation="", related_index="", related_iou="")
        if result["status"] == "TP":
            continue
        box = result["prediction"] or result["gt"]
        others = gt if result["status"] == "FP" else active
        ranked = sorted(others, key=lambda b: (-iou(box["xyxy"], b["xyxy"]), b["index"]))
        different = [b for b in ranked if b["class_id"] != box["class_id"] and iou(box["xyxy"], b["xyxy"]) >= 0.5]
        same = [b for b in ranked if b["class_id"] == box["class_id"]]
        relation, explanation = None, "unmatched_background_or_unannotated" if result["status"] == "FP" else "no_matching_detection"
        if different:
            relation, explanation = different[0], "class_confusion_candidate"
        elif same and iou(box["xyxy"], same[0]["xyxy"]) >= 0.5:
            relation, explanation = same[0], "competing_duplicate_candidate"
        elif same and iou(box["xyxy"], same[0]["xyxy"]) > 0:
            relation, explanation = same[0], "localization_candidate"
        elif result["status"] == "FN":
            low = [p for p in predictions if p["score"] < 0.25 and p["class_id"] == box["class_id"]
                   and iou(box["xyxy"], p["xyxy"]) >= 0.5]
            if low:
                relation = sorted(low, key=lambda p: (-p["score"], p["index"]))[0]
                explanation = "below_fixed_diagnostic_confidence"
        result["possible_explanation"] = explanation
        if relation:
            result.update(related_index=relation["index"], related_iou=iou(box["xyxy"], relation["xyxy"]))
    return results


def load_predictions(root, predictions, rows):
    predictions = Path(predictions).resolve()
    run = json.loads((predictions.parent / "inference_run.json").read_text(encoding="utf-8"))
    if (run.get("schema") != "roadguard_2_7B2_run_v1" or run.get("complete") is not True
        or run.get("protocol") != common.protocol() or run.get("checkpoint_sha256") != common.B2_SHA
        or run.get("manifest_sha256") != common.MANIFEST_SHA
        or run.get("protocol_sha256") != common.sha(Path(root) / "protocol.json")
        or run.get("predictions_sha256") != common.sha(predictions)
        or run.get("inference_script_sha256") != common.sha(common.__file__)
        or run.get("versions", {}).get("ultralytics") != common.VERSION
        or any(run.get("predictor_args", {}).get(key) != value for key, value in common.OPTIONS.items())):
        raise ValueError("Missing/inconsistent prediction provenance or frozen protocol")
    by_id = {r["sample_id"]: r for r in rows}
    groups = {key: [] for key in by_id}
    for record in common.read_csv(predictions):
        key = record["sample_id"]
        if key not in by_id or any(record[field] != by_id[key][field] for field in common.PRED_FIELDS[:8]):
            raise ValueError("Prediction image identity mismatch")
        groups[key].append(record)
    parsed = {}
    for key, records in groups.items():
        if not records:
            raise ValueError("Image omitted from export (empty predictions need a sentinel)")
        if len(records) == 1 and records[0]["record_type"] == "no_predictions":
            if any(records[0][field] for field in common.PRED_FIELDS[8:16]):
                raise ValueError("Non-empty no_predictions sentinel")
            parsed[key] = []
        else:
            detections = []
            for index, record in enumerate(records):
                if record["record_type"] != "prediction" or record["prediction_index"] != str(index):
                    raise ValueError("Invalid/repeated prediction index or sentinel")
                values = [float(record[k]) for k in ("xmin", "ymin", "xmax", "ymax", "score", "class_id")]
                normalized = common.export_result(by_id[key], [values])[0]
                if record["class_id"] != str(normalized["class_id"]) or record["class_name"] != normalized["class_name"]:
                    raise ValueError("Prediction class ID/name mismatch")
                detections.append({"index": index, "class_id": normalized["class_id"], "score": normalized["score"], "xyxy": values[:4]})
            if len(detections) > 300:
                raise ValueError("Prediction cap exceeded")
            parsed[key] = detections
    if run.get("per_image_detections") != {key: len(value) for key, value in parsed.items()}:
        raise ValueError("Incomplete image coverage/detection counts")
    if sorted(run.get("max_det_reached", [])) != sorted(key for key, value in parsed.items() if len(value) == 300):
        raise ValueError("Detection cap warnings differ")
    return parsed, run


def overlay(source, overlays, bounds=(339, 300)):
    """Non-destructive raster display; geometric coordinates remain unchanged."""
    image = ImageOps.contain(source.convert("RGB"), bounds, Image.Resampling.LANCZOS)
    draw, font = ImageDraw.Draw(image), ImageFont.load_default(size=13)
    sx, sy = image.width/source.width, image.height/source.height
    for status, box in overlays:
        x0, y0, x1, y1 = box["xyxy"]
        xy = tuple(min(limit-1, max(0, value*scale)) for value, scale, limit in
                   ((x0, sx, image.width), (y0, sy, image.height), (x1, sx, image.width), (y1, sy, image.height)))
        draw.rectangle(xy, outline="#15202A", width=4)
        draw.rectangle(xy, outline=COLORS[status], width=2)
        text = f"{status}:{common.CLASSES[box['class_id']]}:{box['index']}"
        if "score" in box:
            text += f" {box['score']:.2f}"
        tw = draw.textbbox((0, 0), text, font=font)[2]
        tx, ty = min(xy[0], max(0, image.width-tw-4)), max(0, xy[1]-17)
        draw.rectangle((tx, ty, min(image.width-1, tx+tw+4), min(image.height-1, ty+17)), fill="#15202A")
        draw.text((tx+2, ty), text, font=font, fill=COLORS[status])
    return image


def contact_sheet(root, rows, gt, errors, panel, destination):
    selected = [r for r in rows if r["panel"] == panel]
    columns, cw, ch, margin, gap, header = 4, 720, 480, 18, 14, 112
    nrows = math.ceil(len(selected)/columns)
    with Image.new("RGB", (margin*2+columns*cw+(columns-1)*gap, header+nrows*ch+(nrows-1)*gap+margin), "#EEF2F6") as sheet:
        draw = ImageDraw.Draw(sheet)
        title, regular, small = (ImageFont.load_default(size=s) for s in (25, 18, 14))
        draw.text((margin, 12), f"RoadGuard B2 - {panel} - erreurs relatives aux annotations - conf>=0.25, IoU>=0.50", font=title, fill="#172D44")
        draw.text((margin, 46), "Gauche : toutes les GT. Droite : predictions TP/FP et GT manquees FN. Sans cible != sans degradation.", font=regular, fill="#33485B")
        for i, status in enumerate(COLORS):
            draw.rectangle((margin+i*210, 80, margin+i*210+18, 98), fill=COLORS[status])
            draw.text((margin+i*210+28, 78), status, font=regular, fill="#172D44")
        for index, row in enumerate(selected):
            key = row["sample_id"]
            left, top = margin+(index % columns)*(cw+gap), header+(index//columns)*(ch+gap)
            draw.rounded_rectangle((left, top, left+cw, top+ch), radius=8, fill="white", outline="#CAD5DF")
            counts = Counter(e["status"] for e in errors[key])
            draw.text((left+14, top+10), f"{key} | {row['country']} | {row['split']} | {row['width']}x{row['height']}", font=regular, fill="#172D44")
            draw.text((left+14, top+38), Path(row["image_path"]).name, font=small, fill="#33485B")
            draw.text((left+14, top+61), f"GT={len(gt[key])} | TP={counts['TP']} FP={counts['FP']} FN={counts['FN']}", font=regular, fill="#172D44")
            draw.text((left+14, top+88), "Verite terrain (GT)", font=small, fill="#33485B")
            draw.text((left+374, top+88), "Predictions et GT manquees", font=small, fill="#33485B")
            right = [(e["status"], e["prediction"] or e["gt"]) for e in errors[key]]
            with Image.open(common.safe_path(root, row["image_path"])) as source:
                for overlays, pane in (([("GT", b) for b in gt[key]], left+14), (right, left+374)):
                    thumb = overlay(source, overlays)
                    sheet.paste(thumb, (round(pane+(332-thumb.width)/2), top+112+(300-thumb.height)//2))
                    thumb.close()
            draw.text((left+14, top+422), "Statuts relatifs aux annotations disponibles uniquement.", font=small, fill="#33485B")
            draw.text((left+14, top+447), "Czech : diagnostic post hoc, aucun tuning." if panel == "Czech" else "Echantillon a quotas : aucun taux extrapolable.", font=small, fill="#33485B")
        sheet.save(destination, format="PNG")


def analyze(root, predictions, output):
    root, predictions = Path(root).resolve(), Path(predictions).resolve()
    output = common.separate_output(output, root, predictions.parent)
    rows = common.verify_package(root)
    parsed, run = load_predictions(root, predictions, rows)
    gt = {r["sample_id"]: common.ground_truth(common.safe_path(root, r["label_path"]).read_text(encoding="utf-8"), int(r["width"]), int(r["height"])) for r in rows}
    errors = {key: match(gt[key], value) for key, value in parsed.items()}
    output.mkdir(parents=True)
    records, summary = [], []
    for row in rows:
        for e in errors[row["sample_id"]]:
            g, p = e["gt"], e["prediction"]
            records.append({"sample_id": row["sample_id"], "country": row["country"], "split": row["split"],
                            "status": e["status"], "class_id": e["class_id"], "class_name": common.CLASSES[e["class_id"]],
                            "gt_index": g["index"] if g else "", "prediction_index": p["index"] if p else "",
                            "score": p["score"] if p else "", "iou": e["iou"] if e["iou"] is not None else "",
                            "gt_xyxy": json.dumps(g["xyxy"]) if g else "", "prediction_xyxy": json.dumps(p["xyxy"]) if p else "",
                            **{k: e[k] for k in ("possible_explanation", "related_index", "related_iou")}})
    for country in common.COUNTS:
        subset = [r for r in rows if r["country"] == country]
        for cls, name in enumerate(common.CLASSES):
            relevant = [e for r in subset for e in errors[r["sample_id"]] if e["class_id"] == cls]
            counts = Counter(e["status"] for e in relevant)
            summary.append(dict(country=country, split=subset[0]["split"], class_id=cls, class_name=name,
                                sampled_images=len(subset), images_with_gt=sum(any(b["class_id"] == cls for b in gt[r["sample_id"]]) for r in subset),
                                GT=counts["TP"]+counts["FN"], TP=counts["TP"], FP=counts["FP"], FN=counts["FN"]))
    common.write_csv(output / "errors_B2_32.csv", ERROR_FIELDS, records)
    common.write_csv(output / "error_summary_32.csv", tuple(summary[0]), summary)
    for panel in ("ID", "Czech"):
        contact_sheet(root, rows, gt, errors, panel, output / f"visual_errors_{panel}.png")
    totals = Counter(e["status"] for es in errors.values() for e in es)
    report = ["# Phase 2.7B2 — analyse descriptive des 32 images", "",
              "Résultats relatifs aux annotations YOLO disponibles, pas à une vérité exhaustive de la route.",
              "Czech : diagnostic post hoc uniquement, sans sélection de modèle ni réglage de seuil.",
              "L'échantillon à quotas ne permet pas d'estimer une mAP ou un taux représentatif du dataset.", "",
              f"Images : 32 ; TP={totals['TP']}, FP={totals['FP']}, FN={totals['FN']}.",
              f"Seuil fixe diagnostic=0.25 ; IoU même classe >=0.50 ; export post-NMS conf>=0.001, NMS IoU=0.7.",
              "Tri : score décroissant, index prédiction ; meilleure GT libre, égalité par index GT. Un-à-un, sans réappariement.", "",
              "| Pays | Classe | GT | TP | FP | FN |", "| --- | --- | ---: | ---: | ---: | ---: |"]
    report.extend(f"| {r['country']} | {r['class_name']} | {r['GT']} | {r['TP']} | {r['FP']} | {r['FN']} |" for r in summary)
    report += ["", "## Interprétation et limites", "",
               "GT vert à gauche ; à droite TP bleu et FP rouge sur les prédictions, FN orange sur les GT manquées.",
               "Une erreur de classe peut générer un FP et un FN. Les champs possible_explanation sont des candidats géométriques, pas des causes prouvées.",
               "class_confusion_candidate : chevauchement >=0.50 avec une autre classe ; localization_candidate : même classe et 0<IoU<0.50.",
               "Un chevauchement avec une GT déjà appariée peut évoquer une détection concurrente. Une boîte à score<0.25 n'est pas un FP du diagnostic.",
               "Les objets hors cible ignorés dans les labels mixed et les annotations incomplètes peuvent produire des FP seulement apparents.",
               "Une image sans cible annotée ne prouve pas l'absence de dégradation. Aucune nouvelle causalité du domain shift n'est établie.",
               "Les hypothèses demandent une inspection humaine de l'image et des annotations originales, sans les modifier.",
               f"Images atteignant max_det=300 : {run['max_det_reached']}. Conserver aussi les avertissements NMS du notebook.",
               "Des égalités NMS peuvent dépendre du matériel/runtime ; la détermination de l'appariement ne garantit pas des prédictions identiques sur tout GPU.", "",
               "## Provenance", "", f"Manifeste SHA-256 : `{common.MANIFEST_SHA}`.",
               f"Checkpoint SHA-256 : `{common.B2_SHA}`.", f"Prédictions SHA-256 : `{common.sha(predictions)}`.",
               f"Script analyse SHA-256 : `{common.sha(__file__)}`.",
               "Paramètres et versions exécutées :", "```json", json.dumps(run, ensure_ascii=False, sort_keys=True, indent=2), "```", ""]
    with (output / "diagnostic_2_7B2.md").open("x", encoding="utf-8", newline="\n") as stream:
        stream.write("\n".join(report))
    common.verify_package(root)
    return {"images": 32, "TP": totals["TP"], "FP": totals["FP"], "FN": totals["FN"], "output": str(output)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(analyze(args.root, args.predictions, args.output), indent=2))


if __name__ == "__main__":
    main()
