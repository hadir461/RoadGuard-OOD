#!/usr/bin/env python3
r"""RoadGuard-OOD: galerie visuelle Norway (B4 vs B5-Control).

Aucune inference ni modification des datasets/modeles.
Requiert Python >=3.9 et Pillow. Les JSONL utilises viennent de l'analyse
Norway a conf=0.25, NMS IoU=0.70, appariement GT/prediction IoU>=0.50.

Exemple sous PowerShell, depuis la racine RoadGuard-OOD :
    python .\scripts\analysis\RoadGuard_B5_Norway_visual_review.py `
      --analysis .\reports\analysis\B5_control_norway_dev_v1\norway_errors_v1 `
      --images .\data\processed\roadguard_b5_norway_dev_v1\images\val `
      --output .\reports\analysis\B5_control_norway_dev_v1\norway_visual_review_v1 `
      --per-case 4
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError as exc:
    raise SystemExit("Pillow absent : executer 'python -m pip install Pillow'") from exc

CLASSES = ("D00", "D10", "D20", "D40")
COLORS = {
    "gt": (40, 160, 255),
    "tp": (32, 188, 100),
    "fp": (231, 65, 76),
    "fn": (255, 169, 45),
}
IMAGE_EXT = {".jpg", ".jpeg", ".png"}
CASE_LABELS = {
    "b5_gains_tp": "B5 gagne des detections correctes",
    "b5_loses_tp": "B5 perd des detections correctes",
    "new_fp_on_empty": "Nouveaux FP sur images sans objet annote",
    "both_miss": "Aucun TP des deux modeles",
    "d40_missed": "D40 non detecte par B5",
    "small_cracks_missed": "Petites fissures D00/D10 non detectees par B5",
}


def cli() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--analysis", type=Path,
        default=Path("reports/analysis/B5_control_norway_dev_v1/norway_errors_v1"),
    )
    parser.add_argument(
        "--images", type=Path,
        default=Path("data/processed/roadguard_b5_norway_dev_v1/images/val"),
    )
    parser.add_argument(
        "--output", type=Path,
        default=Path("reports/analysis/B5_control_norway_dev_v1/norway_visual_review_v1"),
    )
    parser.add_argument("--per-case", type=int, default=4)
    parser.add_argument("--panel-width", type=int, default=820)
    args = parser.parse_args()
    if not 1 <= args.per_case <= 20:
        parser.error("--per-case doit etre entre 1 et 20")
    if not 400 <= args.panel_width <= 1400:
        parser.error("--panel-width doit etre entre 400 et 1400")
    return args


def read_jsonl(path: Path) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    records: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            item = json.loads(line)
            name = Path(item["image"]).name
            if name in records:
                raise ValueError(f"Doublon {name} : {path} ligne {line_number}")
            if "gt" not in item or "predictions" not in item:
                raise ValueError(f"GT/predictions manquants dans {path}: {name}")
            records[name] = item
    if len(records) != 1600:
        raise ValueError(f"{path} : {len(records)} images, attendu 1600")
    return records


def load_paired(path: Path) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    rows = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            name = Path(row["image"]).name
            if name in rows:
                raise ValueError(f"Image dupliquee dans CSV : {name}")
            for column in ("gt_B4", "gt_B5", "tp_B4", "tp_B5", "fp_B4", "fp_B5"):
                row[column] = int(row[column])
            row["gain_tp"] = row["tp_B5"] - row["tp_B4"]
            row["gain_fp"] = row["fp_B5"] - row["fp_B4"]
            if row["gt_B4"] != row["gt_B5"]:
                raise ValueError(f"GT incoherents : {name}")
            rows[name] = row
    if len(rows) != 1600:
        raise ValueError(f"{path} : {len(rows)} lignes, attendu 1600")
    return rows


def iou_xyxy(a: list[float], b: list[float]) -> float:
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
    x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    intersection = max(0.0, x2-x1) * max(0.0, y2-y1)
    area_a = max(0.0, a[2]-a[0]) * max(0.0, a[3]-a[1])
    area_b = max(0.0, b[2]-b[0]) * max(0.0, b[3]-b[1])
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def match_predictions(gt: list[dict], predictions: list[dict]) -> tuple[set[int], set[int]]:
    """Meme regle d'appariement glouton que la cellule Norway initiale."""
    gt_taken: set[int] = set()
    pred_tp: set[int] = set()
    for pi in sorted(range(len(predictions)), key=lambda i: predictions[i]["score"], reverse=True):
        p = predictions[pi]
        best_iou = 0.5
        best_index = None
        for gi, g in enumerate(gt):
            if gi in gt_taken or int(g["cls"]) != int(p["cls"]):
                continue
            overlap = iou_xyxy(p["xyxy"], g["xyxy"])
            if overlap >= best_iou:
                best_iou = overlap
                best_index = gi
        if best_index is not None:
            pred_tp.add(pi)
            gt_taken.add(best_index)
    return pred_tp, gt_taken


def font(size: int) -> ImageFont.ImageFont:
    for candidate in (
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def image_map(folder: Path) -> dict[str, Path]:
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    mapping = {}
    for path in folder.iterdir():
        if path.is_file() and path.suffix.lower() in IMAGE_EXT:
            key = path.name.casefold()
            if key in mapping:
                raise ValueError(f"Images ambiguës avec meme nom : {path.name}")
            mapping[key] = path
    if len(mapping) != 1600:
        raise ValueError(f"{folder}: {len(mapping)} images, attendu 1600")
    return mapping


def label_for(cls: Any) -> str:
    idx = int(cls)
    return CLASSES[idx] if 0 <= idx < 4 else f"?{idx}"


def crop_for_box(box: list[float], w: int, h: int) -> tuple[int, int, int, int]:
    bw = max(1.0, box[2]-box[0]); bh = max(1.0, box[3]-box[1])
    side = min(max(w, h), max(360, int(max(bw, bh) * 6)))
    cw = min(w, side); ch = min(h, side)
    center_x = (box[0]+box[2])/2; center_y = (box[1]+box[3])/2
    x0 = int(max(0, min(w-cw, center_x-cw/2)))
    y0 = int(max(0, min(h-ch, center_y-ch/2)))
    return x0, y0, x0+cw, y0+ch


def render_gallery_image(
    original: Image.Image, name: str, category: str,
    b4_record: dict[str, Any], b5_record: dict[str, Any],
    out_path: Path, panel_width: int, crop: tuple[int,int,int,int] | None = None,
) -> None:
    gt = b4_record["gt"]
    results = {
        "B4": (b4_record, *match_predictions(gt, b4_record["predictions"])),
        "B5-Control": (b5_record, *match_predictions(gt, b5_record["predictions"])),
    }
    if crop is None:
        crop = (0, 0, original.width, original.height)
    cropped = original.crop(crop)
    max_img_height = 570
    view = cropped.copy()
    view.thumbnail((panel_width-30, max_img_height), Image.Resampling.LANCZOS)
    scale_x = view.width / cropped.width
    scale_y = view.height / cropped.height
    frame_height = view.height + 110
    banner = 48
    canvas = Image.new("RGB", (3*panel_width, frame_height+banner), (244, 247, 250))
    big = ImageDraw.Draw(canvas)
    zoom_label = " (zoom sur defaut)" if crop != (0, 0, original.width, original.height) else ""
    big.text((14, 12), f"{name} | {CASE_LABELS[category]}{zoom_label}", fill=(18,35,55), font=font(19))

    panel_data = [("Annotations GT", None), ("B4", results["B4"]), ("B5-Control", results["B5-Control"]) ]
    for col, (title, matching) in enumerate(panel_data):
        left = col * panel_width
        image_x = left + (panel_width - view.width)//2
        image_y = banner + 48
        canvas.paste(view, (image_x, image_y))
        draw = ImageDraw.Draw(canvas)
        if matching is None:
            sub = f"{len(gt)} objets GT"
        else:
            record, tp_indices, assigned = matching
            sub = f"TP={len(tp_indices)}  FP={len(record['predictions'])-len(tp_indices)}  FN={len(gt)-len(assigned)}"
        draw.text((left+14, banner+9), title + " | " + sub, fill=(18,35,55), font=font(17))
        draw.rectangle((left+1, banner, left+panel_width-2, frame_height+banner-2), outline=(220,225,230), width=2)

        def box_draw(box: list[float], color: tuple[int,int,int], text: str, line_width: int = 3):
            x1 = image_x + (box[0]-crop[0])*scale_x
            y1 = image_y + (box[1]-crop[1])*scale_y
            x2 = image_x + (box[2]-crop[0])*scale_x
            y2 = image_y + (box[3]-crop[1])*scale_y
            # Pas de rectangles hors du crop; tronquer ceux qui le chevauchent
            bx1 = max(float(image_x), min(x1, x2))
            by1 = max(float(image_y), min(y1, y2))
            bx2 = min(float(image_x+view.width-1), max(x1, x2))
            by2 = min(float(image_y+view.height-1), max(y1, y2))
            if bx2 <= bx1 or by2 <= by1:
                return
            draw.rectangle((int(bx1), int(by1), int(bx2), int(by2)), outline=color, width=line_width)
            text_pos_y = max(image_y, int(by1)-19)
            text_pos_x = int(max(image_x, min(bx1, image_x+view.width-75)))
            text_w = max(58, int(len(text)*9.2))
            draw.rectangle((text_pos_x, text_pos_y, min(text_pos_x+text_w, image_x+view.width), text_pos_y+18), fill=color)
            draw.text((text_pos_x+3, text_pos_y), text, fill=(255,255,255), font=font(13))

        if matching is None:
            for g in gt:
                box_draw(g["xyxy"], COLORS["gt"], label_for(g["cls"]))
        else:
            record, tp_indices, assigned = matching
            for gi, g in enumerate(gt):
                if gi not in assigned:
                    box_draw(g["xyxy"], COLORS["fn"], "FN " + label_for(g["cls"]), 3)
            for pi, p in enumerate(record["predictions"]):
                state = "TP" if pi in tp_indices else "FP"
                box_draw(p["xyxy"], COLORS["tp" if state == "TP" else "fp"], f"{state} {label_for(p['cls'])} {p['score']:.2f}", 3)

    canvas.save(out_path, quality=91, optimize=True)


def small_missed_counts(record: dict[str, Any]) -> tuple[int, int, int]:
    _, matched = match_predictions(record["gt"], record["predictions"])
    missing = [g for i,g in enumerate(record["gt"]) if i not in matched]
    return (
        sum(bool(g.get("small")) and int(g["cls"]) in (0, 1) for g in missing),
        sum(int(g["cls"]) == 3 for g in missing),
        sum(bool(g.get("small")) for g in missing),
    )


def choose(rows: dict[str, dict], b5: dict[str, dict], per_case: int) -> list[tuple[str,str]]:
    selected = []
    used = set()
    extras = {name: small_missed_counts(record) for name,record in b5.items()}

    categories = {
        "b5_gains_tp": sorted(
            (name for name,row in rows.items() if row["gain_tp"] > 0),
            key=lambda n:(-rows[n]["gain_tp"], rows[n]["gain_fp"], -rows[n]["gt_B4"], n),
        ),
        "b5_loses_tp": sorted(
            (name for name,row in rows.items() if row["gain_tp"] < 0),
            key=lambda n:(rows[n]["gain_tp"], -rows[n]["gain_fp"], -rows[n]["gt_B4"], n),
        ),
        "new_fp_on_empty": sorted(
            (name for name,row in rows.items() if row["gt_B4"] == 0 and row["fp_B5"] > row["fp_B4"]),
            key=lambda n:(-rows[n]["gain_fp"], -rows[n]["fp_B5"], n),
        ),
        "both_miss": sorted(
            (name for name,row in rows.items() if row["gt_B4"] > 0 and row["tp_B4"] == 0 and row["tp_B5"] == 0),
            key=lambda n:(-extras[n][2], -rows[n]["gt_B4"], n),
        ),
        "d40_missed": sorted(
            (name for name,x in extras.items() if x[1] > 0),
            key=lambda n:(-extras[n][1], -rows[n]["gt_B4"], n),
        ),
        "small_cracks_missed": sorted(
            (name for name,x in extras.items() if x[0] > 0),
            key=lambda n:(-extras[n][0], -rows[n]["gt_B4"], n),
        ),
    }
    for category, candidates in categories.items():
        count = 0
        for name in candidates:
            if name in used:
                continue
            used.add(name)
            selected.append((category,name))
            count += 1
            if count >= per_case:
                break
    return selected


def write_html(records: list[dict[str,Any]], output: Path):
    parts = [
        '<!doctype html><html lang="fr"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width,initial-scale=1">',
        '<title>RoadGuard OOD - Galerie Norway B4 vs B5-Control</title>',
        '<style>body{background:#f5f7fa;color:#172339;font:16px system-ui,Arial;margin:24px auto;max-width:1260px;padding:0 20px}',
        'h1{font-size:25px}.card{background:white;border:1px solid #dce3ed;border-radius:10px;padding:16px;margin:18px 0}',
        'img{display:block;max-width:100%;height:auto;margin:12px auto;border-radius:7px}',
        'a{color:#175fa4}.legend{background:white;border:1px solid #dce3ed;border-radius:9px;padding:13px}</style></head><body>',
        '<h1>RoadGuard-OOD | Revue visuelle Norway : B4 vs B5-Control</h1>',
        '<p>Selection ciblee, non representative du dataset complet. Aucun nouveau calcul d\'inference.</p>',
        '<div class="legend">GT en bleu ; predictions correctes (TP) en vert ; fausses predictions (FP) en rouge ; annotations manquees (FN) en orange.',
        '<br>Appariement glouton par classe, confiance >= 0,25, IoU >= 0,50. Les erreurs visuelles restent des hypotheses.</div>',
    ]
    for r in records:
        parts.extend([
            '<section class="card">',
            f'<h2>{html.escape(CASE_LABELS[r["case"]])} — {html.escape(r["image"])}</h2>',
            f'<p>GT={r["gt"]} | B4 : TP={r["tp_B4"]}, FP={r["fp_B4"]} | B5 : TP={r["tp_B5"]}, FP={r["fp_B5"]}</p>',
            f'<a href="{html.escape(r["overview"])}"><img loading="lazy" src="{html.escape(r["overview"])}" alt="Comparaison GT B4 B5"></a>',
        ])
        if r["zoom"]:
            parts.append(f'<p>Zoom sur un petit defaut manque : <a href="{html.escape(r["zoom"])}">ouvrir le zoom</a></p>')
            parts.append(f'<a href="{html.escape(r["zoom"])}"><img loading="lazy" src="{html.escape(r["zoom"])}" alt="Zoom comparatif"></a>')
        parts.append('</section>')
    parts.append('</body></html>')
    (output / "index.html").write_text("\n".join(parts), encoding="utf-8")


def main():
    args = cli()
    required = (
        args.analysis / "B4_predictions.jsonl",
        args.analysis / "B5_Control_predictions.jsonl",
        args.analysis / "norway_paired_comparison_v1.csv",
    )
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(f"Fichier d'analyse absent : {path}")
    if args.output.exists():
        raise FileExistsError(f"Sortie deja existante (aucun ecrasement) : {args.output}")

    b4 = read_jsonl(required[0]); b5 = read_jsonl(required[1]); paired = load_paired(required[2]); images = image_map(args.images)
    if set(b4) != set(b5) or set(b4) != set(paired):
        raise ValueError("Ensembles de noms images differents entre JSONL et CSV")
    missing = [n for n in b4 if n.casefold() not in images]
    if missing:
        raise FileNotFoundError(f"Images locales manquantes : {missing[:5]}")

    # Verifier que l'appariement et les bilans par image correspondent au CSV existant.
    for name, row in paired.items():
        if b4[name]["gt"] != b5[name]["gt"]:
            raise ValueError(f"GT B4/B5 differents : {name}")
        gt = b4[name]["gt"]
        for label, record in (("B4", b4[name]), ("B5", b5[name])):
            p_tp, used_gt = match_predictions(gt, record["predictions"])
            if (len(gt) != row[f"gt_{label}"] or
                len(p_tp) != row[f"tp_{label}"] or
                len(record["predictions"]) - len(p_tp) != row[f"fp_{label}"]):
                raise ValueError(f"Comptages incoherents pour {label} : {name}")

    selected = choose(paired, b5, args.per_case)
    if not selected:
        raise ValueError("Aucune image candidate trouvee")

    args.output.mkdir(parents=True)
    records: list[dict[str,Any]] = []
    print("=== ROADGUARD B5 : GALERIE VISUELLE NORWAY ===")
    print("Images verifiees : 1600 | selection :", len(selected))
    for index,(case,name) in enumerate(selected,1):
        path = images[name.casefold()]
        with Image.open(path) as raw:
            original = raw.convert("RGB")
        w,h = original.size
        if (w,h) != (int(b4[name]["width"]),int(b4[name]["height"])):
            raise ValueError(f"Dimensions images / JSONL differentes : {name}")

        safe_name = re.sub(r"[^a-zA-Z0-9_-]+", "_", Path(name).stem)
        prefix = f"{index:02d}_{case}_{safe_name}"
        overview = prefix + ".jpg"
        render_gallery_image(original,name,case,b4[name],b5[name],args.output/overview,args.panel_width)
        _,matched = match_predictions(b5[name]["gt"],b5[name]["predictions"])
        candidates = [
            g for gi,g in enumerate(b5[name]["gt"])
            if gi not in matched and bool(g.get("small")) and int(g["cls"]) in (0,1)
        ]
        zoom = ""
        if candidates:
            # Plus petit objet en aire parmi les fissures manquees.
            target = min(candidates, key=lambda g:(g["xyxy"][2]-g["xyxy"][0])*(g["xyxy"][3]-g["xyxy"][1]))
            roi = crop_for_box(target["xyxy"],w,h)
            zoom = prefix + "_zoom.jpg"
            render_gallery_image(original,name,case,b4[name],b5[name],args.output/zoom,args.panel_width,crop=roi)
        row = paired[name]
        records.append({
            "case":case,"image":name,"gt":row["gt_B4"],
            "tp_B4":row["tp_B4"],"fp_B4":row["fp_B4"],
            "tp_B5":row["tp_B5"],"fp_B5":row["fp_B5"],
            "overview":overview,"zoom":zoom,
        })
        print(f"  {index:02d}/{len(selected)} {case}: {name} {'[zoom]' if zoom else ''}")

    with (args.output/"selection.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0].keys()))
        writer.writeheader();writer.writerows(records)
    write_html(records,args.output)
    count=Counter(r["case"] for r in records)
    summary={
        "protocol":{"confidence":0.25,"iou_match":0.50,"nms_iou":0.70,"selection":"purposeful; not representative"},
        "images_total":1600,"images_selected":len(records),"categories":dict(count),
        "interpretation_warning":"FP/FN sont des mesures au seuil fixe, pas AP; causes des erreurs non prouvees",
    }
    (args.output/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print("\nGALERIE TERMINEE :",args.output)
    print("Ouvrir :",args.output/"index.html")
    print("AUCUN ENTRAINEMENT / AUCUNE INFERENCE / AUCUN ORIGINAL MODIFIE")


if __name__ == "__main__":
    main()
