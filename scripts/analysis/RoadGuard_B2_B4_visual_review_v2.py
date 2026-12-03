"""RoadGuard-OOD — revue qualitative B2/B4 complète, hors ligne, TEST ID.

Sources : paired_images.csv + error_instances.csv, labels/images YOLO test_id,
           predictions.json de B2/B4 dans une archive ZIP existante.
NE LANCE PAS d'inférence, d'entraînement ou de réglage sur test ID/OOD.
NE CHANGE PAS les données, audits ou archives : crée un nouveau dossier.

Les TP/FP/FN utilisent les appariements déjà figés dans l'audit. Les boîtes TP
sont reliées aux GT restantes avec une association un-à-un (même classe,
IoU >= 0.5), et l'opération est refusée si ces appariements sont incompatibles.
Les sous-types d'erreur demeurent des hypothèses heuristiques.

Utilisation Windows PowerShell :
    python .\\scripts\\analysis\\RoadGuard_B2_B4_visual_review_v2.py `
      --dataset .\\data\\processed\\roadguard_tests_v1 `
      --analysis .\\reports\\analysis\\B2_B4_error_audit_test_id_v3 `
      --archive .\\artifacts\\ZIP\\RoadGuard_B2_B4_TestID_Final_Results.zip `
      --output .\\reports\\analysis\\B2_B4_visual_review_test_id_v2 `
      --per-case 4

Nécessite Pillow (déjà présent dans le projet pour la galerie V1).
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import html
import json
import math
from pathlib import Path
from zipfile import ZipFile, BadZipFile

try:
    from PIL import Image, ImageDraw
except ImportError as exc:
    raise SystemExit("Pillow requis : python -m pip install Pillow") from exc

CLASSES = ("D00", "D10", "D20", "D40")
MODELS = ("B2", "B4")
CONF = 0.25
IOU = 0.5
CASES = (
    ("b4_only", "B4 détecte, B2 ne détecte pas", "Au moins un TP B4, aucun TP B2 ; d'autres GT peuvent rester manquées."),
    ("b2_only", "B2 détecte, B4 ne détecte pas", "Au moins un TP B2, aucun TP B4."),
    ("same_gt", "Au moins une GT détectée par les deux", "Au moins une même GT est détectée correctement par les deux modèles."),
    ("neither", "Aucune GT correctement détectée", "Au moins une GT présente, mais zéro TP dans les deux modèles."),
    ("tradeoff", "B4 récupère et perd des objets", "Sur une même image, B4 gagne certaines GT et en perd d'autres."),
    ("more_fp", "Plus de faux positifs avec B4", "Plus de prédictions FP pour B4 au seuil fixe d'audit."),
)
COLORS = {"gt": (50, 112, 224), "fn": (231, 58, 69), "tp": (16, 163, 105), "fp": (248, 154, 40)}


def read_csv(path: Path) -> list[dict]:
    if not path.is_file():
        raise ValueError(f"Fichier manquant : {path}")
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def safe_relative(root: Path, relative: str) -> Path:
    rel = Path(relative)
    if not relative or rel.is_absolute() or ".." in rel.parts or ":" in relative or "\\" in relative:
        raise ValueError(f"Chemin relatif dangereux/inattendu : {relative!r}")
    path = (root / rel).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError(f"Fichier inexistant ou hors dataset : {relative!r}")
    return path


def box4(value) -> tuple[float, float, float, float]:
    if not isinstance(value, (tuple, list)) or len(value) != 4:
        raise ValueError(f"Boîte non reconnue : {value!r}")
    try:
        result = tuple(float(v) for v in value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Coordonnées non numériques : {value!r}") from exc
    if not all(math.isfinite(v) for v in result):
        raise ValueError(f"Boîte non finie : {value!r}")
    return result


def bbox_error(row: dict) -> tuple[float, float, float, float] | None:
    raw = row.get("bbox_xyxy_px", "")
    if not raw or not raw.strip():
        return None
    result = box4(json.loads(raw))
    if result[2] <= result[0] or result[3] <= result[1]:
        raise ValueError(f"Boîte d'erreur dégénérée : {result!r}")
    return result


def archive_box(raw, bbox_format: str) -> tuple[float, float, float, float]:
    x1, y1, c, d = box4(raw)
    x2, y2 = (x1 + c, y1 + d) if bbox_format == "xywh" else (c, d)
    if x2 <= x1 or y2 <= y1:
        raise ValueError("Boîte de prédiction dégénérée")
    return (x1, y1, x2, y2)


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = ix * iy
    area1 = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area2 = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    denom = area1 + area2 - intersection
    return intersection / denom if denom > 0 else 0.0


def distance(a, b) -> float:
    return max(abs(x - y) for x, y in zip(a, b))


def categories(n: dict, fp2: int, fp4: int) -> set[str]:
    found = set()
    if n["GT"] > 0 and n["B2_TP"] == 0 and n["B4_TP"] > 0:
        found.add("b4_only")
    if n["GT"] > 0 and n["B2_TP"] > 0 and n["B4_TP"] == 0:
        found.add("b2_only")
    if n["same_GT_detected_by_both"] > 0:
        found.add("same_gt")
    if n["GT"] > 0 and n["B2_TP"] == 0 and n["B4_TP"] == 0:
        found.add("neither")
    if n["GT_recovered_by_B4"] > 0 and n["GT_lost_by_B4"] > 0:
        found.add("tradeoff")
    if fp4 > fp2:
        found.add("more_fp")
    return found


def sort_key(case: str, row: dict):
    n = row["numeric"]
    values = {
        "b4_only": n["B4_TP"], "b2_only": n["B2_TP"],
        "same_gt": n["same_GT_detected_by_both"], "neither": n["GT"],
        "tradeoff": min(n["GT_recovered_by_B4"], n["GT_lost_by_B4"]),
        "more_fp": row["b4_fp"] - row["b2_fp"],
    }
    return (-values[case], -n["GT"], row["image_id"])


def ingest_archive(zipfile: Path, valid_ids: set[str]):
    """Charge les JSON archivés et n'indexe que les prédictions >= seuil."""
    prediction_index = {}
    meta = {}
    with ZipFile(zipfile) as z:
        protocol_name = "evaluation/execution_protocol.json"
        if protocol_name not in z.namelist():
            raise ValueError(f"Protocole absent de l'archive : {protocol_name}")
        with z.open(protocol_name) as f:
            protocol_bytes = f.read()
        protocol = json.loads(protocol_bytes)
        if protocol.get("chosen_split") != "test_id":
            raise ValueError("Archive non étiquetée test_id par le protocole d'exécution")
        exp = protocol.get("expected", {}).get("test_id", {})
        if exp.get("images") != 1582 or sum(exp.get("instances", {}).values()) != 2302:
            raise ValueError("Effectifs test_id inattendus dans le protocole archiv é")
        meta["execution_protocol_sha256"] = hashlib.sha256(protocol_bytes).hexdigest()
        meta["B4_epoch_conflict"] = protocol.get("B4_epoch_conflict")
        meta["chosen_split"] = protocol.get("chosen_split")
        for model in MODELS:
            member = f"evaluation/{model}_test_id/predictions.json"
            if member not in z.namelist():
                raise ValueError(f"Prédictions archivées absentes : {member}")
            with z.open(member) as f:
                content = f.read()
            objects = json.loads(content)
            if not isinstance(objects, list):
                raise ValueError(f"Prédictions {model} : racine JSON doit être une liste")
            by_image = defaultdict(list)
            invalid_images = set()
            for idx, obj in enumerate(objects):
                if not isinstance(obj, dict) or not {"image_id", "category_id", "bbox", "score", "file_name"} <= obj.keys():
                    raise ValueError(f"{model} : prédiction #{idx} mal formée")
                try:
                    score = float(obj["score"])
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"{model} : score non numérique") from exc
                if not math.isfinite(score) or not 0 <= score <= 1:
                    raise ValueError(f"{model} : score non valide {score}")
                image_id = obj["image_id"]
                if not isinstance(image_id, str) or image_id not in valid_ids:
                    invalid_images.add(str(image_id))
                    continue
                if score < CONF:
                    continue
                cat = obj["category_id"]
                if not isinstance(cat, int) or isinstance(cat, bool):
                    raise ValueError(f"{model} : category_id non entier : {cat!r}")
                nums = box4(obj["bbox"])
                by_image[image_id].append({"class_id": cat, "bbox": nums, "score": score,
                                           "file_name": obj["file_name"], "archived_index": idx})
            if invalid_images:
                raise ValueError(f"{model} : images absentes de paired_images.csv : {list(sorted(invalid_images))[:3]}")
            prediction_index[model] = by_image
            meta[f"{model}_predictions_sha256"] = hashlib.sha256(content).hexdigest()
            meta[f"{model}_raw_prediction_count"] = len(objects)
            meta[f"{model}_above_fixed_conf_count"] = sum(map(len, by_image.values()))
            del content, objects
    return prediction_index, meta


def candidate_matches(err, pred, category_base: int, bbox_format: str) -> tuple[float, float] | None:
    if err.get("class") not in CLASSES:
        return None
    if pred["class_id"] - category_base != CLASSES.index(err["class"]):
        return None
    try:
        score_error = abs(float(err["score"]) - pred["score"])
    except (TypeError, ValueError, KeyError):
        return None
    if score_error > 0.001:
        return None
    wanted = bbox_error(err)
    if wanted is None:
        return None
    try:
        coords = archive_box(pred["bbox"], bbox_format)
    except ValueError:
        return None
    gap = distance(wanted, coords)
    return (gap, score_error) if gap <= 1.5 else None


def calibration(all_errors, predictions, forced_base: str, forced_format: str):
    """Retrouve les FP de l'audit dans l'archive, sans deviner le repère COCO."""
    fps = [e for e in all_errors if e.get("error") == "FP" and e.get("model") in MODELS]
    if not fps:
        raise ValueError("Aucun FP audité disponible pour vérifier les conventions")
    combos = [(int(base), fmt)
              for base in (("0", "1") if forced_base == "auto" else (forced_base,))
              for fmt in (("xywh", "xyxy") if forced_format == "auto" else (forced_format,))]
    results = []
    for base, fmt in combos:
        successes = 0
        for e in fps:
            if any(candidate_matches(e, p, base, fmt) is not None
                   for p in predictions[e["model"]].get(e["image_id"], [])):
                successes += 1
        results.append({"category_base": base, "bbox_format": fmt, "fp_matches": successes,
                        "fp_total": len(fps), "ratio": round(successes / len(fps), 5)})
    results.sort(key=lambda r: (-r["fp_matches"], r["category_base"], r["bbox_format"]))
    best = results[0]
    if best["ratio"] < 0.90 or best["fp_matches"] < min(5, len(fps)):
        raise ValueError(f"Impossible de valider le format à partir des FP archivés : {results}")
    if len(results) > 1 and results[1]["fp_matches"] >= best["fp_matches"]:
        raise ValueError(f"Convention ambiguë : {results}. Fournir --category-base et --bbox-format si justifié")
    return best["category_base"], best["bbox_format"], results


def load_gt(dataset: Path, image_relative: str, width: int, height: int) -> list[dict]:
    if not image_relative.startswith("images/test_id/"):
        raise ValueError(f"Image hors test_id : {image_relative}")
    label_rel = image_relative.replace("images/test_id/", "labels/test_id/", 1)
    label_rel = str(Path(label_rel).with_suffix(".txt")).replace("\\", "/")
    file = safe_relative(dataset, label_rel)
    result = []
    for index, line in enumerate(file.read_text(encoding="utf-8-sig").splitlines()):
        if not line.strip():
            continue
        values = line.split()
        if len(values) != 5 or values[0] not in {"0", "1", "2", "3"}:
            raise ValueError(f"Label YOLO invalide : {label_rel}, ligne {index+1}")
        cx, cy, bw, bh = [float(x) for x in values[1:]]
        if not all(math.isfinite(x) for x in (cx,cy,bw,bh)) or bw <= 0 or bh <= 0:
            raise ValueError(f"Coordonnées YOLO non valides : {label_rel}, ligne {index+1}")
        x1, y1, x2, y2 = ((cx-bw/2)*width, (cy-bh/2)*height,
                           (cx+bw/2)*width, (cy+bh/2)*height)
        if x1 < -1e-4 or y1 < -1e-4 or x2 > width + 1e-4 or y2 > height + 1e-4:
            raise ValueError(f"Boîte GT hors image : {label_rel}, ligne {index+1}")
        result.append({"index": len(result), "cls": CLASSES[int(values[0])], "box": (x1,y1,x2,y2)})
    return result


def assign_fp(preds, errors_fp, base, fmt, image_id, model):
    """Retrouve chaque FP par classe/score/coordonnées dans les prédictions archivées."""
    fp_indices = set()
    for e in errors_fp:
        candidates = []
        for j, p in enumerate(preds):
            if j in fp_indices:
                continue
            match = candidate_matches(e, p, base, fmt)
            if match is not None:
                candidates.append((match, j))
        if not candidates:
            raise ValueError(f"FP absent de l'archive : {model}, {image_id}, score={e.get('score')}, classe={e.get('class')}")
        _, index = min(candidates)
        fp_indices.add(index)
    return fp_indices


def assign_fn(gt, errors_fn, image_id, model):
    fn_gt = set()
    for e in errors_fn:
        wanted = bbox_error(e)
        index = e.get("gt_index", "")
        ranked = []
        for j, truth in enumerate(gt):
            if j in fn_gt or truth["cls"] != e.get("class"):
                continue
            overlap = iou(truth["box"], wanted) if wanted is not None else 0
            if wanted is not None and overlap >= 0.95:
                rank = (0 if str(j) == str(index).strip() else 1, -overlap, j)
                ranked.append((rank, j))
            elif wanted is None and str(j) == str(index).strip():
                ranked.append(((0, 0, j), j))
        if not ranked:
            raise ValueError(f"FN sans GT correspondante : {model}, {image_id}, index={index}, classe={e.get('class')}")
        _, chosen = min(ranked)
        fn_gt.add(chosen)
    return fn_gt


def match_tp(remaining_preds, remaining_gt, preds, truths, base, fmt, image_id, model):
    """Affectation bipartite 1:1 sur les seules TP selon l'audit ; pas d'inférence."""
    adjacency = {}
    for j in remaining_preds:
        p = preds[j]
        cls_id = p["class_id"] - base
        if not 0 <= cls_id < len(CLASSES):
            raise ValueError(f"{model}, {image_id}: category_id hors 4 classes")
        bbox = archive_box(p["bbox"], fmt)
        choices = [(iou(bbox, truths[k]["box"]), k) for k in remaining_gt
                   if truths[k]["cls"] == CLASSES[cls_id]]
        adjacency[j] = [k for overlap,k in sorted(choices, key=lambda z: (-z[0],z[1])) if overlap >= IOU]
    gt_to_pred = {}
    def augment(j, visited):
        for k in adjacency[j]:
            if k in visited:
                continue
            visited.add(k)
            if k not in gt_to_pred or augment(gt_to_pred[k], visited):
                gt_to_pred[k] = j
                return True
        return False
    for j in sorted(remaining_preds, key=lambda idx: (-preds[idx]["score"], idx)):
        if not augment(j, set()):
            raise ValueError(f"TP non appariable (classe / IoU) : {model}, {image_id}; prédiction archive #{preds[j]['archived_index']}")
    if len(gt_to_pred) != len(remaining_gt):
        raise ValueError(f"GT détectée sans prédiction TP : {model}, {image_id}")
    return {pred_index: {"gt_index": gt_index, "iou": iou(archive_box(preds[pred_index]["bbox"],fmt),truths[gt_index]["box"])}
            for gt_index, pred_index in gt_to_pred.items()}


def analyze_image(image_path, row, errors_by, prediction_index, base, fmt):
    image_id = row["image_id"]
    with Image.open(image_path) as img:
        width,height = img.size   # Lire les dimensions, sans transformation EXIF.
    gt = load_gt(image_path.parents[2], row["image_path"], width, height)
    if len(gt) != row["numeric"]["GT"]:
        raise ValueError(f"Nombre GT incohérent : {image_id}, YOLO={len(gt)}, CSV={row['numeric']['GT']}")
    out = {}
    for model in MODELS:
        errors = errors_by.get((image_id, model), [])
        errors_fp = [e for e in errors if e["error"] == "FP"]
        errors_fn = [e for e in errors if e["error"] == "FN"]
        rawpred = prediction_index[model].get(image_id, [])
        filename = image_path.name
        for p in rawpred:
            if p["file_name"] != filename:
                raise ValueError(f"file_name de l'archive différent : {model}, {image_id}")
        fp_indices = assign_fp(rawpred, errors_fp, base, fmt, image_id, model)
        fn_gt = assign_fn(gt, errors_fn, image_id, model)
        remaining_preds = set(range(len(rawpred))) - fp_indices
        remaining_gt = set(range(len(gt))) - fn_gt
        expected_tp = row["numeric"][f"{model}_TP"]
        if len(remaining_preds) != expected_tp or len(remaining_gt) != expected_tp:
            raise ValueError(f"TP incompatibles avec audit : {model}, {image_id}, "
                             f"prédictions restantes={len(remaining_preds)}, GT restantes={len(remaining_gt)}, TP CSV={expected_tp}")
        matched = match_tp(remaining_preds, remaining_gt, rawpred, gt, base, fmt, image_id, model)
        predictions = []
        for j,p in enumerate(rawpred):
            entry = {"cls":CLASSES[p["class_id"]-base],"score":p["score"],
                     "box":archive_box(p["bbox"],fmt),"status":"FP" if j in fp_indices else "TP"}
            if j in matched:
                entry.update(matched[j])
            predictions.append(entry)
        out[model] = {"gt":gt,"fn":fn_gt,"predictions":predictions,
                      "matched":matched,"fp":len(fp_indices),"tp":len(matched),"fn_count":len(fn_gt),"errors":errors}
    return out


def draw_dashed(draw, xy, color, width=2, dash=10, gap=6):
    x1,y1,x2,y2 = xy
    for start,end in (((x1,y1),(x2,y1)),((x2,y1),(x2,y2)),((x2,y2),(x1,y2)),((x1,y2),(x1,y1))):
        dx,dy=end[0]-start[0],end[1]-start[1]
        length=math.hypot(dx,dy)
        if length < 1: continue
        pos=0.0
        while pos < length:
            finish=min(length,pos+dash)
            a=(start[0]+dx*pos/length,start[1]+dy*pos/length)
            b=(start[0]+dx*finish/length,start[1]+dy*finish/length)
            draw.line((a,b),fill=color,width=width)
            pos+=dash+gap


def mark_box(draw, box, factor, size, text, color, dashed=False, label_below=False):
    width,height=size
    x1,y1,x2,y2=(v*factor for v in box)
    x1=max(0,min(width-1,x1));x2=max(0,min(width-1,x2))
    y1=max(0,min(height-1,y1));y2=max(0,min(height-1,y2))
    if x2<=x1 or y2<=y1:
        raise ValueError(f"Rectangle invalide après projection : {box!r}")
    if dashed: draw_dashed(draw,(x1,y1,x2,y2),color,2)
    else: draw.rectangle((x1,y1,x2,y2),outline=color,width=3)
    # Affiche une étiquette au-dessus de la boîte sauf bord supérieur.
    posy = max(0,y1-17) if not label_below else min(height-17,y1+2)
    text_width=min(width-1, int(7.2*len(text)+10))
    draw.rectangle((x1,posy,min(width-1,x1+text_width),posy+16),fill=color)
    draw.text((x1+3,posy+2),text,fill=(255,255,255) if color != COLORS["fp"] else (0,0,0))


def render(image_path:Path, analysis:dict, destination:Path):
    with Image.open(image_path) as img:
        img.load()
        img = img.convert("RGB") # Pas de correction EXIF : coordonnées archive et YOLO natives.
    factor = min(1.0, 960.0/max(img.size))
    view = img.resize((max(1,round(img.width*factor)),max(1,round(img.height*factor))),Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(view)
    for truth in analysis["gt"]:
        k = truth["index"]
        missed = k in analysis["fn"]
        color = COLORS["fn"] if missed else COLORS["gt"]
        mark_box(draw,truth["box"],factor,view.size,f"GT {k} {truth['cls']} {'FN' if missed else 'OK'}",color,dashed=True)
    for pred in analysis["predictions"]:
        color = COLORS["tp"] if pred["status"] == "TP" else COLORS["fp"]
        text = f"{pred['status']} {pred['cls']} {pred['score']:.2f}"
        if pred["status"] == "TP":
            text += f" IoU {pred['iou']:.2f}"
        mark_box(draw,pred["box"],factor,view.size,text,color,label_below=True)
    view.save(destination,format="JPEG",quality=90,optimize=True)
    view.close()


def html_table(values, titles):
    headers = "".join(f"<th>{html.escape(str(k))}</th>" for k in titles)
    rows="".join("<tr>"+"".join(f"<td>{html.escape(str(v))}</td>" for v in r)+"</tr>" for r in values)
    return f"<table><thead><tr>{headers}</tr></thead><tbody>{rows}</tbody></table>"


def panel_detail(analysis, model):
    tps=[]
    for p in analysis["predictions"]:
        if p["status"] == "TP":
            tps.append((p["cls"],f"{p['score']:.4f}",f"{p['iou']:.4f}",p["gt_index"]))
    tps.sort(key=lambda t: t[3])
    tab_tp = html_table(tps,("Classe","Score TP","IoU","GT #")) if tps else "<p>Aucun TP.</p>"
    errs=analysis["errors"]
    rows=[]
    for e in errs[:14]:
        rows.append((e.get("error",""),e.get("class",""),e.get("subtype_heuristic",""),
                     e.get("score",""),e.get("nearest_iou",""),e.get("size_relative","")))
    if errs:
        tab_err=html_table(rows,("Erreur","Classe","Hypothèse heuristique","Score","IoU proche","Taille"))
        if len(errs)>14: tab_err+=f"<p class='small'>+{len(errs)-14} erreurs dans le CSV (tableau abrégé).</p>"
    else:
        tab_err="<p>Aucun FP/FN recensé à ce seuil.</p>"
    return f"<details><summary>Détails des {len(tps)} TP (score et IoU)</summary>{tab_tp}</details><details><summary>Détails des {len(errs)} erreurs FP/FN</summary>{tab_err}</details>"


def write_html(rows, subsets, selected_analyses, previews, output, meta, totals, per_case):
    css="""
    :root{font-family:system-ui,'Segoe UI',sans-serif;color:#193247;background:#f5f7fb}
    *{box-sizing:border-box} body{max-width:1500px;margin:0 auto;padding:22px;line-height:1.45}
    h1{font-size:1.9rem} h2{margin-top:40px;color:#123c62} h3{margin:20px 0 10px}
    .note{background:white;border-left:4px solid #297697;padding:16px;margin:14px 0}
    .subtitle,.small{color:#617083}.small{font-size:.85rem} .meta{background:#edf3f9;border-radius:6px;padding:9px;font-weight:600}
    nav{display:flex;flex-wrap:wrap;gap:8px;margin:18px 0}nav a{background:#e2edf5;color:#143c5b;text-decoration:none;padding:8px;border-radius:6px}
    article{background:white;border:1px solid #dbe4ec;border-radius:12px;padding:18px;margin:18px 0}
    .compare{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,480px),1fr));gap:20px}
    .panel{min-width:0}.panel img{width:100%;height:auto;background:#eee;border-radius:4px}
    .panel h4{margin:8px 0}.legend{display:flex;gap:14px;flex-wrap:wrap;margin:14px 0}
    .chip{display:flex;align-items:center;gap:6px}.chip::before{content:'';background:var(--c);display:inline-block;width:14px;height:14px;border-radius:2px}
    details{margin-top:10px;border:1px solid #dde4ea;border-radius:5px;padding:8px}summary{cursor:pointer;font-weight:600}
    table{border-collapse:collapse;width:100%;font-size:.8rem;overflow-wrap:anywhere}td,th{border:1px solid #dce5ed;padding:6px;text-align:left}th{background:#eaf1f6}
    """
    countries=sorted({r["country"] for r in rows})
    sections=[]
    for key,title,description in CASES:
        part=[f'<section id="{key}"><h2>{html.escape(title)}</h2><p class="subtitle">{html.escape(description)}</p>']
        for country in countries:
            candidates=subsets[key][country]
            part.append(f'<h3>{html.escape(country)} : {len(candidates)} images correspondantes, {min(len(candidates),per_case)} illustrées</h3>')
            for row in candidates[:per_case]:
                image_id=row["image_id"]; n=row["numeric"]
                summary=(f"GT={n['GT']} | TP B2={n['B2_TP']} | TP B4={n['B4_TP']} | "
                         f"récupérées B4={n['GT_recovered_by_B4']} | perdues B4={n['GT_lost_by_B4']} | "
                         f"FP B2={row['b2_fp']} | FP B4={row['b4_fp']}")
                panels=[]
                for model in MODELS:
                    a=selected_analyses[image_id][model]
                    panels.append(f'<div class="panel"><h4>{model} · {a["tp"]} TP / {a["fp"]} FP / {a["fn_count"]} FN</h4>'
                                  f'<img src="{previews[(image_id,model)]}" loading="lazy" alt="GT et prédictions {model} sur {html.escape(image_id)}">'
                                  f'{panel_detail(a,model)}</div>')
                part.append(f'<article><h3>{html.escape(image_id)}</h3><p class="meta">{html.escape(summary)}</p>'
                            f'<p class="small">{html.escape(row["image_path"])}</p><div class="compare">{"".join(panels)}</div></article>')
        part.append('</section>');sections.append('\n'.join(part))
    nav=''.join(f'<a href="#{key}">{html.escape(title)}</a>' for key,title,_ in CASES)
    provenance = '<p><strong>Provenance :</strong> archive test_id ; convention vérifiée sur les FP audités : '+html.escape(meta["format_desc"])
    provenance += '; conflit d\'époque B4 signalé dans le protocole : <strong>'+html.escape(str(meta.get("B4_epoch_conflict")))+'</strong>.</p>'
    document=f'''<!doctype html><html lang="fr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>RoadGuard B2/B4 · Test ID · Galerie V2</title><style>{css}</style></head><body>
<h1>RoadGuard-OOD · B2 contre B4 · Galerie complète V2</h1>
<p class="subtitle">Évaluation TEST ID préexistante · 1 582 images · aucun entraînement, aucune nouvelle inférence.</p>
<div class="note"><strong>Interprétation des boîtes.</strong> Les annotations GT en pointillés sont <strong>bleues</strong> lorsqu'elles sont appariées,
<strong>rouges</strong> lorsqu'elles constituent des FN. Les prédictions archivées sont <strong>vertes</strong> pour les TP et <strong>orange</strong> pour les FP.
Au seuil fixe confiance ≥ 0,25 et IoU ≥ 0,50, les TP sont appariées un-à-un à leurs GT. Les GT et les prédictions peuvent se chevaucher,
et un rectangle FP peut couvrir visuellement une vraie dégradation sans satisfaire simultanément les règles de classe et d'IoU.
Les sous-types d'erreur sont <em>heuristiques</em> ; les images sont choisies intentionnellement, non aléatoirement.
Ce rapport ne constitue ni une mesure de robustesse OOD, ni une justification pour ajuster des modèles sur test_id.</div>
<div class="legend"><span class="chip" style="--c:#3270e0">GT appariée</span><span class="chip" style="--c:#e73a45">GT manquée (FN)</span>
<span class="chip" style="--c:#10a369">Prédiction TP</span><span class="chip" style="--c:#f89a28">Prédiction FP</span></div>
<p><strong>{len(rows)}</strong> images auditées ; <strong>{len(selected_analyses)}</strong> illustrées ; <strong>{totals['GT']}</strong> GT ;
TP B2={totals['B2_TP']} ; TP B4={totals['B4_TP']} ; récupérées B4={totals['GT_recovered_by_B4']} ; perdues B4={totals['GT_lost_by_B4']}.</p>
{provenance}<nav>{nav}</nav>{''.join(sections)}<footer class="small">Sources : audit apparié, labels YOLO test_id et prédictions archivées de B2/B4. Aucun test OOD.</footer>
</body></html>'''
    (output/'index.html').write_text(document,encoding='utf-8')


def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset',type=Path,default=Path('data/processed/roadguard_tests_v1'))
    ap.add_argument('--analysis',type=Path,default=Path('reports/analysis/B2_B4_error_audit_test_id_v3'))
    ap.add_argument('--archive',type=Path,default=Path('artifacts/ZIP/RoadGuard_B2_B4_TestID_Final_Results.zip'))
    ap.add_argument('--output',type=Path,default=Path('reports/analysis/B2_B4_visual_review_test_id_v2'))
    ap.add_argument('--per-case',type=int,default=4)
    ap.add_argument('--category-base',choices=['auto','0','1'],default='auto',help='Base des category_id COCO (auto=validation sur FP)')
    ap.add_argument('--bbox-format',choices=['auto','xywh','xyxy'],default='auto',help='Format des bbox archivées (auto=validation sur FP)')
    args=ap.parse_args()
    try:
        if not 1<=args.per_case<=30:
            raise ValueError('--per-case doit être entre 1 et 30')
        data=args.dataset.resolve();analysis=args.analysis.resolve();archive=args.archive.resolve();output=args.output.resolve()
        for name,p in [('dataset',data),('analysis',analysis)]:
            if not p.is_dir(): raise ValueError(f'Dossier {name} inexistant : {p}')
        if not archive.is_file():raise ValueError(f'Archive absente : {archive}')
        if output.exists():raise ValueError(f'Destination déjà existante : {output}. Choisir une nouvelle version.')
        if output.is_relative_to(data) or output.is_relative_to(analysis) or output.is_relative_to(archive.parent):
            raise ValueError('Le dossier de sortie ne peut pas être dans les sources')
        pairs=read_csv(analysis/'paired_images.csv');errors=read_csv(analysis/'error_instances.csv')
        req_pairs={'country','image_id','image_path','GT','B2_TP','B4_TP','GT_recovered_by_B4','GT_lost_by_B4','same_GT_detected_by_both'}
        req_errors={'model','country','image_id','image_path','error','class','score','bbox_xyxy_px','gt_index'}
        if not pairs or not req_pairs <= set(pairs[0]):raise ValueError('Colonnes manquantes/CSV apparié vide')
        if not errors or not req_errors <= set(errors[0]):raise ValueError('Colonnes manquantes/CSV erreurs vide')
        enriched=[];seen=set();errors_by=defaultdict(list)
        for e in errors:
            if e['model'] not in MODELS or e['error'] not in ('FP','FN'):
                raise ValueError(f'Ligne d\'erreur inattendue : {e}')
            errors_by[(e['image_id'],e['model'])].append(e)
        for row in pairs:
            image_id=row['image_id']
            if image_id in seen:raise ValueError(f'ID image dupliqué : {image_id}')
            seen.add(image_id)
            n={key:int(row[key]) for key in ('GT','B2_TP','B4_TP','GT_recovered_by_B4','GT_lost_by_B4','same_GT_detected_by_both')}
            if any(v<0 for v in n.values()) or max(n['B2_TP'],n['B4_TP'])>n['GT']:
                raise ValueError(f'Comptes d\'audit invalides : {image_id}')
            fp2=sum(e['error']=='FP' for e in errors_by[(image_id,'B2')])
            fp4=sum(e['error']=='FP' for e in errors_by[(image_id,'B4')])
            for model in MODELS:
                fn=sum(e['error']=='FN' for e in errors_by[(image_id,model)])
                if fn+n[f'{model}_TP']!=n['GT']:
                    raise ValueError(f'FN+TP!=GT selon audit : {model}, {image_id}')
            enriched.append({**row,'numeric':n,'b2_fp':fp2,'b4_fp':fp4,'cases':categories(n,fp2,fp4)})
        if any(e['image_id'] not in seen for e in errors):
            raise ValueError('Erreur liée à un image_id absent de paired_images.csv')
        totals={key:sum(r['numeric'][key] for r in enriched) for key in ('GT','B2_TP','B4_TP','GT_recovered_by_B4','GT_lost_by_B4')}
        if (len(enriched),totals['GT'],totals['B2_TP'],totals['B4_TP'])!=(1582,2302,1076,1200):
            raise ValueError(f'Cardinalités audit inattendues pour ce test_id : {totals}')
        if totals['B4_TP']-totals['B2_TP'] != totals['GT_recovered_by_B4']-totals['GT_lost_by_B4']:
            raise ValueError('Bilan récupérées/perdues incompatible avec variation des TP')
        print('Lecture des prédictions ZIP et vérification des conventions...',flush=True)
        predictions,meta=ingest_archive(archive,seen)
        for model in MODELS:
            expected=sum(r['numeric'][f'{model}_TP']+r['b2_fp' if model=='B2' else 'b4_fp'] for r in enriched)
            actual=meta[f'{model}_above_fixed_conf_count']
            if actual!=expected:
                mismatches=[r['image_id'] for r in enriched if len(predictions[model].get(r['image_id'],[]))!=r['numeric'][f'{model}_TP']+r['b2_fp' if model=='B2' else 'b4_fp']]
                raise ValueError(f'{model}: {actual} prédictions >= 0.25 dans ZIP contre {expected} TP+FP audit; premières images : {mismatches[:4]}')
        base,fmt,calibration_results=calibration(errors,predictions,args.category_base,args.bbox_format)
        print(f'Convention contrôlée : category_id base={base} ; bbox={fmt}. FP concordants : {calibration_results[0]["fp_matches"]}/{calibration_results[0]["fp_total"]}',flush=True)
        countries=sorted({r['country'] for r in enriched})
        subsets={};selected={}
        for key,_,_ in CASES:
            subsets[key]={}
            for country in countries:
                matches=sorted((r for r in enriched if r['country']==country and key in r['cases']),key=lambda r:sort_key(key,r))
                subsets[key][country]=matches
                for r in matches[:args.per_case]:selected[r['image_id']]=r
        selected_analyses={};images={}
        print(f'Validation des annotations, TP, FP, FN sur {len(selected)} images sélectionnées...',flush=True)
        for image_id,row in sorted(selected.items()):
            img=safe_relative(data,row['image_path']);images[image_id]=img
            selected_analyses[image_id]=analyze_image(img,row,errors_by,predictions,base,fmt)
        # Ne crée la sortie qu'après validation de toutes les images sélectionnées.
        output.mkdir(parents=True,exist_ok=False)
        assets=output/'assets';assets.mkdir()
        previews={}
        for image_id,analysis_image in sorted(selected_analyses.items()):
            token=hashlib.sha256(image_id.encode('utf-8')).hexdigest()[:18]
            for model in MODELS:
                relative=f'assets/{token}_{model.lower()}.jpg'
                render(images[image_id],analysis_image[model],output/relative)
                previews[(image_id,model)]=relative
        meta.update({'format_desc':f'category_id base={base}, bbox={fmt}',
                     'calibration_candidates':calibration_results,
                     'audit_sha256':{'paired_images.csv':sha256(analysis/'paired_images.csv'),
                                     'error_instances.csv':sha256(analysis/'error_instances.csv')}})
        write_html(enriched,subsets,selected_analyses,previews,output,meta,totals,args.per_case)
        summary={'split':'test_id','conf':CONF,'iou_threshold':IOU,'images_audited':len(enriched),
                 'images_illustrated':len(selected),'totals':totals,'archive_provenance':meta,
                 'categories':{key:{country:{'matching_images':len(subsets[key][country]),
                     'illustrated_images':min(args.per_case,len(subsets[key][country]))}
                     for country in countries}for key,_,_ in CASES},
                 'limitations':['Cas illustratifs non tirés au hasard',
                     'FP/FN hérités du matching déjà effectué et vérifiés avec les prédictions archivées',
                     'IoU des TP reconstruit avec appariement un-à-un uniquement pour les images illustrées',
                     'Sous-types d\'erreurs heuristiques, causalité non démontrée',
                     'Aucun entraînement ni inférence, aucune évaluation OOD réalisée']}
        (output/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
        print('=== ROADGUARD : GALERIE V2 TERMINEE ===')
        print(f'Images auditées : {len(enriched)} | images illustrées : {len(selected)}')
        print(f'GT={totals["GT"]} | TP B2={totals["B2_TP"]} | TP B4={totals["B4_TP"]}')
        for key,title,_ in CASES:
            print(title+' : '+', '.join(f'{c}={len(subsets[key][c])}' for c in countries))
        print(f'Ouvrez : {output/"index.html"}')
        print('Données/rapports/ZIP sources inchangés ; aucune inférence ; aucun entraînement.')
    except (OSError,ValueError,KeyError,TypeError,json.JSONDecodeError,BadZipFile) as exc:
        ap.exit(1,f'ERREUR / AUCUN RESULTAT VALIDE : {exc}\n')

if __name__=='__main__':
    main()
