"""RoadGuard-OOD: galerie qualitative hors ligne B2/B4 sur un test ID archivé.

Lit uniquement les CSV d'audit et les images originales du dataset YOLO préparé.
N'entraîne rien, ne lance aucune inférence et n'altère aucun rapport existant.
Produit dans un NOUVEAU dossier index.html, aperçus FP/FN et résumé JSON.

Exemple depuis la racine RoadGuard-OOD :
  python scripts/analysis/RoadGuard_B2_B4_visual_review.py \
    --dataset data/processed/roadguard_tests_v1 \
    --analysis reports/analysis/B2_B4_error_audit_test_id_v3 \
    --output reports/analysis/B2_B4_visual_review_test_id_v1
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
import hashlib
import html
import json
import math
from pathlib import Path

try:
    from PIL import Image, ImageDraw
except ImportError as exc:
    raise SystemExit("Pillow est requis : python -m pip install Pillow") from exc


CASES = (
    (
        "b4_only", "B4 détecte, B2 ne détecte pas",
        "Sur ces images avec GT, B4 possède au moins un TP et B2 aucun. Cela ne veut pas dire que B4 détecte toutes les GT.",
    ),
    (
        "b2_only", "B2 détecte, B4 ne détecte pas",
        "Sur ces images avec GT, B2 possède au moins un TP et B4 aucun.",
    ),
    (
        "same_gt", "Au moins une GT détectée par les deux",
        "Au moins une même instance GT est correctement détectée par B2 et B4 ; d'autres objets peuvent rester manqués.",
    ),
    (
        "neither", "Aucune GT correctement détectée",
        "Images avec au moins une GT mais zéro TP pour B2 et B4.",
    ),
    (
        "tradeoff", "B4 récupère et perd des objets",
        "Une même image contient des instances récupérées par B4 et d'autres perdues par B4.",
    ),
    (
        "more_fp", "Plus de faux positifs avec B4",
        "Nombre de FP B4 supérieur au nombre de FP B2 dans une même image, au seuil d'audit.",
    ),
)


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Fichier absent : {path}")
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def number(value: str, default: float = 0) -> float:
    try:
        result = float(value)
        return result if math.isfinite(result) else default
    except (TypeError, ValueError):
        return default


def safe_image(dataset: Path, relative: str) -> Path:
    rel = Path(relative)
    if rel.is_absolute() or ".." in rel.parts or ":" in relative or "\\" in relative:
        raise ValueError(f"Chemin non sûr dans CSV : {relative}")
    result = (dataset / rel).resolve()
    if not result.is_relative_to(dataset.resolve()):
        raise ValueError(f"Chemin en dehors du dataset : {relative}")
    if not result.is_file():
        raise FileNotFoundError(f"Image absente : {result}")
    return result


def parse_bbox(value: str) -> tuple[float, float, float, float] | None:
    if not value or not value.strip():
        return None
    try:
        nums = json.loads(value)
        if not isinstance(nums, list) or len(nums) != 4:
            return None
        coords = tuple(float(x) for x in nums)
        if not all(math.isfinite(x) for x in coords):
            return None
        x1, y1, x2, y2 = coords
        return coords if x2 > x1 and y2 > y1 else None
    except (TypeError, ValueError, json.JSONDecodeError):
        return None


def ints(row: dict[str, str]) -> dict[str, int]:
    keys = ("GT", "B2_TP", "B4_TP", "GT_recovered_by_B4", "GT_lost_by_B4", "same_GT_detected_by_both")
    result = {k: int(row[k]) for k in keys}
    if any(x < 0 for x in result.values()):
        raise ValueError(f"Effectif négatif dans {row['image_id']}")
    if max(result["B2_TP"], result["B4_TP"]) > result["GT"]:
        raise ValueError(f"TP > GT dans {row['image_id']}")
    return result


def categories(r: dict[str, int], fp2: int, fp4: int) -> set[str]:
    result = set()
    if r["GT"] > 0 and r["B2_TP"] == 0 and r["B4_TP"] > 0:
        result.add("b4_only")
    if r["GT"] > 0 and r["B2_TP"] > 0 and r["B4_TP"] == 0:
        result.add("b2_only")
    if r["same_GT_detected_by_both"] > 0:
        result.add("same_gt")
    if r["GT"] > 0 and r["B2_TP"] == 0 and r["B4_TP"] == 0:
        result.add("neither")
    if r["GT_recovered_by_B4"] > 0 and r["GT_lost_by_B4"] > 0:
        result.add("tradeoff")
    if fp4 > fp2:
        result.add("more_fp")
    return result


def sort_key(case: str, r: dict) -> tuple:
    n = r["numeric"]
    values = {
        "b4_only": n["B4_TP"],
        "b2_only": n["B2_TP"],
        "same_gt": n["same_GT_detected_by_both"],
        "neither": n["GT"],
        "tradeoff": min(n["GT_recovered_by_B4"], n["GT_lost_by_B4"]),
        "more_fp": r["b4_fp"] - r["b2_fp"],
    }
    return (-values[case], -n["GT"], r["image_id"])


def create_preview(image_path: Path, errors: list[dict], model: str, destination: Path) -> dict:
    """Boîtes orange = prédiction FP ; rouges = boîte GT manquée (FN), si renseignée."""
    with Image.open(image_path) as img:
        img.load()
        image = img.convert("RGB")  # Aucune auto-rotation EXIF : les coordonnées sont dans le repère source.
    w, h = image.size
    factor = min(1.0, 960 / max(w, h))
    view = image.resize((max(1, round(w * factor)), max(1, round(h * factor))), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(view)
    counts, annotated, missing_coords = Counter(), 0, 0
    for error in errors:
        if error.get("error") not in {"FP", "FN"}:
            continue
        counts[error["error"]] += 1
        bbox = parse_bbox(error.get("bbox_xyxy_px", ""))
        if bbox is None:
            missing_coords += 1
            continue
        x1, y1, x2, y2 = [x * factor for x in bbox]
        x1 = min(max(x1, 0), view.width - 1)
        x2 = min(max(x2, 0), view.width - 1)
        y1 = min(max(y1, 0), view.height - 1)
        y2 = min(max(y2, 0), view.height - 1)
        if x2 <= x1 or y2 <= y1:
            missing_coords += 1
            continue
        color = (250, 150, 34) if error["error"] == "FP" else (237, 58, 67)
        draw.rectangle((x1, y1, x2, y2), outline=color, width=3)
        tag = f"{model} {error['error']} {error.get('class', '')}"
        if error["error"] == "FP" and error.get("score"):
            tag += f" {number(error['score']):.2f}"
        tw = max(50, 7 * len(tag) + 10)
        ytop = max(0, y1 - 18)
        draw.rectangle((x1, ytop, min(view.width - 1, x1 + tw), min(view.height - 1, ytop + 17)), fill=color)
        draw.text((x1 + 4, ytop + 2), tag, fill=(0, 0, 0))
        annotated += 1
    view.save(destination, format="JPEG", quality=88, optimize=True)
    return {"fp": counts["FP"], "fn": counts["FN"], "drawn": annotated, "missing_box": missing_coords}


def error_table(errors: list[dict], model: str) -> str:
    wanted = [e for e in errors if e.get("error") in {"FP", "FN"}]
    if not wanted:
        return f"<p>Aucune erreur FP/FN recensée pour {html.escape(model)}.</p>"
    rows = []
    for e in wanted[:12]:
        tp = "GT manquée" if e["error"] == "FN" else "Prédiction sans appariement TP"
        rows.append(
            "<tr>" + "".join(f"<td>{html.escape(str(v))}</td>" for v in (
                e["error"], e.get("class", ""), e.get("subtype_heuristic", ""),
                e.get("score", ""), e.get("nearest_iou", ""), e.get("size_relative", ""), tp,
            )) + "</tr>"
        )
    rest = f"<p>+ {len(wanted)-12} erreur(s) non détaillée(s) dans le tableau.</p>" if len(wanted) > 12 else ""
    return (
        "<table><thead><tr><th>Type</th><th>Classe</th><th>Hypothèse</th>"
        "<th>Score</th><th>IoU proche</th><th>Taille</th><th>Signification</th></tr></thead><tbody>"
        + "".join(rows) + "</tbody></table>" + rest
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/processed/roadguard_tests_v1"))
    parser.add_argument("--analysis", type=Path, default=Path("reports/analysis/B2_B4_error_audit_test_id_v3"))
    parser.add_argument("--output", type=Path, default=Path("reports/analysis/B2_B4_visual_review_test_id_v1"))
    parser.add_argument("--per-case", type=int, default=4, help="Nombre max d'images par catégorie ET pays")
    args = parser.parse_args()
    if not 1 <= args.per_case <= 30:
        parser.error("--per-case doit être entre 1 et 30")
    data = args.dataset.resolve()
    analysis = args.analysis.resolve()
    output = args.output.resolve()
    if output.exists():
        parser.error(f"Sortie déjà existante ; choisissez une nouvelle version : {output}")
    if not data.is_dir():
        parser.error(f"Dataset traité introuvable : {data}")

    pairs = read_csv(analysis / "paired_images.csv")
    errors = read_csv(analysis / "error_instances.csv")
    if not pairs:
        parser.error("paired_images.csv est vide")
    required_pair = {"country", "image_id", "image_path", "GT", "B2_TP", "B4_TP", "GT_recovered_by_B4", "GT_lost_by_B4", "same_GT_detected_by_both"}
    required_error = {"model", "image_id", "error", "subtype_heuristic", "class", "bbox_xyxy_px"}
    if not required_pair <= set(pairs[0]):
        parser.error(f"Colonnes manquantes paired_images : {required_pair-set(pairs[0])}")
    if errors and not required_error <= set(errors[0]):
        parser.error(f"Colonnes manquantes error_instances : {required_error-set(errors[0])}")

    by_id = defaultdict(list)
    for item in errors:
        if item.get("model") in {"B2", "B4"}:
            by_id[(item["image_id"], item["model"])].append(item)
    enriched = []
    seen = set()
    for row in pairs:
        image_id = row["image_id"]
        if image_id in seen:
            parser.error(f"image_id répété dans paired_images : {image_id}")
        seen.add(image_id)
        n = ints(row)
        fp2 = sum(e["error"] == "FP" for e in by_id[(image_id, "B2")])
        fp4 = sum(e["error"] == "FP" for e in by_id[(image_id, "B4")])
        enriched.append({**row, "numeric": n, "b2_fp": fp2, "b4_fp": fp4, "cases": categories(n, fp2, fp4)})

    # Contrôle de cohérence indispensable aux résultats appariés.
    totals = {key: sum(r["numeric"][key] for r in enriched) for key in ("GT", "B2_TP", "B4_TP", "GT_recovered_by_B4", "GT_lost_by_B4")}
    if totals["B4_TP"] - totals["B2_TP"] != totals["GT_recovered_by_B4"] - totals["GT_lost_by_B4"]:
        parser.error("Incohérence : variation des TP différente du gain net récupérés/perdus")

    countries = sorted({r["country"] for r in enriched})
    subsets: dict[str, dict[str, list[dict]]] = {}
    selected: dict[str, dict] = {}
    for key, _, _ in CASES:
        subsets[key] = {}
        for country in countries:
            group = [r for r in enriched if r["country"] == country and key in r["cases"]]
            group.sort(key=lambda r: sort_key(key, r))
            subsets[key][country] = group
            for row in group[:args.per_case]:
                selected[row["image_id"]] = row

    # Vérification préalable des chemins, avant création du nouveau dossier.
    image_files = {image_id: safe_image(data, row["image_path"]) for image_id, row in selected.items()}
    output.mkdir(parents=True, exist_ok=False)
    assets = output / "assets"
    assets.mkdir()
    previews: dict[tuple[str, str], tuple[str, dict]] = {}
    for image_id, row in sorted(selected.items()):
        code = hashlib.sha256(image_id.encode("utf-8")).hexdigest()[:18]
        for model in ("B2", "B4"):
            relative = f"assets/{code}_{model.lower()}.jpg"
            stats = create_preview(image_files[image_id], by_id[(image_id, model)], model, output / relative)
            previews[(image_id, model)] = (relative, stats)

    css = """
    :root{font-family:system-ui,'Segoe UI',sans-serif;color:#192b3d;background:#f7f9fc}
    *{box-sizing:border-box}body{max-width:1420px;margin:0 auto;padding:24px}
    h1{font-size:2rem}h2{margin-top:38px;color:#123c62}h3{margin:20px 0 10px}
    .subtitle{color:#586575}.note{border-left:4px solid #206a86;background:white;padding:14px 18px;line-height:1.55}
    nav{display:flex;flex-wrap:wrap;gap:8px;margin:18px 0}nav a{background:#e7eff6;padding:8px 12px;border-radius:8px;color:#123c62;text-decoration:none}
    article{background:white;border:1px solid #dde5ec;border-radius:12px;padding:20px;margin:18px 0}
    .meta{background:#f2f6fa;border-radius:6px;padding:10px;font-weight:600}
    .compare{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,470px),1fr));gap:20px}
    .panel{min-width:0}.panel img{width:100%;height:auto;border-radius:5px;background:#eee}
    .panel h4{margin:8px 0}.small{font-size:0.87rem;color:#5a6674}
    table{border-collapse:collapse;width:100%;font-size:0.78rem;overflow-wrap:anywhere}
    td,th{border:1px solid #dce5ed;padding:5px;text-align:left}th{background:#eaf1f6}
    .legend{display:flex;gap:20px;flex-wrap:wrap;margin:12px 0}.legend span:before{content:' ';display:inline-block;width:15px;height:9px;margin-right:6px;background:#fa9622}
    .legend span:nth-child(2):before{background:#ed3a43}
    """
    sections = []
    for key, title, explanation in CASES:
        anchor = html.escape(key)
        contents = [f'<section id="{anchor}"><h2>{html.escape(title)}</h2><p class="subtitle">{html.escape(explanation)}</p>']
        for country in countries:
            group = subsets[key][country]
            contents.append(f'<h3>{html.escape(country)} : {len(group)} image(s) correspondante(s), {min(len(group),args.per_case)} illustrée(s)</h3>')
            for r in group[:args.per_case]:
                image_id = r["image_id"]
                n = r["numeric"]
                stats = (f"GT={n['GT']} | TP B2={n['B2_TP']} | TP B4={n['B4_TP']} | "
                         f"GT récupérées={n['GT_recovered_by_B4']} | GT perdues={n['GT_lost_by_B4']} | "
                         f"FP B2={r['b2_fp']} | FP B4={r['b4_fp']}")
                panels = []
                for model in ("B2", "B4"):
                    pic, pstats = previews[(image_id, model)]
                    panel_errors = by_id[(image_id, model)]
                    panels.append(f'''<div class="panel"><h4>{model} · {pstats['fp']} FP / {pstats['fn']} FN</h4>
                    <img src="{pic}" loading="lazy" alt="Erreurs {model} pour {html.escape(image_id)}">
                    <p class="small">Boîtes tracées : {pstats['drawn']} ; coordonnées manquantes/invalides : {pstats['missing_box']}.</p>
                    {error_table(panel_errors,model)}</div>''')
                contents.append(f'''<article><h3>{html.escape(image_id)}</h3><p class="meta">{html.escape(stats)}</p>
                <p class="small">Fichier : {html.escape(r['image_path'])}</p>
                <div class="compare">{''.join(panels)}</div></article>''')
        contents.append("</section>")
        sections.append("\n".join(contents))
    nav = "".join(f'<a href="#{key}">{html.escape(title)}</a>' for key,title,_ in CASES)
    doc = f'''<!doctype html><html lang="fr"><head><meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1"><title>RoadGuard — Revue B2 / B4</title>
    <style>{css}</style></head><body><h1>RoadGuard-OOD · Revue qualitative B2 / B4</h1>
    <p class="subtitle">Test ID · rendu hors ligne à partir des CSV archivés · aucun entraînement ni inférence.</p>
    <div class="note"><strong>Lecture des images.</strong> Les rectangles <strong>orange</strong> indiquent les
    fausses prédictions FP ; les rectangles <strong>rouges</strong> indiquent les objets GT manqués FN
    lorsque leurs coordonnées sont renseignées. Les véritables positifs TP <strong>ne sont pas dessinés</strong>
    : leurs boîtes ne sont pas disponibles dans ces deux CSV. Une image sans rectangle n'est donc pas
    nécessairement une image sans détection. Les sous-types sont <em>heuristiques</em>.
    Ce rapport illustre des cas sélectionnés, il ne fournit pas un taux de réussite représentatif.</div>
    <p><strong>{len(pairs)}</strong> images analysées ; <strong>{len(selected)}</strong> images illustrées ;
    GT={totals['GT']} ; TP B2={totals['B2_TP']} ; TP B4={totals['B4_TP']} ;
    récupérées={totals['GT_recovered_by_B4']} ; perdues={totals['GT_lost_by_B4']}.</p>
    <div class="legend"><span>FP : prédiction non appariée</span><span>FN : GT non détectée</span></div>
    <nav>{nav}</nav>{''.join(sections)}
    <footer><p class="small">Source : paired_images.csv et error_instances.csv. Aucun résultat OOD dans cette galerie.</p></footer>
    </body></html>'''
    (output / "index.html").write_text(doc, encoding="utf-8")
    summary = {
        "analysis": str(analysis), "dataset": str(data), "total_audited_images": len(pairs),
        "total_illustrated_images": len(selected), "max_examples_per_case_per_country": args.per_case,
        "totals": totals, "cases": {
            key: {country: {"matching_images": len(subsets[key][country]),
                            "illustrated_images": min(args.per_case, len(subsets[key][country]))}
                  for country in countries} for key, _, _ in CASES
        },
        "limitations": [
            "Illustrative cases selected deterministically, not a representative random sample",
            "TP boxes are absent from input CSVs and are not drawn",
            "Only FP/FN errors with valid pixel coordinates are drawn",
            "Heuristic error subtype is not a confirmed root cause",
            "No new inference, no training, no OOD evaluation",
        ],
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("=== ROADGUARD B2/B4 : GALERIE TERMINEE ===")
    print(f"Images auditées : {len(pairs)} ; images illustrées : {len(selected)}")
    print(f"GT: {totals['GT']} | TP B2: {totals['B2_TP']} | TP B4: {totals['B4_TP']}")
    print(f"Récupérées: {totals['GT_recovered_by_B4']} | perdues: {totals['GT_lost_by_B4']}")
    for key, title, _ in CASES:
        print(f"{title} : " + ", ".join(f"{c}={len(subsets[key][c])}" for c in countries))
    print(f"Ouvrez : {output / 'index.html'}")
    print("Aucune donnée existante modifiée, aucune inférence, aucun entraînement.")


if __name__ == "__main__":
    main()
