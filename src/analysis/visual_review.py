"""Prepare deterministic GT-only visual review sheets; never perform inference.

Read image/label availability in val_id and test_ood, parse their YOLO metadata,
then decode only selected images. Sources/weights/2.7A reports stay read-only.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import zipfile

from PIL import Image, ImageDraw, ImageFont, ImageOps, __version__ as PILLOW_VERSION

from src.data.audit import CLASSES
from src.data.build_b0_subset import label_counts
from src.data.build_manifest import write_csv
from src.data.prepare_yolo import inside, read_csv, sha
from .domain_shift import geometry, quantile


COLORS = {"D00": "#2B8CFF", "D10": "#E59400", "D20": "#BA54D3", "D40": "#00A878"}
ID_SLOTS = [(name, None) for name in CLASSES] + [
    ("small640", None), ("large640", None), ("no_target", None), ("multiple_objects", None)]
CZ_SLOTS = [("D00", None), ("D00", None), ("D10", None), ("D10", None),
            ("D20_small640", "D20_lower_quartile"), ("D20_small640", "D20_lower_quartile"),
            ("D40_small640", "D40"), ("D40_small640", "D40"), ("D40", None),
            ("large640", None), ("no_target", None), ("no_target", None), ("no_target", None),
            ("multiple_classes", None), ("multiple_classes", None), ("multiple_objects", None)]
FIELDS = ("sample_id", "panel", "seed", "country", "split", "group_id", "category", "source_image",
          "image_path", "label_path", "image_sha256", "label_sha256", "width", "height", "exif_orientation",
          "requested_stratum", "selected_stratum", "selection_note", "group_reused", "target_objects",
          "D00", "D10", "D20", "D40", "classes_present", "no_target_annotated", "multiple_classes",
          "small640_boxes", "large640_boxes", "min_relative_area", "max_relative_area", "boxes_xywh_normalized")
CHECKPOINT = "artifacts/roadguard_B2_fulltrain_artifacts/weights/best.pt"
REPORT_2_7A = ("diagnostic_2_7A.md", "country_comparison.csv", "class_gap.csv", "missing_evidence.md")


def parse_boxes(text):
    label_counts(text)  # shared validation of IDs, finite values and box bounds
    result = []
    for line in text.splitlines():
        cls, x, y, w, h = line.split()
        result.append({"class": CLASSES[int(cls)], "x": float(x), "y": float(y), "w": float(w), "h": float(h)})
    return result


def annotate_features(candidates):
    d20_areas = [b["w"] * b["h"] for r in candidates if r["country"] == "Czech" for b in r["boxes"] if b["class"] == "D20"]
    threshold = quantile(d20_areas, 0.25)
    for row in candidates:
        boxes = row["boxes"]
        flags = {b["class"] for b in boxes}
        if not boxes:
            flags.add("no_target")
        if len(boxes) >= 2:
            flags.add("multiple_objects")
        if len({b["class"] for b in boxes}) >= 2:
            flags.add("multiple_classes")
        for box in boxes:
            g = geometry(box["w"], box["h"])
            for size in ("small640", "large640"):
                if g[size]:
                    flags.add(size)
                    flags.add(box["class"] + "_" + size)
            if row["country"] == "Czech" and box["class"] == "D20" and threshold is not None and box["w"] * box["h"] <= threshold:
                flags.add("D20_lower_quartile")
        row["flags"] = flags
    return threshold


def load_candidates(repo):
    root = (repo / "data/processed/roadguard_v1").resolve()
    manifest = read_csv(repo / "reports/data_preparation/manifest.csv")
    sizes = {r["image_path"]: (int(r["width"]), int(r["height"])) for r in manifest}
    candidates, issues = [], []
    resources = {c: Counter() for c in ("India", "Japan", "Czech")}
    for split in ("val_id", "test_ood"):
        for row in read_csv(repo / f"reports/data_preparation/{split}.csv"):
            country = row["country"]
            if row["split"] != split or (country not in {"India", "Japan"} if split == "val_id" else country != "Czech"):
                raise ValueError("Country/split contamination in sampling inventory")
            resources[country]["expected"] += 1
            image, label = inside(root, row["image_path"]), inside(root, row["label_path"])
            expected_folder = "val" if split == "val_id" else "test_ood"
            if row["image_path"].split("/")[:2] != ["images", expected_folder] or row["label_path"] != str(Path(row["image_path"]).with_suffix(".txt")).replace("\\", "/").replace("images/", "labels/", 1):
                raise ValueError("Image/label path association mismatch")
            resources[country]["images_present"] += image.is_file()
            resources[country]["labels_present"] += label.is_file()
            if not image.is_file() or not label.is_file():
                issues.append({"image_path": row["image_path"], "label_path": row["label_path"],
                               "reason": "missing_image" if not image.is_file() else "missing_label"})
                continue  # never interpret a missing label as an empty annotation
            data = label.read_bytes()
            try:
                if hashlib.sha256(data).hexdigest() != row["label_sha256"]:
                    raise ValueError("Label SHA differs from validated manifest")
                boxes = parse_boxes(data.decode("utf-8"))
                counts = Counter(b["class"] for b in boxes)
                if any(counts[name] != int(row[name]) for name in CLASSES):
                    raise ValueError("Label class counts disagree with manifest")
            except (ValueError, UnicodeError) as error:
                issues.append({"image_path": row["image_path"], "label_path": row["label_path"], "reason": str(error)})
                continue
            width, height = sizes[row["source_image"]]
            candidates.append({**row, "boxes": boxes, "width": width, "height": height})
            resources[country]["eligible"] += 1
    if len({r["image_path"] for r in candidates}) != len(candidates):
        raise ValueError("Repeated sampling image")
    threshold = annotate_features(candidates)
    return candidates, resources, issues, threshold


def select_sample(candidates, seed=42):
    """Allocate fixed slots, rarest available strata first; seeded ties, no scores.

    Prefer a new similarity group per image. If impossible, preserve the image
    quota and record group reuse. Missing strata are explicit fallback slots.
    """
    selected, used_images, used_groups, warnings = [], set(), set(), []
    for country in ("India", "Japan", "Czech"):
        population = sorted((r for r in candidates if r["country"] == country), key=lambda r: r["image_path"])
        shuffled = list(population)
        random.Random(f"{seed}:{country}").shuffle(shuffled)
        rank = {r["image_path"]: i for i, r in enumerate(shuffled)}
        slots = CZ_SLOTS if country == "Czech" else ID_SLOTS
        planned = []
        for index, (requested, fallback) in enumerate(slots):
            actual, note = requested, ""
            if not any(requested in r["flags"] for r in population):
                actual = fallback if fallback and any(fallback in r["flags"] for r in population) else "any_available"
                note = f"No available {requested}; fallback={actual}"
            count = sum(actual in r["flags"] or actual == "any_available" for r in population)
            planned.append((count, index, requested, actual, note))
        allocated = []
        for _, index, requested, actual, note in sorted(planned):
            options = [r for r in population if r["image_path"] not in used_images and (actual in r["flags"] or actual == "any_available")]
            if not options:
                options = [r for r in population if r["image_path"] not in used_images]
                note = (note + "; " if note else "") + f"Distinct candidates exhausted for {actual}; fallback=any_available"
                actual = "any_available"
            if not options:
                warnings.append(f"{country}: slot {index+1} {requested} unfilled; insufficient available distinct images")
                continue
            fresh = [r for r in options if r["group_id"] not in used_groups]
            chosen = min(fresh or options, key=lambda r: rank[r["image_path"]])
            reused = chosen["group_id"] in used_groups
            used_images.add(chosen["image_path"])
            used_groups.add(chosen["group_id"])
            allocated.append((index, {**chosen, "requested_stratum": requested, "selected_stratum": actual,
                                      "selection_note": note, "group_reused": reused}))
        selected.extend(row for _, row in sorted(allocated, key=lambda item: item[0]))
    for panel, countries in (("ID", {"India", "Japan"}), ("Czech", {"Czech"})):
        for index, row in enumerate((r for r in selected if r["country"] in countries), 1):
            row.update(sample_id=("ID" if panel == "ID" else "CZ") + f"{index:02}", panel=panel, seed=seed)
    return selected, warnings


def pixel_box(box, width, height):
    return ((box["x"] - box["w"] / 2) * width, (box["y"] - box["h"] / 2) * height,
            (box["x"] + box["w"] / 2) * width, (box["y"] + box["h"] / 2) * height)


def thumbnail_pair(source, boxes, bounds=(339, 300)):
    """Original thumbnail plus GT overlay copy; never mutate source pixels."""
    original = ImageOps.contain(source.convert("RGB"), bounds, Image.Resampling.LANCZOS)
    annotated = original.copy()
    draw = ImageDraw.Draw(annotated)
    font = ImageFont.load_default(size=13)
    for index, box in enumerate(boxes, 1):
        x0, y0, x1, y1 = pixel_box(box, *original.size)
        xy = (min(original.width-1, max(0, x0)), min(original.height-1, max(0, y0)),
              min(original.width-1, max(0, x1)), min(original.height-1, max(0, y1)))
        draw.rectangle(xy, outline="#17202A", width=4)
        draw.rectangle(xy, outline=COLORS[box["class"]], width=2)
        text = f"{box['class']}:{index}"
        tw = draw.textbbox((0, 0), text, font=font)[2]
        tx = min(max(0, x0), max(0, original.width - tw - 4))
        ty = max(0, y0 - 17)
        draw.rectangle((tx, ty, min(original.width-1, tx+tw+4), min(original.height-1, ty+17)), fill="#17202A")
        draw.text((tx+2, ty), text, fill=COLORS[box["class"]], font=font)
    return original, annotated


def contact_sheet(repo, selected, panel, destination):
    rows = [r for r in selected if r["panel"] == panel]
    if not rows:
        return None
    columns, cell_w, cell_h, gap, margin, header = 4, 720, 480, 14, 18, 112
    nrows = (len(rows) + columns - 1) // columns
    sheet = Image.new("RGB", (margin*2 + columns*cell_w + (columns-1)*gap,
                               header + nrows*cell_h + (nrows-1)*gap + margin), "#EEF2F6")
    draw = ImageDraw.Draw(sheet)
    title, regular, small = (ImageFont.load_default(size=s) for s in (26, 18, 14))
    draw.text((margin, 12), f"RoadGuard - {panel} - annotations GT uniquement - aucune prediction", font=title, fill="#172D44")
    draw.text((margin, 46), "Gauche : original reduit. Droite : verite terrain. Sans cible annotee != absence de degradation.", font=regular, fill="#33485B")
    for i, name in enumerate(CLASSES):
        draw.rectangle((margin+i*210, 80, margin+i*210+18, 98), fill=COLORS[name])
        draw.text((margin+i*210+28, 78), name, font=regular, fill="#172D44")
    root = (repo / "data/processed/roadguard_v1").resolve()
    for index, row in enumerate(rows):
        left, top = margin + (index % columns)*(cell_w+gap), header + (index // columns)*(cell_h+gap)
        draw.rounded_rectangle((left, top, left+cell_w, top+cell_h), radius=8, fill="white", outline="#CAD5DF", width=1)
        image_path = inside(root, row["image_path"])
        if sha(image_path) != row["image_sha256"]:
            raise ValueError(f"Selected image SHA mismatch: {row['image_path']}")
        with Image.open(image_path) as source:
            source.load()
            if source.size != (row["width"], row["height"]):
                raise ValueError("Selected image dimensions disagree with inventory")
            row["exif_orientation"] = source.getexif().get(274, 1)
            original, annotated = thumbnail_pair(source, row["boxes"])
        counts = Counter(b["class"] for b in row["boxes"])
        classes = ", ".join(f"{c}x{counts[c]}" for c in CLASSES if counts[c]) or "Sans cible annotee"
        draw.text((left+14, top+10), f"{row['sample_id']} | {row['country']} | {row['split']} | {row['width']}x{row['height']}", font=regular, fill="#172D44")
        draw.text((left+14, top+38), Path(row["image_path"]).name, font=small, fill="#33485B")
        draw.text((left+14, top+61), f"GT : {classes} | {len(row['boxes'])} boite(s)", font=regular, fill="#172D44")
        draw.text((left+14, top+88), "Original (apercu)", font=small, fill="#33485B")
        draw.text((left+374, top+88), "Verite terrain (couleurs par classe)", font=small, fill="#33485B")
        for thumb, pane_x in ((original, left+14), (annotated, left+374)):
            sheet.paste(thumb, (round(pane_x+(332-thumb.width)/2), top+112+(300-thumb.height)//2))
            thumb.close()
        areas = [b["w"]*b["h"] for b in row["boxes"]]
        area_text = f"Aires relatives min/max : {100*min(areas):.3f}% / {100*max(areas):.3f}%" if areas else "Label vide verifie : aucune cible annotee"
        draw.text((left+14, top+421), area_text, font=small, fill="#33485B")
        draw.text((left+14, top+445), f"Quota : {row['selected_stratum']} | EXIF={row['exif_orientation']}", font=small, fill="#33485B")
    sheet.save(destination, format="PNG", optimize=False)
    sheet.close()
    return str(destination)


def prediction_resources(repo):
    # List candidates; do not infer completeness from a filename or a mosaic.
    roots = [p for p in (repo / "artifacts").rglob("*") if p.is_dir() and (p.name.startswith("B2_test_") or p.name.startswith("B2_val"))]
    numeric = sorted({p.relative_to(repo).as_posix() for root in roots for p in root.rglob("*") if p.is_file()
                      and p.name != "metrics_summary.json" and p.suffix.lower() in {".json", ".jsonl", ".csv", ".txt", ".npy", ".npz"}})
    mosaics = sorted({p.relative_to(repo).as_posix() for root in roots for p in root.glob("*pred*.jpg")})
    archives = []
    for path in sorted((repo / "artifacts").rglob("*.zip")):
        if "b2" not in path.name.lower() or "eval" not in path.name.lower():
            continue
        item = {"path": path.relative_to(repo).as_posix(), "sha256": sha(path)}
        try:
            with zipfile.ZipFile(path) as archive:
                names = [n for n in archive.namelist() if n.lower().endswith((".json", ".jsonl", ".csv", ".txt", ".npy", ".npz"))]
                item["metric_summaries"] = [n for n in names if n.endswith("metrics_summary.json")]
                item["other_numeric_candidates"] = [n for n in names if not n.endswith("metrics_summary.json")]
        except zipfile.BadZipFile:
            item["error"] = "Unreadable ZIP; prediction availability not verified"
        archives.append(item)
    return numeric, mosaics, archives


def manifest_rows(selected):
    result = []
    for row in selected:
        boxes = row["boxes"]
        counts = Counter(b["class"] for b in boxes)
        areas = [b["w"]*b["h"] for b in boxes]
        result.append({**{key: row[key] for key in FIELDS if key in row},
                       "target_objects": len(boxes), **{c: counts[c] for c in CLASSES},
                       "classes_present": json.dumps([c for c in CLASSES if counts[c]]),
                       "no_target_annotated": not boxes, "multiple_classes": len(counts) > 1,
                       "small640_boxes": sum(geometry(b["w"], b["h"])["small640"] for b in boxes),
                       "large640_boxes": sum(geometry(b["w"], b["h"])["large640"] for b in boxes),
                       "min_relative_area": min(areas) if areas else None, "max_relative_area": max(areas) if areas else None,
                       "boxes_xywh_normalized": json.dumps(boxes, sort_keys=True, separators=(",", ":"))})
    return result


def review_report(repo, output, candidates, selected, resources, issues, threshold, warnings, checkpoint, protected, inputs, boards):
    numeric, mosaics, archives = prediction_resources(repo)
    selected_rows = manifest_rows(selected)
    lines = ["# Phase 2.7B1 — revue visuelle GT, avant toute inférence", "",
             "Czech est un diagnostic scientifique post hoc, pas un test aveugle ni un moyen de choisir B3.",
             "Les planches affichent les images réelles réduites et les seules annotations YOLO existantes. Aucun FP/FN n'est identifié.",
             "Une image sans cible annotée peut néanmoins contenir des dégradations non annotées ou hors cible.", "",
             "## Ressources réellement vérifiées", "", "| Pays | Images attendues | Images présentes | Labels présents | Paires exploitables |",
             "| --- | --- | --- | --- | --- |"]
    for country, stats in resources.items():
        lines.append(f"| {country} | {stats['expected']} | {stats['images_present']} | {stats['labels_present']} | {stats['eligible']} |")
    lines += ["", "Présence vérifiée sur les partitions val_id et test_ood ; labels lus et SHA/IDs/bornes/comptes vérifiés.",
              "Seules les images sélectionnées sont décodées et hachées avant/après dessin : aucun réaudit des 21 041 images.",
              f"Checkpoint B2 : `{CHECKPOINT}` ; présent={checkpoint['present']} ; SHA-256=`{checkpoint.get('sha256')}`.",
              f"Comparaison aux SHA enregistrés dans les évaluations : `{json.dumps(checkpoint['evaluation_checks'], ensure_ascii=False)}`.",
              "Le fichier .pt est seulement haché : il n'est ni désérialisé ni chargé par un modèle.", "",
              "### Prédictions existantes", "",
              "Fichiers numériques candidats dans les dossiers B2 test/val : " + ("; ".join(f"`{p}`" for p in numeric) if numeric else "aucun .json/.jsonl/.csv/.txt/.npy/.npz hors metrics_summary.json détecté."),
              "Leur simple présence éventuelle n'établit pas leur exhaustivité ni leur appariement au présent échantillon.",
              "Les métriques B2_test_id portent sur test_id, pas sur la validation ID choisie ici.",
              f"Mosaïques de prédiction d'évaluation repérées : {len(mosaics)} ; elles restent des illustrations partielles.",
              *(f"- `{p}`" for p in mosaics),
              "Les matrices de confusion et courbes PR agrégées ne permettent pas d'attribuer des FP/FN individuels.",
              "Archives B2 d'évaluation inspectées par leur index uniquement, sans extraction ni inférence :",
              *("- " + json.dumps(item, ensure_ascii=False) for item in archives),
              *( ["- Aucune archive B2 d'évaluation trouvée."] if not archives else [] ),
              "Un candidat numérique, même archivé, doit encore être vérifié comme prédiction exhaustive et appariable aux images sélectionnées.", "",
              "## Méthode d'échantillonnage", "", f"Seed={selected[0]['seed'] if selected else 42}. Objectif fixe : 8 India + 8 Japan (validation ID), 16 Czech (test_ood diagnostique).",
              "Slots par pays ID : D00, D10, D20, D40, petite boîte, grande boîte, sans cible, plusieurs objets.",
              "Slots Czech : 2 D00, 2 D10, 2 petites D20, 2 petites D40 + 1 D40, 1 grande boîte, 3 sans cible, 2 multi-classes, 1 multi-objets.",
              "Les slots les plus rares sont alloués d'abord. Les égalités sont départagées par un ordre aléatoire reproductible sur les chemins triés.",
              "Une nouvelle composante de similarité est préférée à chaque choix ; toute réutilisation est signalée. Les groupes ne sont pas des trajets prouvés.",
              "Il s'agit de quotas raisonnés, pas d'un échantillon uniforme : ne pas extrapoler un taux d'erreur à tout le dataset.",
              "Les quotas et leurs replis dépendent uniquement des annotations, jamais des scores/prédictions ou de résultats individuels du modèle.",
              "Définition 2.7A conservée : aire640 = round(w*h*640²,6) ; petite <32² ; grande >=96², sans modifier aucune coordonnée.",
              f"Czech, boîtes D20 dans le pool : {sum(b['class']=='D20' for r in candidates if r['country']=='Czech' for b in r['boxes'])} ; images D20_small640 : {sum(r['country']=='Czech' and 'D20_small640' in r['flags'] for r in candidates)}.",
              f"Repli D20_lower_quartile : au moins une boîte D20 d'aire relative <= p25={threshold}. Ce n'est PAS une boîte petite <32² si ce seuil absolu n'est pas atteint.", "",
              "### Effectifs : présence d'une classe / nombre d'instances", "",
              "| Pays | Images | Sans cible | Multi-objets | Multi-classes | D00 images/objets | D10 images/objets | D20 images/objets | D40 images/objets |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for country in ("India", "Japan", "Czech"):
        rows = [r for r in selected_rows if r["country"] == country]
        values = [country, len(rows), sum(r["no_target_annotated"] for r in rows), sum(r["target_objects"] > 1 for r in rows), sum(r["multiple_classes"] for r in rows)]
        values.extend(f"{sum(r[c]>0 for r in rows)}/{sum(r[c] for r in rows)}" for c in CLASSES)
        lines.append("| " + " | ".join(map(str, values)) + " |")
    lines += ["", "Les présences de classes se chevauchent : leur somme n'est pas l'effectif d'images.", "",
              "### Quotas réellement affectés et replis", "", "| ID | Pays | Demandé | Retenu | Note |", "| --- | --- | --- | --- | --- |"]
    lines.extend(f"| {r['sample_id']} | {r['country']} | {r['requested_stratum']} | {r['selected_stratum']} | {r['selection_note'] or '-'} |" for r in selected)
    lines += ["", "Ressources manquantes/inexploitables :"]
    lines.extend("- " + json.dumps(item, ensure_ascii=False) for item in issues)
    if not issues:
        lines.append("- Aucune image ou annotation manquante/inexploitable dans les deux partitions vérifiées.")
    lines.extend("- " + note for note in warnings)
    lines += ["", "## Planches", ""]
    for panel, path in boards.items():
        lines.append(f"- {panel} : `{Path(path).name}`." if path else f"- {panel} : aucune planche, pas d'image exploitable.")
    lines += ["", "Dans chaque case : original réduit à gauche, mêmes pixels avec GT à droite ; ni recadrage ni auto-rotation EXIF.",
              "Les dimensions originales, classes, numéros de boîtes et aires relatives sont indiqués. Le manifeste donne toutes les coordonnées normalisées.",
              "Seuls l'arrondi et la limitation aux pixels du cadre interviennent dans le dessin ; les labels restent inchangés. Couleurs = classes GT, jamais TP/FP/FN.",
              "Les orientations EXIF sont consignées ; le repère encodé des images est conservé. Les aires de rectangles ne mesurent pas les dimensions physiques des dommages.", "",
              "## Conditions et protocole proposé pour 2.7B2 — NE PAS EXÉCUTER ICI", "",
              "1. Validation humaine du présent manifeste, des limites d'annotation et du protocole avant toute prédiction. Geler son SHA et ne pas remplacer une image après lecture des résultats.",
              "2. Rendre disponibles ces mêmes images et leurs labels, les quatre classes D00=0/D10=1/D20=2/D40=3 et le checkpoint B2 dont le SHA est indiqué plus haut. Vérifier de nouveau les empreintes et les versions.",
              "3. Utiliser uniquement B2 figé, Ultralytics 8.4.211, sans train/tuning. Paramètres déjà archivés : imgsz=640, batch=16, conf=0.001, IoU NMS=0.7. Ne pas conserver implicitement le conf=0.25 par défaut de predict.",
              "4. Pour ce futur diagnostic seulement, soumettre à validation puis figer avant inférence : device=0, quantize=32 (FP32), rect=False (carré 640), augment=False, agnostic_nms=False, classes=None, max_det=300, seed=42 et déterminisme. Ces champs ne sont PAS présentés comme vérifiés sur les anciens runs (2.7A les signalait manquants).",
              "5. Inférer une fois sur la liste exacte sample_manifest.csv, dans son ordre. Écrire dans un NOUVEAU dossier, sans modifier les sources/poids. Ne pas exporter seulement les PNG.",
              "6. Sauvegarder JSONL/CSV exhaustif : sample_id, chemin/SHA image, SHA label/checkpoint, taille originale, classes et toutes les boîtes prédites xyxy en pixels originaux avec score, y compris une liste vide si aucune détection ; conserver paramètres, versions, prétraitement, ordre des classes et avertissements de troncature max_det.",
              "7. Appariement proposé, figé séparément de la NMS : par image, prédictions triées par confiance décroissante (égalité par index), chaque prédiction appariée à la GT libre de même classe de plus grand IoU >=0.50 (égalité par index GT). Un-à-un. Matched=TP relatif aux annotations ; prédiction non appariée=FP relatif aux annotations ; GT non appariée=FN relatif aux annotations. Les erreurs de classe peuvent contribuer à un FP et un FN.",
              "8. Inspecter manuellement l'exhaustivité des annotations : une prédiction non appariée sur une image sans cible n'est pas la preuve d'un faux défaut réel. Ne jamais confondre l'IoU d'appariement 0.50 avec l'IoU NMS 0.70, ni conf=0.001 avec un seuil optimisé sur Czech.",
              "9. Les catégories FP/FN ne pourront être renseignées qu'après ces exports et cet appariement. Ne pas extrapoler ces quotas à la population ; ne pas utiliser Czech pour sélectionner B3.", "",
              "Référence des options vérifiées : https://github.com/ultralytics/ultralytics/blob/v8.4.211/ultralytics/cfg/default.yaml .",
              "Aucun code d'inférence, chargement de modèle ou changement d'hyperparamètre n'est exécuté par ce script.", "",
              "## Reproduction et intégrité", "", f"Pillow {PILLOW_VERSION}, police intégrée ImageFont.load_default, miniature LANCZOS ; mêmes versions requises pour une reproduction PNG octet à octet.",
              "```powershell", ".\\.venv\\Scripts\\python.exe -m unittest discover -s tests -v",
              ".\\.venv\\Scripts\\python.exe -m src.analysis.visual_review --seed 42",
              "# Pour répéter sans écraser : ajouter --output reports/domain_shift/visual_review_recheck", "```", "",
              f"SHA sample_manifest.csv : `{sha(output / 'sample_manifest.csv')}`.",
              "Chemins image/label relatifs à data/processed/roadguard_v1 ; source_image relatif au dataset brut historique (aucun XML brut n'est ouvert).", "",
              "### Empreintes des entrées et des rapports 2.7A préservés", ""]
    lines.extend(f"- `{p}` : `{digest}`" for p, digest in sorted({**protected, **inputs}.items()))
    (output / "visual_review_2_7B1.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(repo, output, seed=42):
    repo, output = Path(repo).resolve(), Path(output).resolve()
    if output.exists():
        raise ValueError("Output already exists; choose a new directory, no overwrite")
    if any(output.is_relative_to(repo / p) for p in ("data", "artifacts", "src", "tests")):
        raise ValueError("Output must be outside dataset/artifacts/code")
    protected = {f"reports/domain_shift/{name}": sha(repo / "reports/domain_shift" / name) for name in REPORT_2_7A}
    paths = ["reports/data_preparation/manifest.csv", "reports/data_preparation/val_id.csv", "reports/data_preparation/test_ood.csv"]
    inputs = {p: sha(repo / p) for p in paths}
    checkpoint_path = repo / CHECKPOINT
    checkpoint = {"present": checkpoint_path.is_file(), "evaluation_checks": {}}
    if checkpoint["present"]:
        checkpoint["sha256"] = sha(checkpoint_path)
    for path in sorted((repo / "artifacts").rglob("metrics_summary.json")):
        if path.parent.name in {"B2_test_id", "B2_test_ood"}:
            inputs[path.relative_to(repo).as_posix()] = sha(path)
            recorded = json.loads(path.read_text(encoding="utf-8")).get("checkpoint_sha256")
            checkpoint["evaluation_checks"][path.parent.name] = "matches" if recorded and recorded == checkpoint.get("sha256") else "not_verified"
    candidates, resources, issues, threshold = load_candidates(repo)
    selected, warnings = select_sample(candidates, seed)
    output.mkdir(parents=True)
    boards = {panel: contact_sheet(repo, selected, panel, output / f"visual_review_{panel}.png") for panel in ("ID", "Czech")}
    write_csv(output / "sample_manifest.csv", FIELDS, manifest_rows(selected))
    data_root = (repo / "data/processed/roadguard_v1").resolve()
    for row in selected:
        if sha(inside(data_root, row["image_path"])) != row["image_sha256"] or sha(inside(data_root, row["label_path"])) != row["label_sha256"]:
            raise ValueError("Selected source changed during rendering")
    if checkpoint["present"] and sha(checkpoint_path) != checkpoint["sha256"]:
        raise ValueError("B2 checkpoint changed during review preparation")
    if any(sha(repo / p) != digest for p, digest in {**protected, **inputs}.items()):
        raise ValueError("Prior reports or input metadata changed")
    review_report(repo, output, candidates, selected, resources, issues, threshold, warnings, checkpoint, protected, inputs, boards)
    return {"output": str(output), "selected_images": len(selected), "countries": dict(Counter(r["country"] for r in selected)),
            "class_presence": {country: {c: sum(r["country"] == country and any(b["class"] == c for b in r["boxes"]) for r in selected) for c in CLASSES} for country in resources},
            "resource_counts": resources, "unavailable_resources": len(issues), "checkpoint": checkpoint,
            "prior_reports_preserved": True, "inference_executed": False, "boards": boards}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, default=Path("reports/domain_shift/visual_review"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    output = args.output if args.output.is_absolute() else args.repo / args.output
    try:
        result = run(args.repo, output, args.seed)
    except (ValueError, OSError, KeyError) as error:
        parser.exit(1, f"Visual review preparation failed: {error}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
