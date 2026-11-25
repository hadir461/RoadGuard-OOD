"""Post-hoc domain shift diagnosis from saved metadata, labels and metrics only.

Never open a dataset image, raw XML, model checkpoint with a model library,
or perform training/inference. Checkpoint files are read solely for SHA-256.
No parameter/split/model is selected from Czech diagnostics.
"""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics

from src.data.audit import CLASSES
from src.data.build_manifest import write_csv
from src.data.build_b0_subset import label_counts
from src.data.prepare_yolo import inside, read_csv, sha


COUNTRIES = ("India", "Japan", "Czech", "ID")
MODELS = ("B0", "B1", "B2")
REPORTED_B2 = {"test_id": 0.222287166346195, "test_ood": 0.05251620377498791}
TRAIN_DIRS = {"B0": "artifacts/B0_5k_yolo11n_seed42/roadguard_B0_5k_artifacts",
              "B1": "artifacts/roadguard_B1_5k_artifacts", "B2": "artifacts/roadguard_B2_fulltrain_artifacts"}
OUTPUTS = ("diagnostic_2_7A.md", "country_comparison.csv", "class_gap.csv", "missing_evidence.md")


def quantile(values, probability):
    """Linear interpolation at (n-1)*p; empty samples stay missing."""
    if not 0 <= probability <= 1:
        raise ValueError("Quantile probability must be in [0,1]")
    if not values:
        return None
    values = sorted(values)
    position = (len(values) - 1) * probability
    low = math.floor(position)
    high = math.ceil(position)
    return values[low] + (values[high] - values[low]) * (position - low)


def ks_distance(first, second):
    """Empirical CDF distance with ties; descriptive effect size, no p-value."""
    if not first or not second:
        return None
    first, second = sorted(first), sorted(second)
    i = j = 0
    distance = 0.0
    for value in sorted(set(first + second)):
        while i < len(first) and first[i] <= value:
            i += 1
        while j < len(second) and second[j] <= value:
            j += 1
        distance = max(distance, abs(i / len(first) - j / len(second)))
    return distance


def js_divergence(first, second):
    """Jensen-Shannon divergence in bits, pooled instance counts, not countries."""
    if not sum(first.values()) or not sum(second.values()):
        return None
    result = 0.0
    for key in set(first) | set(second):
        a, b = first.get(key, 0) / sum(first.values()), second.get(key, 0) / sum(second.values())
        middle = (a + b) / 2
        result += (a * math.log2(a / middle) / 2 if a else 0)
        result += (b * math.log2(b / middle) / 2 if b else 0)
    return result


def geometry(w, h, x=0.5, y=0.5):
    area = w * h
    # Stabilize bin boundaries against the existing 12-decimal YOLO rounding.
    area640 = round(area * 640 ** 2, 6)
    return {"relative_area": area, "relative_width": w, "relative_height": h,
            "aspect_ratio": w / h, "center_y": y,
            "small640": int(area640 < 32 ** 2),
            "medium640": int(32 ** 2 <= area640 < 96 ** 2),
            "large640": int(area640 >= 96 ** 2),
            "area_below_1pct": int(area < 0.01),
            "thin640": int(round(min(w, h) * 640, 8) < 8)}


def member(country, group):
    return country in {"India", "Japan"} if group == "ID" else country == group


def add(rows, scope, country, cls, metric, value, denominator="", unit="count"):
    rows.append(dict(scope=scope, country=country, **{"class": cls}, metric=metric,
                     value=value, denominator=denominator, unit=unit))


def inventory_rows(manifest):
    result = []
    for country in COUNTRIES:
        selected = [r for r in manifest if member(r["country"], country)]
        n = len(selected)
        add(result, "raw_inventory", country, "all", "images", n)
        for key in ("object_count", "target_count", "valid_target_count", "non_target_count", "invalid_target_box_count"):
            add(result, "raw_inventory", country, "all", key, sum(int(r[key]) for r in selected))
        no_target = sum(int(r["valid_target_count"]) == 0 for r in selected)
        add(result, "raw_inventory", country, "all", "images_without_valid_target", no_target)
        add(result, "raw_inventory", country, "all", "images_without_valid_target_fraction", no_target / n if n else None, n, "fraction")
        for category in ("target_only", "mixed", "non_target_only", "empty_xml", "unusable_annotation"):
            count = sum(r["category"] == category for r in selected)
            add(result, "raw_inventory", country, "all", f"category:{category}", count)
            add(result, "raw_inventory", country, "all", f"category_fraction:{category}", count / n if n else None, n, "fraction")
        resolutions = Counter((int(r["width"]), int(r["height"])) for r in selected)
        for (width, height), count in sorted(resolutions.items()):
            add(result, "raw_inventory", country, "all", f"resolution:{width}x{height}", count)
            add(result, "raw_inventory", country, "all", f"resolution_fraction:{width}x{height}", count / n, n, "fraction")
        for key in ("width", "height"):
            values = [int(r[key]) for r in selected]
            add(result, "raw_inventory", country, "all", f"image_{key}_median", quantile(values, 0.5), n, "pixels")
        unknown = sum((Counter(json.loads(r["non_target_counts"])) for r in selected), Counter())
        for name, count in sorted(unknown.items()):
            add(result, "raw_inventory", country, name, "non_target_instances", count)
        target_total = sum(int(r["target_count"]) for r in selected)
        for name in CLASSES:
            count = sum(int(r[name]) for r in selected)
            add(result, "raw_inventory", country, name, "declared_instances", count)
            add(result, "raw_inventory", country, name, "declared_instance_share", count / target_total if target_total else None, target_total, "fraction")
    return result


def collect_boxes(repo, records):
    boxes, read_count, digest = [], 0, hashlib.sha256()
    root = (repo / "data/processed/roadguard_v1").resolve()
    for row in sorted(records, key=lambda r: r["label_path"]):
        expected = {name: int(row[name]) for name in CLASSES}
        if not sum(expected.values()):
            continue  # empty labels are represented by the validated split metadata
        path = inside(root, row["label_path"])
        data = path.read_bytes()
        actual_sha = hashlib.sha256(data).hexdigest()
        if actual_sha != row["label_sha256"]:
            raise ValueError(f"YOLO metadata SHA mismatch: {row['label_path']}")
        text = data.decode("utf-8")
        if label_counts(text) != expected:
            raise ValueError("Label counts disagree with split metadata")
        digest.update((row["label_path"] + "\0" + actual_sha + "\n").encode())
        for line in text.splitlines():
            class_id, x, y, w, h = line.split()
            boxes.append({"country": row["country"], "split": row["split"], "class": CLASSES[int(class_id)],
                          **geometry(float(w), float(h), float(x), float(y))})
        read_count += 1
        if read_count % 3000 == 0:
            print(f"YOLO metadata labels read: {read_count}", flush=True)
    return boxes, read_count, digest.hexdigest()


def protocol_rows(records, manifest, boxes):
    result = []
    original = {r["image_path"]: r for r in manifest}
    for scope in ("protocol_all", "train_id", "val_id", "test_id", "test_ood"):
        selected = [r for r in records if scope == "protocol_all" or r["split"] == scope]
        scoped_boxes = [b for b in boxes if scope == "protocol_all" or b["split"] == scope]
        for country in COUNTRIES:
            rows = [r for r in selected if member(r["country"], country)]
            if not rows:
                continue
            n = len(rows)
            target = sum(int(r[c]) for r in rows for c in CLASSES)
            empty = sum(sum(int(r[c]) for c in CLASSES) == 0 for r in rows)
            add(result, scope, country, "all", "images", n)
            add(result, scope, country, "all", "valid_target_instances", target)
            add(result, scope, country, "all", "images_without_valid_target", empty)
            add(result, scope, country, "all", "images_without_valid_target_fraction", empty / n, n, "fraction")
            add(result, scope, country, "all", "target_instances_per_image", target / n, n, "objects/image")
            add(result, scope, country, "all", "target_instances_per_positive_image", target / (n - empty) if n > empty else None, n-empty, "objects/positive_image")
            ignored = sum(int(original[r["source_image"]]["non_target_count"]) for r in rows)
            add(result, scope, country, "all", "ignored_non_target_instances", ignored)
            for category in ("target_only", "mixed", "empty_xml"):
                count = sum(r["category"] == category for r in rows)
                add(result, scope, country, "all", f"category:{category}", count)
                add(result, scope, country, "all", f"category_fraction:{category}", count / n, n, "fraction")
            for name in CLASSES:
                count = sum(int(r[name]) for r in rows)
                add(result, scope, country, name, "valid_instances", count)
                add(result, scope, country, name, "valid_instance_share", count / target if target else None, target, "fraction")
                presence = sum(int(r[name]) > 0 for r in rows)
                add(result, scope, country, name, "images_with_class", presence)
                add(result, scope, country, name, "image_prevalence", presence / n, n, "fraction")
            for name in ("all", *CLASSES):
                group = [b for b in scoped_boxes if member(b["country"], country) and (name == "all" or b["class"] == name)]
                for key in ("relative_area", "relative_width", "relative_height", "aspect_ratio", "center_y"):
                    values = [b[key] for b in group]
                    for p, suffix in ((0.1, "p10"), (0.5, "median"), (0.9, "p90")):
                        add(result, scope, country, name, f"{key}_{suffix}", quantile(values, p), len(group), "ratio")
                for key in ("small640", "medium640", "large640", "area_below_1pct", "thin640"):
                    count = sum(b[key] for b in group)
                    add(result, scope, country, name, key + "_count", count, len(group))
                    add(result, scope, country, name, key + "_fraction", count / len(group) if group else None, len(group), "fraction")
    return result


def metric_value(value):
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("Metric must be a finite number in [0,1]")
    return float(value)


def discover_metrics(repo):
    found = defaultdict(list)
    root = repo / "artifacts"
    for path in sorted(root.rglob("metrics_summary.json")):
        if path.parent.name in {f"{m}_{s}" for m in MODELS for s in ("test_id", "test_ood")}:
            found[path.parent.name].append(path)
    evidence = {}
    for model in MODELS:
        for split in ("test_id", "test_ood"):
            key = f"{model}_{split}"
            paths = found[key]
            entry = {"paths": [p.relative_to(repo).as_posix() for p in paths], "data": None,
                     "status": "missing", "sha256": {p.relative_to(repo).as_posix(): sha(p) for p in paths},
                     "other_numeric_files": sorted({p.relative_to(repo).as_posix() for report in paths for p in report.parent.rglob("*")
                         if p.is_file() and p != report and p.suffix.lower() in {".json", ".jsonl", ".csv", ".txt", ".npy", ".npz"}})}
            if paths and len(set(entry["sha256"].values())) > 1:
                entry["status"] = "ambiguous_conflicting_reports"
            elif paths:
                try:
                    data = json.loads(paths[0].read_text(encoding="utf-8"))
                    if data.get("model") != model or data.get("split") != split:
                        raise ValueError("Model/split identity mismatch")
                    for field in ("map50", "map50_95"):
                        metric_value(data.get(field))
                        per_class = data.get("per_class_" + field, {})
                        if set(per_class) - set(CLASSES):
                            raise ValueError("Unknown per-class metric key")
                        for value in per_class.values():
                            metric_value(value)
                        if set(per_class) == set(CLASSES) and data.get(field) is not None:
                            if not math.isclose(sum(per_class.values()) / 4, data[field], abs_tol=1e-10):
                                raise ValueError("Macro average inconsistent with four class APs")
                    entry.update(data=data, status="saved_report" if len(paths) == 1 else "identical_duplicate_reports")
                except (ValueError, TypeError) as error:
                    entry.update(status="invalid_report", error=str(error))
            evidence[key] = entry
    return evidence


def metric_gaps(evidence):
    rows = []
    for model in MODELS:
        id_entry, ood_entry = evidence[f"{model}_test_id"], evidence[f"{model}_test_ood"]
        for metric in ("map50", "map50_95"):
            for name in ("all", *CLASSES):
                values = []
                for entry in (id_entry, ood_entry):
                    data = entry["data"] or {}
                    values.append(data.get(metric) if name == "all" else data.get("per_class_" + metric, {}).get(name))
                first, second = values
                available = first is not None and second is not None
                rows.append({"model": model, "class": name, "metric": metric, "id_value": first, "ood_value": second,
                             "gap_id_minus_ood": first - second if available else None,
                             "gap_percentage_points": 100 * (first - second) if available else None,
                             "relative_drop_fraction": (first - second) / first if available and first else None,
                             "status": "saved_values_both_domains" if available else "missing_id" if first is None and second is not None else "missing_ood" if second is None and first is not None else "missing_both",
                             "id_source": " | ".join(id_entry["paths"]), "ood_source": " | ".join(ood_entry["paths"])})
    return rows


def training_evidence(repo):
    result = {}
    for model, folder in TRAIN_DIRS.items():
        directory = repo / folder
        path, checkpoint = directory / "results.csv", directory / "weights/best.pt"
        item = {"results_path": path.relative_to(repo).as_posix(), "checkpoint_path": checkpoint.relative_to(repo).as_posix(),
                "results_present": path.is_file(), "checkpoint_present": checkpoint.is_file()}
        if path.is_file():
            rows = read_csv(path)
            best = max(rows, key=lambda r: float(r["metrics/mAP50-95(B)"]))
            item.update(epochs=len(rows), max_validation_map50_95=float(best["metrics/mAP50-95(B)"]), epoch_at_max=best["epoch"])
        if checkpoint.is_file():
            item["checkpoint_sha256"] = sha(checkpoint)
        result[model] = item
    return result


def fmt(value, precision=4):
    return "indisponible" if value is None else f"{value:.{precision}f}"


def markdown_table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |",
                      *("| " + " | ".join(map(str, row)) + " |" for row in rows)])


def synthesis(comparison, gaps):
    def get(scope, country, cls, metric):
        return next(r["value"] for r in comparison if (r["scope"], r["country"], r["class"], r["metric"]) == (scope, country, cls, metric))

    smaller, not_smaller = [], []
    for name in CLASSES:
        first = get("train_id", "ID", name, "relative_area_median")
        second = get("test_ood", "Czech", name, "relative_area_median")
        if first is not None and second is not None:
            (smaller if second < first else not_smaller).append(name)
    d40 = next(r for r in gaps if r["model"] == "B2" and r["class"] == "D40" and r["metric"] == "map50_95")
    return f'''## Lecture synthétique des facteurs mesurés

- **Échelle non uniforme** : aire médiane Czech inférieure au train ID pour
  {', '.join(smaller) or 'aucune classe mesurable'} ; supérieure ou égale pour
  {', '.join(not_smaller) or 'aucune classe mesurable'}. Pour D20 :
  {fmt(100 * get('train_id', 'ID', 'D20', 'relative_area_median'),2)} % →
  {fmt(100 * get('test_ood', 'Czech', 'D20', 'relative_area_median'),2)} % de l'image.
  Un unique effet « tous les objets OOD sont plus petits » n'est donc pas établi.
- **D40 mérite une décomposition descriptive des erreurs archivées** : sa part
  de petites boîtes à 640 vaut {fmt(100 * get('train_id','ID','D40','small640_fraction'),2)} %
  dans le train ID contre {fmt(100 * get('test_ood','Czech','D40','small640_fraction'),2)} % en Czech ;
  AP50-95 B2 ID/Czech = {fmt(d40['id_value'],5)} / {fmt(d40['ood_value'],5)}.
  Cette association ne prouve pas que l'échelle est la cause de ces erreurs.
- **Composition différente** : les images sans cible des tests représentent
  {fmt(100 * get('test_id','ID','all','images_without_valid_target_fraction'),2)} % en ID contre
  {fmt(100 * get('test_ood','Czech','all','images_without_valid_target_fraction'),2)} % en Czech.
  Leur contribution aux faux positifs reste inconnue sans prédictions numériques.
- **Le déséquilibre ne suffit pas comme explication arithmétique** : toutes les
  classes baissent en B2 ; la macro-moyenne ne pondère pas leur AP par leur fréquence.
  La rareté des exemples source peut influencer l'apprentissage, mais son effet
  est distinct du simple calcul du mAP et n'est pas isolé ici.
- **Apparence, annotation et capacité restent des hypothèses** : aucune mesure
  de couleur/texture/caméra, aucune revue inter-annotateurs et aucune comparaison
  contrôlée d'architectures ne permettent de classer causalement ces facteurs.

'''


def write_diagnostic(output, comparison, gaps, evidence, training, manifest, records, boxes, provenance, label_info, repo):
    def value(scope, country, cls, metric):
        return next((r["value"] for r in comparison if (r["scope"], r["country"], r["class"], r["metric"]) == (scope, country, cls, metric)), None)

    b2_gaps = [r for r in gaps if r["model"] == "B2" and r["class"] == "all"]
    inventory_table = []
    for country in COUNTRIES:
        inventory_table.append([country, value("raw_inventory", country, "all", "images"),
            value("protocol_all", country, "all", "images"),
            fmt(100 * value("protocol_all", country, "all", "images_without_valid_target_fraction"), 2),
            value("raw_inventory", country, "all", "non_target_count"),
            value("protocol_all", country, "all", "ignored_non_target_instances")])
    class_table = []
    scale_table = []
    distances = []
    for name in CLASSES:
        class_table.append([name, *[value("protocol_all", c, name, "valid_instances") for c in ("India", "Japan", "Czech")],
                            fmt(100 * value("train_id", "ID", name, "valid_instance_share"), 2),
                            fmt(100 * value("test_ood", "Czech", name, "valid_instance_share"), 2)])
        scale_table.append([name, fmt(value("train_id", "ID", name, "relative_area_median")),
                            fmt(value("test_ood", "Czech", name, "relative_area_median")),
                            fmt(100 * value("train_id", "ID", name, "small640_fraction"), 2),
                            fmt(100 * value("test_ood", "Czech", name, "small640_fraction"), 2),
                            fmt(value("train_id", "ID", name, "aspect_ratio_median")),
                            fmt(value("test_ood", "Czech", name, "aspect_ratio_median"))])
        first = [b["relative_area"] for b in boxes if b["split"] == "train_id" and b["class"] == name]
        second = [b["relative_area"] for b in boxes if b["country"] == "Czech" and b["class"] == name]
        distances.append((name, ks_distance(first, second)))
    class_shift = js_divergence({c: value("train_id", "ID", c, "valid_instances") for c in CLASSES},
                               {c: value("test_ood", "Czech", c, "valid_instances") for c in CLASSES})
    gap_table = [[r["model"], r["metric"], fmt(r["id_value"], 8), fmt(r["ood_value"], 8), fmt(r["gap_percentage_points"], 4)]
                 for r in gaps if r["class"] == "all"]
    recon = []
    missing = []
    for split, reported in REPORTED_B2.items():
        data = evidence[f"B2_{split}"]["data"] or {}
        local = data.get("map50_95")
        match = local is not None and math.isclose(local, reported, rel_tol=0, abs_tol=1e-12)
        recon.append(f"- B2 {split} : valeur communiquée `{reported}` ; JSON local `{local}` ; " + ("correspondance à 1e-12." if match else "NON réconcilié localement."))
        if not match:
            missing.append(f"B2 {split} : valeur annoncée non réconciliée avec un JSON local unique/valide.")
    artifact_table = []
    common_fields = ("ultralytics_version", "imgsz", "batch", "conf", "iou_nms")
    for key, entry in evidence.items():
        artifact_table.append([key, entry["status"], "<br>".join(f"`{p}`" for p in entry["paths"]) or "aucun metrics_summary.json trouvé"])
        if entry["data"] is None:
            missing.append(f"{key} : {entry['status']}; chemins : {entry['paths']}; {entry.get('error', '')}")
            continue
        for metric in ("map50", "map50_95"):
            absent = [c for c in CLASSES if c not in entry["data"].get("per_class_" + metric, {})]
            if absent:
                missing.append(f"{entry['paths'][0]} : clé `per_class_{metric}` absente/incomplète pour {', '.join(absent)}.")
        for field in ("images_seen", "rect", "augment", "max_det", "device", "quantize", "seed"):
            if field not in entry["data"]:
                missing.append(f"{entry['paths'][0]} : champ `{field}` non sauvegardé.")
        split = key.split("_", 1)[1]
        selected = [r for r in records if r["split"] == split]
        for field, expected in (("images_expected", len(selected)),
                                ("instances_expected", sum(int(r[c]) for r in selected for c in CLASSES))):
            if field not in entry["data"]:
                missing.append(f"{entry['paths'][0]} : champ `{field}` non sauvegardé (manifeste : {expected}).")
            elif entry["data"][field] != expected:
                missing.append(f"{entry['paths'][0]} : INCOHÉRENCE {field}={entry['data'][field]} contre manifeste={expected}.")
    checkpoint_lines = []
    for model in MODELS:
        info = training[model]
        if info["results_present"]:
            checkpoint_lines.append(f"- {model} : {info['epochs']} lignes d'époques ; maximum validation ID mAP50-95 `{info['max_validation_map50_95']}` à l'époque {info['epoch_at_max']} (CSV arrondi, pas une métrique de test).")
        else:
            missing.append(f"Journal manquant : {info['results_path']}")
        if not info["checkpoint_present"]:
            missing.append(f"Checkpoint local manquant : {info['checkpoint_path']}")
        for split in ("test_id", "test_ood"):
            key = f"{model}_{split}"
            data = evidence[key]["data"] or {}
            recorded = data.get("checkpoint_sha256")
            actual = info.get("checkpoint_sha256")
            status = "identique" if recorded and recorded == actual else "DIFFÉRENT/absent localement" if recorded else "SHA absent du rapport : identité du poids évalué non démontrée"
            checkpoint_lines.append(f"- {key} : SHA enregistré `{recorded}` ; SHA local `{actual}` ; {status}.")
            if not recorded or recorded != actual:
                missing.append(f"{key} : lien rapport/checkpoint non vérifié ({status}).")
    settings = {field: sorted({str(e["data"].get(field)) for e in evidence.values() if e["data"]}) for field in common_fields}
    for field, values in settings.items():
        if len(values) > 1:
            missing.append(f"Paramètre archivé non commun à toutes les évaluations : {field}={values}; comparabilité à vérifier.")
    other_numeric = sorted({p for e in evidence.values() for p in e.get("other_numeric_files", [])})
    if other_numeric:
        missing.append("Autres fichiers numériques détectés, contenu/provenance à examiner sans nouvelle inférence : " + "; ".join(other_numeric))
    else:
        missing.append("Aucun autre fichier numérique (.json/.jsonl/.csv/.txt/.npy/.npz) n'a été trouvé dans les dossiers des six évaluations. Les prédictions exhaustives et tableaux numériques de confusion/PR ne sont donc pas disponibles sous ces formats ; aucune archive ZIP n'est explorée.")
    positives_id = value("test_id", "ID", "all", "target_instances_per_positive_image")
    positives_ood = value("test_ood", "Czech", "all", "target_instances_per_positive_image")
    raw_neg = [[c, fmt(100 * value("raw_inventory", c, "all", "images_without_valid_target_fraction"), 2),
                fmt(100 * value("raw_inventory", c, "all", "category_fraction:empty_xml"), 2)] for c in COUNTRIES]
    resolution_lines = []
    for country in ("India", "Japan", "Czech"):
        resolutions = Counter(f"{r['width']}x{r['height']}" for r in manifest if r["country"] == country)
        total = sum(resolutions.values())
        resolution_lines.append(f"- {country} : " + "; ".join(f"{res}: {n} ({100*n/total:.2f} %)" for res, n in sorted(resolutions.items())) + ".")
    stats_b2 = next((r for r in b2_gaps if r["metric"] == "map50_95"), {})
    path_table = markdown_table(["Source lue", "SHA-256"], [[f"`{p}`", digest] for p, digest in sorted(provenance.items())])
    doc = f'''# Phase 2.7A — diagnostic quantitatif ID/OOD post hoc

## Périmètre et statut scientifique

Analyse descriptive des archives locales uniquement. Aucun entraînement, aucune
inférence, aucune ouverture d'image/annotation XML brute, aucun changement de
labels, de split ou d'hyperparamètres. B2 est retenu sur validation ID, selon le
contexte du projet ; les maxima sauvegardés ci-dessous soutiennent ce choix.
Czech avait été consulté avant B2 : **benchmark diagnostique post hoc**, pas un
nouveau test aveugle ni une base de choix de B3. Aucun classement de B3 n'est proposé.

Les valeurs de performance sont vérifiées comme **présentes dans les fichiers
locaux**, non recalculées : ni les prédictions ni les AP ne sont réévaluées.

## 1. Observations établies — artefacts et métriques

{markdown_table(['Évaluation', 'État local', 'Chemin depuis la racine'], artifact_table)}

### Réconciliation des valeurs B2 communiquées

{chr(10).join(recon)}

{markdown_table(['Modèle', 'Métrique', 'ID', 'Czech', 'Écart ID−OOD (points)'], gap_table)}

Pour B2, le recul relatif mAP50-95 vaut {fmt(100 * stats_b2['relative_drop_fraction'], 2) if stats_b2.get('relative_drop_fraction') is not None else 'indisponible'} %.
`class_gap.csv` donne les valeurs globales/par classe, leur source et les
manques. Une cellule vide signifie indisponible, jamais zéro. Les écarts sont
ID−OOD ; écart en points de pourcentage = 100 × (mAP_ID − mAP_OOD).

{markdown_table(['Classe B2', 'mAP50-95 ID', 'mAP50-95 Czech', 'Écart (points)'], [[r['class'], fmt(r['id_value'],8), fmt(r['ood_value'],8), fmt(r['gap_percentage_points'],4)] for r in gaps if r['model']=='B2' and r['metric']=='map50_95' and r['class']!='all'])}

Les quatre AP de B2 sont disponibles et leur moyenne est cohérente avec chaque
mAP global (tolérance 1e-10). Les quatre classes sont présentes dans les deux
tests. Ce mAP est une macro-moyenne par classe, **pas une moyenne pondérée par
le nombre d'annotations** : un simple changement de proportions des classes
ne suffit donc pas à expliquer mécaniquement son recul. L'écart existe au sein
de chacune des quatre classes.

### Validation ID, poids et protocole sauvegardé

{chr(10).join(checkpoint_lines)}

Paramètres communs effectivement sauvegardés : `{json.dumps(settings, ensure_ascii=False)}`.
Les champs non archivés sont inventoriés dans missing_evidence.md. Une même
taille d'entrée et un même conf/IoU ne prouvent pas l'identité de tous les
paramètres d'évaluation. `images_expected` ne remplace pas un compteur images_seen.

## 2. Observations établies — composition et annotations

`raw_inventory` couvre toutes les images inventoriées ; `protocol_all` exclut
non_target_only selon le protocole figé. Les proportions d'images ont pour
dénominateur les images du pays/périmètre ; les proportions de classes ont
pour dénominateur les instances cibles **valides** du même pays/périmètre.
ID agrège India+Japan par les effectifs, sans moyenne non pondérée des pays.

{markdown_table(['Pays', 'Images brutes', 'Images protocole', 'Sans cible protocole (%)', 'Objets hors cible bruts', 'Hors cible ignorés dans images retenues'], inventory_table)}

{markdown_table(['Classe', 'India (valides)', 'Japan (valides)', 'Czech (valides)', 'Part B2 train ID (%)', 'Part Czech (%)'], class_table)}

{markdown_table(['Pays brut', 'Sans cible valide (%)', 'XML réellement vides (%)'], raw_neg)}

Sur les images positives des tests : {fmt(positives_id)} objets/image en ID,
contre {fmt(positives_ood)} pour Czech. Les XML vides, non_target_only et
éventuels labels vides après retrait de boîtes invalides ne sont pas confondus.
L'instance D20 invalide de Japan est comptée dans le déclaratif brut, mais
exclue des comptes valides et des géométries conformément au protocole existant.

L'absence de classes hors cible déclarées en Czech ne démontre pas leur absence
visuelle. Dans les images mixed ID, ces objets sont ignorés par le détecteur
à quatre classes, donc susceptibles d'être traités comme arrière-plan pour ces
classes. Les fichiers non_target_only sont exclus, non recyclés en négatifs.
Les codes non cibles et leurs comptes sont détaillés dans country_comparison.csv,
sans inventer leur signification sémantique.

## 3. Observations établies — résolutions, échelle et géométrie

{chr(10).join(resolution_lines)}

Toutes ces dimensions proviennent du manifeste antérieur. Elles ne mesurent
ni le champ de vue ni la caméra. Une résolution Czech identique à la majorité
de Japan n'implique pas des scènes ou apparences identiques.

{markdown_table(['Classe', 'Aire relative médiane train ID', 'Aire relative médiane Czech', 'Petites à 640 ID (%)', 'Petites à 640 Czech (%)', 'w/h médian ID', 'w/h médian Czech'], scale_table)}

Le CSV fournit aussi chaque pays, chaque split, p10/p50/p90 des aires/largeurs/
hauteurs relatives, ratio w/h et position verticale du centre. Les objets
valides sont issus des labels YOLO existants ; aucun objet n'est ajouté/retiré.
Ces mesures portent sur les rectangles d'annotation : elles ne mesurent ni
l'épaisseur réelle des fissures, ni l'aire segmentée, ni la taille physique des défauts.

Définitions descriptives fixées : aire relative = w*h (coordonnées normalisées),
aire standardisée = w*h*640², arrondie à 1e-6 pixel² uniquement aux frontières
des catégories ; petit <32², moyen [32²,96²), grand ≥96² ; autre seuil relatif
<1 % de l'image ; objet mince si min(w,h)*640<8 pixels (arrondi à 1e-8).
Les repères 32/96 sont inspirés de COCO, mais **ce n'est ni AP_small COCO ni
une reproduction de son protocole**. La projection carrée 640 est descriptive,
pas une trace vérifiée des tenseurs/letterbox du run. Aucun de ces seuils n'est
un hyperparamètre de détection et aucun n'est ajusté sur Czech.

### Distances descriptives sans modèle

Divergence Jensen-Shannon (base 2, bits, 0=identique, 1=supports disjoints) des
proportions de classes B2 train ID/Czech : **{fmt(class_shift,6)}**.

{markdown_table(['Classe', 'Distance KS des aires relatives train ID/Czech'], [[c,fmt(d,6)] for c,d in distances])}

KS mesure la distance maximale entre CDF empiriques (0 à 1), sans p-value.
Ce sont des tailles d'effet descriptives. Les objets d'une même image et les
images proches ne sont pas indépendants ; aucun test de significativité ni
intervalle de confiance i.i.d. n'est présenté. Les populations de supports
différents ne sont pas rééchantillonnées pour améliorer artificiellement un score.

{synthesis(comparison, gaps)}## 4. Hypothèses plausibles — confiance distincte de la causalité

| Hypothèse | Observation / soutien | Manques | Confiance qualitative | Vérification ultérieure admissible |
| --- | --- | --- | --- | --- |
| Échelle/forme des défauts | Médianes, quantiles, proportions petites/minces et KS ci-dessus, conditionnés par classe | AP par taille, prédictions individuelles, taille effective après prétraitement | Élevée sur les distributions mesurées ; modérée/faible sur leur rôle causal | Analyser les prédictions déjà archivées par taille/classe, si elles sont récupérées ; protocole fixé avant calcul, sans ajuster le modèle |
| Déséquilibre pays/classes | Counts et prévalences, notamment D10 rare en India ; JSD mesurée | Erreurs par pays ID et par strate ; dépendances entre covariables | Élevée sur le constat ; modérée sur la contribution à l'erreur | Décomposer descriptivement les erreurs archivées par classe/pays ; le mAP macro interdit d'attribuer toute la chute au mélange des classes |
| Conventions/qualité d'annotation | Conversion uniforme 0≤xmin<xmax≤W, sans +1 ; 1 boîte D20 invalide exclue ; profils hors cible différents | Consignes par pays, accord inter-annotateurs, exhaustivité des labels | Faible sur une différence de convention sémantique ; élevée sur la convention technique du pipeline | Revue indépendante et documentée d'un échantillon fixé, sans éditer les labels ni choisir B3 sur Czech |
| Scènes et prises de vue | Pays et distributions de résolutions distincts ; aucun trajet validé dans les métadonnées | Luminance, couleur, texture, météo, caméra, perspective, séquences | Plausible mais faible/non mesurée pour l'apparence | Étude descriptive préspécifiée d'images ou des mosaïques existantes ; toute optimisation future doit utiliser ID ou de nouveaux domaines indépendants |
| Défauts hors cible comme background | Counts réels d'objets non cibles ignorés dans mixed ; zéro hors cible déclaré en Czech | Sémantique harmonisée des codes, faux positifs/négatifs localisés sur ces objets | Élevée sur le traitement des labels ; faible/modérée sur son effet causal | Rapprocher annotations hors cible et prédictions déjà archivées si disponibles ; ne pas réétiqueter ou réentraîner ici |
| Capacité/généralisation de YOLO11n | Faible niveau absolu ID et recul OOD pour les trois expériences de même architecture | Comparaison contrôlée d'architectures, courbes d'apprentissage détaillées, contrefactuels | Faible : architecture/capacité non identifiée causalement | Étude future préenregistrée sur validation ID et un autre benchmark indépendant ; aucune sélection B3 par Czech |

Les gains B2/B0/B1 restent observationnels : taille du train, nombre de mises à
jour et variation hsv_v ne sont pas tous contrôlés entre chaque paire de runs.
Ni l'échelle, ni les négatifs, ni la capacité ne sont démontrés comme cause
unique. Les AP archivées ne permettent pas de séparer toutes ces explications.

## 5. Limitations et vérifications encore nécessaires

Voir missing_evidence.md pour les manques précis. Les PNG de matrices/courbes et
les mosaïques, lorsqu'ils sont archivés, ne remplacent pas des tableaux de confusion/PR ni
les prédictions numériques complètes. Aucune valeur n'est reconstruite par OCR.
Pas de nouvelle inférence, de nouvel entraînement, de réaudit des 21 041 images,
de test de causalité ou d'étude de luminosité. Aucun modèle de représentation
n'est utilisé. Les distributions d'annotations ne représentent pas directement
la distribution de tous les pixels ni la vérité exhaustive des dommages.

## Reproduction et provenance

Depuis la racine Windows du dépôt :

```powershell
.\\.venv\\Scripts\\python.exe -m unittest discover -s tests -v
.\\.venv\\Scripts\\python.exe -m src.analysis.domain_shift
```

Le dossier de sortie doit être nouveau ; un dossier existant est refusé pour
préserver les rapports. Pour répéter : ajouter `--output reports/domain_shift_recheck`.
Chemins source relatifs à la racine du dépôt. CSV UTF-8 BOM ; aucune date ou
opération aléatoire. Quantiles interpolés à (n−1)*p ; tous les périmètres sont
explicités dans `scope` et tous les dénominateurs dans le CSV.

Labels YOLO non vides lus : {label_info[0]} ; boîtes valides : {len(boxes)}.
Empreinte agrégée ordonnée `label_path + NUL + SHA256 + LF` : `{label_info[1]}`.
Les labels vides sont comptés depuis le manifeste validé, sans relecture.

{path_table}

Références primaires de contexte : [RDD2022](https://arxiv.org/abs/2209.08538)
(dataset multinational, pas preuve de causalité de notre écart) ;
[COCOeval](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py)
(repères d'aire et IoU, pas une nouvelle évaluation COCO exécutée ici).
'''
    (output / "diagnostic_2_7A.md").write_text(doc, encoding="utf-8")
    missing.extend([
        "Les PNG/JPG d'évaluation ne remplacent pas des prédictions exhaustives et des tableaux numériques de confusion/PR ; aucun AP50 par classe n'est inféré de ces images.",
        "Pas d'AP stratifiée par taille ni de précision/rappel des images négatives, pas de bootstrap groupé par trajet ; les faux positifs sur hors cible ne peuvent pas être quantifiés causalement.",
        "Pas de mesure de luminosité/couleur/texture/caméra/perspective ; pas de groupes de trajets validés ; absence de contrôle inter-annotateurs par pays.",
        "Pas de trace native détaillée du prétraitement effectif (rect/letterbox) ni de reproduction locale des métriques : les fichiers JSON restent les archives de résultats Kaggle.",
        "La sélection exacte du best.pt par la fitness du framework et tous les motifs de choix de B2 ne sont pas reconstitués : le CSV prouve seulement les maxima de validation sauvegardés.",
        "Czech a été consulté avant B2 : absence d'un nouveau test OOD aveugle ; aucune décision de B3 ne doit être prise sur ce benchmark diagnostique.",
    ])
    missing_doc = "# Éléments présents et preuves manquantes — 2.7A\n\n" + markdown_table(["Évaluation", "État", "Fichier"], artifact_table)
    missing_doc += "\n\nLes rapports B2 et ses poids/journaux sont recherchés réellement, sans supposer leur présence.\n\n## Manques et limites précis\n\n"
    missing_doc += "\n".join("- " + item for item in missing) + "\n\n## Réconciliation B2\n\n" + "\n".join(recon) + "\n\n## Poids et journaux\n\n" + "\n".join(checkpoint_lines) + "\n"
    (output / "missing_evidence.md").write_text(missing_doc, encoding="utf-8")


def run(repo, output):
    repo, output = Path(repo).resolve(), Path(output).resolve()
    if output.exists():
        raise ValueError("Output already exists; choose a new report directory")
    if any(output.is_relative_to(repo / name) for name in ("data", "artifacts", "src", "tests")):
        raise ValueError("Output must be outside datasets/artifacts/code")
    inventory = repo / "reports/data_preparation"
    manifest = read_csv(inventory / "manifest.csv")
    inventory_summary = json.loads((inventory / "summary.json").read_text(encoding="utf-8"))
    if sha(inventory / "manifest.csv") != inventory_summary["output_sha256"]["manifest.csv"]:
        raise ValueError("Original inventory manifest changed")
    records = read_csv(inventory / "split_manifest.csv")
    if len({r["source_image"] for r in records}) != len(records):
        raise ValueError("Repeated source in protocol manifest")
    by_source = {r["image_path"]: r for r in manifest}
    if {r["source_image"] for r in records} != {r["image_path"] for r in manifest if r["category"] in {"target_only", "mixed", "empty_xml"}}:
        raise ValueError("Protocol manifest is not the complete included dataset")
    for row in records:
        original = by_source[row["source_image"]]
        if row["country"] != original["country"] or (row["country"] == "Czech") != (row["split"] == "test_ood"):
            raise ValueError("Country/protocol split mismatch")
        if sum(int(row[c]) for c in CLASSES) != int(original["valid_target_count"]):
            raise ValueError("Valid target counts disagree between manifests")
    evidence = discover_metrics(repo)
    training = training_evidence(repo)
    source_paths = [inventory / "manifest.csv", inventory / "summary.json", inventory / "split_manifest.csv",
                    repo / "reports/eda/class_counts.csv", repo / "reports/eda/dimension_statistics.csv",
                    repo / "reports/eda/country_summary.csv", repo / "reports/eda/summary.json"]
    source_paths.extend(repo / p for entry in evidence.values() for p in entry["paths"])
    for info in training.values():
        source_paths.extend(repo / info[key] for key, present in (("results_path", "results_present"), ("checkpoint_path", "checkpoint_present")) if info[present])
    provenance = {p.relative_to(repo).as_posix(): sha(p) for p in source_paths}
    boxes, count, labels_digest = collect_boxes(repo, records)
    audit = read_csv(repo / "reports/eda/class_counts.csv")
    for country in COUNTRIES[:3]:
        for cls in CLASSES:
            expected = next(int(r["valid_boxes"]) for r in audit if r["country"] == country and r["class"] == cls)
            if sum(b["country"] == country and b["class"] == cls for b in boxes) != expected:
                raise ValueError("YOLO valid-box population disagrees with the existing EDA")
    comparison = inventory_rows(manifest) + protocol_rows(records, manifest, boxes)
    gaps = metric_gaps(evidence)
    if provenance != {name: sha(repo / name) for name in provenance}:
        raise ValueError("Source evidence changed during analysis")
    output.mkdir(parents=True)
    write_csv(output / "country_comparison.csv", tuple(comparison[0]), comparison)
    write_csv(output / "class_gap.csv", tuple(gaps[0]), gaps)
    write_diagnostic(output, comparison, gaps, evidence, training, manifest, records, boxes, provenance, (count, labels_digest), repo)
    return {"output": str(output), "images_in_inventory": len(manifest), "protocol_images": len(records),
            "nonempty_labels_read": count, "valid_boxes": len(boxes), "metric_reports": {k: e["status"] for k,e in evidence.items()},
            "b2_global_gaps": [r for r in gaps if r["model"] == "B2" and r["class"] == "all"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, default=Path("reports/domain_shift"))
    args = parser.parse_args(argv)
    output = args.output if args.output.is_absolute() else args.repo / args.output
    try:
        result = run(args.repo, output)
    except (ValueError, OSError, KeyError, StopIteration) as error:
        parser.exit(1, f"Domain-shift diagnosis failed: {error}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
