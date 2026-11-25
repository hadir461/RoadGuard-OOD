"""Additional report evidence only; no selected subset, labels or dataset export."""

import argparse
from collections import Counter, defaultdict
import hashlib
from io import BytesIO
import json
from pathlib import Path
import platform
import zipfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont, __version__ as pillow_version

from audit_b4 import ARCHIVES, CLASSES, ROOT, attainable, load_csv, parse_xml, sha, write_csv, write_json

HERE = Path(__file__).resolve().parent


def joint_feasibility(rows, scenario, us_quota=1754, india_quota=3964):
    """Sufficient constructive cardinality proof without selecting any images.

    Force every mixed India/US component. Remaining optional components contain
    only one varying country, so two independent bitsets prove joint quotas.
    Retain every Indian positive for C, Japan entirely, China for B/C.
    """
    groups = defaultdict(list)
    for row in rows:
        if row["country"] == "India" and scenario == "B":
            continue
        if row["country"] == "China_MotorBike" and scenario == "A":
            continue
        groups[row["combined_group"]].append(row)
    forced = Counter()
    optional_india, optional_us = [], []
    for members in groups.values():
        count = Counter(r["country"] for r in members)
        is_forced = (count["Japan"] or count["China_MotorBike"]
                     or scenario == "A" and count["India"]
                     or count["India"] and count["United_States"]
                     or any(r["country"] == "India" and sum(r[c] for c in CLASSES) for r in members))
        if is_forced:
            forced.update(count)
        elif count["India"]:
            optional_india.append(count["India"])
        elif count["United_States"]:
            optional_us.append(count["United_States"])
    india_target = 0 if scenario == "B" else (sum(r["country"] == "India" for r in rows) if scenario == "A" else india_quota)
    india_ok = attainable(optional_india, india_target-forced["India"])
    us_ok = attainable(optional_us, us_quota-forced["United_States"])
    return {"scenario": scenario, "feasible_with_complete_combined_components": india_ok and us_ok,
            "forced_country_image_counts": dict(forced), "India_target": india_target, "US_target": us_quota,
            "optional_India_negative_group_count": len(optional_india), "optional_US_group_count": len(optional_us),
            "additional_India_needed": india_target-forced["India"], "additional_US_needed": us_quota-forced["United_States"],
            "independent_remaining_quotas_attainable": {"India": india_ok, "United_States": us_ok},
            "proof_type": "sufficient cardinality proof, no selected member list generated"}


def run(evidence=None):
    evidence = Path(evidence) if evidence else HERE / "evidence"
    result = json.loads((evidence/"results.json").read_text(encoding="utf-8"))
    raw = load_csv(evidence/"image_metadata.csv")
    for row in raw:
        for cls in CLASSES:
            row[cls] = int(row[cls])
    active = [r for r in raw if (r["country"] in {"India", "Japan"} and r["historical_split"] == "train_id")
              or (r["country"] in {"United_States", "China_MotorBike"} and r["eligible_annotation_policy"] == "True" and r["protected_ID_component"] == "False")]
    group_feasibility = {s: joint_feasibility(active, s) for s in "ABC"}
    write_json(evidence/"scenario_group_feasibility.json", group_feasibility)
    outside = []
    for row in raw:
        for cls, count in json.loads(row["unknown_classes"]).items():
            outside.append({"country": row["country"], "image": row["image_path"], "class": cls, "instances": count,
                            "historical_split": row["historical_split"], "category": row["category"]})
    write_csv(evidence/"outside_taxonomy.csv", outside)
    country_classes, cooccurrence = [], []
    for scope in ("raw_annotated_archive_scope", "candidate_pool_scope"):
        for country, stat in result[scope].items():
            for cls in CLASSES:
                country_classes.append({"scope": scope, "country": country, "class": cls,
                    "images": stat["images"], "valid_instances": stat["instances"][cls],
                    "presence_images": stat["presence"][cls], "empty_xml_images": stat["true_empty_xml"]})
            cooccurrence.extend({"scope": scope, "country": country, "pair": pair, "images": count}
                                for pair, count in stat["cooccurrence_image_counts"].items())
    write_csv(evidence/"country_classes.csv", country_classes)
    write_csv(evidence/"cooccurrence.csv", cooccurrence)
    scenario_rows = []
    for scenario, stat in result["scenarios"].items():
        for cls in CLASSES:
            low, high = stat["total_instances_conservative_bounds"][cls]
            scenario_rows.append({"scenario": scenario, "images": stat["images_if_quota_attainable"],
                                 "class": cls, "instance_lower_bound_relaxing_groups": low,
                                 "instance_upper_bound_relaxing_groups": high,
                                 "joint_quota_feasible": group_feasibility[scenario]["feasible_with_complete_combined_components"]})
    write_csv(evidence/"scenario_comparison.csv", scenario_rows)
    # Audit every cross-country US candidate visually, without resolving/removing it.
    pairs = [r for r in load_csv(evidence/"near_duplicate_candidates.csv")
             if r["country_a"] != r["country_b"] and "United_States" in {r["country_a"], r["country_b"]}]
    lookup = {r["image_path"]: r for r in raw}
    font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 18)
    thumbs, links, review_rows = [], [], []
    for index, pair in enumerate(pairs, 1):
        canvas = Image.new("RGB", (1280, 710), "#14202c")
        for side, key in enumerate(("image_a", "image_b")):
            name = pair[key]; row = lookup[name]
            with zipfile.ZipFile(ARCHIVES/(row["country"]+".zip")) as archive:
                data = archive.read(name)
            if hashlib.sha256(data).hexdigest() != row["sha256"]:
                raise ValueError("Cross-pair image SHA changed")
            with Image.open(BytesIO(data)) as image:
                image.load()
                canvas.paste(image.convert("RGB").resize((640,640), Image.Resampling.BILINEAR), (side*640, 0))
            ImageDraw.Draw(canvas).text((side*640+8, 647), PureName(name)+" | "+row["historical_split"], fill="white", font=font)
        ImageDraw.Draw(canvas).text((8, 680), f'Pair {index:02} | dHash distance {pair["hamming_distance"]} | CANDIDATE ONLY, not proof of duplication', fill="white", font=font)
        relative = f"gallery/cross_US_{index:02}.jpg"
        canvas.save(evidence/relative, quality=90)
        thumbs.append(canvas.resize((640,355), Image.Resampling.LANCZOS))
        links.append(f'<h2>Pair {index:02}</h2><a href="{relative}"><img style="width:100%" src="{relative}" alt="India US similarity candidate"></a>')
        review_rows.append({**pair, "image_a_historical_split": lookup[pair["image_a"]]["historical_split"],
                            "image_b_historical_split": lookup[pair["image_b"]]["historical_split"],
                            "gallery_image": relative})
    if thumbs:
        sheet = Image.new("RGB", (1280, ((len(thumbs)+1)//2)*355), "white")
        for i, im in enumerate(thumbs):
            sheet.paste(im, ((i%2)*640, (i//2)*355))
        sheet.save(evidence/"contact_cross_US.jpg", quality=90)
    with (evidence/"similarity_review.html").open("x", encoding="utf-8") as stream:
        stream.write('<!doctype html><html lang="fr"><meta charset="utf-8"><title>B4 — candidats India-US</title><body style="max-width:1280px;margin:auto;font:18px system-ui"><h1>12 candidats dHash India–US</h1><p>Aucune suppression ni décision de duplication automatique. Aucun val/test ID impliqué. Examiner les scènes et conserver les composantes par prudence.</p>'+''.join(links)+'</body></html>')
    write_csv(evidence/"cross_US_review.csv", review_rows)
    exact = json.loads((evidence/"exact_duplicates.json").read_text())
    exact_annotation_comparison = []
    with zipfile.ZipFile(ARCHIVES/"United_States.zip") as archive:
        for group in exact:
            annotations = []
            for image in group["images"]:
                row = lookup[image]
                _, _, objects = parse_xml(archive.read(row["xml_path"]))
                annotations.append(sorted((o["class"], o["xyxy"]) for o in objects))
            exact_annotation_comparison.append({**group, "same_classes_and_coordinates": all(x == annotations[0] for x in annotations),
                                                "annotations": annotations})
    write_json(evidence/"exact_duplicate_annotation_check.json", exact_annotation_comparison)
    training = {}
    for model, source in (("B2", "artifacts/roadguard_B2_fulltrain_artifacts/results.csv"),
                          ("B3", "artifacts/RoadGuard_B3_Final_Results/results.csv")):
        path = ROOT/source
        if sha(path) != result["historical_sources_sha256_before"][source]:
            raise ValueError("Training evidence changed")
        records = [{k.strip(): v.strip() for k, v in r.items()} for r in load_csv(path)]
        best = max(records, key=lambda r: float(r["metrics/mAP50-95(B)"]))
        training[model] = {"epochs": len(records), "best_logged_epoch": int(best["epoch"]),
                           "best_logged_validation_ID_map50_95": float(best["metrics/mAP50-95(B)"]),
                           "elapsed_50_epochs_seconds": float(records[-1]["time"]), "source": source, "sha256": sha(path)}
    training["B3_minus_B2_validation_ID"] = training["B3"]["best_logged_validation_ID_map50_95"] - training["B2"]["best_logged_validation_ID_map50_95"]
    write_json(evidence/"training_validation_evidence.json", training)
    provenance = {"python": platform.python_version(), "Pillow": pillow_version, "numpy": np.__version__,
                  "scripts_sha256": {p.name: sha(p) for p in HERE.glob("*.py")},
                  "Norway_content_reads": 0, "Czech_in_selection_or_similarity_index": False,
                  "test_or_OOD_model_score_reads": False, "dataset_exports_or_splits_created": False,
                  "existing_sources_unchanged": result["source_files_unchanged"]}
    write_json(evidence/"audit_environment.json", provenance)
    print(json.dumps({"joint_group_feasibility": group_feasibility,
                      "exact_duplicate_annotation_comparison": exact_annotation_comparison,
                      "training_evidence": training}, indent=2))


def final_checks(evidence):
    """Feasibility after prospective quarantine; does not filter a real dataset."""
    evidence = Path(evidence)
    exact = json.loads((evidence/"exact_duplicates.json").read_text())
    quarantine = {name for group in exact for name in group["images"]}
    raw = load_csv(evidence/"image_metadata.csv")
    for row in raw:
        for cls in CLASSES:
            row[cls] = int(row[cls])
    active = [r for r in raw if (r["country"] in {"India", "Japan"} and r["historical_split"] == "train_id")
              or (r["country"] in {"United_States", "China_MotorBike"} and r["eligible_annotation_policy"] == "True" and r["protected_ID_component"] == "False")]
    safe = [r for r in active if r["image_path"] not in quarantine]
    us = [r for r in safe if r["country"] == "United_States"]
    from audit_b4 import loose_bounds
    check = {"hypothetical_quarantine_image_count": len(quarantine), "no_files_removed_or_modified": True,
             "US_eligible_images_after_hypothetical_quarantine": len(us),
             "US_instances_after_hypothetical_quarantine": {c: sum(r[c] for r in us) for c in CLASSES},
             "US_1754_bounds_after_hypothetical_quarantine_relaxing_groups": {
                 c: loose_bounds([{**r, "_valid": {x: r[x] for x in CLASSES}} for r in us], 1754, c) for c in CLASSES},
             "scenario_feasibility_after_hypothetical_quarantine": {s: joint_feasibility(safe, s) for s in "ABC"}}
    write_json(evidence/"prospective_quarantine_feasibility.json", check)
    # Display conflicting boxes over identical pixels for human adjudication.
    font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 18)
    with zipfile.ZipFile(ARCHIVES/"United_States.zip") as package:
        lookup = {r["image_path"]: r for r in raw}
        for group in exact:
            canvas = Image.new("RGB", (1280, 710), "#14202c")
            for side, name in enumerate(group["images"]):
                row = lookup[name]
                data = package.read(name)
                if hashlib.sha256(data).hexdigest() != group["sha256"]:
                    raise ValueError("Exact duplicate pixels changed")
                with Image.open(BytesIO(data)) as image:
                    canvas.paste(image.convert("RGB"), (side*640, 0))
                _, _, objects = parse_xml(package.read(row["xml_path"]))
                draw = ImageDraw.Draw(canvas)
                for obj in objects:
                    x1,y1,x2,y2 = obj["xyxy"]
                    color = "#3694ff" if obj["class"] == "D00" else "#ffae38"
                    draw.rectangle((side*640+x1,y1,side*640+x2,y2), outline=color, width=2)
                    draw.text((side*640+x1,y1),obj["class"],fill=color,font=font,stroke_width=1,stroke_fill="black")
                draw.text((side*640+8,647), PureName(name),fill="white",font=font)
            ImageDraw.Draw(canvas).text((8,680),"Identical image SHA; two bounding boxes differ. Human review required, no automatic deletion.",fill="white",font=font)
            canvas.save(evidence/"gallery/exact_US_annotations.jpg", quality=92)
    write_json(evidence/"final_script_provenance.json", {
        "scripts_sha256": {p.name: sha(p) for p in HERE.glob("*.py")},
        "note": "Final scripts; initial audit_environment.json retains its earlier execution snapshot. Numeric archive evidence is preserved.",
        "python": platform.python_version(), "Pillow": pillow_version, "numpy": np.__version__})
    print(json.dumps(check, indent=2))


def PureName(path):
    return path.rsplit("/", 1)[-1]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=HERE/"evidence")
    parser.add_argument("--final-only", action="store_true", help="Complete an existing initial audit without replacing its files")
    args = parser.parse_args()
    if not args.final_only:
        run(args.evidence)
    final_checks(args.evidence)
