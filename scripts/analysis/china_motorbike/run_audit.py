"""Read-only TRAIN source audit; write derived outputs to the audit report directory.

Reuse the project audit, manifest, dHash, components, geometry and GT renderer.
Never convert labels, assign splits, train, load checkpoints or infer models.
Relocated raw files must already exist and be byte-identical to archive members.
"""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path, PurePosixPath
import random
import shutil
import sys
import xml.etree.ElementTree as ET
import zipfile

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from PIL import Image, ImageDraw, ImageFont
from src.data import audit as audit_module
from src.data.build_manifest import collect_manifest, near_pairs, write_csv, MANIFEST_FIELDS, NEAR_FIELDS
from src.data.prepare_yolo import inside, read_csv, sha, similarity_components
from src.analysis.domain_shift import geometry, quantile
from src.analysis import visual_review

WORK = REPO / "reports/audit/china_motorbike_audit_01"
ARCHIVE = Path(r"C:\RoadGuard-Datasets\RDD2022_released_through_CRDDC2022\RDD2022\China_MotorBike.zip")
ROOT = REPO / "data/raw/RDD2022"
SOURCE = ROOT / "China_MotorBike"
CLASSES = audit_module.CLASSES


def save(name, value):
    (WORK / name).write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2)+"\n", encoding="utf-8")


def main():
    if any((WORK / name).exists() for name in ("results.json", "manifest_China_MotorBike.csv", "audit/summary.json")):
        raise FileExistsError(f"Historical audit outputs already exist; refusing to overwrite {WORK}")
    archive_sha = sha(ARCHIVE)
    protected = {p.relative_to(REPO).as_posix(): sha(p)
                 for base in (REPO / "reports/domain_shift", REPO / "reports/experiments", REPO / "reports/data_preparation")
                 for p in base.rglob("*") if p.is_file() and "__pycache__" not in p.parts}
    for name in ("artifacts/roadguard_B2_fulltrain_artifacts/weights/best.pt", "artifacts/roadguard_B2_fulltrain_artifacts/args.yaml"):
        protected[name] = sha(REPO / name)
    baseline = WORK / "protected_inputs_sha256.json"
    if baseline.exists():
        assert all(sha(REPO / k) == v for k, v in json.loads(baseline.read_text()).items())
    else:
        save(baseline.name, protected)
    with zipfile.ZipFile(ARCHIVE) as z:
        infos = z.infolist()
        names = [i.filename for i in infos]
        assert len(names) == len(set(names)) == len({n.casefold() for n in names})
        assert z.testzip() is None
        archive_stats = {"path": str(ARCHIVE), "bytes": ARCHIVE.stat().st_size, "sha256": archive_sha,
                         "crc_ok": True, "entries": len(infos), "uncompressed_bytes": sum(i.file_size for i in infos)}
        for split in ("train", "test"):
            chosen = [i for i in infos if split in PurePosixPath(i.filename).parts and not i.is_dir()]
            archive_stats[split] = {"files": len(chosen), "extensions": dict(Counter(PurePosixPath(i.filename).suffix.lower() for i in chosen)),
                                    "uncompressed_bytes": sum(i.file_size for i in chosen)}
        for info in infos:
            p = PurePosixPath(info.filename)
            assert not p.is_absolute() and ".." not in p.parts and "\\" not in info.filename and ":" not in info.filename
            assert (info.external_attr >> 16) & 0o170000 != 0o120000
            assert not info.flag_bits & 1
            if info.is_dir() or p.parts[:2] != ("China_MotorBike", "train"):
                continue
            destination = inside(ROOT, info.filename)
            data = z.read(info)
            if destination.exists():
                assert destination.read_bytes() == data
            else:
                raise FileNotFoundError(f"Relocated raw source is missing (read-only): {destination}")
        assert not (ROOT / "China_MotorBike/test").exists()
    print("Archive CRC/SHA checked; relocated train-only source verified", flush=True)
    # The production country registry is intentionally frozen to the original
    # three domains. Register an audit context only in this isolated process.
    previous = dict(audit_module.COUNTRIES)
    try:
        audit_module.COUNTRIES["china_motorbike"] = "China_MotorBike"
        audited = audit_module.audit([SOURCE], convention="rdd2022", verify_images=True, progress=True)
        audit_module.write_reports(audited, WORK / "audit")
        china, manifest_summary = collect_manifest(SOURCE, progress=True)
        # Keep historical paths relative to RDD2022 while scanning China only.
        for row in china:
            for key in ("image_path", "xml_path"):
                if row[key]:
                    row[key] = f"{SOURCE.name}/{row[key]}"
    finally:
        audit_module.COUNTRIES.clear()
        audit_module.COUNTRIES.update(previous)
    write_csv(WORK / "manifest_China_MotorBike.csv", MANIFEST_FIELDS, china)
    save("manifest_summary.json", manifest_summary)
    print("Existing audit and manifest completed", flush=True)
    geometry_samples = defaultdict(lambda: defaultdict(list))
    resolution, truncation, difficulties = Counter(), Counter(), Counter()
    box_evidence = Counter()
    all_boxes, examples = {}, {}
    for row in china:
        if row["xml_status"] != "parsed":
            continue
        path = inside(ROOT, row["xml_path"])
        tree = ET.parse(path).getroot()
        size = audit_module.dimensions(tree)
        boxes = []
        if not size:
            continue
        resolution[f"{row['width']}x{row['height']}"] += 1
        for index, obj in enumerate(tree.findall("object")):
            name = obj.findtext("name", "").strip()
            coordinates = audit_module.coordinates(obj)
            truncation[obj.findtext("truncated", "missing")] += 1
            difficulties[obj.findtext("difficult", "missing")] += 1
            if coordinates:
                x0, y0, x1, y1 = coordinates
                box_evidence["xmin_or_ymin_zero"] += int(x0 == 0 or y0 == 0)
                box_evidence["xmin_or_ymin_one"] += int(x0 == 1 or y0 == 1)
                box_evidence["xmax_or_ymax_at_dimension"] += int(x1 == size[0] or y1 == size[1])
                box_evidence["equal_edges"] += int(x0 == x1 or y0 == y1)
            error = audit_module.box_error(tree, obj, "rdd2022")
            if error:
                continue
            g = geometry((x1-x0)/size[0], (y1-y0)/size[1], (x0+x1)/(2*size[0]), (y0+y1)/(2*size[1]))
            for group in ("all", name):
                for metric, value in g.items():
                    geometry_samples[group][metric].append(value)
            boxes.append({"class": name, "x": (x0+x1)/(2*size[0]), "y": (y0+y1)/(2*size[1]),
                          "w": (x1-x0)/size[0], "h": (y1-y0)/size[1]})
            if name not in examples:
                examples[name] = {"xml": row["xml_path"], "size": list(size), "xyxy": list(coordinates)}
        all_boxes[row["image_path"]] = boxes
    geometry_stats = {}
    for group, metrics in geometry_samples.items():
        geometry_stats[group] = {k: {"count": len(v), "min": min(v), "p10": quantile(v, .1), "p50": quantile(v, .5),
                                    "p90": quantile(v, .9), "max": max(v), "sum": sum(v)} for k, v in metrics.items()}
    # Only archived ID metadata is read; no ID dataset is rebuilt/decoded and
    # Czech rows are excluded before similarity indexing or component analysis.
    inventory = REPO / "reports/data_preparation/manifest.csv"
    certified = json.loads((REPO / "reports/data_preparation/yolo_preparation_summary.json").read_text())
    assert sha(inventory) == certified["input_sha256"]["manifest.csv"]
    id_rows = [r for r in read_csv(inventory) if r["country"] in {"India", "Japan"}]
    combined = id_rows + china
    assert len({r["image_path"] for r in combined}) == len(combined)
    hash_groups = defaultdict(list)
    for r in combined:
        if r["sha256"]:
            hash_groups[r["sha256"]].append(r)
    exact = [g for g in hash_groups.values() if len(g) > 1 and any(r["country"] == "China_MotorBike" for r in g)]
    exact_members = [{"sha256": digest, "country": r["country"], "image_path": r["image_path"]}
                     for digest, group in hash_groups.items() if group in exact for r in group]
    write_csv(WORK / "exact_duplicates_with_China.csv", ("sha256", "country", "image_path"), exact_members)
    stats = {}
    pairs = list(near_pairs(combined, threshold=4, stats=stats, progress=True))
    china_pairs = [p for p in pairs if "China_MotorBike" in (p["country_a"], p["country_b"])]
    write_csv(WORK / "near_duplicate_candidates_with_China.csv", NEAR_FIELDS, china_pairs)
    groups, _ = similarity_components(combined, pairs, 4)
    splits = {r["source_image"]: r["split"] for r in read_csv(REPO / "reports/data_preparation/split_manifest.csv")
              if r["country"] in {"India", "Japan"}}
    china_paths = {r["image_path"] for r in china}
    risky = set()
    group_rows = []
    for gid, members in groups.items():
        new = [p for p in members if p in china_paths]
        if not new:
            continue
        linked_splits = sorted({splits[p] for p in members if p in splits})
        unsafe = bool({"val_id", "test_id"}.intersection(linked_splits))
        if unsafe:
            risky.update(new)
        group_rows.append({"component": gid, "china_images": len(new), "total_images": len(members),
                           "linked_ID_splits": json.dumps(linked_splits), "quarantine_if_B3": unsafe,
                           "members": json.dumps(members)})
    write_csv(WORK / "similarity_components_China.csv", tuple(group_rows[0]), group_rows)
    categories = Counter(r["category"] for r in china)
    eligible = [r for r in china if r["xml_status"] == "parsed" and r["category"] in {"target_only", "mixed", "empty_xml"}
                and not json.loads(r["issues"]) and r["image_path"] not in risky]
    # An independent check that archive bytes, extracted bytes and manifest
    # hashes agree, including XML. Does not re-encode or repair an image.
    with zipfile.ZipFile(ARCHIVE) as z:
        for row in china:
            for path_key, hash_key in (("image_path", "sha256"), ("xml_path", "xml_sha256")):
                if row[path_key]:
                    assert hashlib.sha256(z.read(row[path_key])).hexdigest() == row[hash_key] == sha(inside(ROOT, row[path_key]))
    assert sha(ARCHIVE) == archive_sha
    assert all(sha(REPO / k) == v for k, v in protected.items())
    result = {"archive": archive_stats, "audit": {k: audited[k] for k in ("image_count", "xml_count", "object_count", "empty_xml_count", "matched_pair_count",
              "missing_image_count", "missing_annotation_count", "ambiguous_association_count", "instances_per_class", "valid_boxes_per_class", "unknown_class_counts",
              "invalid_box_count", "anomaly_counts", "image_verification", "coordinate_evidence")},
              "resolutions": dict(resolution), "categories": dict(categories), "geometry": geometry_stats,
              "truncated_values": dict(truncation), "difficult_values": dict(difficulties), "box_evidence": dict(box_evidence), "annotation_examples": examples,
              "sequence_metadata": manifest_summary["sequence_metadata"], "manifest_issue_counts": manifest_summary["issue_counts"],
              "exact_groups_involving_China": len(exact), "exact_groups_cross_ID": sum(any(r["country"] != "China_MotorBike" for r in g) for g in exact),
              "exact_groups_internal_China": sum(all(r["country"] == "China_MotorBike" for r in g) for g in exact),
              "perceptual_index": stats, "near_pairs_involving_China": len(china_pairs),
              "near_pairs_internal_China": sum(p["country_a"] == p["country_b"] for p in china_pairs),
              "near_pairs_cross_ID": sum(p["country_a"] != p["country_b"] for p in china_pairs),
              "near_pair_distances": dict(Counter(p["hamming_distance"] for p in china_pairs)),
              "non_singleton_components_with_China": sum(r["total_images"] > 1 for r in group_rows),
              "largest_China_component": max(r["china_images"] for r in group_rows),
              "China_linked_to_protected_ID": len(risky), "eligible_before_manual_review_and_internal_dedup": len(eligible),
              "eligible_target_instances": {c: sum(r[c] for r in eligible) for c in CLASSES},
              "eligible_ignored_non_target_objects": sum(r["non_target_count"] for r in eligible),
              "ID_reference_images": len(id_rows), "ID_images_redecoded": 0, "Czech_in_comparison": False,
              "protected_sources_preserved": True, "archive_preserved": True, "inference_executed": False,
              "work_disk_bytes": sum(p.stat().st_size for p in SOURCE.rglob("*") if p.is_file())}
    save("results.json", result)
    print(json.dumps({k: v for k, v in result.items() if k not in {"geometry", "annotation_examples", "perceptual_index", "audit", "sequence_metadata"}}, indent=2), flush=True)
    print("AUDIT", json.dumps(result["audit"], ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()
