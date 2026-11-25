"""Standalone standard-library B3 input verifier. Never loads a model."""

from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path, PurePosixPath


PREFIX = "roadguard_b3_china_no_repair_v1"
PRETRAINED_SHA = "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1"
CLASSES = ("D00", "D10", "D20", "D40")
CONFIG = {"names": list(CLASSES), "train": "images/train", "val": "images/val"}
COUNTS = {"train_id": 14427, "val_id": 1583}
COUNTRIES = {"train_id": {"India": 5718, "Japan": 6955, "China_MotorBike": 1754},
             "val_id": {"India": 713, "Japan": 870}}
META = {"manifest.csv", "data.yaml", "b3_train_args.json", "provenance.json", "KAGGLE.md", "verify_inputs.py"}


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def safe_name(name):
    p = PurePosixPath(name)
    if not name or not p.parts or p.is_absolute() or p.as_posix() != name or any(x in {".", ".."} for x in p.parts) or "\\" in name or ":" in name or any(ord(c) < 32 for c in name):
        raise ValueError(f"Unsafe/nonportable path: {name}")
    return name


def label_counts(text):
    counts = dict.fromkeys(CLASSES, 0)
    for line in text.splitlines():
        tokens = line.split()
        if len(tokens) != 5 or tokens[0] not in {"0", "1", "2", "3"}:
            raise ValueError("Invalid YOLO class/line")
        x, y, w, h = map(float, tokens[1:])
        if not all(math.isfinite(v) for v in (x, y, w, h)) or not (
            0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1
        ) or min(x-w/2, y-h/2) < -1e-9 or max(x+w/2, y+h/2) > 1+1e-9:
            raise ValueError("Invalid normalized YOLO coordinates")
        counts[CLASSES[int(tokens[0])]] += 1
    return counts


def verify_dataset(root):
    """Check attached inputs, without installing Ultralytics or changing them."""
    root = Path(root).resolve()
    provenance = json.loads((root/"provenance.json").read_text(encoding="utf-8"))
    if provenance["schema"] != "roadguard_B3_kaggle_package_v1":
        raise ValueError("Unexpected package schema")
    metadata = provenance["metadata_sha256"]
    if set(metadata) != META - {"provenance.json"}:
        raise ValueError("Unexpected package metadata")
    for name, expected in metadata.items():
        if digest(root/safe_name(name)) != expected:
            raise ValueError(f"Metadata SHA mismatch: {name}")
    if json.loads((root/"data.yaml").read_text(encoding="utf-8")) != CONFIG:
        raise ValueError("Class mapping or relative YAML differs")
    with (root/"manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
        records = list(csv.DictReader(stream))
    observed = Counter(r["split"] for r in records)
    if dict(observed) != COUNTS:
        raise ValueError("Frozen train/validation counts differ")
    countries = {s: dict(Counter(r["country"] for r in records if r["split"] == s)) for s in COUNTS}
    if countries != COUNTRIES:
        raise ValueError("Frozen country counts differ (Czech/test forbidden)")
    files, folded, groups, hashes = set(), set(), {}, {}
    instances = {s: dict.fromkeys(CLASSES, 0) for s in COUNTS}
    for index, row in enumerate(records, 1):
        folder = {"train_id": "train", "val_id": "val"}[row["split"]]
        image = PurePosixPath(safe_name(row["image_path"]))
        expected_label = image.with_suffix(".txt").as_posix().replace("images/", "labels/", 1)
        if len(image.parts) != 3 or image.parts[:2] != ("images", folder) or row["label_path"] != expected_label:
            raise ValueError("Image/label association or split differs")
        if row["country"] == "China_MotorBike" and (row["category"] != "target_only" or row["split"] != "train_id"):
            raise ValueError("Repair/negative/validation China entry forbidden")
        for key, sha_key in (("image_path", "image_sha256"), ("label_path", "label_sha256")):
            name = safe_name(row[key])
            if name.casefold() in folded or (root/name).is_symlink():
                raise ValueError("Duplicate/case-colliding path or symbolic link")
            files.add(name); folded.add(name.casefold())
            if digest(root/name) != row[sha_key]:
                raise ValueError(f"Asset SHA mismatch: {name}")
        counts = label_counts((root/row["label_path"]).read_text(encoding="utf-8"))
        if counts != {c: int(row[c]) for c in CLASSES}:
            raise ValueError("Label class counts differ from manifest")
        if row["country"] == "China_MotorBike" and not sum(counts.values()):
            raise ValueError("Chinese negative forbidden")
        for c, n in counts.items():
            instances[row["split"]][c] += n
        for mapping, key in ((groups, row["group_id"]), (hashes, row["image_sha256"])):
            if key in mapping and mapping[key] != row["split"]:
                raise ValueError("Group/exact image crosses train/validation")
            mapping[key] = row["split"]
        if index % 4000 == 0:
            print(f"Kaggle input SHA/labels: {index}/{len(records)}", flush=True)
    actual = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    if actual != files | META:
        raise ValueError("Unexpected/missing input file, including test/checkpoint/secret")
    return {"images": dict(observed), "labels": dict(observed), "countries": countries,
            "instances": instances, "files": len(actual), "training_executed": False}


def verify_pretrained(path):
    path = Path(path)
    if path.name != "yolo11n.pt" or digest(path) != PRETRAINED_SHA:
        raise ValueError("Expected separate official B3 yolo11n.pt, never B2 best.pt")
    return {"path": str(path.resolve()), "sha256": PRETRAINED_SHA,
            "historical_B2_byte_identity": "not independently verified"}


def runtime_yaml(root, destination):
    """Write only a runtime configuration, outside the read-only input folder."""
    root, destination = Path(root).resolve(), Path(destination).resolve()
    if destination.is_relative_to(root):
        raise ValueError("Runtime YAML must be outside dataset inputs")
    content = json.dumps({**CONFIG, "path": root.as_posix()}, indent=2)+"\n"
    if destination.exists():
        if destination.read_text(encoding="utf-8") != content:
            raise ValueError("Refusing to overwrite a different runtime YAML")
    else:
        with destination.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(content)
    return str(destination)
