"""Standalone test-package integrity check and absolute Kaggle YAML creation.

Standard library only. This file is shipped as prepare_kaggle.py. It never
imports Ultralytics, loads weights, evaluates a model or starts training.
"""

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path, PurePosixPath


VERSION = "8.4.211"
CLASSES = ("D00", "D10", "D20", "D40")
SPLITS = ("test_id", "test_ood")
METADATA = ("manifest.csv", "summary.json", "test_id.yaml", "test_ood.yaml",
            "prepare_kaggle.py", "KAGGLE.md")


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def safe_path(root, relative):
    name = PurePosixPath(relative)
    if not relative or name.is_absolute() or ".." in name.parts or "\\" in relative or ":" in relative:
        raise ValueError(f"Non-portable path: {relative}")
    root = Path(root).resolve()
    lexical = root / name
    path = lexical.resolve()
    if not path.is_relative_to(root) or lexical.is_symlink():
        raise ValueError(f"Path/link escapes package policy: {relative}")
    return path


def config(split):
    if split not in SPLITS:
        raise ValueError("Only test_id/test_ood configurations are allowed")
    # 8.4.211 requires these keys, but accepts empty train/val with split='test'.
    return {"train": "", "val": "", "test": f"images/{split}", "names": list(CLASSES)}


def label_counts(text):
    result = dict.fromkeys(CLASSES, 0)
    for line in text.splitlines():
        tokens = line.split()
        if len(tokens) != 5 or tokens[0] not in {"0", "1", "2", "3"}:
            raise ValueError("Invalid YOLO class/line")
        x, y, w, h = map(float, tokens[1:])
        if not all(math.isfinite(v) for v in (x, y, w, h)) or not (
            0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1
        ) or min(x - w / 2, y - h / 2) < -1e-9 or max(x + w / 2, y + h / 2) > 1 + 1e-9:
            raise ValueError("YOLO box outside normalized bounds")
        result[CLASSES[int(tokens[0])]] += 1
    return result


def validate(root, progress=False):
    """Check every manifest entry, metadata, association, digest, class and box."""
    root = Path(root).resolve()
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    if summary["ultralytics_version"] != VERSION or summary["classes"] != list(CLASSES):
        raise ValueError("Unexpected version/classes")
    if set(summary["splits"]) != set(SPLITS):
        raise ValueError("Package must contain exactly the two test splits")
    expected_artifacts = set(METADATA) - {"summary.json"}
    if set(summary["artifact_sha256"]) != expected_artifacts:
        raise ValueError("Metadata digest list incomplete")
    for name, expected in summary["artifact_sha256"].items():
        if digest(safe_path(root, name)) != expected:
            raise ValueError(f"Metadata SHA mismatch: {name}")
    for split in SPLITS:
        if json.loads((root / f"{split}.yaml").read_text(encoding="utf-8")) != config(split):
            raise ValueError("Test YAML configuration changed")
    with (root / "manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    files, sources, groups, hashes = set(), set(), {}, {}
    actual = {split: {"images": 0, "labels": 0, "empty_labels": 0,
                      "countries": Counter(), "instances": Counter()} for split in SPLITS}
    for index, row in enumerate(rows, 1):
        split = row["split"]
        if split not in SPLITS or (row["country"] not in {"India", "Japan"} if split == "test_id" else row["country"] != "Czech"):
            raise ValueError("Country/split contamination")
        if row["source_image"] in sources:
            raise ValueError("Repeated source image")
        sources.add(row["source_image"])
        image = PurePosixPath(row["image_path"])
        label = image.with_suffix(".txt").as_posix().replace("images/", "labels/", 1)
        if len(image.parts) != 3 or image.parts[:2] != ("images", split) or image.suffix.lower() not in {".jpg", ".jpeg", ".png"} or row["label_path"] != label:
            raise ValueError("Invalid image/label association")
        for mapping, key in ((groups, row["group_id"]), (hashes, row["image_sha256"])):
            if key in mapping and mapping[key] != split:
                raise ValueError("Group/exact image identity crosses test domains")
            mapping[key] = split
        for key, hash_key in (("image_path", "image_sha256"), ("label_path", "label_sha256")):
            if row[key] in files:
                raise ValueError("Repeated image/label path")
            files.add(row[key])
            if digest(safe_path(root, row[key])) != row[hash_key]:
                raise ValueError(f"SHA mismatch: {row[key]}")
        counts = label_counts(safe_path(root, label).read_text(encoding="utf-8"))
        if counts != {name: int(row[name]) for name in CLASSES}:
            raise ValueError("Label class counts differ from manifest")
        stats = actual[split]
        stats["images"] += 1
        stats["labels"] += 1
        stats["empty_labels"] += int(not sum(counts.values()))
        stats["countries"][row["country"]] += 1
        stats["instances"].update(counts)
        if progress and index % 1500 == 0:
            print(f"Integrity: {index}/{len(rows)} test image/label pairs", flush=True)
    for split in SPLITS:
        expected = summary["splits"][split]
        if not actual[split]["images"] or actual[split] != expected:
            raise ValueError(f"Split statistics differ from summary: {split}")
    listed = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    if listed != files | set(METADATA):
        raise ValueError("Unexpected or missing package file (train/val/weights forbidden)")
    return {"ok": True, "splits": actual, "images": len(rows), "labels": len(rows),
            "normalized_boxes": sum(sum(s["instances"].values()) for s in actual.values()),
            "train_val_files": 0, "ultralytics_runtime_tested": False}


def prepare(root, working, progress=False):
    """Verify read-only input and write absolute YAMLs outside the package."""
    root, working = Path(root).resolve(), Path(working).resolve()
    if working.is_relative_to(root) or root.is_relative_to(working):
        raise ValueError("Runtime output must be separate from the input package")
    result = validate(root, progress)
    working.mkdir(parents=True, exist_ok=True)
    configs = {}
    for split in SPLITS:
        value = {**config(split), "path": root.as_posix()}
        text = json.dumps(value, sort_keys=True, indent=2) + "\n"
        path = working / f"{split}.yaml"
        if path.exists():
            if path.read_text(encoding="utf-8") != text:
                raise ValueError("Refusing to overwrite a different runtime configuration")
        else:
            with path.open("x", encoding="utf-8", newline="\n") as stream:
                stream.write(text)
        configs[split] = str(path)
    return {**result, "configs": configs, "required_ultralytics_version": VERSION}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--working", type=Path, default=Path("/kaggle/working/roadguard_final_eval"))
    args = parser.parse_args(argv)
    result = prepare(args.root, args.working, progress=True)
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    main()
