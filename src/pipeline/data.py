"""Validate frozen B0 data and prepare independent smoke copies.

Only train/val are read. Images are counted and hashed, never decoded. Positive
dimensions mean normalized YOLO box width/height, not decoded image dimensions.
Individual xywh values must be in [0, 1], with strictly positive width/height.
Derived corners tolerate 1e-6 normalized units for decimal rounding; labels are
never clamped or rewritten. This is a smoke sample, not a scientific split.

Validation report and dataset are separate outputs. Existing outputs are never
overwritten: DVC must manage removal of its own outputs before rerunning stages.
"""

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import random
import re
import shutil
import stat
import sys
import tempfile

import yaml


CLASSES = ("D00", "D10", "D20", "D40")
SOURCE = "data/processed/roadguard_b0_5k"
OUTPUT = "pipeline_runs/smoke"
BOX_EPSILON = 1e-6
REPO_ROOT = Path(__file__).resolve().parents[2]


class DataError(ValueError):
    """Invalid input or unsafe operation; messages use relative paths only."""


@dataclass(frozen=True)
class Config:
    root: Path
    params_path: str
    params_sha256: str
    train_images: int
    val_images: int
    seed: int

    @property
    def source(self):
        return safe_path(self.root, SOURCE)

    @property
    def output(self):
        return safe_path(self.root, OUTPUT)


def _linked(path):
    return path.is_symlink() or path.is_junction()


def safe_path(root, relative):
    """Resolve a portable relative path without traversing links/junctions."""
    if not isinstance(relative, str) or not relative:
        raise DataError("A nonempty relative path is required")
    parts = relative.split("/")
    if (PurePosixPath(relative).is_absolute() or PureWindowsPath(relative).drive
            or any(c in relative for c in '\\:\x00<>"|?*')
            or any(p in {"", ".", ".."} or p.endswith((" ", ".")) for p in parts)):
        raise DataError("Unsafe or nonportable relative path")
    devices = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)),
               *(f"LPT{i}" for i in range(1, 10))}
    if any(p.split(".")[0].upper() in devices for p in parts):
        raise DataError("Reserved Windows path")
    root = Path(root).resolve()
    path = root
    for part in parts:
        path = path / part
        if _linked(path):
            raise DataError("Symlinks and junctions are not accepted")
    if not path.resolve().is_relative_to(root):
        raise DataError("Path escapes its root")
    return path


def _regular(path):
    if _linked(path) or not path.is_file():
        raise DataError("A regular, non-linked input file is required")
    info = path.stat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise DataError("Input files must not be shared hardlinks")
    return info


def _read(path):
    before = _regular(path)
    with path.open("rb") as stream:
        opened = os.fstat(stream.fileno())
        if (opened.st_dev, opened.st_ino) != (before.st_dev, before.st_ino):
            raise DataError("Input changed while opening")
        content = stream.read()
    after = _regular(path)
    if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (
            after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns):
        raise DataError("Input changed while reading")
    return content


def _sha(content):
    return hashlib.sha256(content).hexdigest()


def _yaml(content, description):
    try:
        value = yaml.safe_load(content.decode("utf-8-sig"))
    except (UnicodeError, yaml.YAMLError) as exc:
        raise DataError(f"Invalid YAML: {description}") from exc
    if not isinstance(value, dict):
        raise DataError(f"YAML mapping required: {description}")
    return value


def load_config(params="params.yaml", *, root=None):
    root = Path(root if root is not None else REPO_ROOT).resolve()
    content = _read(safe_path(root, params))
    value = _yaml(content, "params")
    pipeline, data = value.get("pipeline"), value.get("data")
    if not isinstance(pipeline, dict) or set(pipeline) != {
            "profile", "output_dir", "scientific_comparison", "promote_model"}:
        raise DataError("Explicit pipeline parameters are required")
    if pipeline["profile"] != "smoke" or pipeline["output_dir"] != OUTPUT:
        raise DataError("Only the smoke profile and its fixed output are allowed")
    if pipeline["scientific_comparison"] is not False or pipeline["promote_model"] is not False:
        raise DataError("scientific_comparison and promote_model must be false")
    keys = {"source", "train_split", "val_split", "train_images", "val_images", "seed", "classes"}
    if not isinstance(data, dict) or set(data) != keys:
        raise DataError("Explicit data parameters are required; unknown keys are refused")
    if (data["source"] != SOURCE or data["train_split"] != "train"
            or data["val_split"] != "val" or data["classes"] != list(CLASSES)):
        raise DataError("Only frozen B0 train/val and ordered D00 D10 D20 D40 are allowed")
    for key in ("train_images", "val_images"):
        if type(data[key]) is not int or data[key] < 1:
            raise DataError(f"data.{key} must be a positive integer")
    if type(data["seed"]) is not int or not 0 <= data["seed"] < 2**32:
        raise DataError("data.seed must be an integer in [0, 2**32)")
    config = Config(root, params, _sha(content), data["train_images"], data["val_images"], data["seed"])
    config.source  # Check existing ancestors before any reads/writes.
    output = config.output
    if output.exists() and not output.is_dir():
        raise DataError("Smoke output must be a directory")
    if safe_path(root, params).is_relative_to(output):
        raise DataError("Parameters must be independent of pipeline outputs")
    return config


def parameter_provenance(config, sections):
    """Hash only consumed parameter groups; retain full-file hashes separately.

    The full hash still detects edits DURING a process. Across stages, downstream
    parameter edits must not invalidate unchanged data or training inputs.
    """
    content = _read(safe_path(config.root, config.params_path))
    if _sha(content) != config.params_sha256:
        raise DataError("Parameters changed since configuration was loaded")
    document = _yaml(content, "params")
    values = {name: document[name] for name in sections}
    digest = _sha(json.dumps(values, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())
    return {"values": values, "sha256": digest}


def compatible_validation_report(report, expected):
    """Compare all validation evidence except the historical full-YAML hash."""
    if not isinstance(report, dict) or not isinstance(report.get("params_sha256"), str):
        return False
    if not re.fullmatch(r"[0-9a-f]{64}", report["params_sha256"]):
        return False
    actual = {k: v for k, v in report.items() if k != "params_sha256"}
    wanted = {k: v for k, v in expected.items() if k != "params_sha256"}
    try:
        return json.dumps(actual, sort_keys=True, allow_nan=False) == json.dumps(wanted, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError):
        return False


def label_counts(content, relative):
    counts = [0] * 4
    try:
        lines = content.decode("utf-8-sig").splitlines()
    except UnicodeError as exc:
        raise DataError(f"Invalid UTF-8 label: {relative}") from exc
    for number, line in enumerate(lines, 1):
        tokens = line.split()
        if not tokens:
            continue
        where = f"{relative}:{number}"
        if len(tokens) != 5:
            raise DataError(f"Five YOLO values required: {where}")
        if tokens[0] not in {"0", "1", "2", "3"}:
            raise DataError(f"Invalid integer class ID: {where}")
        try:
            x, y, width, height = map(float, tokens[1:])
        except ValueError as exc:
            raise DataError(f"Invalid YOLO coordinates: {where}") from exc
        values = (x, y, width, height)
        if not all(math.isfinite(v) and 0 <= v <= 1 for v in values):
            raise DataError(f"Non-finite or non-normalized coordinates: {where}")
        if width <= 0 or height <= 0:
            raise DataError(f"Positive box dimensions required: {where}")
        corners = (x - width / 2, x + width / 2, y - height / 2, y + height / 2)
        if not all(-BOX_EPSILON <= v <= 1 + BOX_EPSILON for v in corners):
            raise DataError(f"Box corners outside image bounds: {where}")
        counts[int(tokens[0])] += 1
    return counts


def _files(base, relative, extensions):
    folder = safe_path(base, relative)
    if not folder.is_dir():
        raise DataError(f"Missing directory: {relative}")
    def unreadable_directory(error):
        raise DataError(f"Unable to enumerate input directory: {relative}") from error

    result = {}
    for current, dirs, files in os.walk(folder, followlinks=False, onerror=unreadable_directory):
        dirs.sort()
        for name in dirs:
            child = Path(current) / name
            safe_path(base, child.relative_to(base).as_posix())
        for name in sorted(files):
            path = Path(current) / name
            rel = path.relative_to(base).as_posix()
            safe_path(base, rel)
            _regular(path)
            if path.suffix.lower() not in extensions:
                raise DataError(f"Unexpected input file: {rel}")
            key = path.stem.casefold()
            if key in result:
                raise DataError(f"Ambiguous filename stem: {relative}/{path.stem}")
            result[key] = rel
    return result


def inspect_dataset(base):
    """Inspect only data.yaml and the two permitted image/label partitions."""
    base = Path(base)
    yaml_bytes = _read(safe_path(base, "data.yaml"))
    metadata = _yaml(yaml_bytes, "data.yaml")
    names = metadata.get("names")
    if isinstance(names, dict):
        if len(names) != 4 or any(type(k) is not int for k in names) or set(names) != set(range(4)):
            raise DataError("data.yaml class IDs must be 0, 1, 2, 3")
        names = [names[i] for i in range(4)]
    if (names != list(CLASSES) or metadata.get("train") != "images/train"
            or metadata.get("val") != "images/val"
            or set(metadata) - {"names", "train", "val", "path", "nc"}
            or metadata.get("path", ".") != "."
            or ("nc" in metadata and (type(metadata["nc"]) is not int or metadata["nc"] != 4))):
        raise DataError("Invalid four-class train/val data.yaml contract")
    splits = {}
    for split in ("train", "val"):
        images = _files(base, f"images/{split}", {".jpg", ".jpeg", ".png"})
        labels = _files(base, f"labels/{split}", {".txt"})
        missing_labels = sorted(set(images) - set(labels))
        missing_images = sorted(set(labels) - set(images))
        if missing_labels or missing_images:
            raise DataError(f"Unpaired {split}: missing labels={missing_labels}; missing images={missing_images}")
        records = []
        for key in sorted(images):
            image, label = images[key], labels[key]
            image_suffix = PurePosixPath(image).relative_to(f"images/{split}").with_suffix(".txt")
            label_suffix = PurePosixPath(label).relative_to(f"labels/{split}")
            if image_suffix != label_suffix:
                raise DataError(f"Ambiguous case or directory pairing: {image}")
            pixels, annotations = _read(safe_path(base, image)), _read(safe_path(base, label))
            if not pixels:
                raise DataError(f"Zero-byte image: {image}")
            records.append({"image": image, "label": label, "image_bytes": len(pixels),
                            "label_bytes": len(annotations), "image_sha256": _sha(pixels),
                            "label_sha256": _sha(annotations), "class_counts": label_counts(annotations, label)})
        splits[split] = sorted(records, key=lambda r: r["image"])
    train_names = {PurePosixPath(r["image"]).stem.casefold() for r in splits["train"]}
    val_names = {PurePosixPath(r["image"]).stem.casefold() for r in splits["val"]}
    common = sorted(train_names & val_names)
    if common:
        raise DataError(f"Common train/val filenames: {common}")
    return splits, _sha(yaml_bytes)


def statistics(records):
    return {"images": len(records), "labels": len(records),
            "empty_labels": sum(not any(r["class_counts"]) for r in records),
            "objects": sum(sum(r["class_counts"]) for r in records),
            "per_class": {name: {"instances": sum(r["class_counts"][i] for r in records),
                                 "images": sum(r["class_counts"][i] > 0 for r in records)}
                          for i, name in enumerate(CLASSES)}}


def select_records(records, count, seed):
    """Exact four-bit class cover, then seeded filling; never switch partitions.

    Sixteen DP states find a minimal-size class-cover witness. This avoids a
    greedy false failure when coverage needs fewer images than four. Ties follow
    a seeded shuffle of sorted paths. The result is not an unbiased sample.
    """
    if count > len(records):
        raise DataError("Requested image count exceeds the source split")
    order = sorted(records, key=lambda r: r["image"])
    random.Random(seed).shuffle(order)
    witnesses = {0: ()}
    for index, row in enumerate(order):
        mask = sum(1 << i for i, n in enumerate(row["class_counts"]) if n)
        for covered, chosen in list(witnesses.items()):
            combined = covered | mask
            candidate = chosen + (index,)
            if len(candidate) <= count and (combined not in witnesses or len(candidate) < len(witnesses[combined])):
                witnesses[combined] = candidate
    if 15 not in witnesses:
        raise DataError("Four-class coverage impossible at the requested image count")
    selected = set(witnesses[15])
    for index in range(len(order)):
        if len(selected) == count:
            break
        selected.add(index)
    return sorted((order[i] for i in selected), key=lambda r: r["image"])


def build_validation(config):
    if _sha(_read(safe_path(config.root, config.params_path))) != config.params_sha256:
        raise DataError("Parameters changed since configuration was loaded")
    records, yaml_sha = inspect_dataset(config.source)
    selected = {split: select_records(records[split], count, config.seed)
                for split, count in (("train", config.train_images), ("val", config.val_images))}
    describe = lambda groups: {**{s: statistics(rr) for s, rr in groups.items()},
                               "total": statistics(groups["train"] + groups["val"])}
    return {"schema_version": 1, "profile": "smoke", "params_file": config.params_path,
            "params_sha256": config.params_sha256,
            "parameters": parameter_provenance(config, ("pipeline", "data")),
            "configuration": {"source": SOURCE, "output_dir": OUTPUT, "seed": config.seed,
                              "train_images": config.train_images, "val_images": config.val_images,
                              "classes": list(CLASSES), "scientific_comparison": False, "promote_model": False},
            "checks": {"image_decoding_performed": False, "positive_dimensions": "normalized box width/height",
                       "coordinate_range": "finite xywh in [0,1]; width/height > 0",
                       "corner_rounding_tolerance": BOX_EPSILON, "labels_modified_or_clamped": False,
                       "common_train_val_names": [], "near_duplicates_checked": False},
            "selection_method": "Per-split local Random(seed), sorted paths, minimal four-class cover then fill; smoke only",
            "paths_relative_to": "source dataset root", "source_data_yaml_sha256": yaml_sha,
            "source": describe(records), "source_inventory": records,
            "selection": describe(selected), "selected_files": selected}


def validate(config, *, check_only=False):
    report_path = safe_path(config.root, OUTPUT + "/data_validation.json")
    if not check_only and report_path.exists():
        raise DataError("Refusing to overwrite data_validation.json")
    report = build_validation(config)
    if not check_only:
        config.output.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
        created = False
        try:
            with report_path.open("x", encoding="utf-8", newline="\n") as stream:
                created = True
                stream.write(payload)
        except OSError as exc:
            if created:
                report_path.unlink()
            raise DataError("Unable to create validation report without overwriting") from exc
    return report


def _remove_temporary(path, output):
    """Delete only the private temp directory we created, never source/manual data."""
    if path.exists():
        if (_linked(path) or path.resolve().parent != output.resolve()
                or not path.name.startswith(".dataset-")):
            raise DataError("Unsafe temporary cleanup refused")
        shutil.rmtree(path)


def prepare(config):
    output, source = config.output, config.source
    destination = safe_path(config.root, OUTPUT + "/dataset")
    if destination.exists():
        raise DataError("Refusing to overwrite an existing dataset")
    report_path = safe_path(config.root, OUTPUT + "/data_validation.json")
    try:
        report = json.loads(_read(report_path).decode("utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise DataError("A readable validation report is required before preparation") from exc
    expected = build_validation(config)
    if not compatible_validation_report(report, expected):
        raise DataError("Obsolete or inconsistent validation report; validate again")
    temporary = Path(tempfile.mkdtemp(prefix=".dataset-", dir=output))
    try:
        for split in ("train", "val"):
            for kind in ("images", "labels"):
                (temporary / kind / split).mkdir(parents=True)
            for row in expected["selected_files"][split]:
                for key in ("image", "label"):
                    original = safe_path(source, row[key])
                    _regular(original)
                    copied = safe_path(temporary, row[key])
                    copied.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(original, copied, follow_symlinks=False)
                    _regular(copied)
                    if (os.path.samefile(original, copied)
                            or _sha(_read(copied)) != row[key + "_sha256"]
                            or _sha(_read(original)) != row[key + "_sha256"]):
                        raise DataError("Copy/source integrity mismatch")
        (temporary / "data.yaml").write_text(yaml.safe_dump(
            {"names": list(CLASSES), "train": "images/train", "val": "images/val"},
            sort_keys=False, allow_unicode=True), encoding="utf-8")
        copied_records, _ = inspect_dataset(temporary)
        if copied_records != expected["selected_files"]:
            raise DataError("Prepared dataset differs from the validated selection")
        if destination.exists() or _linked(destination):
            raise DataError("Dataset destination appeared during preparation")
        # Windows rename refuses an existing destination. Never use replace().
        os.rename(temporary, destination)
    except OSError as exc:
        raise DataError("Preparation failed; private temporary dataset will be removed") from exc
    finally:
        _remove_temporary(temporary, output)
    return {"dataset": OUTPUT + "/dataset", "selection": expected["selection"], "seed": config.seed}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("validate", "prepare"))
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "prepare" and args.check_only:
        parser.error("--check-only applies only to validate")
    try:
        config = load_config(args.params)
        if args.command == "validate":
            report = validate(config, check_only=args.check_only)
            result = {"status": "valid", "check_only": args.check_only,
                      "source": report["source"], "selection": report["selection"],
                      "seed": config.seed, "image_decoding_performed": False}
        else:
            result = prepare(config)
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    except (DataError, OSError) as exc:
        message = str(exc) if isinstance(exc, DataError) else "Unable to access required pipeline files"
        print(f"Data validation error: {message}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
