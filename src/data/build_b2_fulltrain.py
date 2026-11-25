"""Package all approved ID train/val files, without reading any test assets/results.

Reuse B0 file/label checks and ID-only reference statistics. No resampling,
new splits, label conversion, model loading, training or dependency install.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import shutil
import zipfile

from PIL import Image

from .build_b0_subset import CONFIG, describe, verify_files
from .build_manifest import write_csv
from .prepare_yolo import inside, read_csv, sha, write_json


PREFIX = "roadguard_b2_fulltrain"
EXPECTED = {"train_id": 12673, "val_id": 1583}
REQUIRED_ARGS = {"model": "yolo11n.pt", "pretrained": True, "imgsz": 640, "batch": 16,
                 "epochs": 50, "optimizer": "AdamW", "lr0": 0.001, "seed": 42,
                 "patience": 10, "hsv_v": 0.40, "resume": False}
TRANSPORT_KEYS = {"data", "project", "name", "save_dir"}
META = ("data.yaml", "b2_train_args.json", "b0_reference_args.yaml", "manifest.csv",
        "class_statistics.csv", "summary.json", "KAGGLE.md")


def read_b0_args(path):
    """Read only the flat scalar YAML emitted in this project's B0 args.yaml.

    Deliberately not a general YAML parser: reject duplicate keys, containers,
    multiline values, tags, anchors and quoted non-JSON strings.
    """
    result = {}
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        key, separator, value = line.partition(":")
        value = value.strip()
        if not separator or not re.fullmatch(r"[a-z][a-z0-9_]*", key) or key in result or not value:
            raise ValueError("B0 reference must contain unique flat scalar arguments")
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            if value.startswith(("[", "{", "'", '"', "|", ">", "!", "&", "*")) or " #" in value:
                raise ValueError("Unsupported B0 YAML scalar") from None
            parsed = value
        if isinstance(parsed, (list, dict)):
            raise ValueError("B0 reference containers are unsupported")
        result[key] = parsed
    if not result:
        raise ValueError("Empty B0 reference")
    for key, value in REQUIRED_ARGS.items():
        if result.get(key) != value:
            raise ValueError(f"B0 reference differs from the requested fixed protocol: {key}")
    return result


def training_args(reference):
    result = {k: v for k, v in reference.items() if k != "save_dir"}
    result.update(data="data.yaml", project="roadguard_runs", name="B2_fulltrain_yolo11n_seed42")
    return result


def load_id_records(inventory, b0_summary, expected=None):
    """Read train_id.csv/val_id.csv only, locked by the earlier B0 ID report."""
    inventory = Path(inventory).resolve()
    baseline = json.loads(Path(b0_summary).read_text(encoding="utf-8"))
    expected = EXPECTED if expected is None else expected
    if not baseline.get("verification", {}).get("ok"):
        raise ValueError("The B0 reference has no completed validation")
    rows = []
    for split, key in (("train_id", "full_train"), ("val_id", "validation_id")):
        path = inventory / f"{split}.csv"
        if sha(path) != baseline["input_report_sha256"][path.name]:
            raise ValueError(f"Approved ID manifest changed: {path.name}")
        subset = read_csv(path)
        if len(subset) != expected[split] or any(r["split"] != split or r["country"] not in {"India", "Japan"} for r in subset):
            raise ValueError("ID manifest cardinality/country/split mismatch")
        stats = describe(subset)
        if any(stats[k] != baseline[key][k] for k in stats):
            raise ValueError("Full ID statistics disagree with the frozen B0 reference")
        rows.extend(subset)
    if len({r["source_image"] for r in rows}) != len(rows):
        raise ValueError("Source image overlap between ID splits")
    groups, hashes = {}, {}
    for row in rows:
        for mapping, key in ((groups, row["group_id"]), (hashes, row["image_sha256"])):
            if key in mapping and mapping[key] != row["split"]:
                raise ValueError("Group/image identity crosses train and validation")
            mapping[key] = row["split"]
    return sorted(rows, key=lambda r: (r["split"], r["image_path"]))


def input_digests(inventory, b0_summary, b0_args):
    return {"train_id.csv": sha(Path(inventory) / "train_id.csv"),
            "val_id.csv": sha(Path(inventory) / "val_id.csv"),
            "b0_summary": sha(b0_summary), "b0_args": sha(b0_args)}


def decode_copies(output, rows):
    for index, row in enumerate(rows, 1):
        with Image.open(inside(output, row["image_path"])) as image:
            image.load()  # no EXIF transpose, save, repair or re-encoding
            if min(image.size) <= 0:
                raise ValueError("Invalid decoded image dimensions")
        if index % 3000 == 0:
            print(f"Pillow decoded: {index}/{len(rows)} copied images", flush=True)
    return len(rows)


def instructions():
    return '''# B2 Full Train — préparation Kaggle, sans lancement

Importer roadguard_b2_fulltrain.zip comme nouveau Dataset Kaggle privé et
l'attacher au Notebook avec Add Input. Ne pas attacher les datasets de test à
ce Notebook. Le package contient exactement le train et la validation ID
approuvés. Aucun échantillonnage ou nouveau split ; aucun label n'est changé.

## Cellule de contrôle et configuration uniquement

```python
from pathlib import Path
import csv, hashlib, json, math

roots = [p.parent for p in Path("/kaggle/input").rglob("b2_train_args.json")
         if (p.parent / "manifest.csv").is_file() and (p.parent / "data.yaml").is_file()]
assert len(roots) == 1, f"Choisir explicitement le package B2 : {roots}"
root = roots[0].resolve()
summary = json.loads((root / "summary.json").read_text())
for name, expected in summary["artifact_sha256"].items():
    with (root / name).open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == expected
with (root / "manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
    rows = list(csv.DictReader(stream))
for row in rows:
    assert row["split"] in {"train_id", "val_id"} and row["country"] in {"India", "Japan"}
    for key, digest in [("image_path", "image_sha256"), ("label_path", "label_sha256")]:
        path = (root / row[key]).resolve()
        assert path.is_relative_to(root)
        with path.open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == row[digest]
    for line in (root / row["label_path"]).read_text().splitlines():
        tokens = line.split()
        assert len(tokens) == 5 and tokens[0] in {"0", "1", "2", "3"}
        x, y, w, h = map(float, tokens[1:])
        assert all(math.isfinite(v) for v in [x, y, w, h])
        assert 0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1
        assert min(x-w/2, y-h/2) >= -1e-9 and max(x+w/2, y+h/2) <= 1+1e-9
counts = {s: sum(r["split"] == s for r in rows) for s in ["train_id", "val_id"]}
assert counts == {s: summary["splits"][s]["images"] for s in counts}
data = json.loads((root / "data.yaml").read_text())
assert data == {"train": "images/train", "val": "images/val", "names": ["D00", "D10", "D20", "D40"]}
data["path"] = root.as_posix()
working = Path("/kaggle/working/roadguard_b2_fulltrain")
working.mkdir(parents=True, exist_ok=True)
yaml_path = working / "data.yaml"
yaml_path.write_text(json.dumps(data, indent=2) + "\\n")
args = json.loads((root / "b2_train_args.json").read_text())
assert all(args[k] == v for k, v in summary["required_training_args"].items())
args["data"] = str(yaml_path.resolve())
args["project"] = "/kaggle/working/roadguard_runs"
args_path = working / "b2_train_args.json"
args_path.write_text(json.dumps(args, sort_keys=True, indent=2) + "\\n")
print(counts, yaml_path, args_path)
```

Cette cellule ne charge aucun poids et ne lance ni entraînement ni évaluation.
La configuration future reprend tous les arguments scalaires B0 : seuls data,
project, name sont adaptés et save_dir, chemin de sortie dérivé, est retiré.
Les différences sont consignées dans summary.json. b0_reference_args.yaml est
une référence historique uniquement ; ne pas le lancer comme configuration B2.

Modèle futur : YOLO11n pré-entraîné depuis yolo11n.pt, pas depuis best.pt de B0
ou B1. imgsz=640, batch=16, epochs=50, AdamW, lr0=0.001, seed=42, patience=10,
hsv_v=0.40, même validation ID, resume=False. Conserver les autres paramètres
B0 et Ultralytics 8.4.211. Aucun modèle n'est téléchargé par ce package.

Quand Ultralytics est disponible sur Kaggle, ce contrôle ne lance aucun modèle :

```python
from importlib.metadata import version
assert version("ultralytics") == "8.4.211"
from ultralytics.data.utils import check_det_dataset
checked = check_det_dataset(str(yaml_path), autodownload=False)
assert Path(checked["train"]).resolve() == root / "images" / "train"
assert Path(checked["val"]).resolve() == root / "images" / "val"
```

## Traçabilité scientifique

Le test Czech a déjà été consulté avant B2. Décrire B2 comme expérience
supplémentaire postérieure à cette consultation ; ce test ne redevient pas
aveugle. Aucun résultat de test n'est lu ou utilisé par ce générateur. La
préparation dépend uniquement des manifestes ID, du résumé ID antérieur B0 et
de sa configuration d'entraînement. Ne pas ajuster B2 à partir des tests.

Les catégories, négatifs, exclusions antérieures et groupes restent inchangés.
Les objets hors cible des images mixed restent ignorés suivant le protocole
à quatre classes ; les XML vides restent des négatifs annotés, sans garantir
la complétude sémantique des annotations. Aucun nouveau contrôle ne garantit
l'indépendance de tous les trajets. Les statistiques sont des inventaires,
pas des métriques de modèle. Les sources, rapports B0/B1 et poids sont préservés.

Références : https://www.kaggle.com/docs/datasets et
https://github.com/ultralytics/ultralytics/blob/v8.4.211/ultralytics/engine/model.py .
'''


def write_zip(output, archive):
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as package:
        for path in sorted(output.rglob("*")):
            if not path.is_file():
                continue
            info = zipfile.ZipInfo(f"{PREFIX}/" + path.relative_to(output).as_posix(), (2020, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            info.compress_type, info.compress_level = zipfile.ZIP_DEFLATED, 1
            with path.open("rb") as src, package.open(info, "w", force_zip64=True) as dest:
                shutil.copyfileobj(src, dest)


def verify_zip(output, archive):
    expected = {f"{PREFIX}/" + p.relative_to(output).as_posix(): p for p in output.rglob("*") if p.is_file()}
    with zipfile.ZipFile(archive) as package:
        if len(package.namelist()) != len(expected) or set(package.namelist()) != set(expected):
            raise ValueError("Unexpected/missing ZIP entry")
        for name, path in expected.items():
            with package.open(name) as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != sha(path):
                    raise ValueError("ZIP content SHA mismatch")
    return len(expected)


def verify_output(source, rows, output, reference):
    result = verify_files(output, rows, source=source, progress=True)
    if read_csv(output / "manifest.csv") != rows:
        raise ValueError("Output manifest differs from complete frozen train/val")
    if json.loads((output / "data.yaml").read_text(encoding="utf-8")) != CONFIG:
        raise ValueError("Unexpected dataset YAML")
    if json.loads((output / "b2_train_args.json").read_text(encoding="utf-8")) != training_args(reference):
        raise ValueError("B2 arguments differ from B0 beyond allowed transport fields")
    expected_files = {r[key] for r in rows for key in ("image_path", "label_path")} | set(META)
    if {p.relative_to(output).as_posix() for p in output.rglob("*") if p.is_file()} != expected_files:
        raise ValueError("Unexpected/missing package file (test assets forbidden)")
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    if set(summary["artifact_sha256"]) != set(META) - {"summary.json"}:
        raise ValueError("Incomplete metadata SHA list")
    for name, digest in summary["artifact_sha256"].items():
        if sha(output / name) != digest:
            raise ValueError("Metadata SHA mismatch")
    for split in EXPECTED:
        if summary["splits"][split] != describe([r for r in rows if r["split"] == split]):
            raise ValueError("Summary statistics differ from frozen ID records")
    return result


def build(source, inventory, b0_summary, b0_args, output, reports, archive, expected=None):
    source, inventory, b0_summary, b0_args, output, reports, archive = (Path(p).resolve() for p in
        (source, inventory, b0_summary, b0_args, output, reports, archive))
    for dest in (output, reports, archive):
        if any(dest.is_relative_to(p) or p.is_relative_to(dest) for p in (source, inventory, b0_summary.parent, b0_args.parent)) or any(
            p.name.casefold() == "raw" for p in (dest, *dest.parents)
        ):
            raise ValueError("Destinations must be outside source/raw/previous reports and artifacts")
        if dest.exists():
            raise ValueError("Destination already exists; choose new paths, no overwrite/deletion")
    if output.is_relative_to(reports) or reports.is_relative_to(output) or archive.is_relative_to(output) or archive.is_relative_to(reports):
        raise ValueError("Dataset, reports and ZIP must have separate destinations")
    inputs = input_digests(inventory, b0_summary, b0_args)
    rows = load_id_records(inventory, b0_summary, expected)
    reference = read_b0_args(b0_args)
    args = training_args(reference)
    verify_files(source, rows, progress=True)
    output.mkdir(parents=True)
    reports.mkdir(parents=True)
    for index, row in enumerate(rows, 1):
        for key in ("image_path", "label_path"):
            dest = output / row[key]
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(inside(source, row[key]), dest)
        if index % 3000 == 0:
            print(f"Independent copies: {index}/{len(rows)}", flush=True)
    decoded = decode_copies(output, rows)
    write_csv(output / "manifest.csv", tuple(rows[0]), rows)
    statistics = []
    for split in EXPECTED:
        for country in ("India", "Japan"):
            subset = [r for r in rows if r["split"] == split and r["country"] == country]
            for name in CONFIG["names"]:
                statistics.append({"split": split, "country": country, "class": name,
                                   "images": len(subset), "presence": sum(int(r[name]) > 0 for r in subset),
                                   "instances": sum(int(r[name]) for r in subset),
                                   "empty_xml": sum(r["category"] == "empty_xml" for r in subset)})
    write_csv(output / "class_statistics.csv", tuple(statistics[0]), statistics)
    write_json(output / "data.yaml", CONFIG)
    write_json(output / "b2_train_args.json", args)
    shutil.copyfile(b0_args, output / "b0_reference_args.yaml")
    (output / "KAGGLE.md").write_text(instructions(), encoding="utf-8")
    summary = {"experiment": "B2 Full Train", "schema_version": 1, "ultralytics_version": "8.4.211",
               "selection": "all frozen train_id and val_id rows; no split or sampling",
               "splits": {s: describe([r for r in rows if r["split"] == s]) for s in EXPECTED},
               "input_sha256": inputs, "required_training_args": REQUIRED_ARGS,
               "configuration_changes": {k: {"b0": reference.get(k), "b2": args.get(k)} for k in sorted(TRANSPORT_KEYS)},
               "artifact_sha256": {name: sha(output / name) for name in META if name != "summary.json"},
               "integrity": {"pillow_decoded_images": decoded, "source_train_val_pairs": len(rows),
                             "test_assets_or_results_used": False, "training_executed": False,
                             "ultralytics_runtime_tested": False},
               "scientific_context": "Czech test was consulted before B2; B2 is a subsequent experiment, not a fresh blind test"}
    write_json(output / "summary.json", summary)
    checks = verify_output(source, rows, output, reference)
    verify_files(source, rows, progress=True)
    if inputs != input_digests(inventory, b0_summary, b0_args):
        raise ValueError("Frozen inputs changed during packaging")
    for name in ("manifest.csv", "class_statistics.csv", "summary.json", "KAGGLE.md", "b2_train_args.json"):
        shutil.copyfile(output / name, reports / name)
    archive.parent.mkdir(parents=True, exist_ok=True)
    print("Writing and checking B2 ZIP...", flush=True)
    write_zip(output, archive)
    entries = verify_zip(output, archive)
    receipt = {"filename": archive.name, "bytes": archive.stat().st_size, "sha256": sha(archive), "entries_verified": entries}
    write_json(reports / "zip_receipt.json", receipt)
    return {"verification": {"ok": True, **checks, "pillow_decoded_images": decoded},
            "splits": summary["splits"], "zip": receipt, "zip_absolute_path": str(archive)}


def validate_existing(source, inventory, b0_summary, b0_args, output, reports, archive, expected=None):
    source, inventory, b0_summary, b0_args, output, reports, archive = map(Path,
        (source, inventory, b0_summary, b0_args, output, reports, archive))
    rows = load_id_records(inventory, b0_summary, expected)
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    if summary["input_sha256"] != input_digests(inventory, b0_summary, b0_args):
        raise ValueError("B2 input provenance changed")
    reference = read_b0_args(b0_args)
    verify_files(source, rows)
    result = verify_output(source, rows, output, reference)
    for name in ("manifest.csv", "class_statistics.csv", "summary.json", "KAGGLE.md", "b2_train_args.json"):
        if sha(output / name) != sha(reports / name):
            raise ValueError("Local/package report mismatch")
    entries = verify_zip(output, archive)
    receipt = json.loads((reports / "zip_receipt.json").read_text(encoding="utf-8"))
    if receipt != {"filename": archive.name, "bytes": archive.stat().st_size, "sha256": sha(archive), "entries_verified": entries}:
        raise ValueError("ZIP receipt mismatch")
    return {"ok": True, **result, "zip_entries_verified": entries, "zip_sha256": receipt["sha256"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/processed/roadguard_v1"))
    parser.add_argument("--inventory", type=Path, default=Path("reports/data_preparation"))
    parser.add_argument("--b0-summary", type=Path, default=Path("reports/b0_5k/summary.json"))
    parser.add_argument("--b0-args", type=Path, default=Path("artifacts/B0_5k_yolo11n_seed42/roadguard_B0_5k_artifacts/args.yaml"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/roadguard_b2_fulltrain"))
    parser.add_argument("--reports", type=Path, default=Path("reports/b2_fulltrain"))
    parser.add_argument("--zip", type=Path, default=Path("data/processed/roadguard_b2_fulltrain.zip"))
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args(argv)
    try:
        function = validate_existing if args.validate_only else build
        result = function(args.input, args.inventory, args.b0_summary, args.b0_args, args.output, args.reports, args.zip)
    except (ValueError, OSError, KeyError, zipfile.BadZipFile) as error:
        parser.exit(1, f"B2 preparation failed: {error}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
