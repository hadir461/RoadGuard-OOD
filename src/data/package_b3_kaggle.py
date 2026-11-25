"""Archive the existing certified B3 dataset; never rebuild or train it."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import platform
import shutil
import zipfile
import zlib

from .build_b3_china import validate_existing
from .prepare_yolo import read_csv, sha
from . import kaggle_b3_inputs as runtime


DEFAULT_DATASET = Path("data/processed/roadguard_b3_china_no_repair_v1")
DEFAULT_REPORTS = Path("reports/experiments/B3_multisource")
DEFAULT_BUNDLE = Path("artifacts/roadguard_B3_pretrained/B3_pretrained_bundle.zip")
DEFAULT_ARCHIVE = Path("artifacts/roadguard_B3_china/roadguard_B3_china_train_val.zip")


def check_members(entries):
    for entry in entries:
        if runtime.safe_name(entry.orig_filename) != entry.filename:
            raise ValueError("Noncanonical original ZIP path")
    names = [runtime.safe_name(i.filename) for i in entries]
    if len(names) != len(set(n.casefold() for n in names)):
        raise ValueError("Duplicate ZIP paths/case collision")
    if any(i.is_dir() or i.flag_bits & 1 or (i.external_attr >> 16) & 0o170000 == 0o120000 for i in entries):
        raise ValueError("Unexpected ZIP directory, encrypted member or symbolic link")
    return names


def check_bundle(path):
    with zipfile.ZipFile(path) as bundle:
        if set(check_members(bundle.infolist())) != {"yolo11n.pt", "provenance.json"} or bundle.testzip() is not None:
            raise ValueError("Unexpected pretrained bundle or bad CRC")
        weight = bundle.read("yolo11n.pt")
        provenance = json.loads(bundle.read("provenance.json"))
        if hashlib.sha256(weight).hexdigest() != runtime.PRETRAINED_SHA or provenance["sha256"] != runtime.PRETRAINED_SHA:
            raise ValueError("Pretrained SHA differs from the authorized identity")
        if provenance["filename"] != "yolo11n.pt" or provenance["size_bytes"] != len(weight):
            raise ValueError("Pretrained size/name differs")
    return {"bundle_filename": Path(path).name, "bundle_sha256": sha(path),
            "weight_filename": "yolo11n.pt", "weight_sha256": runtime.PRETRAINED_SHA,
            "source": provenance["source"], "size_bytes": len(weight),
            "historical_B2_byte_identity": provenance.get("historical_B2_byte_identity", "not independently verified"),
            "included_in_dataset_zip": False}


def instructions():
    return '''# B3 China : import privé Kaggle, sans entraînement

Dataset privé proposé : `roadguard-b3-china-train-val`.
Après validation humaine, téléverser uniquement `roadguard_B3_china_train_val.zip`
dans ce nouveau Dataset privé. Ne pas transférer automatiquement depuis Codex.
Ajouter séparément le Dataset privé contenant `B3_pretrained_bundle.zip`,
déjà sauvegardé. Aucun checkpoint n'est inclus dans le ZIP des données.

Après extraction automatique, la structure attendue est :
```text
<input Kaggle>/roadguard_b3_china_no_repair_v1/
  images/train/       # 14427
  images/val/         # 1583
  labels/train/      # 14427
  labels/val/        # 1583
  data.yaml          # chemins relatifs, D00=0 D10=1 D20=2 D40=3
  manifest.csv
  b3_train_args.json
  provenance.json
  KAGGLE.md
  verify_inputs.py
```
Le nom/montage effectif des inputs est découvert ci-dessous ; aucun input
n'est présumé attaché. Ne pas attacher les partitions de test/Czech au notebook.
Si Kaggle conserve un ZIP au lieu de l'extraire, arrêter et vérifier l'import.

## Cellule de contrôle uniquement, à copier après attachement des inputs

```python
from pathlib import Path
import runpy, json

inputs = Path("/kaggle/input")
print("Inputs réellement présents:", [str(p) for p in inputs.iterdir()])
roots = [p.parent for p in inputs.rglob("provenance.json")
         if p.parent.name == "roadguard_b3_china_no_repair_v1"]
assert len(roots) == 1, f"Attacher exactement un dataset B3 extrait ; candidats={roots}"
root = roots[0]
helper = runpy.run_path(str(root / "verify_inputs.py"))
print(json.dumps(helper["verify_dataset"](root), indent=2))

weights = list(inputs.rglob("yolo11n.pt"))
assert len(weights) == 1, f"Attacher séparément le pretrained officiel ; candidats={weights}"
print(json.dumps(helper["verify_pretrained"](weights[0]), indent=2))
config = helper["runtime_yaml"](root, "/kaggle/working/roadguard_b3_runtime.yaml")
print("YAML absolu:", config)
print("Train:", root / "images/train")
print("Validation ID:", root / "images/val")
print("Initialisation officielle:", weights[0])
```

Cette cellule utilise seulement la bibliothèque standard, ne charge aucun poids
et ne lance aucun entraînement ou inférence. Elle ne nécessite pas Ultralytics.
Une future exécution autorisée devra employer Ultralytics 8.4.211 et le chemin
absolu de ce `yolo11n.pt`, pas `B2 best.pt`. `b3_train_args.json` conserve les
hyperparamètres B2 ; data/project/name et le chemin model seront reconstruits
au runtime, après autorisation, sans changer les hyperparamètres scientifiques.

L'empreinte attendue du pretrained est :
`0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1`.
Le bundle permet d'identifier l'initialisation officielle B3. L'identité binaire
avec l'initialisation historique B2 reste non vérifiée indépendamment ; les
anciens rapports sont conservés tels quels. Aucun entraînement n'est autorisé
par ce package. Czech reste exclu de la sélection. Les 223 images chinoises
contenant Repair sont exclues en entier ; les politiques ID historiques restent
inchangées. L'absence de fuite détectée par SHA/dHash n'est pas une preuve
d'indépendance totale des scènes.
'''


def verify_archive(archive, expected):
    with zipfile.ZipFile(archive) as package:
        names = check_members(package.infolist())
        if set(names) != set(expected):
            raise ValueError("Unexpected/missing archived file (test/checkpoint/secret forbidden)")
        if package.testzip() is not None:
            raise ValueError("ZIP CRC failed")
        for index, name in enumerate(names, 1):
            with package.open(name) as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != expected[name]:
                    raise ValueError(f"ZIP SHA mismatch: {name}")
            if index % 8000 == 0:
                print(f"ZIP CRC/SHA: {index}/{len(names)}", flush=True)
        return {"entries": len(names), "uncompressed_bytes": sum(i.file_size for i in package.infolist()),
                "CRC": "passed", "all_entry_SHA256": "passed", "duplicate_or_unsafe_paths": 0}


def write_archive(archive, files):
    """Sorted members, fixed dates/modes, unchanged source bytes, exclusive create."""
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as package:
        for index, (name, value) in enumerate(sorted(files.items()), 1):
            runtime.safe_name(name)
            info = zipfile.ZipInfo(name, (2020, 1, 1, 0, 0, 0))
            info.create_system, info.external_attr = 3, 0o100644 << 16
            info.compress_type, info.compress_level = zipfile.ZIP_DEFLATED, 1
            if isinstance(value, bytes):
                package.writestr(info, value)
            else:
                with value.open("rb") as source, package.open(info, "w", force_zip64=True) as destination:
                    shutil.copyfileobj(source, destination)
            if index % 8000 == 0:
                print(f"ZIP unchanged bytes: {index}/{len(files)}", flush=True)


def prepare(dataset, reports, bundle, archive):
    dataset, reports, bundle, archive = (Path(p).resolve() for p in (dataset, reports, bundle, archive))
    receipt_path = archive.with_suffix(".json")
    guide_path = archive.parent/"KAGGLE.md"
    if any(p.exists() for p in (archive, receipt_path, guide_path)) or archive.is_relative_to(dataset):
        raise ValueError("Refusing existing output or archive inside source dataset")
    pretrained = check_bundle(bundle)
    print("Validating existing B3, without rebuilding it", flush=True)
    validation = validate_existing(dataset, reports)
    if not validation["ok"]:
        raise ValueError("Existing B3 validation failed")
    records = read_csv(dataset/"manifest.csv")
    summary = json.loads((reports/"dataset_summary_B3.json").read_text(encoding="utf-8"))
    if {s: sum(r["split"] == s for r in records) for s in runtime.COUNTS} != runtime.COUNTS:
        raise ValueError("B3 counts differ")
    countries = {s: dict(Counter(r["country"] for r in records if r["split"] == s)) for s in runtime.COUNTS}
    if countries != runtime.COUNTRIES:
        raise ValueError("B3 country counts differ")
    excluded = read_csv(reports/"excluded_Repair_B3.csv")
    china = [r for r in records if r["country"] == "China_MotorBike"]
    if len(excluded) != 223 or {r["source_image"] for r in excluded}.intersection(r["source_image"] for r in china):
        raise ValueError("Repair exclusion provenance differs")
    if any(r["category"] != "target_only" or r["split"] != "train_id" for r in china):
        raise ValueError("Chinese Repair/negative or validation entry")
    files, expected = {}, {}
    for row in records:
        for path_key, sha_key in (("image_path", "image_sha256"), ("label_path", "label_sha256")):
            name = f"{runtime.PREFIX}/{runtime.safe_name(row[path_key])}"
            if name in files:
                raise ValueError("Duplicate source path")
            files[name], expected[name] = dataset/row[path_key], row[sha_key]
    for name in ("manifest.csv", "data.yaml", "b3_train_args.json"):
        files[f"{runtime.PREFIX}/{name}"] = dataset/name
        expected[f"{runtime.PREFIX}/{name}"] = summary["metadata_sha256"][name]
    extras = {"KAGGLE.md": instructions().encode("utf-8"),
              "verify_inputs.py": Path(runtime.__file__).read_bytes()}
    provenance = {"schema": "roadguard_B3_kaggle_package_v1", "dataset_version": runtime.PREFIX,
                  "training_authorized": False, "counts": runtime.COUNTS, "countries": countries,
                  "source_summary_sha256": sha(reports/"dataset_summary_B3.json"),
                  "source_protocol_sha256": sha(reports/"protocol_B3_China.md"),
                  "source_exclusion_manifest_sha256": sha(reports/"excluded_Repair_B3.csv"),
                  "source_China_archive_sha256": summary["source_archive"]["sha256"],
                  "Repair_policy": "exclude all 223 Chinese images containing Repair, including mixed images",
                  "pretrained_separate": pretrained, "anti_leakage": summary["anti_leakage"],
                  "metadata_sha256": {**{n:summary["metadata_sha256"][n] for n in ("manifest.csv", "data.yaml", "b3_train_args.json")},
                                      **{n:hashlib.sha256(b).hexdigest() for n,b in extras.items()}},
                  "writer": {"Python": platform.python_version(), "zlib": zlib.ZLIB_VERSION,
                             "compression": "DEFLATE level 1", "member_timestamp": "2020-01-01T00:00:00"}}
    extras["provenance.json"] = (json.dumps(provenance, sort_keys=True, indent=2)+"\n").encode("utf-8")
    for name, content in extras.items():
        files[f"{runtime.PREFIX}/{name}"] = content
        expected[f"{runtime.PREFIX}/{name}"] = hashlib.sha256(content).hexdigest()
    archive.parent.mkdir(parents=True, exist_ok=True)
    write_archive(archive, files)
    checks = verify_archive(archive, expected)
    if check_bundle(bundle) != pretrained:
        raise ValueError("Pretrained bundle changed during packaging")
    result = {"archive": str(archive), "size_bytes": archive.stat().st_size, "sha256": sha(archive),
              "images": runtime.COUNTS, "labels": runtime.COUNTS, "countries": countries,
              "pre_archive_validation": validation, "archive_checks": checks,
              "pretrained_separate": pretrained, "provenance_sha256": expected[f"{runtime.PREFIX}/provenance.json"],
              "training_executed": False, "transfer_executed": False}
    with receipt_path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(result, sort_keys=True, indent=2)+"\n")
    with guide_path.open("xb") as stream:
        stream.write(extras["KAGGLE.md"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--reports", type=Path, default=DEFAULT_REPORTS)
    parser.add_argument("--pretrained-bundle", type=Path, default=DEFAULT_BUNDLE)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    args = parser.parse_args()
    print(json.dumps(prepare(args.dataset, args.reports, args.pretrained_bundle, args.archive), indent=2))


if __name__ == "__main__":
    main()
