"""Package the frozen RoadGuard ID/OOD tests for final Kaggle evaluation.

No split creation, selection, training, evaluation, image re-encoding or label
conversion. Source images/labels and prior reports are opened read-only.
"""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shutil
import zipfile

from .build_manifest import write_csv
from .prepare_yolo import inside, load_inventory, read_csv, sha, similarity_components, write_json
from .kaggle_test_runtime import CLASSES, METADATA, SPLITS, VERSION, config, label_counts, validate


EXPECTED_COUNTS = {"test_id": 1582, "test_ood": 2829}
FIELDS = ("split", "group_id", "country", "category", "source_image", "image_path", "label_path",
          "image_sha256", "label_sha256", "D00", "D10", "D20", "D40")
PREFIX = "roadguard_tests_v1"


def load_frozen_tests(inventory, expected_counts=None):
    inventory = Path(inventory).resolve()
    expected_counts = EXPECTED_COUNTS if expected_counts is None else expected_counts
    baseline = json.loads((inventory / "yolo_preparation_summary.json").read_text(encoding="utf-8"))
    if not baseline.get("validation", {}).get("ok"):
        raise ValueError("Phase 2.2 validation has not passed")
    for name, digest in baseline["input_sha256"].items():
        if sha(inside(inventory, name)) != digest:
            raise ValueError(f"Previous input report changed: {name}")
    original, pairs, previous = load_inventory(inventory)
    _, membership = similarity_components(original, pairs, previous["near_duplicates"]["threshold"])
    original = {r["image_path"]: r for r in original}
    rows = read_csv(inventory / "split_manifest.csv")
    if len({r["source_image"] for r in rows}) != len(rows):
        raise ValueError("Duplicate original source image")
    groups, hashes = {}, {}
    for row in rows:
        split, source = row["split"], original[row["source_image"]]
        if split not in {"train_id", "val_id", *SPLITS}:
            raise ValueError("Unexpected original split")
        if row["group_id"] != membership[row["source_image"]] or row["country"] != source["country"] or row["image_sha256"] != source["sha256"] or row["category"] != source["category"]:
            raise ValueError("Original split disagrees with the validated inventory")
        if (row["country"] == "Czech") != (split == "test_ood"):
            raise ValueError("Czech contamination of original ID splits")
        for mapping, key in ((groups, row["group_id"]), (hashes, row["image_sha256"])):
            if key in mapping and mapping[key] != split:
                raise ValueError("Original group/SHA crosses splits")
            mapping[key] = split
    tests = []
    for split in SPLITS:
        subset = [r for r in rows if r["split"] == split]
        if len(subset) != expected_counts[split] or len(subset) != baseline["splits"][split]["images"]:
            raise ValueError(f"Frozen test cardinality mismatch: {split}")
        if read_csv(inventory / f"{split}.csv") != subset:
            raise ValueError("Per-test manifest disagrees with global manifest")
        tests.extend({key: row[key] for key in FIELDS} for row in subset)
    return sorted(tests, key=lambda r: (r["split"], r["image_path"]))


def verify_sources(source, records, copied=None, progress=False):
    """Verify the frozen v1 assets without reading raw XML or training assets."""
    source = Path(source).resolve()
    for index, row in enumerate(records, 1):
        split = row["split"]
        if split not in SPLITS:
            raise ValueError("Only test assets may be copied")
        if row["image_path"].split("/")[:2] != ["images", split]:
            raise ValueError("Source image is outside its test directory")
        expected_label = row["image_path"].replace("images/", "labels/", 1).rsplit(".", 1)[0] + ".txt"
        if row["label_path"] != expected_label:
            raise ValueError("Image/label association mismatch")
        for key, hash_key in (("image_path", "image_sha256"), ("label_path", "label_sha256")):
            path = inside(source, row[key])
            if sha(path) != row[hash_key]:
                raise ValueError(f"Frozen source SHA mismatch: {row[key]}")
            if copied is not None and os.path.samefile(path, inside(copied, row[key])):
                raise ValueError("Test copies must be independent of v1")
        counts = label_counts(inside(source, row["label_path"]).read_text(encoding="utf-8"))
        if counts != {name: int(row[name]) for name in CLASSES}:
            raise ValueError("Frozen label counts disagree with manifest")
        if progress and index % 1500 == 0:
            print(f"Source verification: {index}/{len(records)} test pairs", flush=True)


def instructions():
    return '''# RoadGuard — package privé d'évaluation finale

Créer un nouveau Dataset Kaggle **privé** depuis roadguard_tests_v1.zip ;
l'attacher au Notebook avec Add Input. Les archives Dataset sont décompressées
en conservant leurs sous-dossiers. Ce package contient exclusivement les tests
ID/OOD et leurs labels, ainsi que les manifestes/configurations de contrôle.
Les poids B0/B1 restent séparés : les attacher comme entrées privées distinctes.

## Cellule 1 : contrôles et chemins absolus (aucune inférence)

```python
from pathlib import Path
import runpy

helpers = list(Path("/kaggle/input").rglob("prepare_kaggle.py"))
assert len(helpers) == 1, f"Choisir explicitement le package final : {helpers}"
namespace = runpy.run_path(str(helpers[0]))
prepared = namespace["prepare"](
    helpers[0].parent, Path("/kaggle/working/roadguard_final_eval"), progress=True
)
configs = prepared["configs"]
print(prepared)
```

Le script vérifie effectifs, fichiers attendus, SHA-256, associations, classes et
bornes YOLO. Il ne modifie pas les entrées Kaggle et crée deux YAML absolus dans
/kaggle/working/roadguard_final_eval. Aucun chemin Windows n'est embarqué.

## Cellule 2 : version et parseur natif (aucun modèle chargé)

```python
from importlib.metadata import version
assert version("ultralytics") == "8.4.211", "Utiliser exactement la version validée"
from ultralytics.data.utils import check_det_dataset

for split, yaml_path in configs.items():
    checked = check_det_dataset(yaml_path, autodownload=False, split="test")
    expected = helpers[0].parent.resolve() / "images" / split
    assert Path(checked["test"]).resolve() == expected
    assert not checked["train"] and not checked["val"]
    assert checked["names"] == {0: "D00", 1: "D10", 2: "D20", 3: "D40"}
print("Configurations test ID/OOD acceptées")
```

Ultralytics doit déjà être disponible en 8.4.211 ; ce package n'installe rien.
Son contrôle natif peut rechercher une police de tracé ; aucun poids ou dataset
n'est demandé par ces cellules. L'exécution native/GPU n'a pas été faite
localement : seules la préparation et les validations indépendantes sont livrées.

## Utilisation lors de la phase d'évaluation approuvée

Les clés train et val restent des chaînes vides : le parseur 8.4.211 exige leur
présence, sans exiger d'images correspondantes quand split="test" est demandé.
Chaque YAML désigne son propre test via la clé test. Aucun alias val vers les
tests, aucun dossier train/val, aucune copie de ces partitions n'est présent.
Il faut explicitement appeler la validation Ultralytics avec split="test" :
`model.val(data=configs["test_id"], split="test", **parametres_evaluation_valides)`
et séparément `model.val(data=configs["test_ood"], split="test", **parametres_evaluation_valides)`.
Ces exemples sont des instructions ; aucun appel d'évaluation n'est exécuté
par prepare_kaggle.py. Ne jamais appeler model.train sur ce package.

B1 est déjà sélectionné sur validation ID. Reprendre les paramètres d'évaluation
arrêtés AVANT les tests et les conserver pour les deux modèles/domaines ; ne
pas ajuster seuils, augmentations, poids ou protocole à partir des résultats.
Ne pas utiliser Czech pour sélectionner un modèle. Les tests sont complets,
sans échantillonnage. Labels et images sont copiés octet pour octet ; les objets
hors cible des images mixed restent ignorés suivant le protocole existant.
Les labels vides restent les négatifs annotés du protocole validé. Aucun
résultat expérimental n'est produit par cette préparation. Les contrôles de
groupes/doublons connus ne garantissent pas l'indépendance de tous les trajets.

Références vérifiées :
https://github.com/ultralytics/ultralytics/blob/v8.4.211/ultralytics/data/utils.py
(check_det_dataset : clés obligatoires et résolution du split demandé) ;
https://github.com/ultralytics/ultralytics/blob/v8.4.211/ultralytics/engine/validator.py
(passage explicite de self.args.split au parseur et au dataloader) ;
https://www.kaggle.com/docs/datasets .
'''


def create_zip(output, archive):
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as package:
        for path in sorted(output.rglob("*")):
            if not path.is_file():
                continue
            name = f"{PREFIX}/" + path.relative_to(output).as_posix()
            info = zipfile.ZipInfo(name, (2020, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            info.compress_level = 1
            with path.open("rb") as source, package.open(info, "w", force_zip64=True) as dest:
                shutil.copyfileobj(source, dest)


def verify_zip(output, archive):
    expected = {f"{PREFIX}/" + p.relative_to(output).as_posix(): p
                for p in output.rglob("*") if p.is_file()}
    with zipfile.ZipFile(archive) as package:
        if len(package.namelist()) != len(expected) or set(package.namelist()) != set(expected):
            raise ValueError("ZIP entry list mismatch")
        for name, path in expected.items():
            with package.open(name) as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != sha(path):
                    raise ValueError("ZIP content SHA mismatch")
    return len(expected)


def validate_existing(source, inventory, output, reports, archive, expected_counts=None):
    source, inventory, output, reports, archive = map(Path, (source, inventory, output, reports, archive))
    rows = load_frozen_tests(inventory, expected_counts)
    if read_csv(output / "manifest.csv") != rows:
        raise ValueError("Package manifest differs from frozen tests")
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    for name, digest in summary["input_report_sha256"].items():
        if sha(inside(inventory, name)) != digest:
            raise ValueError("Existing input report changed")
    verify_sources(source, rows, copied=output, progress=True)
    result = validate(output, progress=True)
    for name in ("manifest.csv", "summary.json", "KAGGLE.md"):
        if sha(reports / name) != sha(output / name):
            raise ValueError("Local/package reports differ")
    result["zip_entries_verified"] = verify_zip(output, archive)
    receipt = json.loads((reports / "zip_receipt.json").read_text(encoding="utf-8"))
    if receipt != {"filename": archive.name, "bytes": archive.stat().st_size,
                   "sha256": sha(archive), "entries_verified": result["zip_entries_verified"]}:
        raise ValueError("ZIP receipt differs from archive")
    result["zip_sha256"] = receipt["sha256"]
    return result


def build(source, inventory, output, reports, archive, expected_counts=None):
    source, inventory, output, reports, archive = (Path(p).resolve() for p in
                                                  (source, inventory, output, reports, archive))
    for dest in (output, reports, archive):
        if dest.is_relative_to(source) or source.is_relative_to(dest) or dest.is_relative_to(inventory) or any(
            p.name.casefold() == "raw" for p in (dest, *dest.parents)
        ):
            raise ValueError("Destinations must be outside source/raw/existing reports")
        if dest.exists():
            raise ValueError("Destination already exists; use new paths (no overwrite/deletion)")
    if output.is_relative_to(reports) or reports.is_relative_to(output) or archive.is_relative_to(output) or archive.is_relative_to(reports):
        raise ValueError("Dataset, reports and ZIP must be separate")
    input_hashes = {p.name: sha(p) for p in inventory.iterdir() if p.is_file()}
    rows = load_frozen_tests(inventory, expected_counts)
    verify_sources(source, rows, progress=True)
    output.mkdir(parents=True)
    reports.mkdir(parents=True)
    for index, row in enumerate(rows, 1):
        for key in ("image_path", "label_path"):
            dest = output / row[key]
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(inside(source, row[key]), dest)
        if index % 1500 == 0:
            print(f"Independent test copies: {index}/{len(rows)}", flush=True)
    write_csv(output / "manifest.csv", FIELDS, rows)
    for split in SPLITS:
        write_json(output / f"{split}.yaml", config(split))
    shutil.copyfile(Path(__file__).with_name("kaggle_test_runtime.py"), output / "prepare_kaggle.py")
    (output / "KAGGLE.md").write_text(instructions(), encoding="utf-8")
    stats = {}
    for split in SPLITS:
        subset = [r for r in rows if r["split"] == split]
        stats[split] = {"images": len(subset), "labels": len(subset),
                        "countries": dict(Counter(r["country"] for r in subset)),
                        "empty_labels": sum(not sum(int(r[n]) for n in CLASSES) for r in subset),
                        "instances": {n: sum(int(r[n]) for r in subset) for n in CLASSES}}
    summary = {"schema_version": 1, "ultralytics_version": VERSION, "classes": list(CLASSES),
               "selection": "complete frozen test_id and test_ood; no selection or randomness",
               "splits": stats, "input_report_sha256": input_hashes,
               "artifact_sha256": {name: sha(output / name) for name in METADATA if name != "summary.json"},
               "image_decoding_repeated": False, "ultralytics_runtime_tested": False,
               "training_or_evaluation_executed": False}
    write_json(output / "summary.json", summary)
    result = validate(output, progress=True)
    verify_sources(source, rows, copied=output, progress=True)
    if input_hashes != {p.name: sha(p) for p in inventory.iterdir() if p.is_file()}:
        raise ValueError("Previous reports changed during packaging")
    for name in ("manifest.csv", "summary.json", "KAGGLE.md"):
        shutil.copyfile(output / name, reports / name)
    archive.parent.mkdir(parents=True, exist_ok=True)
    print("Creating test-only ZIP...", flush=True)
    create_zip(output, archive)
    entries = verify_zip(output, archive)
    receipt = {"filename": archive.name, "bytes": archive.stat().st_size,
               "sha256": sha(archive), "entries_verified": entries}
    write_json(reports / "zip_receipt.json", receipt)
    return {"integrity": result, "zip": receipt, "zip_absolute_path": str(archive)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/processed/roadguard_v1"))
    parser.add_argument("--inventory", type=Path, default=Path("reports/data_preparation"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/roadguard_tests_v1"))
    parser.add_argument("--reports", type=Path, default=Path("reports/final_evaluation_package"))
    parser.add_argument("--zip", type=Path, default=Path("data/processed/roadguard_tests_v1.zip"))
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args(argv)
    try:
        function = validate_existing if args.validate_only else build
        result = function(args.input, args.inventory, args.output, args.reports, args.zip)
    except (ValueError, OSError, KeyError, zipfile.BadZipFile) as error:
        parser.exit(1, f"Test packaging failed: {error}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
