"""RoadGuard-OOD — inspection PRE-B5, 100 % en lecture seule.

Lit les paramètres B2/B4 et la provenance B4 dans l'archive d'évaluation.
Ne lance ni Ultralytics, ni entraînement, ni inférence, ni évaluation OOD.

Depuis la racine RoadGuard-OOD (PowerShell) :
  python .\\scripts\\data_preparation\\RoadGuard_prepare_B5_inspect.py `
    --archive .\\artifacts\\ZIP\\RoadGuard_B2_B4_TestID_Final_Results.zip
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import re
from zipfile import BadZipFile, ZipFile

MODELS = ("B2", "B4")
PARAMS = (
    "model", "data", "imgsz", "epochs", "batch", "optimizer", "lr0", "lrf",
    "momentum", "weight_decay", "warmup_epochs", "patience", "seed",
    "deterministic", "pretrained", "resume", "freeze", "fraction", "device",
    "workers", "amp", "cos_lr", "multi_scale", "rect", "cache", "hsv_h",
    "hsv_s", "hsv_v", "degrees", "translate", "scale", "shear", "perspective",
    "flipud", "fliplr", "mosaic", "mixup", "copy_paste", "close_mosaic", "erasing",
)
PRIORITY = ("imgsz", "epochs", "batch", "model", "data", "seed", "optimizer",
            "lr0", "lrf", "hsv_h", "hsv_s", "hsv_v", "scale", "mosaic", "mixup",
            "close_mosaic", "resume")
METRICS = ("metrics/mAP50-95(B)", "metrics/mAP50(B)",
           "metrics/precision(B)", "metrics/recall(B)")


def read_member(zipfile, name, required=True):
    if name not in zipfile.namelist():
        if required:
            raise ValueError(f"Fichier essentiel absent de l'archive : {name}")
        return None
    return zipfile.read(name)


def parse_yaml(raw):
    text = raw.decode("utf-8-sig")
    try:
        import yaml
        data = yaml.safe_load(text)
        if isinstance(data, dict):
            return data, "PyYAML"
    except (ImportError, ValueError, TypeError):
        pass
    # Les args.yaml Ultralytics sont des dictionnaires plats.
    data = {}
    for line in text.splitlines():
        match = re.match(r"^([A-Za-z_][\w]*):\s*(.*)$", line)
        if match:
            data[match.group(1)] = match.group(2).split(" #", 1)[0].strip()
    return data, "lecture texte (valeurs non typées)"


def fmt(value):
    value = str(value)
    return value if len(value) < 125 else value[:122] + "..."


def numeric(value):
    try:
        result = float(value)
        if result != result or not abs(result) < float("inf"):
            return None
        return result
    except (ValueError, TypeError):
        return None


def parse_results(raw, label):
    stream = io.StringIO(raw.decode("utf-8-sig", errors="replace"))
    reader = csv.DictReader(stream)
    if not reader.fieldnames:
        print(f"  {label}: CSV vide ou sans en-tête")
        return
    rows = [{k.strip(): v for k, v in row.items() if k is not None}
            for row in reader]
    print(f"  {label}: {len(rows)} lignes de suivi ; colonnes : {', '.join(k.strip() for k in reader.fieldnames)}")
    if not rows:
        return
    print(f"    Premier epoch enregistré : {fmt(rows[0].get('epoch', 'absent'))} ; "
          f"dernier epoch enregistré : {fmt(rows[-1].get('epoch', 'absent'))}")
    for col in METRICS:
        samples = [(row.get("epoch", str(i)), numeric(row.get(col)))
                   for i, row in enumerate(rows)]
        valid = [(epoch, v) for epoch, v in samples if v is not None]
        if valid:
            best_epoch, best = max(valid, key=lambda item: item[1])
            last_epoch, last = valid[-1]
            print(f"    {col}: max val={best:.5f} (epoch déclaré={best_epoch}) ; "
                  f"dernière val={last:.5f} (epoch déclaré={last_epoch})")
    print("    ATTENTION : max d'une courbe de validation ≠ preuve de l'epoch du checkpoint best.pt")


def print_metadata(raw, name, max_matches=25):
    if raw is None:
        print(f"  {name}: absent")
        return
    try:
        obj = json.loads(raw)
    except (ValueError, UnicodeDecodeError) as exc:
        print(f"  {name}: JSON illisible : {exc}")
        return
    if not isinstance(obj, dict):
        print(f"  {name}: type={type(obj).__name__}")
        return
    print(f"  {name}: clés racine = {', '.join(map(str, list(obj)[:28]))}")
    found = []
    terms = ("epoch", "conflict", "best", "checkpoint", "resume", "status",
             "train", "source", "selection", "reason", "seed")

    def walk(value, path="", depth=0):
        if len(found) >= max_matches or depth > 6:
            return
        if isinstance(value, dict):
            for key, item in value.items():
                target = f"{path}.{key}" if path else str(key)
                if any(t in str(key).lower() for t in terms) and not isinstance(item, (dict, list)):
                    found.append((target, item))
                if isinstance(item, (dict, list)):
                    walk(item, target, depth + 1)
                if len(found) >= max_matches:
                    return
        elif isinstance(value, list):
            for index, item in enumerate(value[:5]):
                walk(item, f"{path}[{index}]", depth + 1)

    walk(obj)
    for key, value in found:
        print(f"    {key} = {fmt(value)}")
    if not found:
        print("    Aucun champ simple de provenance sélectionné ; consulter le JSON original si nécessaire.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    args = parser.parse_args()
    if not args.archive.is_file():
        parser.error(f"Archive introuvable : {args.archive}")
    try:
        with ZipFile(args.archive, "r") as archive:
            print("=== ROADGUARD-OOD : CONTROLE AVANT B5 (LECTURE SEULE) ===")
            print(f"Archive : {args.archive}")
            protocol_raw = read_member(archive, "evaluation/execution_protocol.json")
            protocol = json.loads(protocol_raw)
            expected = protocol.get("files_sha256", {})
            print(f"B4_epoch_conflict (protocole) : {protocol.get('B4_epoch_conflict', 'non renseigné')}")
            print(f"Checkpoint hash protocole : {protocol.get('checkpoints', {})}")

            configs = {}
            print("\n1. PARAMETRES D'ENTRAINEMENT ARCHIVES")
            for model in MODELS:
                name = f"provenance/{model}/args.yaml"
                raw = read_member(archive, name)
                if name in expected:
                    digest = hashlib.sha256(raw).hexdigest()
                    if digest != expected[name]:
                        raise ValueError(f"SHA-256 incorrect pour {name} : archive/protocole incohérents")
                    print(f"  {model}: SHA-256 args.yaml conforme au protocole")
                configs[model], method = parse_yaml(raw)
                print(f"  {model}: {len(configs[model])} paramètres disponibles ({method})")
            print("\n  PARAMETRE                 B2                             B4")
            print("  " + "-" * 78)
            for key in PARAMS:
                v2 = fmt(configs["B2"].get(key, "[absent]"))
                v4 = fmt(configs["B4"].get(key, "[absent]"))
                flag = " !=" if v2 != v4 else "   "
                print(f"  {key:<24} {v2[:29]:<29} {v4[:29]:<29}{flag}")
            print("\n  Différences sur les paramètres prioritaires :")
            for key in PRIORITY:
                if key not in configs["B2"] or key not in configs["B4"]:
                    print(f"    {key}: non comparable (champ absent d'au moins une configuration)")
                elif str(configs["B2"][key]) != str(configs["B4"][key]):
                    print(f"    {key}: B2={fmt(configs['B2'][key])} ; B4={fmt(configs['B4'][key])}")

            print("\n2. COURBES DE VALIDATION ENREGISTREES")
            for model in MODELS:
                name = f"provenance/{model}/results.csv"
                raw = read_member(archive, name, required=False)
                if raw is None:
                    print(f"  {model}: pas de results.csv à ce chemin")
                else:
                    if name in expected and hashlib.sha256(raw).hexdigest() != expected[name]:
                        raise ValueError(f"SHA-256 incorrect pour {name}")
                    parse_results(raw, model)

            print("\n3. PROVENANCE B4 : PIECES DISPONIBLES")
            for name in ("provenance/B4/status.json",
                         "provenance/B4/scientific_protocol.json",
                         "provenance/B4/archive_manifest.json"):
                print_metadata(read_member(archive, name, required=False), name)

            print("\n4. AVANT DE CHOISIR B5")
            print("  - Ne pas interpréter l'epoch 'best' à partir du seul maximum de results.csv.")
            print("  - Comparer les paramètres B4 à ceux des runs antérieurs B0/B1/B3 si disponibles.")
            print("  - Choisir une seule variable pour B5 ; validation ID exclusivement.")
            print("  - Les mAP test_id/test_ood déjà consultées ne servent pas à choisir B5.")
            print("\nFIN : AUCUN FICHIER MODIFIE ; AUCUNE INFERENCE ; AUCUN ENTRAINEMENT")
    except (BadZipFile, OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"ERREUR : {exc}\n")


if __name__ == "__main__":
    main()
