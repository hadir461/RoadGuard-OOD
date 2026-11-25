"""Package exactly the approved 2.7B1 sample; never load a model or infer."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import zipfile

from . import infer_visual_review as common
from .visual_review import CHECKPOINT


PREFIX = "roadguard_visual_review_32"
RUNTIMES = ("infer_visual_review.py", "analyze_visual_errors.py")


def instructions(summary):
    """Actual local paths/hashes; Kaggle paths are discovered, never assumed."""
    return f'''# Phase 2.7B2 — protocole figé, inférence NON exécutée

## État réel de cette préparation

32 paires copiées indépendamment : India 8 / Japan 8 en validation ID ; Czech 16 en test_ood diagnostique post hoc.
L'échantillon 2.7B1, ses chemins relatifs, ses labels et ses noms sont conservés sans resélection.
Les données brutes, les splits, les poids sources et les rapports précédents restent en lecture seule.
Aucun accès à un notebook Kaggle n'est configuré ici. Aucun import Torch/Ultralytics ou appel predict n'a été exécuté localement.
Les résultats TP/FP/FN et les six livrables de résultats ne sont pas encore disponibles : ils demandent votre validation puis une exécution Kaggle.

## Fichiers à transférer dans un Dataset Kaggle privé

- ZIP : `{summary['zip_path']}` ({summary['zip_bytes']} octets), SHA-256 `{summary['zip_sha256']}`.
- Checkpoint COPIÉ : `{summary['checkpoint_path']}`, nommé `B2_best.pt`, SHA-256 `{common.B2_SHA}`.
- Les deux scripts du même dossier : `infer_visual_review.py` et `analyze_visual_errors.py`.
- Optionnel : `package_summary.json`, pour conserver les empreintes et l'état de préparation.

Le ZIP contient uniquement 32 images, 32 labels, le manifeste 2.7B1 octet pour octet, `protocol.json` et `SHA256SUMS.json`.
Les noms et les sous-dossiers `images/val`, `labels/val`, `images/test_ood`, `labels/test_ood` sont conservés.
Le checkpoint et les scripts sont séparés du ZIP d'images, sans fichier train ni test_id.
Les empreintes protègent la cohérence avec les fichiers locaux validés ; elles ne constituent pas une signature cryptographique.
Après import privé, ouvrir un notebook GPU et utiliser Add Input pour attacher ces fichiers. Aucun slug ou montage n'est présumé.

## Paramètres figés avant toute prédiction

Modèle : exclusivement B2_best.pt de SHA ci-dessus ; Ultralytics 8.4.211 ; D00=0, D10=1, D20=2, D40=3.
imgsz=640, batch=16, conf prédiction=0.001, NMS iou=0.7, max_det=300, agnostic_nms=False, augment=False.
Compléments figés pour cette exécution diagnostique : GPU device=0, rect=False (letterbox carré 640), quantize=32 (FP32), classes=None,
seed=42, deterministic=True, compile=False, tile=False ; aucune sauvegarde automatique sur les entrées.
Ce ne sont pas des affirmations sur les options non archivées des anciens runs.
Les images sont chargées en PIL RGB sans rotation EXIF ; leur orientation EXIF est vérifiée égale à 1 ; Ultralytics convertit vers BGR.
Deux lots de 16 images sont soumis dans l'ordre exact du manifeste, jamais depuis une exploration globale de dossiers.
La correspondance des pixels originaux de chaque résultat est vérifiée avant export en xyxy dans le repère original.

Diagnostic : score >=0.25, figé avant l'analyse ; appariement IoU >=0.50 de même classe, continu sans +1.
Par image : tri décroissant du score, égalité par index de prédiction ; meilleure GT libre, égalité par index GT.
Appariement glouton un-à-un, sans second passage ni optimisation de seuil.
TP = prédiction appariée, FP = prédiction active non appariée, FN = GT non appariée. Les scores <0.25 restent dans l'export mais pas dans les FP.
Le seuil de diagnostic n'est ni le seuil de prédiction ni le seuil NMS.

## Kaggle — cellule 1 : inventaire, vérifications, aucune inférence

Si nécessaire, installer seulement la version Ultralytics dans Kaggle, jamais sur Windows :
`%pip install --no-deps ultralytics==8.4.211`
Cette commande est à exécuter manuellement si le runtime GPU possède déjà ses dépendances ; redémarrer le kernel si nécessaire.

```python
from pathlib import Path
import hashlib, json, subprocess, sys
from importlib.metadata import version

INPUT = Path('/kaggle/input')
assert INPUT.is_dir(), 'Ce notebook doit tourner sur Kaggle'
def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()
def unique_by_sha(name, expected):
    candidates = list(INPUT.rglob(name))
    print(name, [str(p) for p in candidates])
    matches = [p for p in candidates if sha(p) == expected]
    assert len(matches) == 1, f'Attacher un seul fichier valide {{name}} ; trouvé {{len(matches)}}'
    return matches[0]

MANIFEST = unique_by_sha('sample_manifest.csv', '{common.MANIFEST_SHA}')
ROOT = MANIFEST.parent
WEIGHTS = unique_by_sha('B2_best.pt', '{common.B2_SHA}')
INFER = unique_by_sha('infer_visual_review.py', '{summary['scripts_sha256']['infer_visual_review.py']}')
ANALYZE = unique_by_sha('analyze_visual_errors.py', '{summary['scripts_sha256']['analyze_visual_errors.py']}')
assert INFER.parent == ANALYZE.parent, 'Placer les deux scripts côte à côte dans le Dataset privé'
assert version('ultralytics') == '8.4.211'
print('ROOT:', ROOT, 'WEIGHTS:', WEIGHTS)
subprocess.run([sys.executable, str(INFER), '--root', str(ROOT),
                '--checkpoint', str(WEIGHTS), '--verify-only'], check=True)
```

Si aucun manifeste extrait n'est trouvé, consulter d'abord `list(INPUT.rglob('*.zip'))` et vérifier le SHA du ZIP indiqué plus haut.
Ne pas utiliser une extraction arbitraire comme validation : le script doit ensuite vérifier tous les fichiers et les chemins du package.
Les cellules échouent si les inputs sont absents, ambigus, modifiés ou si un autre modèle est fourni ; elles ne téléchargent aucun poids.

## Kaggle — cellule 2 : UNIQUEMENT après validation humaine

```python
HUMAN_APPROVED = False  # mettre True uniquement après validation explicite
assert HUMAN_APPROVED, 'STOP : validation humaine requise avant toute inférence'
PRED = Path('/kaggle/working/roadguard_B2_review_predictions')
assert not PRED.exists(), 'Choisir un nouveau dossier, ne pas écraser une exécution'
subprocess.run([sys.executable, str(INFER), '--root', str(ROOT),
                '--checkpoint', str(WEIGHTS), '--output', str(PRED), '--approved'], check=True)
```

Cette cellule produit `predictions_B2_32.csv` et `inference_run.json`.
Toutes les boîtes retournées après NMS à conf>=0.001 sont exportées, dans la limite fixée de 300 par image.
Une ligne `no_predictions` distingue une image vide d'un export incomplet. Les indices sont à base zéro.
La provenance contient les SHA, les versions effectivement utilisées, les paramètres du predictor, le GPU et les comptes par image.
Les images atteignant max_det sont signalées ; conserver aussi les logs du notebook pour les avertissements de limite de temps NMS.
Un dépassement de limite ne doit pas déclencher un réglage automatique du protocole à partir de Czech.
La graine et le déterminisme ne garantissent pas des égalités NMS identiques entre matériels ou versions CUDA.

## Kaggle — cellule 3 : analyse sans nouvelle inférence

```python
ERRORS = Path('/kaggle/working/roadguard_B2_review_errors')
subprocess.run([sys.executable, str(ANALYZE), '--root', str(ROOT),
                '--predictions', str(PRED / 'predictions_B2_32.csv'),
                '--output', str(ERRORS)], check=True)
```

Produits attendus : `errors_B2_32.csv`, `error_summary_32.csv`, `visual_errors_ID.png`, `visual_errors_Czech.png`, `diagnostic_2_7B2.md`.
Télécharger ces fichiers ET `predictions_B2_32.csv` ET `inference_run.json`, ainsi que les logs du notebook.
Le fichier errors inclut TP/FP/FN ; aucune ligne n'est créée pour un vrai négatif sans GT ni prédiction active.
Toutes les 32 images restent néanmoins présentes dans l'export, les contrôles et les planches.

## Interprétation scientifique

Planches : GT vert à gauche ; à droite TP bleu / FP rouge sur les boîtes prédites, FN orange sur les GT manquées.
Les mauvais IDs de classe produisent un FP et un FN, sans appariement interclasse.
Les hypothèses `class_confusion_candidate` (IoU>=0.50, autre classe) et `localization_candidate` (même classe, 0<IoU<0.50)
sont des relations géométriques à inspecter, pas des causes établies. Elles ne changent jamais les comptes.
Les GT sous le seuil de confiance, les détections concurrentes et les indices associés sont documentés lorsque possible.
Les objets hors cible ignorés dans mixed et les omissions de GT peuvent provoquer des FP seulement apparents.
Une image sans cible annotée ne prouve pas l'absence de dégradation. Les statuts sont relatifs aux annotations disponibles.
Aucune mAP représentative n'est calculée sur ces quotas ; aucun résultat Czech ne sert à sélectionner B3 ou ajuster les seuils.

## Vérification PowerShell et analyse locale ultérieure

```powershell
.\\.venv\\Scripts\\python.exe -m unittest discover -s tests -v
.\\.venv\\Scripts\\python.exe -m src.analysis.infer_visual_review `
  --root artifacts/roadguard_B2_visual_review/roadguard_visual_review_32 `
  --checkpoint artifacts/roadguard_B2_visual_review/B2_best.pt --verify-only
# Après retour des vrais exports Kaggle (aucun Torch nécessaire pour analyser) :
.\\.venv\\Scripts\\python.exe -m src.analysis.analyze_visual_errors `
  --root artifacts/roadguard_B2_visual_review/roadguard_visual_review_32 `
  --predictions CHEMIN_EXPORTS/predictions_B2_32.csv `
  --output reports/domain_shift/visual_review/errors_B2_32
```

Référence des options : [configuration officielle 8.4.211](https://github.com/ultralytics/ultralytics/blob/v8.4.211/ultralytics/cfg/default.yaml).
Validation syntaxique et tests synthétiques locaux effectués séparément ; aucune compatibilité GPU ne sera affirmée avant exécution Kaggle.
'''


def build(repo, destination, protocol_report):
    repo, destination, protocol_report = Path(repo).resolve(), Path(destination).resolve(), Path(protocol_report).resolve()
    if destination.exists() or protocol_report.exists():
        raise ValueError("Output already exists; refuse to overwrite")
    if not destination.is_relative_to(repo / "artifacts") or not protocol_report.is_relative_to(repo / "reports/domain_shift/visual_review"):
        raise ValueError("New outputs must stay in artifacts and visual_review")
    source = repo / "data/processed/roadguard_v1"
    manifest = repo / "reports/domain_shift/visual_review/sample_manifest.csv"
    checkpoint = repo / CHECKPOINT
    if common.sha(manifest) != common.MANIFEST_SHA or common.sha(checkpoint) != common.B2_SHA:
        raise ValueError("Approved manifest/checkpoint SHA mismatch")
    protected = {p: common.sha(p) for p in (repo / "reports/domain_shift").rglob("*") if p.is_file()}
    protected[checkpoint] = common.sha(checkpoint)
    rows = common.read_csv(manifest)
    if len(rows) != 32:
        raise ValueError("Frozen manifest needs exactly 32 images")
    destination.mkdir(parents=True)
    package = destination / PREFIX
    package.mkdir()
    for row in rows:
        for key in ("image", "label"):
            relative = row[key + "_path"]
            original, copied = common.safe_path(source, relative), common.safe_path(package, relative)
            if common.sha(original) != row[key + "_sha256"]:
                raise ValueError(f"Source SHA mismatch: {relative}")
            protected[original] = row[key + "_sha256"]
            copied.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(original, copied)
            if os.path.samefile(original, copied):
                raise ValueError("Copies must be independent")
    shutil.copyfile(manifest, package / "sample_manifest.csv")
    common.write_json(package / "protocol.json", common.protocol())
    sums = {p.relative_to(package).as_posix(): common.sha(p) for p in sorted(package.rglob("*")) if p.is_file()}
    common.write_json(package / "SHA256SUMS.json", sums)
    weight_copy = destination / "B2_best.pt"
    shutil.copyfile(checkpoint, weight_copy)
    common.verify_package(package, weight_copy)
    scripts = {}
    for name in RUNTIMES:
        path = repo / "src/analysis" / name
        shutil.copyfile(path, destination / name)
        scripts[name] = common.sha(path)
        if common.sha(destination / name) != scripts[name]:
            raise ValueError("Runtime copy SHA mismatch")
    archive = destination / f"{PREFIX}.zip"
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for path in sorted(package.rglob("*")):
            if path.is_file():
                info = zipfile.ZipInfo(f"{PREFIX}/{path.relative_to(package).as_posix()}", date_time=(1980, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = 0o100644 << 16
                z.writestr(info, path.read_bytes())
    with zipfile.ZipFile(archive) as z:
        expected = {f"{PREFIX}/{p.relative_to(package).as_posix()}": common.sha(p) for p in package.rglob("*") if p.is_file()}
        if len(z.infolist()) != len(expected) or set(z.namelist()) != set(expected):
            raise ValueError("ZIP file inventory differs")
        for name, digest in expected.items():
            with z.open(name) as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                    raise ValueError("ZIP SHA mismatch")
    if os.path.samefile(checkpoint, weight_copy) or common.sha(weight_copy) != common.B2_SHA:
        raise ValueError("Checkpoint copy changed/not independent")
    if any(common.sha(path) != digest for path, digest in protected.items()):
        raise ValueError("A protected input or previous report changed")
    summary = {"schema": "roadguard_2_7B2_preparation_v1", "images": 32, "labels": 32,
               "countries": common.COUNTS, "package_files": len(expected), "source_files_preserved": True,
               "previous_reports_preserved": True, "manifest_sha256": common.MANIFEST_SHA,
               "checkpoint_path": str(weight_copy), "checkpoint_sha256": common.B2_SHA,
               "zip_path": str(archive), "zip_bytes": archive.stat().st_size, "zip_sha256": common.sha(archive),
               "scripts_sha256": scripts, "protocol_sha256": common.sha(package / "protocol.json"),
               "inference_executed": False, "kaggle_runtime_tested": False}
    common.write_json(destination / "package_summary.json", summary)
    with protocol_report.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(instructions(summary))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--destination", type=Path, default=Path("artifacts/roadguard_B2_visual_review"))
    args = parser.parse_args()
    print(json.dumps(build(args.repo, args.destination, args.repo / "reports/domain_shift/visual_review/inference_protocol_2_7B2.md"), indent=2))


if __name__ == "__main__":
    main()
