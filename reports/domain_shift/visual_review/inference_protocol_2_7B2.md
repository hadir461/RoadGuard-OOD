# Phase 2.7B2 — protocole figé, inférence NON exécutée

## État réel de cette préparation

32 paires copiées indépendamment : India 8 / Japan 8 en validation ID ; Czech 16 en test_ood diagnostique post hoc.
L'échantillon 2.7B1, ses chemins relatifs, ses labels et ses noms sont conservés sans resélection.
Les données brutes, les splits, les poids sources et les rapports précédents restent en lecture seule.
Aucun accès à un notebook Kaggle n'est configuré ici. Aucun import Torch/Ultralytics ou appel predict n'a été exécuté localement.
Les résultats TP/FP/FN et les six livrables de résultats ne sont pas encore disponibles : ils demandent votre validation puis une exécution Kaggle.

## Fichiers à transférer dans un Dataset Kaggle privé

- ZIP : `C:\Users\PC\Documents\ING5\projet dp_mlops\RoadGuard-OOD\artifacts\roadguard_B2_visual_review\roadguard_visual_review_32.zip` (2053409 octets), SHA-256 `169c4289eb874c383573f30bca29beae3cb9d07a8e20d8d781e87f205bca5739`.
- Checkpoint COPIÉ : `C:\Users\PC\Documents\ING5\projet dp_mlops\RoadGuard-OOD\artifacts\roadguard_B2_visual_review\B2_best.pt`, nommé `B2_best.pt`, SHA-256 `ba69e6f703a7a3bf4b08019ea6870bb6c2a9ddf500f0859f8723dc5f66819731`.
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
    assert len(matches) == 1, f'Attacher un seul fichier valide {name} ; trouvé {len(matches)}'
    return matches[0]

MANIFEST = unique_by_sha('sample_manifest.csv', '078a54173909b1bbc7f7ca1803087b537db92843348cf6fd3a3525191cf61a89')
ROOT = MANIFEST.parent
WEIGHTS = unique_by_sha('B2_best.pt', 'ba69e6f703a7a3bf4b08019ea6870bb6c2a9ddf500f0859f8723dc5f66819731')
INFER = unique_by_sha('infer_visual_review.py', '60c487e9260211cfe9106d49c3616e02019a179214845a4e2c3458fb8922ad84')
ANALYZE = unique_by_sha('analyze_visual_errors.py', 'c5e5a0683a5e1d48271a53c8eb8f3af2fe42b037e7cb3e98db2c33207babfde2')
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
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m src.analysis.infer_visual_review `
  --root artifacts/roadguard_B2_visual_review/roadguard_visual_review_32 `
  --checkpoint artifacts/roadguard_B2_visual_review/B2_best.pt --verify-only
# Après retour des vrais exports Kaggle (aucun Torch nécessaire pour analyser) :
.\.venv\Scripts\python.exe -m src.analysis.analyze_visual_errors `
  --root artifacts/roadguard_B2_visual_review/roadguard_visual_review_32 `
  --predictions CHEMIN_EXPORTS/predictions_B2_32.csv `
  --output reports/domain_shift/visual_review/errors_B2_32
```

Référence des options : [configuration officielle 8.4.211](https://github.com/ultralytics/ultralytics/blob/v8.4.211/ultralytics/cfg/default.yaml).
Validation syntaxique et tests synthétiques locaux effectués séparément ; aucune compatibilité GPU ne sera affirmée avant exécution Kaggle.
