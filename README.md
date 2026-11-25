# RoadGuard-OOD
Road Damage Detection with YOLO11 and MLOps

Objectif : détecter les dégradations routières avec YOLO11n, étudier les données
ID/OOD et construire progressivement le suivi MLOps.

## Audit RDD2022

Depuis la racine du dépôt, avec Python 3.10 ou supérieur :

```powershell
python -m src.data.audit --input data/raw/RDD2022 --output reports/eda
python -m unittest discover -s tests -v
```

`--input` accepte un ou plusieurs dossiers. L'exploration est récursive ; les
chemins qui se recouvrent sont dédupliqués. Les extensions JPG/JPEG/PNG/XML sont
reconnues sans distinction de casse. India, Japan et Czech sont identifiés par
leurs dossiers ; les autres emplacements sont regroupés sous `unassigned`.
Les associations utilisent le même nom de base, sans distinction de casse,
dans un même périmètre (parent commun de `images/` et `annotations/`, normalement
`pays/train/`). Aucun appariement ne traverse les pays ou partitions existantes.
Un nom ambigu, par exemple deux extensions d'image pour un XML, est signalé.
Le champ XML `filename` est aussi comparé aux noms disponibles.

Le mode CLI par défaut, `--box-convention rdd2022`, accepte les bornes observées
dans les XML réels : `0 <= xmin < xmax <= width`, de même pour y. Par exemple,
`India_005123.xml` contient `(0, 373, 226, 720)` pour une image de 720 × 720,
et `Japan_000076.xml` contient `(0, 141, 47, 159)` pour 600 × 600. Les exemples
et compteurs de coordonnées sont conservés dans `coordinate_evidence` du JSON.
Les étendues géométriques sont `xmax-xmin` et `ymax-ymin` ; une étendue nulle
est signalée. Ce choix ne prouve pas l'inclusivité des pixels des annotations.
Le contrôle initial reste disponible avec `--box-convention voc` : origine 1,
bords inclus, étendues `xmax-xmin+1`. L'API Python `audit()` garde ce mode initial
et désactive le décodage par défaut pour préserver son comportement existant.

Chaque objet exige une boîte et des dimensions XML entières strictement positives.
Les instances D00/D10/D20/D40 incluent les boîtes invalides ; les statistiques de
boîtes les excluent. Les classes supplémentaires ne sont ni supprimées ni
remappées : elles figurent dans les anomalies et les fréquences de classes
inconnues. Les statistiques globales de boîtes incluent les classes inconnues ;
les statistiques par classe cible les séparent. Les XML sans objet sont comptés
à part et contribuent aux dimensions d'images si leur taille est valide.

Pillow, lorsqu'il est déjà installé, effectue `Image.open()` puis `load()` sur
chaque image, sans sauvegarde ni réparation. Les échecs et différences de taille
avec le XML sont signalés. Sinon, `image_integrity_checked` vaut `false` et le
statut indique explicitement l'absence de Pillow. `--skip-image-verification`
permet un audit des seules métadonnées. Aucun paquet n'est installé par le script.

Fichiers générés dans `--output` :

- `summary.json` : résumé global et par pays, anomalies détaillées et statistiques.
- `country_summary.csv` : fichiers, objets, associations et décodages par pays.
- `class_counts.csv` : instances et boîtes valides par pays et classe, plus classes inconnues.
- `dimension_statistics.csv` : effectif, minimum, maximum, moyenne et médiane des
  dimensions XML, dimensions/aires/ratios des boîtes et aires relatives ; aussi par classe cible.
- `anomalies.csv` : erreurs XML, dimensions, classes, boîtes, noms, doublons et décodage.
- `missing_associations.csv` : images sans XML et XML sans image, avec pays et partition.

Les CSV sont encodés en UTF-8 avec BOM pour Excel. Les statistiques de dimensions
d'images proviennent des XML, même lorsque le décodage est activé. Une statistique
sans observation a un effectif nul et des valeurs `null`, jamais des résultats inventés.

Les sources sont ouvertes en lecture seule. Le dossier de sortie doit être hors
des dossiers d'entrée. Chaque lancement actualise les six rapports dans ce dossier.
Un dossier vide produit un rapport à zéro avec
`dataset_found: false`. Les erreurs d'accès aux entrées donnent un code de sortie
1 ; les alertes de qualité XML sont consignées dans le rapport et n'empêchent pas
un audit terminé de retourner 0.

État lors de la première version de cet audit : données RDD2022 extraites localement, sans modification
des données brutes. Aucun split, conversion YOLO, entraînement, résultat ID/OOD
ou service applicatif n'est encore produit. Czech reste un domaine d'évaluation
OOD et ne doit jamais servir à l'entraînement ou à la sélection du modèle.
Les 16 tests initiaux sont conservés ; les nouveaux tests utilisent uniquement
des XML et images synthétiques explicitement identifiés comme tels.

## Backend applicatif — B2 ONNX CPU

Le dépôt contient désormais les préparations et expériences ultérieures à cet
audit. B2 est le modèle de démonstration ; B3 reste un challenger. Le backend
FastAPI modulaire est dans `src/api/` : `/health`, `/model/metadata`, `/predict`
et `/predict/visualize`. L'export B2 est maintenant disponible localement dans
`artifacts/roadguard_B2_onnx/B2_best.onnx` : session ONNX Runtime CPU réutilisée,
SHA/provenance vérifiés, letterbox 640, NMS par classe et coordonnées xyxy dans
l'image orientée. Les tests couvrent des moteurs simulés et l'inférence B2 réelle.
Un modèle absent, non approuvé ou incompatible reste indisponible (POST à 503).
La parité numérique PyTorch/ONNX n'a pas encore été mesurée.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-api.txt
$env:MODEL_VERSION = "B2"
$env:MODEL_PATH = "artifacts/roadguard_B2_onnx/B2_best.onnx"
.\.venv\Scripts\python.exe -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Configuration `MODEL_PATH` / `MODEL_VERSION`, contrat de coordonnées et étapes
restantes et preuves locales : [documentation ONNX réelle](docs/api_step2.md).

## Interface React — première intégration réelle

Le frontend Vite/React est dans `frontend/`. Il importe une photo JPEG/PNG,
appelle FastAPI et rend les boîtes depuis le JSON de `/predict`, avec scores,
coordonnées et temps moteur. Un recours explicite au PNG serveur est proposé
uniquement si les dimensions orientées de l'aperçu sont incompatibles.
Aucun mock n'est utilisé par défaut. Les métadonnées et la connexion sont
chargées à l'ouverture, sans polling.

Terminal 1, depuis la racine :

```powershell
$env:MODEL_VERSION = "B2"
$env:MODEL_PATH = "artifacts/roadguard_B2_onnx/B2_best.onnx"
.\.venv\Scripts\python.exe -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

Terminal 2, depuis la racine :

```powershell
Set-Location frontend
# Installation initiale sur un poste vierge : npm.cmd ci
$env:VITE_API_BASE_URL = "http://127.0.0.1:8000"
npm.cmd run dev
```

Interface : `http://127.0.0.1:5173`. Tests/build : `npm.cmd test` et
`npm.cmd run build` dans `frontend/`. CORS autorise par défaut uniquement
`http://localhost:5173` et `http://127.0.0.1:5173` ; variable configurable
`CORS_ALLOW_ORIGINS`. Les schémas Pydantic et les routes sont conservés.

L'intégration HTTP réelle avec B2 est vérifiée. Le contrôle visuel dans Chrome
est resté bloqué par l'expiration de l'autorisation de l'outil ; les tests
jsdom ne le remplacent pas. Commandes et portée des preuves :
[documentation frontend](docs/frontend_step3.md).

## MLflow local — expériences historiques et registre B2

MLflow est isolé dans `.venv-mlflow`, sans dépendance au démarrage de l'API.
Depuis la racine, terminal 1 :

```powershell
& .\.venv-mlflow\Scripts\python.exe -m src.mlops serve
```

Terminal 2 :

```powershell
& .\.venv-mlflow\Scripts\python.exe -m src.mlops import-history
& .\.venv-mlflow\Scripts\python.exe -m src.mlops verify
Start-Process 'http://127.0.0.1:5000'
```

Quatre imports historiques B0–B3 (`historical_import=true`), courbes par époque,
validation/test ID et diagnostic Czech séparés. B2 reste champion initial :
gain validation B3 de +0,00304 sous le seuil +0,010. Registre
`RoadGuard-OOD-Detector`, flavor ONNX et alias `champion` ; téléchargement et
SHA vérifiés. Base SQLite et artefacts dans `.local/mlflow/`, hors Git.
Installation, tests, limites des preuves et procédure future :
[MLflow étape 4](docs/mlflow_step4.md).

## RoadGuard Intelligence — console d'analyse

La refonte visuelle conserve le client FastAPI B2, l'orientation EXIF et les
boîtes SVG. Résultats à côté de l'image sur desktop, détails de détection sans
nouvelle inférence et traçabilité accessible. Aucune nouvelle dépendance.
Lancement : `npm.cmd run dev` dans `frontend/`, puis `http://127.0.0.1:5173`.
Tests, design system et limites de revue navigateur :
[documentation de la console](docs/ui_premium.md).

### Console Light Premium

Cinq vues locales : vue d'ensemble, analyse routière, modèle IA, expériences
historiques vérifiées et présentation du projet. Sidebar rétractable/mobile,
logo SVG original et surfaces claires, sans nouvelle dépendance. L'état de
l'analyse B2 est conservé entre les vues, sans inférence supplémentaire.
Accès : `http://127.0.0.1:5173/#/overview`.
[Design, commandes et limites de validation visuelle](docs/light_redesign.md).

### Console V2 — dashboard et navigation

Six vues, dont Aide/FAQ, avec graphiques historiques B0–B3 vérifiés et
répartition des détections de la session. Pages modulaires, sidebar animée,
composants partagés et Motion 14.14.0 ; le parcours B2 ONNX reste préservé.
51 tests React, build Vite et contrôle HTTP B2 réels réussis. La revue pixel
desktop/mobile reste à réaliser : navigateur contrôlé indisponible.
[Sources, commandes et bilan V2](docs/frontend_redesign_v2.md).

### Console V3 — inspection et analytics

La version actuelle ouvre le Dashboard : sidebar sombre, navigation directe,
titres techniques, graphiques interactifs et 200 époques historiques B0–B3
vérifiées. Analyse avec zoom, déplacement et curseur avant/après local, sans
inférence supplémentaire. B2 ONNX et les contrats FastAPI sont préservés.
Accès : `http://127.0.0.1:5173/#/overview`.
La validation visuelle navigateur reste bloquée et n'est pas annoncée comme
réussie. [Documentation et preuves V3](docs/frontend_redesign_v3.md).
