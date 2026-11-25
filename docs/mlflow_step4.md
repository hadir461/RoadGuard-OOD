# MLflow local — import historique RoadGuard-OOD

MLflow **3.18.0**, Python **3.13.13**, Windows. Environnement séparé
`.venv-mlflow` ; le backend continue à charger son ONNX local via `MODEL_PATH`.
MLflow n'est importé ni par les routes, ni par le moteur applicatif.
Aucun entraînement, aucune nouvelle évaluation du dataset, aucune installation
Torch et aucun changement React/FastAPI ne sont nécessaires.

## Installation et lancement PowerShell

Depuis la racine du dépôt :

```powershell
# Seulement sur un poste où cet environnement n'existe pas encore :
python -m venv .venv-mlflow
& .\.venv-mlflow\Scripts\python.exe -m pip install -r requirements-mlflow.txt
# Pour reproduire aussi les versions transitives validées :
# & .\.venv-mlflow\Scripts\python.exe -m pip install -r requirements-mlflow.lock.txt

# Terminal 1, garder ouvert ; Ctrl+C arrête le serveur.
& .\.venv-mlflow\Scripts\python.exe -m src.mlops serve
```

Le lanceur construit les chemins absolus à partir du dépôt, avec des arguments
séparés pour les espaces Windows. Il lance `mlflow server`, uniquement sur
`127.0.0.1:5000`, un worker, avec :

- SQLite : `.local/mlflow/tracking.db` ; registre dans la même base ;
- artefacts locaux : `.local/mlflow/artifacts/`, servis par le proxy MLflow ;
- racine logique : `mlflow-artifacts:/`.

Ces fichiers et l'environnement sont ignorés par Git. Les rapports JSON sont des
preuves versionnables, sans poids ni données. Sauvegarder **la base et le dossier
d'artefacts ensemble**, serveur arrêté, pour conserver les liens et versions.
Ne pas lancer plusieurs importeurs simultanément sur cette base locale.
L'avertissement MLflow « job execution not supported on Windows » concerne ses
jobs distants, inutilisés ici ; tracking, UI et registre sont vérifiés séparément.

## Import et contrôle

Terminal 2, même racine :

```powershell
Start-Process 'http://127.0.0.1:5000'
Invoke-WebRequest 'http://127.0.0.1:5000/health'
& .\.venv-mlflow\Scripts\python.exe -m src.mlops import-history
& .\.venv-mlflow\Scripts\python.exe -m src.mlops verify
# Option : nouvelle preuve JSON, jamais un fichier déjà existant.
# & .\.venv-mlflow\Scripts\python.exe -m src.mlops verify --output reports/mlflow_step4/verification_manual.json
```

Expérience **RoadGuard-OOD-YOLO11n** ; noms exacts :

| Expérience | Run | Train | Pays train | Val ID |
|---|---|---:|---|---:|
| B0 | B0_5k_yolo11n_seed42 | 5 000 | India/Japan | 1 583 |
| B1 | B1_5k_hsvv065_seed42 | 5 000 | India/Japan | 1 583 |
| B2 | B2_fulltrain_yolo11n_seed42 | 12 673 | India/Japan | 1 583 |
| B3 | B3_china_no_repair_yolo11n_seed42 | 14 427 | India/Japan/China_MotorBike | 1 583 |

Tous portent `historical_import=true`. Dates de début/fin MLflow et timestamps
des points = **dates d'import**, pas dates d'entraînement. L'axe `step` conserve
l'époque réelle ; `history.elapsed_seconds` conserve le temps cumulé du CSV.
Les SHA des sources, paramètres et résultats sont réunis dans
`historical_evidence.json` de chaque run. Configurations finales `args.yaml`
prioritaires sur les configurations de préparation ; B3 a réellement
`save_period=1`, contre 5 dans son JSON de préparation.

Les fichiers importés sont explicitement sélectionnés : configs, CSV, manifestes,
résumés/provenances, checkpoints best/last disponibles, courbes/matrices utiles.
Aucune image du dataset ni ZIP de dataset n'est importé.

L'import calcule une empreinte des preuves, puis réutilise le run correspondant.
Une reprise partielle conserve l'ID et n'ajoute que les points absents. Un run
terminé est relu et vérifié. Sources modifiées, run supprimé, doublons ou valeurs
contradictoires provoquent un arrêt, sans création d'un run de remplacement.
Il faut examiner l'écart humainement ; ne pas supprimer la base pour le masquer.

## Lire les métriques dans l'interface

Sélectionner les runs puis **Compare**. Pour les courbes, choisir les clés
`history.val_id.map50_95`, `history.val_id.map50`, les pertes train/validation et
les taux d'apprentissage ; utiliser l'axe **Step**.

- `val_id.best_logged_map50_95` : maximum du journal, avec première époque en
  cas d'égalité ; ne constitue pas une réévaluation du checkpoint `best.pt`.
- `val_id.final_*` : dernière époque, distincte du maximum.
- `validation_e4_640.*` et `validation_e4_896.*` : évaluations sauvegardées B2
  de l'ablation E4, y compris métriques par classe. 896 reste rejeté.
- `test_id.*` : évaluations sauvegardées India/Japan, pas sélection du champion.
- `ood_diagnostic.Czech.*` : diagnostic post hoc Czech, jamais critère de sélection.
- `*.class.D00/D10/D20/D40.*` : valeurs réellement présentes dans les JSON.

Les six évaluations B0/B1/B2 existent. Leurs métriques globales sont importées.
Les évaluations ID B0/B1 ne contiennent pas de scores par classe. Les JSON de
test B3 sont absents. Les scores AP50 par classe sont absents des six résumés de
test ; AP50-95 par classe existe pour les trois Czech et B2 ID. Les CSV train
ne contiennent pas de métriques par classe.

La comparaison du maximum journalisé, sur validation archivée commune, donne
B2 **0,21214**, B3 **0,21518**, soit **+0,00304**, inférieur au seuil préalable
**+0,010**. B2 reste champion. Les manifestes communs ne prouvent pas à eux seuls
les octets effectivement montés lors de chaque entraînement Kaggle. Les sources
China B3 ont été préparées sans Repair, selon la provenance historique conservée.
Czech a déjà été consulté : ce n'est plus un test aveugle.

Versions connues : Ultralytics 8.4.211 pour les six évaluations ; bannières des
notebooks B0/B2 : Python 3.13.16, Torch 2.11.0+cu130, Ultralytics 8.4.211.
Un extrait de preuve avec SHA des notebooks se trouve dans
`reports/mlflow_step4/training_version_evidence.json`. Les notebooks originaux
restent dans Downloads. Versions train Python/Torch B1/B3 non établies ; ne pas
les déduire de la version de Python qui a préparé le dataset.
SHA de l'initialisation originale B0/B1/B2 non établi ; `yolo11n.pt` est configuré.
L'initialisation B3 archivée est vérifiée, sans preuve d'identité binaire avec
l'initialisation historique B2. Commit Git d'entraînement non établi.

## Registre et récupération vérifiée

**Models → RoadGuard-OOD-Detector → version 1 → alias champion**, run parent B2.
Le modèle est enregistré avec le flavor natif `onnx` de MLflow ; son `MLmodel`
contient une signature float32 `[1,3,640,640] → [1,8,8400]` et les exigences
d'environnement. Les fichiers supplémentaires contiennent la provenance
d'origine et la configuration d'inférence applicative. Le SHA attendu est :

```text
741b6d5de32119a7b34110948e933671e186bfb89d1d3b3bb211dff0104cefc3
```

Le graphe est sauvegardé sans données externes, puis son empreinte est vérifiée
avant enregistrement. `verify` télécharge **models:/RoadGuard-OOD-Detector@champion**,
vérifie le flavor, les octets ONNX, la provenance, la configuration et le run
parent. Les sources restent intactes ; les poids ne sont jamais chargés comme
code PyTorch. L'environnement MLflow exige ONNX Runtime CPU pour la validation
du flavor ; cette opération ne lance pas de nouvelle inférence.

Le flavor ONNX représente le **graphe brut** : il ne remplace pas le décodage,
letterbox, inverse des coordonnées et NMS de l'API. L'API garde son chemin local
configuré. La provenance indique encore `parity_test=not_yet_performed` :
intégrité binaire et tests applicatifs ne démontrent pas une parité numérique
complète PyTorch/ONNX. Robustesse OOD non validée, prototype expérimental.

## Tests

```powershell
& .\.venv\Scripts\python.exe -m unittest discover -s tests -v
& .\.venv-mlflow\Scripts\python.exe -m unittest discover -s tests_mlflow -v
& .\.venv-mlflow\Scripts\python.exe -m pip check
Push-Location frontend
npm.cmd test
npm.cmd run build
Pop-Location
```

Les tests MLflow utilisent SQLite, des preuves synthétiques et un graphe ONNX
constant explicitement synthétique ; aucune prédiction ni mesure expérimentale
n'est fabriquée. Ils couvrent reprise, idempotence, refus de sources changées,
détection d'artefact altéré et téléchargement du champion via le flavor réel.
Ils sont séparés pour éviter d'imposer MLflow aux tests de l'application.

## Futur modèle B4 — après validation humaine

Créer une nouvelle expérience/run avec provenance complète et protocole ID
figé ; pour un futur entraînement réellement suivi, ne pas appliquer
`historical_import=true`. Enregistrer son ONNX comme nouvelle version, vérifier
la parité et les contrats applicatifs, ses hashes et les critères ID prédéfinis.
Czech reste exclu de cette sélection. Après décision humaine seulement,
`MlflowClient.set_registered_model_alias('RoadGuard-OOD-Detector', 'champion',
version_validee)` déplacera l'alias. Garder B2 pour retour arrière. Une nouvelle
exécution de l'import historique **refuse de déplacer un champion différent**.
Le changement applicatif de `MODEL_PATH`/`MODEL_VERSION` est une action distincte,
non effectuée à cette étape. Aucun pipeline B4, DVC ou Docker n'est créé ici.

Documentation primaire utilisée : [flavor ONNX MLflow](https://mlflow.org/docs/latest/api_reference/python_api/mlflow.onnx.html),
[registre et alias](https://mlflow.org/docs/latest/ml/model-registry/workflow/).
