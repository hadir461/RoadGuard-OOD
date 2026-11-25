# Application : première tranche FastAPI

> Document historique de l'étape 1, avant réception de l'ONNX. L'état courant
> et les preuves d'inférence réelle sont dans [api_step2.md](api_step2.md).

## État réellement inspecté le 20 novembre 2026

- Dépôt Git existant, branche `main`, HEAD `301ca19` (`feat(data): add reproducible YOLO dataset preparation pipeline`), remote `origin` vers `hadir461/RoadGuard-OOD`. Nombreux fichiers d'expériences/rapports déjà non suivis ; aucun commit, reset, changement de branche ou push effectué.
- Python `.venv` : **3.13.13**, Pillow **13.0.0**. Aucun backend applicatif existant à réutiliser. Les modules data/analysis et leurs tests sont conservés.
- B2 disponible : `artifacts/roadguard_B2_fulltrain_artifacts/weights/best.pt`, SHA-256 `ba69e6f703a7a3bf4b08019ea6870bb6c2a9ddf500f0859f8723dc5f66819731`. Une copie existe aussi dans `artifacts/roadguard_B2_visual_review/B2_best.pt`.
- B3 est maintenant effectivement présent dans `artifacts/RoadGuard_B3_Final_Results/weights/` et dans son ZIP. Il reste challenger ; aucun checkpoint n'est chargé par cette tranche.
- Aucun `.onnx` trouvé dans le dépôt hors `.git`/`.venv`, ni dans les archives d'artefacts inspectées. Les packages de données train/val ne sont pas extraits ou réaudités.
- Une recherche ciblée dans Downloads/Desktop n'a trouvé que des exemples ONNX (`sigmoid`, `mul_1`, `logreg_iris`) d'un autre projet de cours, aucun modèle RoadGuard B2. Ils ne sont pas réutilisés.
- FastAPI/Pydantic/Starlette/Uvicorn, multipart et clients HTTP étaient absents ; les petites dépendances applicatives et de test ont été installées dans `.venv`. Les versions exactes testées sont dans `requirements-api.txt`. Le client HTTPX2 évite l'interface HTTPX dépréciée du TestClient Starlette actuel.
- `torch`, `ultralytics`, `onnx`, `onnxruntime` et `numpy` restent absents de cette `.venv`. Aucun paquet lourd installé, aucun téléchargement de poids, aucune inférence de modèle réel, aucun export ou entraînement réalisé.

## Architecture et remplacement du modèle

```text
src/api/
  config.py       Settings, MODEL_PATH et MODEL_VERSION
  schemas.py      contrat Pydantic versionné, classes et boîtes
  inference.py    décodage, contrat Detector, service et rendu PNG
  routes.py       transport HTTP et injection du service
  main.py         create_app(), état applicatif et erreurs JSON
```

`create_app(settings, detector)` permet l'injection explicite d'un moteur pour
les tests. Le contrat `Detector.predict(image_rgb)` retourne des `Detection`
dans l'espace image défini ci-dessous. Les routes ne connaissent pas les tenseurs
ou fichiers de poids. Aucun modèle simulé n'est activable par variable
d'environnement ; il existe seulement dans `tests/test_api.py`.

Par défaut, `UnavailableDetector` ne produit aucune prédiction et répond 503.
Même déposer un fichier ONNX ne suffit pas à activer l'inférence : l'adaptateur
ONNX reste à implémenter après inspection d'un véritable export. Un changement
de `MODEL_VERSION` ne constitue ni un chargement ni une validation du modèle.

Configuration : `MODEL_VERSION=B2` par défaut ; `MODEL_PATH` par défaut :
`artifacts/roadguard_B2_onnx/B2_best.onnx` (**absent**, nouveau dossier prévu pour préserver les artefacts d'entraînement).
Un chemin relatif est résolu depuis la racine du dépôt, indépendamment du
dossier courant. Un `.pt` est signalé `model_format_not_onnx` et jamais exécuté.
Une chaîne vide ou une version mal formée déclenche une erreur de configuration.
La configuration est lue à la création de l'application ; redémarrer le service
après un changement d'artefact, de `MODEL_PATH` ou de `MODEL_VERSION`.

## Contrat HTTP v1.0

| Route | Réponse | État actuel sans ONNX |
| --- | --- | --- |
| `GET /health` | JSON : `status`, `model_ready`, `model_version`, `backend` | 200, `status=ok`, `model_ready=false`, `backend=unavailable` |
| `GET /model/metadata` | JSON : version, disponibilité, motif, nom/SHA de l'artefact s'il existe, classes, limites | 200, `model_artifact_missing` |
| `POST /predict` | `PredictionResponse` JSON, ou erreur structurée | Image valide : 503 ; résultat 200 uniquement testé avec moteur simulé |
| `POST /predict/visualize` | PNG annoté, ou erreur JSON | Image valide : 503 ; PNG 200 uniquement testé avec moteur simulé |

`/health` est un contrôle de vie du service, pas une preuve de disponibilité du
modèle. Le client doit consulter `model_ready`/`ready`. Un résultat de test
simulé porte explicitement `backend=mock`. Il ne mesure aucune performance B2.

Les POST acceptent exactement un champ multipart `file`, sans paramètre de
seuil fourni par le client. Formats acceptés : `image/jpeg` et `image/png`,
vérifiés par décodage Pillow, pas par le nom du fichier. Limites : **10 Mio**
par fichier lu et **20 millions de pixels** ; images animées refusées.
La limite de lecture du fichier n'est pas une limite réseau du corps multipart
avant son analyse par le serveur.

Réponse de prédiction :

- `schema_version="1.0"`, `model_version`, `backend` ;
- `image` : dimensions originales et orientées, `exif_transposed` ;
- `coordinate_system="xyxy_pixels_oriented_image"` ;
- `confidence_threshold=0.25`, fixé dans la configuration du service, sans tuning OOD ;
- `detections` : `class_id`, `class_name`, `confidence`, `bbox` ;
- `inference_ms` : temps observé de l'appel du moteur et validation des détections, hors upload/décodage/rendu. Une durée mock n'est pas une latence du modèle réel.

Mapping : **0=D00, 1=D10, 2=D20, 3=D40**. Chaque boîte contient
`x_min`, `y_min`, `x_max`, `y_max`, flottants finis en pixels continus :
`0 <= x_min < x_max <= width`, idem pour y. Aucune normalisation YOLO dans la
réponse, aucun `+1`. Les dimensions et boîtes se rapportent à l'image après
correction EXIF (rotation/miroir), puis conversion RGB. Un futur moteur devra
inverser son redimensionnement/letterbox dans cet espace avant de retourner
ses boîtes. Aucun clipping silencieux d'une sortie incohérente.

Le service valide toutes les détections avant de conserver celles dont le score
est **>=0.25**, seuil inclus. Une liste vide n'est valide que si un moteur
disponible a effectivement été appelé. Avec un moteur absent, jamais de réponse
200 contenant une fausse liste vide.

Le PNG utilise la même image orientée et les mêmes détections filtrées ; ses
en-têtes incluent `X-Model-Version`, `X-Inference-Backend`,
`X-Coordinate-System`, `X-Detection-Count`. Aucun fichier uploadé ou résultat
n'est conservé dans le dépôt. Le PNG ne conserve pas les métadonnées EXIF.

Erreurs prévues : `{"error":{"code":"...","message":"..."}}` :
400 image vide/corrompue, 413 limites dépassées, 415 type/animation non accepté,
422 requête multipart invalide, 503 modèle indisponible, 500 moteur défaillant
ou sortie violant le contrat. Les détails internes du moteur restent dans les
logs serveur, pas dans la réponse. Les 404/405 standard restent ceux de FastAPI.

## Commandes PowerShell

Depuis la racine, après installation des dépendances légères déjà effectuée :

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-api.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_api.py -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -v

$env:MODEL_VERSION = 'B2'
$env:MODEL_PATH = 'artifacts/roadguard_B2_onnx/B2_best.onnx'
.\.venv\Scripts\python.exe -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

Dans un deuxième terminal, pendant que le serveur tourne :

```powershell
Invoke-RestMethod 'http://127.0.0.1:8000/health'
Invoke-RestMethod 'http://127.0.0.1:8000/model/metadata'
# Remplacer le chemin par une image locale ; réponse 503 attendue sans ONNX.
curl.exe -i -F 'file=@C:\chemin\image.jpg;type=image/jpeg' http://127.0.0.1:8000/predict
# Swagger : http://127.0.0.1:8000/docs
```

Les tests utilisent uniquement des images synthétiques et un moteur injecté ;
ils n'ouvrent aucun modèle ou dataset historique. Ils couvrent le contrat des
quatre classes, coordonnées et seuil, la rotation EXIF, les PNG annotés,
les requêtes invalides, limites, erreurs moteur et absence d'ONNX.

Validation réellement réalisée : **197 tests réussis**, dont **22 applicatifs**,
et `pip check` sans incompatibilité. Un serveur Uvicorn local temporaire a aussi
été lancé : santé/métadonnées accessibles en HTTP, prédiction et visualisation
à 503 avec une image synthétique valide et sans ONNX. Il a ensuite été arrêté.
Le SHA du checkpoint B2 est identique avant/après le travail. Ces vérifications
ne constituent pas un test de modèle ONNX réel.

## Étape suivante proposée, non exécutée

1. Exporter le **B2 best.pt vérifié** en ONNX depuis l'environnement Kaggle
   autorisé, avec Ultralytics **8.4.211**, résolution **640** et configuration
   d'export CPU documentée (précision, batch, opset, NMS intégré ou non). Ne pas
   remplacer B2 par le pretrained ou le challenger B3. Archiver SHA et provenance.
2. Rapatrier cet export à `MODEL_PATH`. Relever réellement noms, types, formes,
   classes et sorties : aucun format de tenseur ONNX n'a été supposé ici.
3. Installer alors seulement les dépendances CPU nécessaires (`onnxruntime`,
   `numpy` ; `onnx` pour les contrôles de graphe). Pour l'export, les dépendances
   absentes localement sont notamment PyTorch/Ultralytics/ONNX ; aucun besoin
   de les installer sur ce Windows pour cette première tranche.
4. Implémenter l'adaptateur ONNX : prétraitement, décodage réel, NMS selon
   l'export, inversion des coordonnées. Vérifier la parité avec la référence
   sur des cas figés et mesurer la latence CPU avant de déclarer l'inférence prête.

B2 reste un modèle de démonstration expérimental, sans robustesse OOD validée.
Aucune modification des poids, des datasets, des splits ou des rapports
scientifiques. Aucune configuration React, MLflow ou Docker à cette étape.

Références techniques : [fichiers multipart FastAPI](https://fastapi.tiangolo.com/tutorial/request-files/),
[injection pour les tests](https://fastapi.tiangolo.com/advanced/testing-dependencies/),
[modèles Pydantic](https://docs.pydantic.dev/latest/concepts/models/),
[installation ONNX Runtime](https://onnxruntime.ai/docs/install/),
[export Ultralytics](https://docs.ultralytics.com/modes/export/).
Les valeurs scientifiques B2 proviennent des fichiers locaux, pas des valeurs
par défaut des documentations actuelles.
