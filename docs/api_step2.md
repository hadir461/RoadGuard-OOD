# Étape 2 : B2 ONNX réel sur CPU

## Modèle et environnement réellement vérifiés

L'application utilise maintenant `OnnxDetector`, sans PyTorch, Ultralytics ou
OpenCV sur ce Windows. Une session ONNX Runtime est créée à la construction de
l'application, puis réutilisée entre les requêtes. Les routes et le contrat
Pydantic **1.0** sont conservés. B2 reste le champion initial ; aucun challenger
n'est sélectionné ou évalué dans cette intervention.

| Élément | Valeur observée |
| --- | --- |
| ONNX | `artifacts/roadguard_B2_onnx/B2_best.onnx` |
| Taille | 10 626 942 octets |
| SHA-256 ONNX | `741b6d5de32119a7b34110948e933671e186bfb89d1d3b3bb211dff0104cefc3` |
| Provenance | `artifacts/roadguard_B2_onnx/B2_ONNX_provenance.json` |
| SHA-256 provenance | `23723c26b8ad44430936804d072dffba37d744b4b6fcea7acd9df294966bd239` |
| Checkpoint source déclaré et attendu | `ba69e6f703a7a3bf4b08019ea6870bb6c2a9ddf500f0859f8723dc5f66819731` |
| Provider effectivement chargé | `CPUExecutionProvider`, exclusivement |
| Entrée réellement inspectée | `images`, `tensor(float)`, `[1,3,640,640]` |
| Sortie réellement exécutée | `output0`, `float32`, `[1,8,8400]` |
| Export déclaré et métadonnées intégrées | Ultralytics 8.4.211, opset 17, FP32, statique, sans NMS, non end-to-end |

Versions installées dans `.venv` : **onnxruntime 1.32.0**, **numpy 2.5.5** ;
dépendances transitives ajoutées : flatbuffers 25.12.19, packaging 26.3,
protobuf 7.36.2. Toutes sont épinglées dans `requirements-api.txt`. Les
dépendances HTTP précédentes restent inchangées. `torch`, `ultralytics` et le
package `onnx` restent absents : la validation locale utilise le parseur ONNX
Runtime et les formes/métadonnées du graphe, pas un nouvel `onnx.checker` local.

## Chargement sûr et configuration

Le SHA attendu de B2 est épinglé dans la configuration. Le JSON de provenance ne
suffit pas à autoriser arbitrairement un nouveau modèle : ses SHA doivent
correspondre aux identités attendues. Le chargement valide version, checkpoint
source, classes/ordre, noms/formes/types, export FP32, statique, sans NMS et
métadonnées YOLO embarquées. La session reçoit les **octets qui ont été hashés**,
pas un chemin rouvert après vérification. L'optimisation Runtime reste en mémoire ;
le fichier ONNX n'est pas modifié.

En cas de fichier absent, SHA/provenance incorrects, dépendance absente,
incompatibilité ou erreur de chargement : `model_ready=false`, motif explicite
dans `/model/metadata`, et 503 sur une prédiction valide. Aucun mock de secours.
Une sortie Runtime invalide entraîne une erreur HTTP 500 structurée.

| Variable | Défaut |
| --- | --- |
| `MODEL_VERSION` | `B2` |
| `MODEL_PATH` | `artifacts/roadguard_B2_onnx/B2_best.onnx` |
| `MODEL_PROVENANCE_PATH` | fichier frère `<MODEL_VERSION>_ONNX_provenance.json` |
| `CONFIDENCE_THRESHOLD` | `0.25`, inclusif |
| `NMS_IOU_THRESHOLD` | `0.7` |
| `MAX_DETECTIONS` | `300` |
| `ONNX_INTRA_OP_THREADS` | `1` ; inter-op fixé à 1 |

Pour un futur modèle compatible, `MODEL_SHA256` et
`MODEL_SOURCE_CHECKPOINT_SHA256` doivent explicitement identifier les artefacts
approuvés, avec le bon sidecar et `MODEL_VERSION`. Une version inconnue n'est pas
autorisée automatiquement. Ces options ne sélectionnent pas B3 et ne remplacent
pas une validation scientifique. Redémarrer après tout changement de modèle ou
de configuration ; aucun rechargement implicite entre requêtes.

## Prétraitement et coordonnées

1. Validation JPEG/PNG, limites de 10 Mio et 20 millions de pixels, EXIF et RGB
   déjà implémentés dans `inference.py`, conservés sans changement.
2. Letterbox **640×640**, centré, `auto=False`, conservation des proportions,
   agrandissement autorisé. Gain nominal `min(640/W,640/H)` ; dimensions arrondies
   avec `round`, chacune au moins 1 pixel. Padding RGB **114** ; bord gauche/haut
   `round(padding_total/2-0.1)`, bord opposé complémentaire.
3. Redimensionnement bilinéaire NumPy, échantillonnage demi-pixel, bords
   répliqués, sans élargissement du filtre lors de la réduction. Arrondi uint8
   au plus proche avec demi supérieur. Aucun échange RGB/BGR : Pillow fournit
   déjà RGB. Conversion float32, division par 255, tenseur NCHW contigu.
4. Conservation des dimensions redimensionnées et du padding effectivement
   appliqué. Inversion avec gains `new_W/W` et `new_H/H` pour tenir compte de
   l'arrondi, puis clipping dans l'image orientée. Calcul géométrique restauré
   en float64 ; sortie API toujours en pixels continus, sans `+1`.

Cette interpolation vise le comportement géométrique `INTER_LINEAR` du pipeline
Ultralytics sans ajouter OpenCV. **L'équivalence pixel par pixel avec OpenCV
n'est pas mesurée.** Les détails d'arrondi/fixed-point peuvent différer. La
géométrie est vérifiée par tests de retour aux coordonnées à tolérance 1e-6
pixel sur les cas synthétiques usuels, y compris padding impair et images fines.

## Posttraitement

- Transposition des 8 canaux : `(cx,cy,w,h)` en pixels du canevas 640, puis
  quatre probabilités D00/D10/D20/D40. **Aucun canal objectness supplémentaire**,
  aucune seconde sigmoid ni multiplication fictive des scores.
- Meilleure classe par candidat (`multi_label=False`), égalité de classes
  résolue par l'ID le plus petit. Filtrage score **>= seuil** ; extents bruts
  non positifs écartés. Forme, dtype, valeurs finies et probabilités contrôlés.
- `xywh → xyxy`, NMS gloutonne **par classe**, suppression si **IoU > 0.7**,
  maximum 300. Tri décroissant de confiance, égalités départagées par l'index
  du candidat. Aucun tirage aléatoire ni limite temporelle dépendant de la machine.
- NMS avant inversion/clipping, puis rejet des boîtes devenues d'aire nulle.
  Retour des classes, scores et coordonnées via les schémas existants.

Différences explicites à contrôler lors de la parité : le contrat API préexistant
est inclusif au seuil, alors que le code Ultralytics consulté utilise `>` ;
les égalités de scores peuvent être départagées autrement dans Torch/torchvision ;
les boîtes d'aire nulle après clipping sont rejetées pour respecter l'API.
Le seuil et la NMS n'ont pas été optimisés sur Czech.

`inference_ms` conserve son champ existant : temps du moteur, incluant
prétraitement NumPy, appel Runtime, posttraitement et validation des détections,
hors upload/décodage et dessin PNG. Le temps brut `session.run` est mesuré
séparément dans la preuve locale, pas ajouté au schéma HTTP.

## Preuve réelle conservée

Commande effectivement exécutée :

```powershell
.\.venv\Scripts\python.exe -m src.api.verify_onnx
```

Elle utilise `India_007789` de validation ID, image déjà sélectionnée lors de la
revue visuelle historique, sans modifier l'image, les annotations ou les splits.
Sorties nouvelles :

- `reports/application/onnx_step2/verification.json` : empreintes, provider,
  sortie réellement calculée, quatre statuts HTTP, paramètres et réponse réelle ;
- `reports/application/onnx_step2/prediction.png` : réponse réelle de visualisation,
  inspectée visuellement.
- `reports/application/onnx_step2/uvicorn_smoke.json` : même validation via un
  véritable serveur Uvicorn temporaire et HTTP loopback, quatre réponses 200.
  Temps moteur observé lors de cette requête : **156.20 ms**. Le serveur a été
  arrêté après vérification ; ce test n'est pas un benchmark non plus.

Sur cette exécution : une détection **D40**, score **0.5542525053**,
boîte `(413.5636, 483.4368, 450.7795, 507.1925)` sur une image **720×720**.
Ce constat ne qualifie pas la détection de TP/FP et n'est pas une estimation
de précision globale.

Temps observés : premier appel brut Runtime **93.96 ms** ; moteur API
**199.36 ms**. Session CPU intra-op=1, mesures réalisées pendant d'autres tests
locaux ; **pas un benchmark de latence ou un engagement de performance**.
Les SHA image, ONNX et provenance ont été recomparés après exécution : inchangés.
Le script refuse d'écraser son dossier de sortie ; pour une nouvelle preuve,
fournir un nouveau `--output` sous `reports/`.

## Routes et tests

| Route | Statut effectivement obtenu avec B2 réel |
| --- | --- |
| `GET /health` | 200, `model_ready=true`, `backend=onnxruntime` |
| `GET /model/metadata` | 200, B2, SHA et mapping corrects |
| `POST /predict` | 200 JSON, version B2, score et xyxy réels |
| `POST /predict/visualize` | 200 PNG, étiquettes et en-têtes ONNX réels |

Les 22 tests API sont conservés ; l'ancien cas « adaptateur non implémenté »
vérifie désormais le refus d'un ONNX non approuvé. Les nouveaux tests couvrent
géométrie, interpolation, couleurs, normalisation, seuil, NMS, SHA/provenance,
formes/métadonnées incompatibles, session réutilisée et **trois tests réels B2**
(sortie Runtime, API/PNG, image ID existante). Sans poids locaux, les tests réels
sont explicitement ignorés, pas remplacés par un mock ni déclarés validés.

Résultat réellement obtenu sur ce poste : **216 tests réussis en 118.961 s**,
dont les **19 nouveaux tests ONNX** (trois avec le modèle B2 réel), aucun échec
et aucun test ignoré. `pip check` ne signale aucune incompatibilité.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-api.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_onnx_engine.py -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -v

$env:MODEL_VERSION = "B2"
$env:MODEL_PATH = "artifacts/roadguard_B2_onnx/B2_best.onnx"
.\.venv\Scripts\python.exe -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

Depuis un second terminal :

```powershell
Invoke-RestMethod 'http://127.0.0.1:8000/health'
Invoke-RestMethod 'http://127.0.0.1:8000/model/metadata'
$image = 'data/processed/roadguard_v1/images/val/India__India_007789__8c35d4f88528.jpg'
curl.exe -F "file=@$image;type=image/jpeg" http://127.0.0.1:8000/predict
curl.exe -F "file=@$image;type=image/jpeg" http://127.0.0.1:8000/predict/visualize --output prediction_local.png
```

## Parité PyTorch/ONNX : NON réalisée

Le chargement, l'intégrité, les sorties réelles et le fonctionnement HTTP ne
prouvent pas l'équivalence numérique. Aucun PyTorch local et aucun appel `.pt`
pendant cette étape. Le sidecar d'export original reste inchangé avec son statut
`not_yet_performed` ; la preuve locale indique `not_performed`.

Protocole préparé, non exécuté :

1. Utiliser sur Kaggle le `.pt` et l'ONNX identifiés ci-dessus, Ultralytics
   8.4.211, CPU FP32, batch 1, taille 640 ; enregistrer versions et empreintes.
   Aucun entraînement et aucun changement d'hyperparamètres.
2. Cas figés : images synthétiques de couleurs/ratios connus puis les 16 images
   India/Japan déjà retenues dans `sample_manifest.csv` (`panel=ID`). Pas de
   Czech pour régler le pipeline ou choisir un modèle.
3. D'abord fournir **le même tenseur float32 exact** aux deux moteurs pour
   isoler l'export. Comparer `[1,8,8400]`, finitude, maximum/moyenne des erreurs
   absolues et relatives séparément pour coordonnées et probabilités.
   Critères proposés avant mesure : coordonnées `atol=1e-2, rtol=1e-4`,
   scores `atol=1e-5, rtol=1e-4` ; enregistrer tout échec sans annoncer la parité.
4. Comparer ensuite les prétraitements image (EXIF, letterbox, RGB, padding).
   Mesurer les écarts uint8 ; une différence <=1 niveau est une tolérance
   proposée pour l'interpolation, **pas une propriété déjà vérifiée**.
5. Enfin comparer les sorties après le même posttraitement : appariement
   un-à-un par classe, IoU>=0.99, écart de score<=1e-4 et coordonnées<=1 pixel
   proposés. Rapporter séparément les cas proches des seuils et égalités NMS.
   Un désaccord demande un diagnostic, pas une adaptation sur Czech.

Pas de mAP recalculée, pas de robustesse OOD revendiquée, pas de React/MLflow,
pas de commit/push. Prochaine action proposée : exécuter ce protocole de parité
dans l'environnement autorisé avant une validation de déploiement plus large.

Références primaires consultées :
[LetterBox v8.4.211](https://github.com/ultralytics/ultralytics/blob/v8.4.211/ultralytics/data/augment.py),
[scale_boxes v8.4.211](https://github.com/ultralytics/ultralytics/blob/v8.4.211/ultralytics/utils/ops.py),
[NMS v8.4.211](https://github.com/ultralytics/ultralytics/blob/v8.4.211/ultralytics/utils/nms.py),
[API ONNX Runtime](https://onnxruntime.ai/docs/api/python/api_summary.html).
