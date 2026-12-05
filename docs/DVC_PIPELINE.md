# RoadGuard-OOD — Pipeline DVC smoke

État documentaire au **5 décembre 2026**. Le pipeline M2 a été implémenté et exécuté
localement avec succès. Cette page décrit les fichiers et rapports présents ; aucune
installation, réexécution, évaluation ou inférence n'est lancée pour sa rédaction.
Les six sorties finales smoke sont synchronisées sur Google Drive via `roadguard_remote`
depuis M2.10.B. Les métadonnées M2, dont `dvc.lock`, ne sont pas encore publiées sur
GitHub. Aucune restauration indépendante des sorties smoke n'a été réalisée.

## 1. Périmètre technique et historique scientifique

Le [versioning historique M1](DVC_VERSIONING.md) couvre toujours **8 datasets,
7 modèles entraînés et 9 artefacts (7 PT et 2 ONNX), soit 17 pointeurs `.dvc`**.
Il décrit leur conservation et leur récupération, indépendamment du pipeline M2.
Les réserves de sécurité et de portabilité de ce document restent ouvertes.

Le smoke teste l'enchaînement technique données → entraînement → évaluation → ONNX.
Il n'est **pas une huitième expérimentation scientifique du benchmark**. B5_DG reste
le Champion scientifique, MLflow V2 ; B2 reste le rollback V3. Aucune promotion,
modification du registre ou substitution du modèle FastAPI n'est effectuée par M2.

La seule source est `data/processed/roadguard_b0_5k/`, avec ses splits train/val gelés.
La sélection conserve 32 images train et 16 images val ID, seed 42, sans déplacement
entre splits. Test ID, Norway DEV et Czech OOD ne sont pas consultés par le pipeline.
`scientific_comparison=false` et `promote_model=false` sont obligatoires.

## 2. Configuration, graphe et provenance

| Fichier ou mécanisme | Rôle réel |
|---|---|
| [params.yaml](../params.yaml) | Profil smoke, source, tailles de sélection, seed et paramètres train/evaluate/export, chargés avec `yaml.safe_load` et contrôlés explicitement |
| [dvc.yaml](../dvc.yaml) | Six commandes, dépendances de code/fichiers/environnement, sections de paramètres et sorties distinctes |
| [dvc.lock](../dvc.lock) | Généré par DVC lors de l'exécution ; enregistre commandes, valeurs des paramètres et empreintes des entrées/sorties ; ne pas fabriquer ou éditer manuellement |
| Cache DVC local | Contenu adressé par empreinte MD5, avec manifestes `.dir` pour les dossiers ; sorties des six stages conservées en cache |
| Rapports JSON | SHA-256 et tailles des fichiers consommés/produits, versions, paramètres effectifs, statistiques et limites de validation |

Les SHA-256 du YAML complet sont conservés comme **provenance historique**. Les valeurs
et empreintes des sections pertinentes déterminent la compatibilité entre étapes ;
les contrôles du YAML complet pendant une opération refusent une modification concurrente.
Une empreinte prouve une cohérence d'octets, pas la confiance à accorder à un checkpoint PT.

```mermaid
flowchart TD
    B0["B0 gelé : train / val ID<br/>pointeur .dvc historique"] --> V["validate_data<br/>data_validation.json"]
    B0 --> P["prepare_data<br/>dataset indépendant"]
    V --> P
    P --> T["train<br/>best.pt + train_report.json"]
    V --> T
    T --> E["evaluate<br/>metrics.json + evaluation_report.json"]
    P --> E
    E --> X["export_onnx<br/>model.onnx + export_report.json"]
    T --> X
    X --> C["validate_export<br/>validation_report.json"]
    P --> C
    Q["params.yaml : sections consommées"] -.-> V
    Q -.-> T
    Q -.-> E
    Q -.-> X
    Q -.-> C
```

Le diagramme montre les dépendances principales. `dvc.yaml` déclare aussi le rapport
de validation et le dataset pour les étapes aval, les rapports/checkpoints précis,
ainsi que les modules importés indirectement.

| Stage | Sections de paramètres suivies par DVC |
|---|---|
| `validate_data`, `prepare_data` | `pipeline`, `data` |
| `train` | `pipeline`, `data`, `train` |
| `evaluate` | `pipeline`, `data`, `train`, `evaluate` |
| `export_onnx`, `validate_export` | `pipeline`, `data`, `train`, `evaluate`, `export` |

`params.yaml` n'est pas une dépendance globale `deps` de chaque étape : cela évite
qu'un changement exclusivement export invalide les données et l'entraînement.
Les seeds data/train doivent rester identiques. Les dépendances aux modules sont
conservatrices : une modification de `data.py` affecte aussi ses consommateurs.

## 3. Les six stages

Toutes les commandes ci-dessous partent de la racine, avec des interpréteurs explicites.
Les sorties sont relatives à `pipeline_runs/smoke/`. Les CLI directes refusent les
écrasements manuels ; pour une reproduction, utiliser DVC comme décrit en section 5.

### 3.1. validate_data

- **Objectif/module :** inventorier et valider B0, puis sélectionner le smoke ; [src/pipeline/data.py](../src/pipeline/data.py).
- **Commande :** `& .\.venv-dvc\Scripts\python.exe -B -m src.pipeline.data validate --params params.yaml`.
- **Dépendances :** dataset B0 complet, `src/__init__.py`, `src/pipeline/__init__.py`, `data.py`, `requirements-dvc.txt`, `requirements-dvc.lock.txt`.
- **Paramètres :** `pipeline` et `data` : profil/sortie/indicateurs de sécurité ; source, splits, 32/16 images, seed 42 et ordre D00/D10/D20/D40.
- **Sortie :** `data_validation.json`, inventaires et statistiques séparés source/sélection, chemins relatifs à la racine du dataset et SHA-256 individuels.
- **Contrôles/échec :** YAML, associations individuelles, noms ambigus ou communs train/val, classes entières 0–3, cinq valeurs YOLO, coordonnées finies normalisées et largeur/hauteur strictement positives. Labels vides acceptés. Seuls les coins dérivés tolèrent `1e-6` d'arrondi ; aucun label n'est corrigé. Refus des chemins dangereux et fichiers liés ; création exclusive du rapport, retrait du seul rapport partiel en cas d'échec d'écriture. CLI en erreur : code 1.

La couverture des quatre classes est construite par split sur des chemins triés,
avec un générateur local `Random(seed)`, une couverture minimale puis remplissage.
Un effectif ou une couverture impossible provoque un échec explicite. Cet échantillon
contraint n'est pas un échantillonnage statistiquement non biaisé. Aucun décodage
intégral des images source ni contrôle de quasi-doublons n'est revendiqué ici.

### 3.2. prepare_data

- **Objectif/module :** copier indépendamment les 48 couples sélectionnés ; [src/pipeline/data.py](../src/pipeline/data.py).
- **Commande :** `& .\.venv-dvc\Scripts\python.exe -B -m src.pipeline.data prepare --params params.yaml`.
- **Dépendances :** celles de `validate_data`, plus `data_validation.json` ; la source est relue pour refuser un rapport obsolète.
- **Paramètres :** `pipeline`, `data`.
- **Sortie :** `dataset/` : `images/train`, `images/val`, `labels/train`, `labels/val` et `data.yaml` à chemins relatifs, soit 97 fichiers.
- **Contrôles/échec :** comparaison de la sélection, des statistiques et empreintes ; copies sans hardlink/symlink, SHA-256 source/copie revérifiés. Construction dans un dossier temporaire privé, publication par renommage sans écrasement. En cas d'échec, nettoyage de ce seul temporaire ; aucune modification de B0. CLI en erreur : code 1.

### 3.3. train

- **Objectif/module :** entraîner le modèle technique YOLO11n initialisé aléatoirement ; [src/pipeline/train.py](../src/pipeline/train.py).
- **Commande :** `& .\.venv-export\Scripts\python.exe -B -m src.pipeline.train --params params.yaml`.
- **Dépendances :** rapport et dataset préparés ; `src/__init__.py`, `src/pipeline/__init__.py`, `data.py`, `train.py`, `requirements-data.txt`, `requirements-train.txt`.
- **Paramètres :** `pipeline`, `data`, `train` : `yolo11n.yaml`, `pretrained=false`, 1 époque, imgsz 320, batch 4, CPU, workers 0, seed 42, AdamW, lr0 0.001, deterministic=true, amp=false, plots=false.
- **Sortie :** `training/weights/best.pt`, `last.pt`, `results.csv`, `train_report.json` et `args.yaml` original s'il est généré.
- **Contrôles/échec :** dépendances locales et architecture installée, ordre des classes, copies privées du dataset, arguments effectifs et effectifs réellement consommés par le moteur. Téléchargements et intégrations externes désactivés ; contrôles SHA-256 et ZIP/CRC des PT, CSV fini et historique complet. Publication seulement après succès ; temporaire nettoyé en cas d'échec, sans publication du résultat. CLI en erreur : code 1.

Le moteur décode les images sélectionnées pendant son fonctionnement : cela ne
constitue pas un audit du décodage des 6 583 images B0. `args.yaml` et les PT restent
préservés tels que produits, peuvent contenir des chemins temporaires absolus et
ne doivent pas être publiés directement dans Git.

### 3.4. evaluate

- **Objectif/module :** nouvelle validation native du checkpoint smoke sur les 16 images val ; [src/pipeline/evaluate.py](../src/pipeline/evaluate.py).
- **Commande :** `& .\.venv-export\Scripts\python.exe -B -m src.pipeline.evaluate --params params.yaml`.
- **Dépendances :** rapport/dataset préparés, `training/weights/best.pt`, `training/train_report.json` ; code et requirements du train, plus `evaluate.py`.
- **Paramètres :** sections amont et `evaluate` : split val, imgsz 320, batch 4, CPU, workers 0, conf 0.001, IoU 0.7, max_det 300, plots=false ; augment=false, agnostic_nms=false et rect=true sont également contrôlés.
- **Sortie :** `evaluation/metrics.json` et `evaluation/evaluation_report.json` ; les sorties natives temporaires du validateur ne sont pas conservées.
- **Contrôles/échec :** provenance train/data, SHA-256 et ZIP/CRC du checkpoint, cohorte et annotations effectivement évaluées, métriques finies dans [0,1]. Données et poids sont copiés dans un espace privé puis revérifiés ; publication seulement après succès, sinon nettoyage du temporaire et code 1.

Les cinq métriques viennent du nouvel objet de validation `result.box`, pas du CSV
d'entraînement. Les classes utilisent `ap_class_index` sans compléter une classe
absente par la moyenne. Précision/rappel sont natifs Ultralytics, pas un point de
fonctionnement fixé à conf=0.001. Aucun F1 ni COCOeval n'est ajouté. Le fichier
`metrics.json` est déclaré au premier niveau de `dvc.yaml`, dans l'unique sortie
en cache `evaluation/`, sans chevauchement de sorties.

### 3.5. export_onnx

- **Objectif/module :** convertir exclusivement le checkpoint smoke vérifié ; [src/pipeline/export.py](../src/pipeline/export.py), sous-commande `export`.
- **Commande :** `& .\.venv-export\Scripts\python.exe -B -m src.pipeline.export export --params params.yaml`.
- **Dépendances :** entrées de l'évaluation, ses deux JSON, `export.py` et `requirements-export.txt`, en plus des dépendances de code/environnement amont.
- **Paramètres :** toutes les sections jusqu'à `export` : ONNX, imgsz 320, batch 1, CPU, opset 17, dynamic=false, half=false, simplify=false ; nms=false imposé par le module.
- **Sortie :** `export/model.onnx` et `export/export_report.json`.
- **Contrôles/échec :** checkpoint et évaluation cohérents, route locale Ultralytics `torch2onnx` avec `dynamo=False`, export FP32 statique, métadonnées/classes/architecture, absence de données externes/NMS et checker ONNX. Copies privées et SHA-256 revérifiés ; aucun ONNX publié en cas d'échec, nettoyage du temporaire et code 1.

### 3.6. validate_export

- **Objectif/module :** vérifier structure, runtime CPU et parité numérique brute ; [src/pipeline/export.py](../src/pipeline/export.py), sous-commande `validate`.
- **Commande :** `& .\.venv-export\Scripts\python.exe -B -m src.pipeline.export validate --params params.yaml`.
- **Dépendances :** celles de l'export, plus `export/model.onnx` et `export/export_report.json` ; les données préparées et le checkpoint restent contrôlés.
- **Paramètres :** mêmes sections que l'export ; trois images val choisies avec seed 42 ; tolérances techniques fixes du module, 0.1 pixel et 0.001 pour les scores.
- **Sortie :** `export_validation/validation_report.json` uniquement.
- **Contrôles/échec :** checker, contrat FP32, CPUExecutionProvider, sortie finie sur tenseur déterministe, puis mêmes tenseurs pour PyTorch/ORT sur trois images. Comparaisons et maxima revérifiés indépendamment du booléen de succès. Une divergence bloque la publication ; aucune relaxation automatique, temporaire nettoyé et code 1.

Les sorties DVC sont distinctes, sans `persist` ni `always_changed`. DVC gère ses
anciennes sorties avant une étape à réexécuter ; les modules ne font aucun nettoyage
général pour contourner leur refus d'écrasement. Un échec peut laisser la sortie de
l'étape indisponible dans le workspace : le pipeline n'est pas une transaction de
rollback globale. Le cache conserve les contenus déjà enregistrés, sous réserve
qu'ils y soient disponibles. Le mode effectif local est `reflink,copy` : fichiers
indépendants par copie ou copie sur écriture, sans hardlink/symlink.

## 4. Environnements et installation

| Environnement | Versions vérifiées localement |
|---|---|
| `.venv-dvc` | Python 3.13.13 ; DVC 3.67.1 ; PyYAML 6.0.4 |
| `.venv-export` | Python 3.13.13 ; PyTorch 2.15.0+cpu ; torchvision 0.29.2+cpu ; Ultralytics 8.4.218 ; PyYAML 6.0.4 ; ONNX 1.23.2 ; ONNX Runtime 1.32.0 |

Les [requirements DVC](../requirements-dvc.txt) et leur
[instantané Windows](../requirements-dvc.lock.txt) sont distincts des
[requirements train](../requirements-train.txt) et [export](../requirements-export.txt).
L'export inclut le train, qui inclut [Pillow](../requirements-data.txt), sans duplication.
Les requirements train/export figent les dépendances directes inspectées ; **ils ne
sont pas des locks transitifs exhaustifs**. `onnxslim`, `onnxscript` et `onnx_ir` ne
sont pas requis par la route inspectée `dynamo=False`, `simplify=False`.

Installation indicative, seulement sur une machine à provisionner, sans recréer les
environnements existants. **Aucune réinstallation indépendante n'a été démontrée.**
Vérifier que le lanceur fournit Python 3.13.13 avant de poursuivre :

```powershell
py -3.13 --version
py -3.13 -m venv .venv-dvc
& .\.venv-dvc\Scripts\python.exe -m pip install -r requirements-dvc.lock.txt
& .\.venv-dvc\Scripts\python.exe -m pip check

py -3.13 -m venv .venv-export
# Exemple de dossier local à approvisionner au préalable, pas un dossier fourni :
$cpuWheels = ".local/wheels/pytorch-cpu"
& .\.venv-export\Scripts\python.exe -m pip install --find-links $cpuWheels -r requirements-export.txt
& .\.venv-export\Scripts\python.exe -m pip check
```

Les versions `+cpu` exigent des wheels CPU authentiques compatibles avec Python 3.13
et Windows x86_64. Leur disponibilité pour une nouvelle installation n'est pas
attestée par l'environnement déjà installé. Les obtenir d'une source officielle
vérifiée, contrôler leur provenance et placer les fichiers nécessaires dans le
répertoire local indiqué ; aucune URL de wheel n'est supposée ici. Si la résolution
échoue, arrêter et diagnostiquer : ne pas retirer les pins `+cpu` ni substituer CUDA.
Pour train/evaluate seuls, utiliser `requirements-train.txt` avec le même mécanisme.
Les ressources locales du paquet Ultralytics et la police Matplotlib sont vérifiées
par les modules ; aucun téléchargement automatique ne complète un prérequis manquant.
L'API conserve son environnement indépendant, sans installation PyTorch requise.

## 5. Commandes de reproduction

Prérequis : source B0 restaurée et inchangée, environnements et ressources locales
disponibles, fichiers M2 présents. Les commandes sont documentées pour une exécution
ultérieure autorisée ; **aucune n'a été lancée pendant M2.10.A**.

```powershell
# Depuis la racine, sans dépendre de l'environnement activé :
& .\.venv-dvc\Scripts\python.exe -m dvc dag

# Peut exécuter les six étapes, dont un entraînement smoke si nécessaire :
& .\.venv-dvc\Scripts\python.exe -m dvc repro validate_export

& .\.venv-dvc\Scripts\python.exe -m dvc status
& .\.venv-dvc\Scripts\python.exe -m dvc metrics show
```

Lors du dry-run initial M2.5, DVC a reconnu `validate_data`, puis s'est arrêté sur
`prepare_data` : `data_validation.json` n'existait pas encore et `--dry` ne le créait
pas. Aucun faux rapport n'a été créé pour contourner cette limite. Ce dry-run ne
démontrait ni l'exécution complète ni la réutilisation du cache ; la première
exécution réelle ultérieure a généré les rapports et `dvc.lock`.

Les binaires, datasets, `args.yaml` et `pipeline_runs/smoke/` restent hors Git.
`dvc.yaml`, `params.yaml` et le `dvc.lock` généré sont des métadonnées destinées à une
publication contrôlée ultérieure. Après M1, la synchronisation des six sorties finales
M2 a été réalisée séparément en M2.10.B ; elle ne vaut pas validation d'une restauration
indépendante du smoke.

## 6. Preuves de l'exécution réelle

Sources locales : [validation des données](../pipeline_runs/smoke/data_validation.json),
[entraînement](../pipeline_runs/smoke/training/train_report.json),
[évaluation](../pipeline_runs/smoke/evaluation/evaluation_report.json),
[métriques](../pipeline_runs/smoke/evaluation/metrics.json),
[export](../pipeline_runs/smoke/export/export_report.json),
[validation ONNX](../pipeline_runs/smoke/export_validation/validation_report.json)
et [dvc.lock](../dvc.lock). Ces liens sont exploitables localement ; les sorties ne
sont pas annoncées comme accessibles sur GitHub.

Le compte rendu M2 transmis par l'équipe indique : six stages réussis, code retour 0,
durée totale **00:05:43.1592796**, `dvc.lock` généré automatiquement, statut final
`Data and pipelines are up to date.`, **28 fichiers protégés vérifiés et 0 divergence**.
Ces éléments d'exécution sont rapportés comme tels ; les JSON locaux confirment
les résultats ci-dessous, sans constituer un journal complet du lancement.
Matériel communiqué : Intel Core i5-1135G7, 4 cœurs physiques/8 threads,
15.79 Gio de RAM, CUDA indisponible ; calcul CPU.

### Synchronisation distante M2.10.B

Le compte rendu M2.10.B transmis par l'équipe atteste la synchronisation des six
sorties finales sur Google Drive via `roadguard_remote`. Leur inventaire local
confirme les effectifs et tailles ci-dessous ; aucun transfert ni contrôle distant
n'est relancé pendant M2.10.C.

| Sortie finale | Fichiers | Octets |
|---|---:|---:|
| `pipeline_runs/smoke/data_validation.json` | 1 | 3 228 387 |
| `pipeline_runs/smoke/dataset/` | 97 | 3 298 743 |
| `pipeline_runs/smoke/training/` | 5 | 10 864 335 |
| `pipeline_runs/smoke/evaluation/` | 2 | 8 265 |
| `pipeline_runs/smoke/export/` | 2 | 10 450 090 |
| `pipeline_runs/smoke/export_validation/` | 1 | 10 798 |
| **Total** | **108** | **27 860 618 (26,57 Mio)** |

| Résultat de la synchronisation rapporté | Valeur |
|---|---|
| Nouveaux objets DVC transférés | 17 |
| Code retour du push | 0 |
| Durée | 00:01:12.5980468 |
| Fichiers protégés contrôlés | 139 |
| Divergences SHA-256 | 0 |

Statuts finaux rapportés :

```text
Cache and remote 'roadguard_remote' are in sync.
Data and pipelines are up to date.
```

Le nombre de fichiers ne correspond pas au nombre de nouveaux objets transférés :
DVC adresse les contenus par empreinte et certains objets existent déjà sur le remote.
Cette synchronisation n'est **pas une restauration indépendante**, qui reste à réaliser.
M2 n'est pas encore publié sur GitHub : la publication contrôlée des métadonnées,
notamment `dvc.lock`, reste à effectuer. Les sorties binaires ne seront pas ajoutées à Git.

### Données et sélection

| Périmètre | Images/labels train | Images/labels val | Objets | Labels vides |
|---|---:|---:|---:|---:|
| Source B0 | 5 000 / 5 000 | 1 583 / 1 583 | 9 693 | 1 956 |
| Smoke sélectionné | 32 / 32 | 16 / 16 | 50 | 21 |

La source représente 6 583 images et 6 583 labels, sans anomalie bloquante rapportée.
Le smoke contient 34 objets et 14 labels vides train, 16 objets et 7 labels vides val.
Les quatre classes sont présentes dans chaque split :

| Classe | Instances train | Instances val |
|---|---:|---:|
| D00 | 7 | 7 |
| D10 | 3 | 2 |
| D20 | 15 | 5 |
| D40 | 9 | 2 |

### Entraînement et évaluation

Une époque YOLO11n, initialisation aléatoire, imgsz 320, batch 4, CPU, AdamW,
lr0 0.001 et seed 42 a été réalisée. `metrics.json` enregistre réellement :

| map50_95 | map50 | map75 | precision | recall |
|---:|---:|---:|---:|---:|
| 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

Ces valeurs nulles sont acceptées pour valider le fonctionnement technique, pas
une qualité de détection. Le modèle ne doit pas être présenté comme performant,
comparable aux sept modèles historiques ou apte au déploiement scientifique.

| Artefact smoke | Taille en octets | SHA-256 |
|---|---:|---|
| `training/weights/best.pt` | 5 427 098 | `f760c80dd9e9cce2307ab0825b4847cc1294cf7e3a47a32a89ac1ab929f5eea2` |
| `export/model.onnx` | 10 441 404 | `3e5c4ed1a5251a6ace1e2bc0ae743cbc51a424ae597b96f84b66badf920b12a9` |

### Validation ONNX et portée exacte

- Entrée `images` FP32 : `[1,3,320,320]` ; sortie `output0` FP32 : `[1,8,2100]`.
- Opset 17, IR version 8, sans NMS embarquée ni données externes ; checker réussi.
- `CPUExecutionProvider` ; inférence réussie sur un tenseur déterministe seed 42,
  avec sortie finie FP32. Ce test n'est pas une preuve de répétabilité bit à bit.
- Parité brute sur **3/3 images val ID : PASS**.
- Erreur maximale coordonnées : **0.0001220703125 pixel**, tolérance **0.1 pixel**.
- Erreur maximale scores : **7.750350050628185e-08**, tolérance **0.001**.

Les quatre premières composantes sont `xywh` en pixels de l'entrée réseau après
letterbox, suivies des scores D00/D10/D20/D40, **avant NMS**. Prétraitement partagé :
orientation EXIF, RGB, redimensionnement bilinéaire Pillow, remplissage 114,
NCHW FP32 /255. PyTorch et ORT reçoivent des tenseurs de mêmes valeurs ; PyTorch
est en mode eval/FP32, Conv/BN fusionnés en mémoire, tête en mode export ONNX.
Cela ne démontre ni parité post-NMS, ni accuracy ONNX complète, ni équivalence
exacte avec le prétraitement FastAPI, ni robustesse OOD.

## 7. Tests et réexécution sélective

Résultats M2 déjà validés, non réexécutés pour cette mission documentaire :

| Suite | Tests distincts réussis |
|---|---:|
| data | 33 |
| train | 31 |
| evaluate | 35 |
| export | 37 |
| intégration DVC | 19 |
| **Total** | **155** |

Les 19 tests d'intégration ont aussi réussi dans `.venv-dvc` : c'est une seconde
exécution de ces tests, **pas 174 tests distincts**. Les tests utilisent des données,
checkpoints/moteurs simulés ou graphes ONNX synthétiques selon les cas ; ils sont
distincts de l'exécution réelle RoadGuard-OOD décrite en section 6.

```powershell
& .\.venv-export\Scripts\python.exe -B -m unittest discover -s tests -p "test_pipeline_*.py" -v
& .\.venv-dvc\Scripts\python.exe -B -m unittest discover -s tests -p "test_pipeline_dvc.py" -v
```

Le mini pipeline DVC synthétique vit dans un dépôt temporaire indépendant et
exécute des marqueurs JSON, jamais les entraînements scientifiques :

| Modification synthétique | Étapes réexécutées |
|---|---|
| Aucune | Aucune |
| data | Les six |
| train | train, evaluate, export_onnx, validate_export |
| evaluate | evaluate, export_onnx, validate_export |
| export | export_onnx, validate_export |

Le compte rendu des essais sur le **véritable pipeline** décrit séparément :

| Essai | Preuve disponible |
|---|---|
| A1, configuration inchangée | Sorties inchangées : True |
| A2, changement temporaire `evaluate.conf` de 0.001 à 0.005 | Étapes détectées comme affectées : evaluate, export_onnx, validate_export ; données et entraînement inchangés : True |
| A3, retour à la configuration originale | Toutes les sorties initiales restaurées à l'identique : True ; données et entraînement inchangés : PASS ; checkpoint initial préservé : PASS ; DVC status final à jour |

SHA-256 final de `params.yaml`, confirmé dans les fichiers locaux :

```text
86e14d24a97395fe5f9b0906e8e2a94e98ed9404fce0b60d3eb57af203f233c4
```

Les messages intermédiaires DVC A1–A3 ne sont pas disponibles. Les comparaisons
d'empreintes et les étapes détectées sont les preuves communiquées ; elles ne
démontrent pas formellement le mécanisme précis du run cache ni une nouvelle
exécution bit à bit reproductible de l'entraînement.

## 8. Limites et suite soumise à validation

- Smoke non représentatif scientifiquement, performances de détection nulles.
- Aucune promotion automatique ; aucun test ID ou domaine OOD utilisé dans M2.
- Parité limitée aux sorties brutes de trois images val ID et à des tenseurs identiques.
- Reproductibilité bit à bit d'un nouvel entraînement, portabilité Linux et
  réinstallation indépendante non démontrées.
- Six sorties finales smoke synchronisées sur Google Drive ; publication GitHub
  des métadonnées M2 dont `dvc.lock` restant à effectuer. Aucune restauration
  indépendante smoke réalisée ; ne pas extrapoler les restaurations M1 au nouveau smoke.
- Réserves M1 maintenues : installation Windows/Linux, accès d'un collaborateur
  distinct, confirmation de rotation OAuth et sécurité des dépendances anciennes.
- Orchestration, CI/CD/CT, monitoring et promotion contrôlée restent des étapes
  distinctes ; le smoke n'est pas un système de réentraînement de production.

Toute publication ultérieure doit être contrôlée séparément. Ne publier ni secrets,
identifiants OAuth, configurations privées, `args.yaml`, checkpoints ou données
directement dans Git. Cette page ne déclenche aucune opération distante.
