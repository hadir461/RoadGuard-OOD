# RoadGuard-OOD

**Détection des dégradations routières et étude de la généralisation inter-domaines avec YOLO11 et MLOps.**

![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB)
![React 19](https://img.shields.io/badge/React-19-149ECA)
![MLflow 3.18](https://img.shields.io/badge/MLflow-3.18-0194E2)
![ONNX Runtime CPU](https://img.shields.io/badge/ONNX_Runtime-CPU-203B3E)

Projet académique de Deep Learning avancé et MLOps, réalisé par **Nour Ben Hassine et Hadir Felli**.

> **État documentaire vérifié au 5 décembre 2026.** La phase Deep Learning est terminée pour le périmètre
> académique actuel. B5_DG — YOLO11s est le Champion MLflow V2 et le modèle
> actif FastAPI ; B2 est le modèle de rollback. Le code source historique et les métadonnées DVC M1 sont publiés sur GitHub.
> Les datasets et les poids sont récupérables via DVC avec un accès Google Drive autorisé.
> Certaines archives intermédiaires et la base MLflow restent hors Git. Le prototype nécessite une vérification humaine ; sa robustesse OOD
> et son aptitude à un déploiement autonome ne sont pas établies.

Le **pipeline DVC smoke M2 à six étapes a été exécuté et validé localement**.
Il constitue une validation technique MLOps séparée des sept expérimentations scientifiques ;
son modèle n'est pas promu et B5_DG reste Champion. Les six sorties finales smoke sont
synchronisées sur Google Drive via `roadguard_remote` depuis M2.10.B. Les métadonnées M2,
dont `dvc.lock`, restent locales : leur publication GitHub reste à effectuer.

## Sommaire

- [Architecture](#architecture)
- [Données, audit et protocole](#données-audit-et-protocole)
- [Sept expérimentations](#sept-expérimentations)
- [Résultats scientifiques définitifs](#résultats-scientifiques-définitifs)
- [MLflow et registre des modèles](#mlflow-et-registre-des-modèles)
- [Déploiement ONNX et application](#déploiement-onnx-et-application)
- [Pipeline DVC smoke](#pipeline-dvc-smoke)
- [Installation et lancement sous PowerShell](#installation-et-lancement-sous-powershell)
- [Validation et reproductibilité](#validation-et-reproductibilité)
- [État MLOps et perspectives](#état-mlops-et-perspectives)
- [Limites scientifiques](#limites-scientifiques)
- [Auteurs et références](#auteurs-et-références)

## Architecture

```mermaid
flowchart LR
    A["RDD2022"] --> B["Audit et préparation"]
    B --> C["Entraînements YOLO sur notebooks"]
    C --> D["Évaluations ID / OOD"]
    D --> E["MLflow Tracking"]
    E --> F["Model Registry"]
    F --> G["ONNX Runtime CPU"]
    G --> H["FastAPI"]
    H --> I["React"]
```

**Les runs sont des imports historiques, pas des entraînements suivis en direct.**
Cette description concerne les sept modèles scientifiques ; le pipeline smoke local
est distinct de ces imports et n'écrit pas dans MLflow.

| Emplacement | Rôle |
|---|---|
| [src/data/](src/data/) | Audit, manifestes, groupes de similarité, conversion YOLO et packages |
| [src/analysis/](src/analysis/) | Protocoles d’évaluation, comparaisons et diagnostics |
| [src/pipeline/](src/pipeline/) | Six étapes DVC smoke : validation, préparation, entraînement technique, évaluation et export/validation ONNX |
| [src/mlops/](src/mlops/) · [scripts/](scripts/) | Imports historiques, unification et déploiement par le registre |
| [src/api/](src/api/) · [frontend/](frontend/) | Backend ONNX CPU et interface React/Vite |
| [reports/](reports/) · [artifacts/](artifacts/) | Preuves, configurations et résultats archivés, en partie locaux |
| [tests/](tests/) · [tests_mlflow/](tests_mlflow/) | Tests Python applicatifs, données et MLflow |

Organisation locale après réorganisation — les données et artefacts ci-dessous ne sont pas
tous inclus dans GitHub :

```text
RoadGuard-OOD/
├── src/
│   ├── data/                         # Audit, manifestes et préparation
│   ├── analysis/                     # Évaluation et diagnostics
│   ├── api/                          # FastAPI et ONNX Runtime
│   ├── pipeline/                     # Pipeline DVC smoke isolé des expériences historiques
│   └── mlops/                        # Tracking et imports historiques
├── scripts/
│   ├── analysis/
│   │   └── china_motorbike/          # run_audit.py, visual_check.py
│   ├── data_preparation/             # Scripts B5 déplacés depuis la racine
│   ├── kaggle/                       # Packages et outils Kaggle
│   ├── deploy_registry_model.py
│   └── import_b5_mlflow.py
├── frontend/                         # Application React, tests et preuves locales
├── tests/
├── tests_mlflow/
├── notebook/                         # Notebooks archivés localement
├── docs/
│   └── DVC_PIPELINE.md               # Fonctionnement et preuves du smoke M2
├── dvc.yaml                         # Six étapes smoke, actuellement locales
├── dvc.lock                         # Généré par DVC ; publication M2 à effectuer
├── params.yaml                      # Profil smoke et paramètres contrôlés
├── pipeline_runs/smoke/             # Sorties en cache DVC et synchronisées, hors Git
├── reports/
│   ├── audit/china_motorbike_audit_01/
│   └── repository_reorganization/    # Preuves M1.1.A et M1.1.A.2
├── data/                             # Pointeurs DVC suivis ; contenus hors Git
│   ├── raw/RDD2022/
│   │   ├── India/
│   │   ├── Japan/
│   │   ├── Czech/
│   │   └── China_MotorBike/
│   └── processed/                    # Partitions et packages dérivés gelés
├── artifacts/                        # Poids, exports et archives locales
└── .local/mlflow/                    # SQLite et stockage MLflow, hors Git
```

## Données, audit et protocole

[RDD2022](https://github.com/sekilab/RoadDamageDetector) fournit les images et annotations Pascal VOC.
India/Japan constituent les sources ID initiales ; China MotorBike et USA sont ajoutés dans des
expériences distinctes. Aucun des sept entraînements ne combine simultanément les quatre sources.
Norway est un domaine externe **DEV** ; Czech est un benchmark **diagnostique post hoc**, déjà consulté.
Tous deux sont exclus des ensembles d’entraînement utilisés. Ils ne sont pas présentés comme
des tests entièrement aveugles : Norway a servi au développement externe et Czech a déjà été évalué.

### Périmètres bruts et reproductibilité

| Périmètre local | Images | XML | Portée |
|---|---:|---:|---|
| Historique India / Japan / Czech | 21 041 | 21 041 | Audit et manifeste initiaux |
| China_MotorBike | 1 977 | 1 977 | Source additionnelle auditée séparément |
| Dossier `data/raw/RDD2022/` actuel | 23 018 | 23 018 | Union des deux périmètres précédents |

Les **23 018 images ne représentent pas la totalité des données de toutes les expériences** :
USA et Norway sont documentés dans leurs préparations et archives distinctes. Les quatre pays
sources d’entraînement utilisés selon les configurations sont India, Japan, China MotorBike et USA.
L’ajout de China dans le dossier brut commun ne modifie ni les manifestes historiques ni les splits gelés.

Les contrôles [M1.1.A](reports/repository_reorganization/M1_1_A_20261203_1796307988582/compte_rendu_M1_1_A.txt)
et [M1.1.A.2](reports/repository_reorganization/M1_1_A_2_20261203_1796309766515/compte_rendu_M1_1_A_2.txt)
documentent l’intégrité de la réorganisation puis la sélection explicite `--countries`.
Sans cette option, audit et manifeste conservent un parcours **global avec avertissement**.
Pour reproduire l’historique, sélectionner `India Japan Czech` explicitement ; les commandes
avec `--countries` exigent une **destination neuve** et refusent de rafraîchir un dossier existant.
Les commandes complètes figurent dans [Validation et reproductibilité](#validation-et-reproductibilité).

| ID YOLO | Classe | Dégradation |
|---:|---|---|
| 0 | D00 | Fissure longitudinale |
| 1 | D10 | Fissure transversale |
| 2 | D20 | Fissuration en réseau |
| 3 | D40 | Nid-de-poule |

### Partitions d’évaluation gelées

| Domaine | Images | Objets cibles | Images sans cible annotée |
|---|---:|---:|---:|
| Val ID — India/Japan | 1 583 | 2 353 | 472 |
| Test ID — India/Japan | 1 582 | 2 302 | 472 |
| Norway DEV | 1 600 | 2 307 | 1 029 |
| Czech OOD | 2 829 | 1 745 | 1 757 |
| **Total** | **7 594** | **8 707** | **3 730** |

Ces partitions ne sont pas reconstruites pour comparer les modèles.
« Sans cible annotée » ne garantit pas l’absence physique de dégradation.

### Qualité et préparation

L’audit initial **India/Japan/Czech**, dont le périmètre est de **21 041 images/XML appariés**,
rapporte zéro erreur de décodage, zéro association manquante, **34 702 objets**,
**25 046 objets cibles dont 25 045 boîtes valides**, **9 656 objets hors cible** et **6 472 XML sans objet**.
L’unique boîte cible invalide, D20 dans `Japan_001265.xml`, est exclue à la conversion.

- Convention RDD2022 : `0 <= xmin < xmax <= width`, idem pour y ; étendues
  `xmax-xmin` et `ymax-ymin`, **sans +1 arbitraire**. Le mode historique `voc` reste disponible.
- Associations récursives par nom de base dans un périmètre pays/partition ; ambiguïtés,
  XML invalides, classes inconnues et incohérences de dimensions sont signalés.
- Vérification non destructive des images avec Pillow lorsqu’il est disponible ;
  sinon le rapport déclare explicitement le décodage non effectué.
- L’inventaire initial trouve **0 paire exacte SHA-256** et **984 paires candidates dHash64 ≤ 4**.
  Les composantes de similarité sont indivisibles pour les splits ID ; zéro chevauchement
  de composante est rapporté. dHash n’est pas une preuve de duplication ni d’absence de fuite.
- Les images `non_target_only` sont exclues ; les XML réellement vides sont conservés comme
  négatifs annotés. Les images `mixed` historiques ne gardent que les quatre classes :
  ignorer leurs objets hors cible crée un risque de faux arrière-plan.
- China MotorBike : les **223 images contenant Repair** sont exclues intégralement,
  laissant **1 754 images**. USA : **4 803 images** retenues, après exclusion des deux membres
  d’un doublon exact aux annotations contradictoires.

L’[audit](src/data/audit.py) ne modifie pas les sources. Il produit `summary.json`,
`country_summary.csv`, `class_counts.csv`, `dimension_statistics.csv`, `anomalies.csv` et
`missing_associations.csv`. Les dimensions statistiques proviennent des XML ; les CSV
sont en UTF-8 avec BOM. Un dossier vide est signalé par `dataset_found: false`.

Preuves : [audit initial archivé — provenance locale conservée](reports/eda/summary.json), [politique d’inventaire](reports/data_preparation/data_policy.md),
[préparation YOLO](reports/data_preparation/yolo_preparation_summary.json),
[filtrage China archivé — provenance locale conservée](reports/experiments/B3_multisource/dataset_summary_B3.json) et
[contrôles USA](reports/data_preparation/b5_us_export_check_v3/summary.json).
Ces résultats ne constituent pas un audit exhaustif des six domaines.

## Sept expérimentations

| Modèle | Architecture | Sources train | Images train | Objectif |
|---|---|---|---:|---|
| B0 | YOLO11n | India + Japan | 5 000 | Baseline |
| B1 | YOLO11n | India + Japan | 5 000 | Augmentation photométrique HSV V = 0,65 |
| B2 | YOLO11n | India + Japan | 12 673 | Augmentation du volume ID |
| B3 | YOLO11n | India + Japan + China MotorBike | 14 427 | Diversification multi-source |
| B4 | YOLO11s | India + Japan | 12 673 | Augmentation de capacité |
| B5_Control | YOLO11s | India + Japan + USA | 17 476 | Contrôle multi-source |
| B5_DG | YOLO11s | India + Japan + USA | 17 476 | Domain Generalization |

Les sept historiques contiennent **50 observations d’époques**, à `imgsz=640`, `batch=16`,
avec AdamW et `seed=42`. B0/B1 utilisent le même sous-ensemble ; B2/B4 le même train ID complet.

| Configuration | Paramètres distinctifs archivés |
|---|---|
| B0–B4 | `lr0=0.001` ; `hsv_v=0.40`, sauf B1 à `0.65` |
| B5_Control | `lr0=0.0003`, `hsv_v=0.40`, `patience=50` |
| B5_DG | `lr0=0.0003`, initialisation `B4_best.pt`, RandomGamma `gamma_limit=(75,135)`, `p=0.35`, Albumentations `2.0.8` |

Les `args.yaml`, CSV et protocoles originaux font autorité :
[protocole B5_DG](artifacts/RoadGuard_B5_DG_Resume_Epoch18/B5_DG_protocol.json),
[notebook archivé](notebook/roadguard-ood-b5-dg.ipynb) et
[snapshot React portable — configurations et empreintes originales](frontend/src/data/experiments.json).
Les paramètres non documentés ne sont pas extrapolés.
RandomGamma et son passage à `augmentations=dg_augmentations` sont présents dans les sources B5_DG.
La cellule de prévalidation archivée a été exécutée ; la cellule d’entraînement sauvegardée n’a pas
de compteur d’exécution. Cela ne prouve ni son application à chaque image ni un effet causal sur les scores.

## Résultats scientifiques définitifs

**Toutes les valeurs des tableaux ci-dessous sont des pourcentages, arrondis à trois décimales.**
Les différences sont calculées avant arrondi. Ce sont les réévaluations finales des checkpoints,
pas les maxima des journaux d’entraînement.

Sources : [archive Ultralytics](artifacts/benchmarks/ultralytics_final_v1/),
[archive COCOeval](artifacts/benchmarks/coco_final_v1/),
[56 résultats complets](reports/mlflow_final_import_v3/20261129T200055_589527Z/final_metrics.csv) et
[224 résultats par classe](reports/mlflow_final_import_v3/20261129T200055_589527Z/final_class_metrics.csv).

### mAP50–95 — Ultralytics

| Modèle | Val ID | Test ID | Norway DEV | Czech OOD |
|---|---:|---:|---:|---:|
| B0 | 17,805 | 18,832 | 2,925 | 4,496 |
| B1 | 18,289 | 19,314 | 2,630 | 4,038 |
| B2 | 21,152 | 22,228 | 3,282 | 5,252 |
| B3 | 21,536 | 22,114 | 2,973 | 5,154 |
| B4 | 22,888 | 23,313 | 3,785 | 5,314 |
| B5_Control | 23,829 | 24,386 | 4,224 | 4,953 |
| B5_DG | 23,999 | 23,989 | 4,037 | 5,324 |

### mAP50–95 — COCOeval

| Modèle | Val ID | Test ID | Norway DEV | Czech OOD |
|---|---:|---:|---:|---:|
| B0 | 17,183 | 18,636 | 3,110 | 4,661 |
| B1 | 17,782 | 18,514 | 2,815 | 4,246 |
| B2 | 20,490 | 21,238 | 3,411 | 5,245 |
| B3 | 20,748 | 21,706 | 2,937 | 5,198 |
| B4 | 21,992 | 22,487 | 3,874 | 5,508 |
| B5_Control | 22,323 | 22,723 | 4,256 | 4,782 |
| B5_DG | 22,624 | 22,521 | 4,013 | 5,279 |

Les **56 évaluations** comprennent **28 Ultralytics et 28 COCOeval** :
7 modèles × 4 domaines × 2 évaluateurs. Les six métriques principales
(`mAP50–95`, `mAP50`, `mAP75`, précision, rappel, F1) représentent **336 valeurs globales**.

| Paramètre | Ultralytics natif | COCOeval |
|---|---|---|
| `imgsz` | 640 | 640 |
| `batch` | 16 | 1 |
| `conf` de prédiction | 0.001 | 0.001 |
| NMS `iou` | 0.70 | 0.70 |
| `max_det` YOLO | 300 | 300 |
| `rect` | `True` | `False` |
| Précision numérique | FP32 | FP32 |
| `device` | CPU | CPU |

Les deux protocoles conservent `augment=False`, `agnostic_nms=False` et `seed=42`.
Le [protocole natif](artifacts/benchmarks/ultralytics_final_v1/protocol/native_protocol.json)
et le [protocole COCO Val ID](artifacts/benchmarks/coco_final_v1/protocol/protocol.json)
archivent Ultralytics `8.4.218` ; ce dernier utilise pycocotools `2.0.11` et la méthode `standard_640`.
Ils diffèrent aussi par le nombre de threads CPU déclaré : 2 pour le natif, 1 pour COCO.
Les empreintes propres aux domaines sont conservées ; l’identité complète des environnements
et du prétraitement entre évaluateurs n’est pas présumée.

<details>
<summary><strong>Métriques Val ID complètes des sept modèles — deux évaluateurs</strong></summary>

#### Ultralytics

| Modèle | mAP50–95 | mAP50 | mAP75 | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| B0 | 17,805 | 41,361 | 12,527 | 46,541 | 45,446 | 45,885 |
| B1 | 18,289 | 41,665 | 13,039 | 46,672 | 43,256 | 44,800 |
| B2 | 21,152 | 48,074 | 15,403 | 53,118 | 47,664 | 50,106 |
| B3 | 21,536 | 47,278 | 16,427 | 51,887 | 49,237 | 50,437 |
| B4 | 22,888 | 50,586 | 17,703 | 53,866 | 51,195 | 52,451 |
| B5_Control | 23,829 | 52,385 | 18,062 | 58,236 | 51,327 | 54,394 |
| B5_DG | 23,999 | 52,792 | 18,348 | 57,399 | 51,495 | 54,155 |

#### COCOeval et point de fonctionnement

| Modèle | mAP50–95 | mAP50 | mAP75 | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| B0 | 17,183 | 40,504 | 11,342 | 54,835 | 40,969 | 46,899 |
| B1 | 17,782 | 41,388 | 11,863 | 55,800 | 40,884 | 47,192 |
| B2 | 20,490 | 46,584 | 14,346 | 61,474 | 43,944 | 51,252 |
| B3 | 20,748 | 45,943 | 14,968 | 60,408 | 44,029 | 50,934 |
| B4 | 21,992 | 49,216 | 15,938 | 60,660 | 47,641 | 53,368 |
| B5_Control | 22,323 | 50,589 | 16,156 | 61,253 | 49,851 | 54,967 |
| B5_DG | 22,624 | 50,933 | 15,791 | 61,828 | 50,319 | 55,483 |

</details>

**Conventions :** Ultralytics conserve ses précision/rappel natifs et `F1_native_macro`,
moyenne des F1 par classe. Ce F1 n’est pas recalculé depuis les moyennes globales.
COCOeval calcule les AP avec `maxDets=[1,10,100]` ; ses précision/rappel/F1 sont ceux de
l’appariement à **confiance ≥ 0.25**, **IoU ≥ 0.50**, même classe, un-à-un.
Ils ne correspondent pas au même point de fonctionnement que les métriques natives.
COCOeval est un évaluateur, pas une méthode améliorant les prédictions.

### Choix du Champion et comparaison B5_DG / B5_Control

Le [candidat figé](artifacts/benchmarks/coco_final_v1/candidate_freeze/candidate_freeze.json)
désigne **B5_DG sur Val ID**, avant le benchmark externe final :
mAP50–95 COCOeval **22,624 %**, devant B5_Control de **0,302 point**.
Le classement Val ID natif concorde, avec un gain de **0,170 point**.
Test ID, Norway et Czech ne modifient pas cette décision.

| Domaine | DG − Control, Ultralytics (points) | DG − Control, COCOeval (points) |
|---|---:|---:|
| Val ID | +0,170 | +0,302 |
| Test ID | -0,397 | -0,202 |
| Norway DEV | -0,187 | -0,243 |
| Czech OOD | +0,372 | +0,498 |

B5_Control conserve les meilleures mAP50–95 Test ID et Norway dans les deux évaluateurs.
Sur Czech, B5_DG arrive premier en mAP native, mais B4 arrive premier en COCOeval.
DG n’améliore donc pas systématiquement tous les domaines ou toutes les métriques.
Ces écarts descriptifs ne démontrent pas que RandomGamma en est la cause.
Pour B5_DG, la mAP native passe de **23,999 % Val ID à 4,037 % Norway et 5,324 % Czech** :
le changement de domaine reste important. Ces AP ne sont pas des pourcentages d’images correctement détectées.

Les anciennes sélections Norway à 960 pixels et les diagnostics B2 restent historiques,
distincts du candidat final `standard_640`. Les limites d’interprétation figurent plus bas.
Les courbes d’entraînement décrivent **350 observations archivées** et ne remplacent pas les
benchmarks définitifs : pour B5_DG, **23,587 % à l’époque 50**, **23,865 % au maximum historique**
et **23,999 % au benchmark final Ultralytics Val ID** correspondent à trois contextes distincts.

## MLflow et registre des modèles

**Validation locale :** MLflow **3.18.0**, expérience principale **RoadGuard-OOD**, ID **4**,
avec **sept runs historiques centralisés**, liés à leurs sources et identifiés comme imports historiques.
Le [rapport d’import final](reports/mlflow_final_import_v3/20261129T200055_589527Z/import_report.json) atteste :

- 56 évaluations scientifiques et **2 044 nouvelles valeurs de métriques** ;
- 224 enregistrements par classe ;
- **112 artefacts importés et vérifiés par SHA-256** ;
- conservation des paramètres/métriques historiques et des quatre empreintes de protocole COCOeval.

Les résultats finaux utilisent le namespace `final_v1.*`, séparé des historiques.
Stockage hors Git : SQLite `.local/mlflow/tracking.db` et `.local/mlflow/artifacts/`.
Relancer un ancien import ne restaure pas la base finale.

Registre : **RoadGuard-OOD-Detector**.

| Version | Modèle | Rôle actuel |
|---|---|---|
| V1 | B2 | Version historique conservée |
| V2 | B5_DG | Alias `champion` |
| V3 | B2 | Alias `rollback` |

V2/V3 référencent les runs de l’expérience 4. Le
[rapport de promotion](reports/application/registry_promotion_v2/20261129T200631_379072Z/promotion_report.json)
vérifie le cycle **B5_DG → rollback B2 → rétablissement B5_DG**,
avec téléchargement réel des artefacts et inférences FastAPI **TestClient**.
Ce n’est pas une preuve de basculement à chaud ni de continuité de service :
le serveur HTTP actif n’a pas été redémarré pendant cette validation.
Certaines descriptions historiques citent encore B2 ; les alias courants font autorité.

## Déploiement ONNX et application

B5_DG — YOLO11s est exporté en **ONNX FP32, opset 17, entrée fixe [1,3,640,640]**,
**sortie [1,8,8400]**, sans NMS embarquée. ONNX Runtime CPU assure l’inférence ; prétraitement et NMS par classe
sont réalisés dans le backend, sans dépendance PyTorch au démarrage de l’API.

SHA-256 de l’ONNX Champion :

```text
3b07ebae47fd1df0fb8d9cf5825b267d2daabb3868019548f49a40a684510d4a
```

La [parité numérique brute](reports/application/b5_dg_onnx_parity_v1/parity_report.json)
PyTorch/ONNX est validée sur **20/20 images** : erreur maximale de coordonnées
**0,001647949 pixel** pour une tolérance de **0,1 pixel**, erreur maximale de score
**0,000001714** pour une tolérance de **0,001**. Elle ne valide ni la mAP ONNX sur tout
le dataset, ni la parité après NMS. L’[intégration API](reports/application/b5_dg_onnx_api_validation_v1/)
et la [preuve HTTP archivée du 3 décembre](frontend/reports/scientific_ui/final_validation_http_1796306044119.json)
sont distinctes.

### Compromis détection / coût CPU

| Indicateur archivé | B2 — YOLO11n | B5_DG — YOLO11s |
|---|---:|---:|
| Taille ONNX (Mio) | 10,13 | 36,14 |
| Inférence CPU moyenne (ms) | 75,41 | 218,24 |
| Inférence CPU P95 (ms) | 79,09 | 230,95 |
| Pipeline estimé moyen (ms) | 159,98 | 302,83 |
| mAP50–95 Val ID du benchmark final Ultralytics (%) | 21,152 | 23,999 |

Le [benchmark opérationnel](reports/application/b2_vs_b5_dg_onnx_v1/operational_report.json)
utilise 20 images ID, trois répétitions et trois préchauffages par modèle, un thread CPU.
B5_DG coûte environ **2,89 fois** la latence d’inférence et **3,57 fois** la taille de B2.
L’inférence exclut décodage et HTTP ; le pipeline est une **somme estimée** des composants,
pas une latence FastAPI bout en bout. Les AP proviennent des checkpoints PyTorch évalués séparément.
Le **temps moteur FastAPI** inclut prétraitement, inférence et post-traitement, hors upload ;
le **temps HTTP complet** inclut en plus les transferts et le traitement de la requête.
Ni le benchmark ONNX seul ni le pipeline estimé ne doivent être étiquetés comme temps HTTP.

### API et interface

| Route | Fonction |
|---|---|
| `GET /health` | État du service, disponibilité et version du modèle |
| `GET /model/metadata` | Classes, SHA-256, contraintes d’entrée et métadonnées |
| `POST /predict` | JPEG/PNG multipart `file` → détections JSON |
| `POST /predict/visualize` | Image → PNG annoté, recours explicite |

Le contrat `1.0` fournit des coordonnées **xyxy en pixels dans l’image orientée EXIF**.
Erreurs structurées, validation des images et 503 sur une prédiction valide si le moteur est indisponible ; aucun mock de secours.

L’interface **React/Vite, Asphalt & Horizon**, propose huit vues :
Dashboard, Analyse routière, Données et audit, Expériences, Généralisation ID/OOD,
Modèle IA, Aide/FAQ et À propos. Elle conserve le logo et la route animés, la sidebar
rétractable/mobile et les thèmes clair/sombre persistants.

L’analyse comprend import JPEG/PNG et glisser-déposer, aperçu orienté, boîtes SVG,
scores/classes, zoom, comparaison avant/après et dernière analyse de session.
Le parcours normal effectue un seul `POST /predict` ; le PNG serveur est demandé explicitement.
Les pages scientifiques affichent 56 évaluations et sept courbes de 50 époques vérifiées.
L’absence de détection ne garantit pas une route sans dommage.

L’état applicatif local est une **console scientifique** : les illustrations animées ne sont pas
des inférences en direct et les métriques affichées proviennent des archives ou du backend identifié.

## Pipeline DVC smoke

Le [guide du pipeline DVC](docs/DVC_PIPELINE.md) décrit les six étapes réelles,
leurs dépendances, paramètres, contrôles d'intégrité, échecs et preuves locales :
`validate_data` → `prepare_data` → `train` → `evaluate` → `export_onnx` → `validate_export`.
Il complète le [versioning historique M1](docs/DVC_VERSIONING.md), sans changer les
8 datasets, 9 artefacts de modèles et 17 pointeurs historiques.

La source B0 contient **6 583 images et autant de labels**, dont 5 000 train et 1 583 val ID.
Le smoke sélectionne **32 train + 16 val ID**, seed 42 : 50 objets, 21 labels vides,
les quatre classes dans chaque split. Il ne consulte ni Test ID, ni Norway, ni Czech.
Une époque YOLO11n initialisée aléatoirement, CPU, imgsz 320, batch 4, AdamW,
lr0 0.001 a été exécutée. Les cinq métriques de validation sont réellement **0.0** :
ce résultat valide un fonctionnement technique, pas une qualité de détection.

Le compte rendu de première exécution indique six étapes réussies, code 0,
**00:05:43.1592796**, 28 fichiers protégés sans divergence et DVC à jour.
Les rapports locaux confirment l'entraînement, l'évaluation, l'export FP32
`[1,3,320,320]` → `[1,8,2100]` et la **parité brute sur 3/3 images val ID**.
Cela ne valide ni la parité après NMS, ni l'accuracy ONNX complète, ni une équivalence
exacte du prétraitement FastAPI. Les SHA-256 et tolérances figurent dans le guide.

Les dépendances granulaires et les essais de réexécution sélective sont documentés
avec leurs limites : les empreintes et étapes affectées sont disponibles, mais les
messages intermédiaires A1–A3 ne démontrent pas formellement le mécanisme du run cache.
Le smoke n'est pas une huitième expérimentation du benchmark et ne remplace jamais B5_DG.

M2.10.B a synchronisé les **six sorties finales**, soit **108 fichiers, 27 860 618 octets
(26,57 Mio)**, sur `roadguard_remote`. Le compte rendu indique **17 nouveaux objets
transférés**, code retour 0, durée **00:01:12.5980468**, **139 fichiers protégés contrôlés**
et **0 divergence SHA-256** ; cache et remote synchronisés, données et pipeline à jour.
Aucune restauration indépendante des sorties smoke n'a encore été réalisée.
Les résultats détaillés sont dans le [guide du pipeline](docs/DVC_PIPELINE.md#synchronisation-distante-m210b).

## Installation et lancement sous PowerShell

### Versioning et récupération DVC

Les ressources volumineuses sont stockées dans Google Drive,
via le remote DVC `roadguard_remote`.

- 8 datasets versionnés.
- 7 modèles entraînés.
- 9 artefacts de modèles : 7 checkpoints PT et 2 exports ONNX.
- 17 pointeurs DVC publiés sur GitHub.
- 71 803 objets dans l'inventaire de cache historique M1, hors nouveaux objets smoke.

La restauration indépendante des neuf artefacts et des
3 201 fichiers du dataset Norway DEV a été validée.

Un nouveau clone GitHub a également permis de récupérer
le modèle champion B5_DG ONNX depuis un cache vide,
avec une empreinte SHA-256 conforme.

Pour installer DVC et récupérer les ressources, consulter
[la documentation DVC](docs/DVC_VERSIONING.md).

Les sept autres datasets sont synchronisés mais n'ont pas
fait l'objet d'une restauration indépendante exhaustive.

La portabilité complète de MLflow et l'accès depuis un
autre compte Google restent à valider.

### Prérequis et artefacts privés

Commandes depuis la **racine du dépôt**, dans des terminaux séparés. Environnement local
vérifié : Windows, Python **3.13.13**, Node.js **24.13.1** (projet : Node ≥ **22.12.0**), npm.

| Environnement | Usage et dépendances |
|---|---|
| `.venv` | API/tests : [requirements-api.txt](requirements-api.txt), ONNX Runtime 1.32.0 ; aucun besoin de Torch/Ultralytics |
| `.venv-mlflow` | MLflow 3.18.0 isolé : [requirements-mlflow.txt](requirements-mlflow.txt), [instantané des versions](requirements-mlflow.lock.txt) |
| `.venv-dvc` | DVC 3.67.1 et étapes data smoke ; Python 3.13.13, PyYAML 6.0.4 ; [requirements DVC](requirements-dvc.lock.txt) |
| `.venv-export` | Train/évaluation/export/parité smoke ; Torch 2.15.0+cpu, torchvision 0.29.2+cpu, Ultralytics 8.4.218, PyYAML 6.0.4, ONNX 1.23.2, ORT 1.32.0 ; [train](requirements-train.txt), [export](requirements-export.txt) ; non requis pour servir l’API |
| `frontend/` | Dépendances [package.json](frontend/package.json) et verrou [package-lock.json](frontend/package-lock.json) |

Récupérer séparément la base MLflow et son stockage privé. Le démarrage exige les versions
approuvées V2/V3, MLflow accessible et l’image de smoke test
`data/processed/roadguard_v1/images/val/India__India_007789__8c35d4f88528.jpg`.
Les archives scientifiques sont nécessaires pour régénérer les tableaux. Aucun transfert n’est automatique.
Les données et les poids scientifiques historiques sont versionnés avec DVC et
synchronisés avec Google Drive. Leur récupération nécessite une
authentification autorisée.

Consulter le [guide DVC](docs/DVC_VERSIONING.md) pour installer
l'environnement dédié, configurer le remote et récupérer les ressources.

Installation initiale **uniquement si les environnements sont absents** :

```powershell
py -3.13 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements-api.txt

py -3.13 -m venv .venv-mlflow
& .\.venv-mlflow\Scripts\python.exe -m pip install -r requirements-mlflow.txt
```

Pour les deux environnements smoke, suivre les [instructions d'installation](docs/DVC_PIPELINE.md#4-environnements-et-installation).
Les requirements train/export ne sont pas des locks exhaustifs ; les wheels PyTorch
CPU compatibles doivent être disponibles. Aucune réinstallation indépendante ni
portabilité Linux n'est démontrée. Aucun environnement n'est recréé pour cette documentation.

Les commandes utilisent les interpréteurs explicites. Activation interactive facultative : `.\.venv\Scripts\Activate.ps1`, puis `deactivate` pour sortir.

### 1. MLflow

```powershell
& .\.venv-mlflow\Scripts\python.exe -B -m src.mlops serve
```

Ouvrir **http://127.0.0.1:5000**, expérience **RoadGuard-OOD**. Une base neuve reste vide.

### 2. FastAPI avec le Champion du registre

```powershell
# Racine : vérification en lecture seule de l’alias avant le déploiement
$registry = Invoke-RestMethod "http://127.0.0.1:5000/api/2.0/mlflow/registered-models/get?name=RoadGuard-OOD-Detector"
$registry.registered_model.aliases

& .\.venv-mlflow\Scripts\python.exe -B scripts/deploy_registry_model.py serve
```

Le [script](scripts/deploy_registry_model.py) résout `champion`, contrôle version, run et provenance,
télécharge l’ONNX et son sidecar en dossier temporaire et vérifie leurs SHA-256.
Il configure `.venv`, exécute un smoke test réel, revérifie l’alias et lance Uvicorn.
Le dossier temporaire subsiste pendant le service. Swagger : **http://127.0.0.1:8000/docs**.

Utiliser **`serve`** : `promote` modifie les alias. Un Uvicorn direct sans configuration
utilise encore B2 par défaut, sans résolution MLflow. Un changement nécessite un redémarrage contrôlé,
sans hot reload ni basculement à chaud.

### 3. React

```powershell
Set-Location frontend
# Seulement lors de la première installation :
npm.cmd ci
$env:VITE_API_BASE_URL = "http://127.0.0.1:8000"
npm.cmd run dev
```

Interface : **http://127.0.0.1:5173**. Le backend autorise par défaut les origines
`http://localhost:5173` et `http://127.0.0.1:5173` ; voir `CORS_ALLOW_ORIGINS`.

## Validation et reproductibilité

Les commandes de contrôle applicatif ci-dessous sont à choisir selon les ressources
disponibles ; ce premier bloc ne relance aucun entraînement :

```powershell
# Racine : tests Python et MLflow, certains contrôles réels nécessitent les artefacts locaux
& .\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
& .\.venv-mlflow\Scripts\python.exe -B -m unittest discover -s tests_mlflow -v

# Lecture seule : nécessite les archives locales, MLflow et FastAPI B5_DG démarrés
$env:ROADGUARD_PYTHON = (Resolve-Path ".\.venv\Scripts\python.exe").Path
node frontend/scripts/export-experiments.mjs --check

# Services démarrés : identité du modèle réellement servi
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod http://127.0.0.1:8000/model/metadata

# Frontend
Set-Location frontend
npm.cmd test -- --maxWorkers=2
npm.cmd run build
```

### Reproduction du pipeline smoke M2

Depuis la racine, avec la source B0 et les deux environnements disponibles.
Ces commandes sont documentées pour une exécution ultérieure autorisée ; elles
ne sont pas lancées pour cette mise à jour documentaire.

```powershell
& .\.venv-dvc\Scripts\python.exe -m dvc dag

# Peut entraîner le modèle smoke si nécessaire ; jamais les modèles historiques :
& .\.venv-dvc\Scripts\python.exe -m dvc repro validate_export

& .\.venv-dvc\Scripts\python.exe -m dvc status
& .\.venv-dvc\Scripts\python.exe -m dvc metrics show
```

Le dry-run initial ne pouvait pas poursuivre après `validate_data` : le rapport
intermédiaire n'existait pas encore et `--dry` ne le produisait pas. L'exécution
réelle ultérieure a généré les rapports et `dvc.lock` ; le dry-run seul ne validait pas le cache.

Les suites ciblées M2 ont validé **155 tests distincts** : data 33, train 31,
evaluate 35, export 37, intégration DVC 19. La seconde exécution des 19 tests
dans `.venv-dvc` ne porte pas ce total à 174. Tests synthétiques et exécution
réelle smoke restent deux preuves distinctes, non relancées pour M2.10.A.

```powershell
& .\.venv-export\Scripts\python.exe -B -m unittest discover -s tests -p "test_pipeline_*.py" -v
& .\.venv-dvc\Scripts\python.exe -B -m unittest discover -s tests -p "test_pipeline_dvc.py" -v
```

### Inventaires à périmètre explicite

Ces commandes sont à lancer depuis la **racine**, indépendamment du bloc frontend précédent.
Elles sont documentées pour une reproduction ultérieure ; **aucun audit scientifique réel n’a été
relancé pour cette mise à jour du README**. Le suffixe horodaté fournit des destinations neuves :

```powershell
$runId = Get-Date -Format "yyyyMMdd_HHmmss_fff"

# Audit historique India/Japan/Czech
& .\.venv\Scripts\python.exe -B -m src.data.audit `
  --input data/raw/RDD2022 `
  --countries India Japan Czech `
  --output "reports/audit/historical_$runId"

# Audit China MotorBike seul
& .\.venv\Scripts\python.exe -B -m src.data.audit `
  --input data/raw/RDD2022 `
  --countries China_MotorBike `
  --output "reports/audit/china_motorbike_$runId"

# Audit global : tous les dossiers présents, pas seulement les trois pays historiques
& .\.venv\Scripts\python.exe -B -m src.data.audit `
  --input data/raw/RDD2022 `
  --countries all `
  --output "reports/audit/global_$runId"

# Manifeste historique : chemins conservés relativement à data/raw/RDD2022
& .\.venv\Scripts\python.exe -B -m src.data.build_manifest `
  --input data/raw/RDD2022 `
  --countries India Japan Czech `
  --output "reports/data_preparation/historical_manifest_$runId"
```

Un pays inconnu, absent ou ambigu est signalé avant traitement. `--countries all` inclut aussi
les éventuels nouveaux dossiers ; il ne fige pas le périmètre historique. Le manifeste produit
un inventaire, pas une nouvelle partition scientifique. Les anciens rapports restent en place.

### Résultats de validation archivés et portée

Une [validation antérieure du 3 décembre](frontend/reports/scientific_ui/final_interface_validation_20261203_1796306126098.json)
rapporte **151 tests frontend réussis**, un build Vite réussi, **336 métriques principales vérifiées**
et **350 observations historiques vérifiées**. Le build signale un bundle > 500 Ko, sans échec.
La validation technique **M1.1.E du 3 décembre 2026** rapporte **317 tests Python**,
**25 tests MLflow** et **156 tests React**, soit **498 tests distincts réussis, sans échec ni test ignoré**.
Les **cinq tests de portabilité sont déjà compris dans les 156 tests React** et ne s’ajoutent pas au total.
Le build Vite a réussi, avec un avertissement non bloquant sur la taille du bundle (> 500 Ko).
Le contrôle `export-experiments.mjs --check` confirme les sept modèles, les sept historiques et
les 56 évaluations sans changer les instantanés. Ces validations sont archivées ; les suites
et le build ne sont pas relancés pour la présente actualisation documentaire seule.

Le [test HTTP réel archivé](frontend/reports/scientific_ui/final_validation_http_1796306044119.json)
utilise le même client API que React, via Node : un seul `POST /predict`, réponse 200,
B5_DG ONNX réel, aucun mock. Sur `India_007789.jpg`, **720 × 720 pixels**, il rapporte
deux détections, **D20 à 49,8 %** et **D40 à 45,7 %**, avec un temps moteur ponctuel d’environ
**1 559 ms**. Ce contrôle HTTP n’atteste pas à lui seul le rendu dans un navigateur.

Le scénario manuel **React → FastAPI → ONNX Runtime** communiqué par l’équipe décrit la même
image et les mêmes deux détections, avec **864 ms observés**. Cette observation ponctuelle
n’est pas un benchmark ni la durée du test HTTP JSON ci-dessus. Sa capture ou son procès-verbal
n’a pas été retrouvé dans les preuves locales examinées ; elle est rapportée comme validation
manuelle déclarée par l’équipe, et non comme mesure navigateur certifiée par ces JSON.
La dernière preuve archivée qualifie la revue navigateur de partielle : import/prédiction depuis
l’interface et audit des chevauchements non achevés dans cette session automatisée.
Toutes les interactions, les débordements, le contraste et le rendu EXIF ne sont donc pas
annoncés comme vérifiés exhaustivement ; jsdom ne remplace pas cette revue.

La validation ciblée [M1.1.A.2](reports/repository_reorganization/M1_1_A_2_20261203_1796309766515/validation.json)
rapporte séparément **70 tests réussis** : 15 de sélection des pays, 27 d’audit, 14 de manifeste
et 14 de préparation YOLO. Ce nombre n’est pas additionné aux autres suites comme un total global.

Les SHA-256 relient checkpoints, exports, protocoles et fichiers de preuve. Ils établissent
une cohérence des octets, pas une certification indépendante de l’exécution distante.

### Disponibilité des fichiers et des preuves

| Ressources | Disponibilité documentée au 5 décembre 2026 |
|---|---|
| Sources historiques `src/`, frontend, tests et dépendances documentées | Périmètre M1 sélectionné et publié sur GitHub ; ajouts M2 locaux |
| `scripts/`, notebook B5_DG et preuves scientifiques sélectionnées | Sources et preuves sélectionnées, publiées sur GitHub |
| Images/XML, datasets préparés, poids PT/ONNX, archives ZIP | Datasets et poids récupérables via DVC ; archives ZIP conservées séparément hors Git |
| `artifacts/benchmarks/ultralytics_final_v1/` et `coco_final_v1/` | Extraits de métriques/protocoles sélectionnés pour GitHub ; archives complètes et sorties intermédiaires conservées séparément |
| `.local/mlflow/` | Base et artefacts de suivi locaux hors Git |
| `reports/repository_publication/` | Inventaires et arbitrages internes ignorés par Git ; restent locaux jusqu’à validation distincte |
| Métadonnées et stockage DVC | 17 pointeurs publiés ; 8 datasets et 9 artefacts synchronisés avec Google Drive |
| Pipeline M2 et sorties smoke | Six sorties finales synchronisées sur Google Drive (M2.10.B) ; métadonnées dont `dvc.lock` non encore publiées sur GitHub ; restauration indépendante smoke non réalisée |

Les liens historiques visent les sources et preuves sélectionnées et publiées sur GitHub ;
les nouveaux liens M2 désignent des fichiers actuellement locaux. Les rapports historiques liés conservent leurs chemins locaux de
provenance et leurs SHA-256 originaux ; ces chemins ne sont pas des instructions de lancement.
Le snapshot React dérivé expose des chemins relatifs et des identifiants d’artefacts externes,
tout en conservant les empreintes des sources originales. Les datasets et modèles versionnés hors Git sont récupérables via DVC.
Les autres archives locales ne sont pas toutes incluses dans ce périmètre.
Les anciennes documentations dans `docs/` et les diagnostics
[2.7A](reports/domain_shift/diagnostic_2_7A.md)/[2.7C archivé](reports/domain_shift/diagnostic_final_2_7C.md)
décrivent leur état historique ; les tableaux finaux et la promotion du 29 novembre font autorité sur l’état actuel.

## État MLOps et perspectives

| Composant | État local | Portée / travail restant |
|---|---|---|
| Historique Git M1 | Publié | Code historique et métadonnées DVC M1 synchronisés avec GitHub ; M2 non encore publié sur GitHub |
| Deep Learning et diagnostics ID/OOD | Terminé pour les sept expériences | Limites OOD documentées |
| MLflow Tracking et Model Registry | Validés | Imports historiques, provenance et alias vérifiés |
| Promotion et rollback fonctionnel | Validés | TestClient ; pas de basculement de service sans interruption |
| Export ONNX et FastAPI | Validés localement | Parité brute et inférences réelles ; précision ONNX complète à compléter |
| Déploiement piloté par MLflow | Validé localement | Artefacts contrôlés avant démarrage |
| Frontend React | Intégré et testé | 156 tests React validés en M1.1.E ; 151 lors d’une validation antérieure ; revue navigateur partielle, limites ci-dessus |
| Versioning Git M1 | Validé | Publication du commit DVC M1 et clonage indépendant réussis ; publication M2 à effectuer |
| DVC : données et modèles historiques | Validé | Synchronisation M1 complète et restauration ciblée vérifiée par SHA-256 |
| Pipeline DVC smoke à six étapes | Exécuté, validé et sorties synchronisées | Publication GitHub des métadonnées M2, restauration indépendante smoke et réinstallation à effectuer ; aucune promotion |
| Orchestration Prefect | À réaliser | Planification et suivi des tâches |
| Gestion des erreurs et reprise de bout en bout | Partielle | Contrôles d'intégrité et réexécution sélective smoke testés ; mécanisme précis du run cache non formellement démontré ; orchestration à finaliser |
| Docker et CI GitHub Actions | À réaliser | Conteneurisation et tests automatisés |
| CD et Continuous Training contrôlé | À réaliser selon les exigences du projet | Déclencheurs, validations et règles de promotion |
| Monitoring système/modèle et détection de dérive | À réaliser | Télémétrie, alertes et diagnostic de dérive |
| Validation finale MLOps | À réaliser | Vérification intégrée après ces étapes |

## Limites scientifiques

- Norway DEV n’est pas un test aveugle ; Czech a été consulté historiquement.
  Le gel final sur Val ID ne rend pas rétroactivement ces données inédites.
- Val ID est réutilisée, les configurations ne disposent que d’une répétition :
  ni significativité statistique ni composition géographique optimale démontrée.
- Volume, initialisation, architecture et augmentations varient entre certaines expériences :
  un gain ne peut être attribué exclusivement à l’ajout d’un pays.
- Les groupes dHash réduisent les risques détectés sans prouver l’indépendance des trajets
  ou supprimer tout risque de fuite. Les annotations peuvent être incomplètes ou hors cible.
- RandomGamma et une capacité supérieure ne garantissent pas la robustesse OOD.
  Aucun changement d’évaluateur ne corrige les prédictions.
- Une confiance élevée ne mesure ni la gravité du défaut ni la sécurité de la route.
  L’absence de détection ne prouve pas l’absence de dommage ; inspection humaine requise.

Le smoke reste technique : métriques nulles, aucune promotion automatique, parité
limitée à trois images val ID avant NMS. Une nouvelle exécution d'entraînement
bit à bit identique, la réinstallation indépendante et la portabilité Linux ne
sont pas démontrées. Les sorties finales M2 sont synchronisées à distance ; leur
restauration indépendante et la publication GitHub M2 restent à effectuer.
Les réserves M1 de sécurité et de portabilité restent ouvertes, voir le [guide](docs/DVC_PIPELINE.md#8-limites-et-suite-soumise-à-validation).

Les perspectives concernent d’abord la publication contrôlée des métadonnées M2,
la restauration indépendante du smoke, la reproductibilité et la traçabilité MLOps,
puis des réplications multi-seed, une validation ONNX plus étendue et une évaluation
externe prospective avec protocole gelé. Aucun nouvel entraînement n’est déclenché par ce README.

## Auteurs et références

**Nour Ben Hassine · Hadir Felli** — projet universitaire Deep Learning avancé et MLOps.

- [RDD2022 / RoadDamageDetector — source officielle](https://github.com/sekilab/RoadDamageDetector)
- [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11/)
- [MLflow Model Registry](https://mlflow.org/docs/latest/ml/model-registry/)
- [ONNX Runtime](https://onnxruntime.ai/docs/)
- [FastAPI](https://fastapi.tiangolo.com/)

Les conditions d’utilisation des datasets et dépendances restent celles de leurs sources respectives.
