# Rapport d'Avancement de Mi-Parcours — Projet Deep Learning Avancé

> **Cycle Ingénieur en IA & Data Science — 3ème Année**  
> **Module :** Deep Learning 2 / Deep Learning Avancé  
> **Enseignant :** Haythem Ghazouani  
> **Année Universitaire :** 2026–2027  
> **Projet :** RoadGuard-OOD — Nour Ben Hassine & Hadir Felli

---

## 📌 Section 1 : Fiche d'Identité et État Global du Projet

| Champ | Informations du Groupe |
| :--- | :--- |
| **Intitulé du Sujet** | **RoadGuard-OOD — Détection automatique des dégradations routières et étude de la robustesse entre pays (ID/OOD)** |
| **Track Métier** | **Track 2 — Smart City** |
| **Identifiant du Groupe** | **RoadGuard-OOD — binôme Nour Ben Hassine / Hadir Felli** |
| **URL du Dépôt Git** | https://github.com/hadir461/RoadGuard-OOD |
| **Workspace MLflow / W&B** | **Non disponible à ce stade dans le dépôt vérifié.** Configuration prévue avec la première baseline. |
| **Pourcentage d'Avancement Global** | **≈ 15 %**, au regard de l'ensemble des livrables finaux : sujet et protocole cadrés, recherches documentaires structurées, outil d'audit RDD2022 et tests codés ; baseline, DVC/MLflow et application encore non démontrés dans le dépôt public. |

### Membres de l'Équipe & Rôles

1. **Hadir Felli** — *Axe principal proposé : recherche scientifique, analyse exploratoire (EDA), définition des partitions ID/OOD, modélisation et interprétation des résultats.*
2. **Nour Ben Hassine** — *Réalisation vérifiable : développement et documentation de l'outil d'audit RDD2022 et de ses tests. Axe principal proposé pour la suite : pipeline MLOps, API et intégration.*

**Problématique scientifique.** Un détecteur entraîné sur des images routières de pays sources peut-il reconnaître les mêmes dommages dans un pays non observé ? Nous proposons de mesurer la performance **in-distribution (ID)** et **out-of-distribution (OOD)**, puis d'étudier des stratégies simples d'amélioration de la robustesse. Le plan initial retient **Japon et Inde comme sources** et la **République tchèque comme domaine OOD candidat** ; ce choix sera confirmé après l'analyse des classes par pays.

---

## 🛠️ Section 2 : Travail Déjà Réalisé (Fait & Validé)

### 2.0. Recherche scientifique, étude préalable et décisions justifiées

Le projet a été cadré à partir de travaux scientifiques complémentaires, afin de distinguer **détection de dommages**, **généralisation de domaine**, **adaptation de domaine** et **robustesse aux corruptions** :

| Publication étudiée dans le cadrage | Apport utile au projet | Décision retenue |
| :--- | :--- | :--- |
| **Arya et al., RDD2022** — [arXiv](https://arxiv.org/abs/2209.08538), [revue](https://doi.org/10.1002/gdj3.260) | Dataset multinational annoté pour les dommages routiers. | Retenir RDD2022 et examiner **les classes pays par pays** avant de figer ID/OOD. |
| **Li et al., RDD-YOLO** — [Applied Sciences](https://doi.org/10.3390/app14083360) | Détection routière par YOLO et comparaison de modifications architecturales. | Partir d'une **baseline YOLO11n simple**, puis réaliser des comparaisons contrôlées. |
| **Gulrajani & Lopez-Paz, DomainBed** — [arXiv](https://arxiv.org/abs/2007.01434) | Importance du protocole, des références solides et de la sélection équitable. | Choisir les hyperparamètres sur **validation ID**, sans exploiter le test OOD. |
| **Lin et al., DA-RDD** — [IEEE](https://doi.org/10.1109/TITS.2022.3221067) | Étudie le transfert entre pays avec adaptation de domaine. | Distinguer notre **généralisation sans données cibles d'entraînement** de l'adaptation. |
| **Hendrycks et al., AugMix** — [arXiv](https://arxiv.org/abs/1912.02781) | Robustesse à certaines corruptions d'image, étudiée en classification. | Envisager des **augmentations photométriques prudentes** en B1, sans prétendre reproduire AugMix. |

**Choix du dataset.** RDD2020 est une base pertinente mais couvre moins de pays ; BDD100K vise principalement des catégories de perception routière différentes. **RDD2022** est mieux aligné avec nos quatre classes et la comparaison entre domaines. Sa diversité crée néanmoins des risques de déséquilibre et de confusion (caméras, résolutions, revêtements, cadrages), à mesurer plutôt qu'à ignorer. Le projet ne revendique pas de nouvelle architecture : sa contribution envisagée est une **évaluation expérimentale reproductible**.

### 2.1. Données & Versioning (DVC)

- **Dataset source :** **RDD2022 — Road Damage Dataset** ([publication](https://doi.org/10.1002/gdj3.260) ; [ressource officielle](https://github.com/sekilab/RoadDamageDetector)). La littérature décrit **47 420 images de six pays** ; ce total **ne correspond pas automatiquement au sous-ensemble local**. Classes retenues : **D00** (fissures longitudinales), **D10** (transversales), **D20** (réseau) et **D40** (nids-de-poule).
- **Exploration et audit réalisés dans le code :** `src/data/audit.py` inventorie récursivement images et XML, identifie les pays reconnus, apparie les fichiers dans le **même pays et la même partition**, contrôle dimensions, noms, classes et bounding boxes ; le script détecte les XML invalides, classes hors cible, boîtes d'étendue nulle, associations manquantes ou ambiguës et, **si Pillow est disponible**, images illisibles ou tailles incohérentes.
- **Analyse quantitative implémentée :** effectifs globaux/par pays/par classe ; instances et boîtes valides distinguées ; largeur, hauteur, aire, ratio et aire relative des boîtes ; minima, maxima, moyennes et médianes. Les boîtes invalides restent comptées comme anomalies mais sont exclues des statistiques géométriques.
- **Spécificité technique maîtrisée :** le mode CLI `rdd2022` accepte les coordonnées aux bords de l'image (`0 ≤ xmin < xmax ≤ W`, idem en hauteur), contrairement à certaines conventions VOC à origine 1. Les données brutes sont **lues sans modification** et les sorties sont enregistrées séparément.
- **Rapports générables :** `summary.json`, `country_summary.csv`, `class_counts.csv`, `dimension_statistics.csv`, `anomalies.csv`, `missing_associations.csv` (**1 JSON + 5 CSV**).
- **Vérification logicielle :** **27 méthodes de test définies** dans `tests/test_audit.py`, sur des images et XML synthétiques (fichiers manquants, erreurs XML, classes inconnues, boîtes invalides, corruption d'image, export, préservation des sources). **Résultat d'exécution local à joindre :** `[tests exécutés : … / 27 ; capture : …]`.
- **Bilan local communiqué lors de la préparation, à rapprocher des rapports bruts avant soumission :** **21 041 paires image/XML**, **25 046 instances cibles**, **9 656 étiquettes hors cible**, **1 boîte de largeur nulle**. **Ces chiffres ne sont pas vérifiables depuis les seuls fichiers publiés sur GitHub et restent à confirmer** dans `reports/eda/summary.json`.
- **Prétraitement non encore terminé :** déduplication exacte/perceptuelle, graphiques EDA consolidés, partitions définitives et conversion XML → YOLO. **DVC :** ni `data.dvc` ni dépôt distant DVC configuré ne figurent actuellement dans le dépôt public.

**Commandes documentées dans le dépôt** (avec dataset présent localement) :

```powershell
python -m unittest discover -s tests -v
python -m src.data.audit --input data/raw/RDD2022 --output reports/eda
```

### 2.2. Modélisation & Entraînement Deep Learning (Baseline)

- **Architecture retenue, non encore entraînée dans les éléments vérifiés :** **YOLO11n** pré-entraîné, à adapter par fine-tuning aux quatre classes. Choix motivé par la détection multi-objets, l'apprentissage par transfert et le coût de calcul maîtrisable.
- **Protocole conçu :** baseline **B0** (fine-tuning standard), **B1** (augmentations photométriques), **B2** (équilibrage des pays/classes), puis combinaison éventuelle. Comparaison à partitions et métriques constantes ; **test OOD réservé à l'évaluation finale**.
- **Perte, GPU, hyperparamètres, poids et courbes réellement obtenus :** **non disponibles / non vérifiés**. Aucun entraînement ne doit être annoncé sans journal ou checkpoint correspondant.

| Métrique adaptée à la détection | Baseline initiale vérifiée | Cible méthodologique |
| :--- | :---: | :--- |
| **mAP50-95** | Non mesurée | Indicateur principal sur test ID/OOD ; résultats par classe |
| **mAP50, précision, rappel, F1** | Non mesurés | Mesures complémentaires avec même protocole |
| **Latence CPU/image** | Non mesurée | Mesure reproductible à matériel et résolution fixés |

### 2.3. Traçabilité MLOps (MLflow / Weights & Biases)

- **Runs et workspace observables dans le dépôt public :** **aucun** ; des essais locaux restent à vérifier.
- **Traçabilité prévue :** MLflow pour enregistrer `seed`, version des données, `imgsz`, `epochs`, `batch_size`, `learning_rate`, mAP, courbes, poids et matrice de confusion ; DVC pour les données et artefacts volumineux, sans les committer dans Git.

### 2.4. Services Logiciels (FastAPI & Interface Utilisateur)

- **Backend FastAPI :** non implémenté dans les fichiers publics. Endpoints cibles : `GET /health`, `GET /model/metadata`, `POST /predict`, `POST /predict/visualize` avec validation Pydantic.
- **Frontend React :** non implémenté publiquement. Fonctions prévues : upload, affichage des boîtes et scores, exemples d'images, webcam et latence.
- **ONNX, Docker Compose et CI/CD :** architecture envisagée, non opérationnelle dans le dépôt examiné. L'effort reste prioritairement orienté **audit et modélisation**.

### Tableau Synthétique d'Avancement par Composant

> **Pourcentages indicatifs (estimation d'équipe à confirmer), et non mesures automatiques.** Les travaux bibliographiques et méthodologiques sont décrits séparément ; ils n'impliquent pas que les composants logiciels soient achevés.

| Composant Technique | Statut (%) | Éléments Concrètement Prêts & Testés | Prochaine Action Immédiate (Semaine +1) |
| :--- | :---: | :--- | :--- |
| **1. Dataset & DVC** | **≈ 30 %** | Script d'audit, 6 exports codés, 27 tests définis ; DVC absent du dépôt. | Consolider EDA réelle, doublons, splits, puis DVC. |
| **2. Modèle DL (Baseline)** | **0 % réalisé** | YOLO11n et expérience B0 définis ; entraînement non vérifié. | Conversion XML → YOLO et premier run B0. |
| **3. Tracking MLOps** | **0 % réalisé** | Aucun run MLflow public vérifié. | Installer/configurer MLflow et tracer B0. |
| **4. API FastAPI** | **0 % réalisé** | Interfaces et endpoints spécifiés seulement. | Initialiser et tester `/health` puis `/predict`. |
| **5. Frontend UI** | **0 % réalisé** | Parcours utilisateur défini au cadrage. | Initialiser React et écran d'upload. |
| **6. Docker & CI/CD** | **0 % réalisé** | Infrastructure cible décrite ; aucun workflow public. | Dockerfiles, Compose et GitHub Actions. |

---

## ⚠️ Section 3 : Difficultés Rencontrées, Verrous & Solutions Envisagées

| N° | Verrou / Difficulté Rencontrée | Impact sur le Projet | Solution Technique Retenue |
| :---: | :--- | :--- | :--- |
| **1** | **Répartition potentiellement déséquilibrée des classes/pays** ; fréquences locales à confirmer. | Apprentissage orienté vers les classes ou pays dominants ; test OOD peu représentatif. | Exploiter `class_counts.csv`, tableaux pays × classe et proportions ; fixer le pays OOD **après l'audit** ; tester B2 si pertinent. |
| **2** | **Annotations hors cible / boîtes invalides / associations incomplètes**, contrôlées par l'outil. | Risque de labels erronés, de conversion incorrecte et de fausses cibles négatives. | Analyser `anomalies.csv`, documenter règle de filtrage/correction sans modifier les bruts, puis vérifier XML → YOLO visuellement. |
| **3** | **Doublons visuels et images de séquences proches** non encore vérifiés. | Fuite entre train, validation et test ; performances artificiellement optimistes. | Hash SHA-256 + hash perceptuel, inspection des voisins et split par groupes si nécessaire. |
| **4** | **Contamination possible du test OOD** par réglage ou sélection. | Évaluation non indépendante de la généralisation. | Validation et sélection uniquement sur ID ; verrouiller le jeu OOD jusqu'à l'évaluation finale. |
| **5** | **Chaîne de modélisation / traçabilité non encore démontrée.** | Absence de métriques et de preuves de baseline reproductibles. | Convertir les annotations, lancer un test de pipeline, puis B0 tracée dans MLflow avec paramètres et artefacts. |

---

## 🎯 Section 4 : Travail Restant à Accomplir (Ce qu'il reste à faire)

1. **Préparation des données et recherche expérimentale :**
   - [ ] Joindre les rapports d'audit réels et l'état d'exécution des tests ; compléter les histogrammes par pays/classe et des mosaïques d'annotations.
   - [ ] Examiner les étiquettes hors cible, boîtes invalides et images orphelines ; contrôler doublons exacts et quasi-doublons.
   - [ ] Figer des partitions **train / val / test ID** et un pays **OOD indépendant**, avec manifeste et politique anti-fuite.
   - [ ] Convertir XML en format YOLO, tester les coordonnées normalisées, générer `data.yaml` et établir la baseline **B0**.
   - [ ] Comparer **B1/B2** seulement après obtention d'une baseline stable ; analyser les métriques **ID/OOD**, les classes et la latence.
2. **Ingénierie MLOps et production :**
   - [ ] Activer **DVC** pour les données et artefacts ; utiliser **MLflow** pour journaliser les runs, métriques et checkpoints.
   - [ ] Exporter le modèle sélectionné en **ONNX** ; mesurer et documenter l'inférence CPU.
   - [ ] Développer **FastAPI** (routes, Pydantic, tests) et **React** (upload, prédictions et boîtes) ; intégrer par Docker Compose.
   - [ ] Mettre en place **GitHub Actions**, tests automatiques et monitoring minimal des entrées.
3. **Documentation et validation finale :**
   - [ ] Tenir le README et les scripts d'exécution à jour ; rendre les tests, données et expériences reproductibles.
   - [ ] Préparer la démonstration technique et vérifier que chaque résultat présenté possède une preuve réelle.

---

## 📅 Section 5 : Planning Prévisionnel Ajusté & Répartition des Tâches

### Planning Gantt Hebdomadaire (Jusqu'à la Soutenance Finale)

| Tâche / Sous-Système | Semaine +1 | Semaine +2 | Semaine +3 | Semaine +4 (Livraison) | Responsable Attitré |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Audit réel, graphiques EDA, déduplication et splits** | ● |  |  |  | **Nour + Hadir** |
| **Conversion YOLO, baseline B0, métriques ID** | ● | ● |  |  | **Nour** |
| **DVC, MLflow et preuves d'expérimentation** | ● | ● |  |  | **Hadir** |
| **Variantes B1/B2, analyse ID/OOD** |  | ● | ● |  | **Nour** |
| **Export ONNX, API FastAPI et tests API** |  | ● | ● |  | **Hadir** |
| **Interface React, Docker Compose et CI/CD** |  |  | ● | ● | **Nour + Hadir** |
| **Contrôle final, README, intégration et démonstration** |  |  | ● | ● | **Les deux** |

### Matrice RACI (Responsabilités au sein du Groupe)

* **R (Responsible) :** réalise la tâche ; **A (Accountable) :** valide le résultat ; **C (Consulted) :** contribue aux choix techniques ; **I (Informed) :** est tenue informée. Cette répartition est **proposée pour les travaux à venir**, à confirmer avec les contributions réelles.

| Tâche | Nour | Hadir |
| :--- | :---: | :---: |
| **Outil d'audit Python et tests déjà développés** | C | **R/A** |
| **Exploration statistique, visualisation et splits ID/OOD** | **R/A** | C |
| **Conversion YOLO, baseline B0 et variantes** | **R/A** | C |
| **DVC, MLflow et versionnement des expériences** | C | **R/A** |
| **ONNX et backend FastAPI** | C | **R/A** |
| **Frontend React et expérience utilisateur** | **R/A** | C |
| **Docker, CI/CD et validation intégrée** | R | **A** |
| **Rapport, pitch et démonstration** | **A** | **R** |

---

## 📷 Annexes : Captures d'Écran et Preuves d'Exécution

1. **Audit logiciel :** capture du terminal après `python -m unittest discover -s tests -v`  et commande d'exécution de `src.data.audit`.
2. **Exploration RDD2022 :** extrait réel de `country_summary.csv` / `class_counts.csv` et graphique comparatif **pays × classe**. 
