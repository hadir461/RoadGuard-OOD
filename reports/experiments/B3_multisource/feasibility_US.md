# B3 multisource US : audit de faisabilité avant entraînement

**NO-GO pour lancer B3 avec les preuves disponibles.** Données US non trouvées, accès unitaire non établi, qualité et délai non vérifiés. B2 à 640 reste le modèle de démonstration. Aucun téléchargement de dataset, entraînement, inférence ou changement de données/checkpoint n'a été réalisé.

## 1. Présence locale et accès officiel

Recherche dans le dépôt, `C:\Users\PC\Documents`, `Downloads` et `Desktop`, plus les index ZIP du dépôt/archives RDD repérées : **aucune copie US trouvée**. `data/raw/RDD2022/` contient India, Japan et Czech. Limites : autres lecteurs/cloud et environnements logiciels non parcourus ; six dossiers d'outillage PDF sous `tmp/pdfs/rendering/` inaccessibles. L'absence sur toute la machine n'est pas démontrée.

- Source officielle : [sekilab/RoadDamageDetector](https://github.com/sekilab/RoadDamageDetector#dataset) : **`RDD2022_United_States.zip`, 423,8 MB annoncés**, train JPG/XML Pascal VOC et test sans annotations. Taille exacte, SHA et contenu US non vérifiés.
- URL pays : `https://bigdatacup.s3.ap-northeast-1.amazonaws.com/2022/CRDDC2022/RDD2022/Country_Specific_Data_CRDDC2022/RDD2022_United_States.zip`. Accès web et HEAD : **HTTP 403** ; fichier non certifié accessible, sans conclure à sa disparition.
- Miroir officiel [Figshare](https://doi.org/10.6084/m9.figshare.21431547.v1) : l'[API consultée](https://api.figshare.com/v2/articles/21431547) liste seulement le ZIP global `RDD2022_released_through_CRDDC2022.zip`, **13 264 172 619 octets**, et trois métadonnées. Aucun ZIP US séparé. **Ne pas télécharger le global**, contenant plusieurs pays.

Associations, corruption, XML vides/malformés, classes inconnues, dimensions, boîtes et doublons US : **non mesurés**, jamais assimilés à zéro.

## 2. Comparaison disponible et risque de déséquilibre

L'[article des auteurs, figures 4–5 et méthode d'acquisition](https://arxiv.org/pdf/2209.08538), annonce **4 805 images train annotées, 1 200 images test sans annotations, 11 014 objets cibles US**, issus de Google Street View ; résolution annoncée 640×640. Ces statistiques publiées ne remplacent pas un audit de la copie à obtenir.

| Classe | India, valides archivées | Japan, valides archivées | Czech, valides archivées | US, publication uniquement |
| --- | ---: | ---: | ---: | ---: |
| D00 | 1 555 | 4 049 | 988 | 6 750 |
| D10 | 68 | 3 979 | 399 | 3 295 |
| D20 | 2 021 | 6 198 | 161 | 834 |
| D40 | 3 187 | 2 243 | 197 | 135 |

Colonnes locales : `reports/domain_shift/country_comparison.csv`, `protocol_all`, distinct du seul train B2 ; D20 Japan exclut la boîte invalide connue. Czech sert uniquement à caractériser le problème, jamais à sélectionner B3.

**Scénario non audité** : ajouter tous les objets US publiés aux 18 645 du train B2, sans filtrage/pondération : 29 659 instances. Proportions d'objets, pas d'images :

| Classe | Train B2 actuel | US publié | Train combiné hypothétique |
| --- | ---: | ---: | ---: |
| D00 | 24,32 % | 61,29 % | 38,05 % |
| D10 | 17,21 % | 29,92 % | 21,93 % |
| D20 | 35,29 % | 7,57 % | 24,99 % |
| D40 | 23,18 % | 1,23 % | 15,03 % |

**D00 gagne en poids relatif, D20/D40 sont diluées**, malgré une augmentation absolue. Le filtrage modifiera ces valeurs. Aucun bénéfice OOD ni rééquilibrage automatique n'est garanti.

## 3. Audit obligatoire si une copie US devient disponible

Réutiliser `src/data/audit.py`, `build_manifest.py` et les fonctions de `prepare_yolo.py` : associations par nom, XML/vides/classes, décodage Pillow et fichiers zéro octet, dimensions XML/image, boîtes/aires/ratios par classe. Vérifier la convention sur des exemples US avant conversion, sans +1 arbitraire. Conserver la politique existante des catégories/exclusions ; un label absent n'est jamais un négatif.

SHA-256/dHash US, comparaisons US/US et US/India-Japan avec empreintes ID archivées, notamment val/test ID. Réutiliser Hamming ≤4 et l'index par bandes ; inspecter les candidats. Les groupes US liés aux partitions ID protégées sont **mis en quarantaine**, sans déplacer les images ID. Noms différents et dHash ne prouvent ni indépendance des trajets ni duplication réelle. Aucun filtrage B3 à partir des fichiers Czech.

Vérifier aussi les conventions sémantiques, omissions et répétitions de scènes. Le test US non annoté reste exclu, sans pseudo-label ni assimilation à des négatifs.

## 4. Protocole B3 proposé, sans exécution

- YOLO11n, 640, **même `yolo11n.pt` initial que B2, pas `B2 best.pt`**. Initialisation absente du dépôt ; retrouver l'artefact/SHA, car `args.yaml` seul ne certifie pas son identité binaire.
- Train : les **12 673 images train ID figées**, plus uniquement le train US annoté retenu après audit. Validation ID **1 583 images** et test ID **1 582 images** inchangés, labels et groupes compris. Czech absent de l'entraînement, du tuning, de la sélection et de l'évaluation décisionnelle B3.
- Configuration B2 : 50 époques, batch=16, AdamW, lr0=0.001, patience=10, hsv_v=0.40, seed=42, déterminisme, Ultralytics 8.4.211. Évaluateur ID commun : conf=0.001, NMS IoU=0.7, max_det=300, même précision/prétraitement. Critères d'adoption ID à figer avant entraînement ; test ID final après sélection autorisée.
- À 50 époques, davantage d'images implique davantage de mises à jour : effet géographique non isolé causalement. La validation India/Japan ne mesure pas à elle seule la généralisation US.
- Si autorisé ultérieurement : dérivé additif B3 et manifestes/SHA. **Ne pas relancer le découpage global** : générateurs actuels figés sur trois pays/effectifs B2. Prévoir un adaptateur limité et des tests de conservation des splits.

Czech reste post hoc. L'archive locale `artifacts/RoadGuard_E4_Results.zip` confirme 640=0,21151907 contre 896=0,19203350 en mAP50-95 validation, sans nouvelle évaluation.

## 5. Besoins et décision opérationnelle

| Poste | Estimation et limites |
| --- | --- |
| Acquisition | Archive pays annoncée ≈424 MB ; accès US lisible et autorisation de téléchargement encore nécessaires |
| Stockage | Prévoir **3–5 Go supplémentaires** pour ZIP, brut extrait, dérivé avec copies indépendantes et transfert ; provision, pas taille mesurée. Décompression US inconnue. Disque C: observé ≈107,8 Gio libres : pas le blocage principal |
| Préparation | Audit d'environ 4 805 paires attendues, analyse anti-fuite et revue des anomalies, conversion limitée aux ajouts, tests et transfert Kaggle. Durée non mesurée ; elle dépend des erreurs et du débit, pas seulement du nombre de fichiers |
| GPU futur | Jusqu'à environ **17 478 images train avant filtrage**, soit 1,379× B2. Le CSV B2 termine à **5 420,64 s** pour 50 époques ; extrapolation linéaire grossière ≈**7 476 s, 2 h 05**, uniquement à environnement comparable. Ni quota GPU, disponibilité, débit ni marge avant soutenance ne sont établis ; ce n'est pas une mesure B3 |
| Intégration | Architecture et taille d'entrée conservées ; adaptation du manifest/packaging requise. Aucun besoin démontré d'installer une dépendance lourde, changer de GPU ou toucher B2/MLOps pour cet audit |

**GO conditionnel seulement si**, avant la limite de temps décidée humainement : copie US officielle accessible et autorisée, intégrité/annotations/exclusions documentées, absence de fuite détectée vers les partitions ID protégées, déséquilibre accepté explicitement, initialisation identifiée, tests réussis et créneau GPU + préparation + intégration compatibles avec la soutenance. À défaut d'une seule de ces garanties : **NO-GO ; conserver B2 à 640**. La qualité US n'est pas jugée mauvaise : elle est non vérifiée ici.

**Première action concrète :** fournir un chemin vers une copie US existante, ou obtenir un lien officiel US opérationnel puis autoriser uniquement l'acquisition de cette archive pays (~424 MB). Lancer ensuite son audit en lecture seule dans une tâche séparée autorisée. Aucun téléchargement, conversion ou entraînement ne commence automatiquement.

Vérification PowerShell depuis la racine :

```powershell
Get-ChildItem data/raw/RDD2022 -Directory
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Ce rapport est le seul livrable ajouté. Les fichiers de données, rapports antérieurs, configurations et checkpoints sont préservés. Arrêt après l'audit de faisabilité, dans l'attente de validation humaine.
