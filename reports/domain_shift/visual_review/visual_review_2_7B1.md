# Phase 2.7B1 — revue visuelle GT, avant toute inférence

Czech est un diagnostic scientifique post hoc, pas un test aveugle ni un moyen de choisir B3.
Les planches affichent les images réelles réduites et les seules annotations YOLO existantes. Aucun FP/FN n'est identifié.
Une image sans cible annotée peut néanmoins contenir des dégradations non annotées ou hors cible.

## Ressources réellement vérifiées

| Pays | Images attendues | Images présentes | Labels présents | Paires exploitables |
| --- | --- | --- | --- | --- |
| India | 713 | 713 | 713 | 713 |
| Japan | 870 | 870 | 870 | 870 |
| Czech | 2829 | 2829 | 2829 | 2829 |

Présence vérifiée sur les partitions val_id et test_ood ; labels lus et SHA/IDs/bornes/comptes vérifiés.
Seules les images sélectionnées sont décodées et hachées avant/après dessin : aucun réaudit des 21 041 images.
Checkpoint B2 : `artifacts/roadguard_B2_fulltrain_artifacts/weights/best.pt` ; présent=True ; SHA-256=`ba69e6f703a7a3bf4b08019ea6870bb6c2a9ddf500f0859f8723dc5f66819731`.
Comparaison aux SHA enregistrés dans les évaluations : `{"B2_test_id": "matches", "B2_test_ood": "matches"}`.
Le fichier .pt est seulement haché : il n'est ni désérialisé ni chargé par un modèle.

### Prédictions existantes

Fichiers numériques candidats dans les dossiers B2 test/val : aucun .json/.jsonl/.csv/.txt/.npy/.npz hors metrics_summary.json détecté.
Leur simple présence éventuelle n'établit pas leur exhaustivité ni leur appariement au présent échantillon.
Les métriques B2_test_id portent sur test_id, pas sur la validation ID choisie ici.
Mosaïques de prédiction d'évaluation repérées : 6 ; elles restent des illustrations partielles.
- `artifacts/roadguard_B2_final_evaluations/B2_test_id/val_batch0_pred.jpg`
- `artifacts/roadguard_B2_final_evaluations/B2_test_id/val_batch1_pred.jpg`
- `artifacts/roadguard_B2_final_evaluations/B2_test_id/val_batch2_pred.jpg`
- `artifacts/roadguard_B2_final_evaluations/B2_test_ood/val_batch0_pred.jpg`
- `artifacts/roadguard_B2_final_evaluations/B2_test_ood/val_batch1_pred.jpg`
- `artifacts/roadguard_B2_final_evaluations/B2_test_ood/val_batch2_pred.jpg`
Les matrices de confusion et courbes PR agrégées ne permettent pas d'attribuer des FP/FN individuels.
Archives B2 d'évaluation inspectées par leur index uniquement, sans extraction ni inférence :
- {"path": "artifacts/roadguard_B2_final_evaluations.zip", "sha256": "466cdf48cda42fc433a88d9572aeb8aa169ff6f795380108d96205aef55c4eff", "metric_summaries": ["B2_test_id/metrics_summary.json", "B2_test_ood/metrics_summary.json"], "other_numeric_candidates": []}
Un candidat numérique, même archivé, doit encore être vérifié comme prédiction exhaustive et appariable aux images sélectionnées.

## Méthode d'échantillonnage

Seed=42. Objectif fixe : 8 India + 8 Japan (validation ID), 16 Czech (test_ood diagnostique).
Slots par pays ID : D00, D10, D20, D40, petite boîte, grande boîte, sans cible, plusieurs objets.
Slots Czech : 2 D00, 2 D10, 2 petites D20, 2 petites D40 + 1 D40, 1 grande boîte, 3 sans cible, 2 multi-classes, 1 multi-objets.
Les slots les plus rares sont alloués d'abord. Les égalités sont départagées par un ordre aléatoire reproductible sur les chemins triés.
Une nouvelle composante de similarité est préférée à chaque choix ; toute réutilisation est signalée. Les groupes ne sont pas des trajets prouvés.
Il s'agit de quotas raisonnés, pas d'un échantillon uniforme : ne pas extrapoler un taux d'erreur à tout le dataset.
Les quotas et leurs replis dépendent uniquement des annotations, jamais des scores/prédictions ou de résultats individuels du modèle.
Définition 2.7A conservée : aire640 = round(w*h*640²,6) ; petite <32² ; grande >=96², sans modifier aucune coordonnée.
Czech, boîtes D20 dans le pool : 161 ; images D20_small640 : 0.
Repli D20_lower_quartile : au moins une boîte D20 d'aire relative <= p25=0.019655555555586113. Ce n'est PAS une boîte petite <32² si ce seuil absolu n'est pas atteint.

### Effectifs : présence d'une classe / nombre d'instances

| Pays | Images | Sans cible | Multi-objets | Multi-classes | D00 images/objets | D10 images/objets | D20 images/objets | D40 images/objets |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| India | 8 | 1 | 5 | 3 | 2/2 | 1/1 | 5/5 | 4/10 |
| Japan | 8 | 1 | 4 | 4 | 3/3 | 2/4 | 5/6 | 2/2 |
| Czech | 16 | 3 | 9 | 6 | 8/11 | 3/3 | 4/6 | 4/5 |

Les présences de classes se chevauchent : leur somme n'est pas l'effectif d'images.

### Quotas réellement affectés et replis

| ID | Pays | Demandé | Retenu | Note |
| --- | --- | --- | --- | --- |
| ID01 | India | D00 | D00 | - |
| ID02 | India | D10 | D10 | - |
| ID03 | India | D20 | D20 | - |
| ID04 | India | D40 | D40 | - |
| ID05 | India | small640 | small640 | - |
| ID06 | India | large640 | large640 | - |
| ID07 | India | no_target | no_target | - |
| ID08 | India | multiple_objects | multiple_objects | - |
| ID09 | Japan | D00 | D00 | - |
| ID10 | Japan | D10 | D10 | - |
| ID11 | Japan | D20 | D20 | - |
| ID12 | Japan | D40 | D40 | - |
| ID13 | Japan | small640 | small640 | - |
| ID14 | Japan | large640 | large640 | - |
| ID15 | Japan | no_target | no_target | - |
| ID16 | Japan | multiple_objects | multiple_objects | - |
| CZ01 | Czech | D00 | D00 | - |
| CZ02 | Czech | D00 | D00 | - |
| CZ03 | Czech | D10 | D10 | - |
| CZ04 | Czech | D10 | D10 | - |
| CZ05 | Czech | D20_small640 | D20_lower_quartile | No available D20_small640; fallback=D20_lower_quartile |
| CZ06 | Czech | D20_small640 | D20_lower_quartile | No available D20_small640; fallback=D20_lower_quartile |
| CZ07 | Czech | D40_small640 | D40_small640 | - |
| CZ08 | Czech | D40_small640 | D40_small640 | - |
| CZ09 | Czech | D40 | D40 | - |
| CZ10 | Czech | large640 | large640 | - |
| CZ11 | Czech | no_target | no_target | - |
| CZ12 | Czech | no_target | no_target | - |
| CZ13 | Czech | no_target | no_target | - |
| CZ14 | Czech | multiple_classes | multiple_classes | - |
| CZ15 | Czech | multiple_classes | multiple_classes | - |
| CZ16 | Czech | multiple_objects | multiple_objects | - |

Ressources manquantes/inexploitables :
- Aucune image ou annotation manquante/inexploitable dans les deux partitions vérifiées.

## Planches

- ID : `visual_review_ID.png`.
- Czech : `visual_review_Czech.png`.

Dans chaque case : original réduit à gauche, mêmes pixels avec GT à droite ; ni recadrage ni auto-rotation EXIF.
Les dimensions originales, classes, numéros de boîtes et aires relatives sont indiqués. Le manifeste donne toutes les coordonnées normalisées.
Seuls l'arrondi et la limitation aux pixels du cadre interviennent dans le dessin ; les labels restent inchangés. Couleurs = classes GT, jamais TP/FP/FN.
Les orientations EXIF sont consignées ; le repère encodé des images est conservé. Les aires de rectangles ne mesurent pas les dimensions physiques des dommages.

## Conditions et protocole proposé pour 2.7B2 — NE PAS EXÉCUTER ICI

1. Validation humaine du présent manifeste, des limites d'annotation et du protocole avant toute prédiction. Geler son SHA et ne pas remplacer une image après lecture des résultats.
2. Rendre disponibles ces mêmes images et leurs labels, les quatre classes D00=0/D10=1/D20=2/D40=3 et le checkpoint B2 dont le SHA est indiqué plus haut. Vérifier de nouveau les empreintes et les versions.
3. Utiliser uniquement B2 figé, Ultralytics 8.4.211, sans train/tuning. Paramètres déjà archivés : imgsz=640, batch=16, conf=0.001, IoU NMS=0.7. Ne pas conserver implicitement le conf=0.25 par défaut de predict.
4. Pour ce futur diagnostic seulement, soumettre à validation puis figer avant inférence : device=0, quantize=32 (FP32), rect=False (carré 640), augment=False, agnostic_nms=False, classes=None, max_det=300, seed=42 et déterminisme. Ces champs ne sont PAS présentés comme vérifiés sur les anciens runs (2.7A les signalait manquants).
5. Inférer une fois sur la liste exacte sample_manifest.csv, dans son ordre. Écrire dans un NOUVEAU dossier, sans modifier les sources/poids. Ne pas exporter seulement les PNG.
6. Sauvegarder JSONL/CSV exhaustif : sample_id, chemin/SHA image, SHA label/checkpoint, taille originale, classes et toutes les boîtes prédites xyxy en pixels originaux avec score, y compris une liste vide si aucune détection ; conserver paramètres, versions, prétraitement, ordre des classes et avertissements de troncature max_det.
7. Appariement proposé, figé séparément de la NMS : par image, prédictions triées par confiance décroissante (égalité par index), chaque prédiction appariée à la GT libre de même classe de plus grand IoU >=0.50 (égalité par index GT). Un-à-un. Matched=TP relatif aux annotations ; prédiction non appariée=FP relatif aux annotations ; GT non appariée=FN relatif aux annotations. Les erreurs de classe peuvent contribuer à un FP et un FN.
8. Inspecter manuellement l'exhaustivité des annotations : une prédiction non appariée sur une image sans cible n'est pas la preuve d'un faux défaut réel. Ne jamais confondre l'IoU d'appariement 0.50 avec l'IoU NMS 0.70, ni conf=0.001 avec un seuil optimisé sur Czech.
9. Les catégories FP/FN ne pourront être renseignées qu'après ces exports et cet appariement. Ne pas extrapoler ces quotas à la population ; ne pas utiliser Czech pour sélectionner B3.

Référence des options vérifiées : https://github.com/ultralytics/ultralytics/blob/v8.4.211/ultralytics/cfg/default.yaml .
Aucun code d'inférence, chargement de modèle ou changement d'hyperparamètre n'est exécuté par ce script.

## Reproduction et intégrité

Pillow 13.0.0, police intégrée ImageFont.load_default, miniature LANCZOS ; mêmes versions requises pour une reproduction PNG octet à octet.
```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m src.analysis.visual_review --seed 42
# Pour répéter sans écraser : ajouter --output reports/domain_shift/visual_review_recheck
```

SHA sample_manifest.csv : `078a54173909b1bbc7f7ca1803087b537db92843348cf6fd3a3525191cf61a89`.
Chemins image/label relatifs à data/processed/roadguard_v1 ; source_image relatif au dataset brut historique (aucun XML brut n'est ouvert).

### Empreintes des entrées et des rapports 2.7A préservés

- `artifacts/roadguard_B2_final_evaluations/B2_test_id/metrics_summary.json` : `a997381920ccaec76a042dbee949c92723139b4e43186b30aace75f82cca6772`
- `artifacts/roadguard_B2_final_evaluations/B2_test_ood/metrics_summary.json` : `858cb0565fc7661aebc2c2fa61178724cefe4214e29d6f448894ca0894c39460`
- `reports/data_preparation/manifest.csv` : `4f1f8a3f033e49a8920b069a960ad310546c1aedf60d7e09534caac03ca0dec8`
- `reports/data_preparation/test_ood.csv` : `72e99b9752bee1cb0465255e4e6871cc9c930d5b2593ad9068ab6c7b4e58de90`
- `reports/data_preparation/val_id.csv` : `d01701c526d1277ccbfaccf70c83186d762ce5539d2b6e6430572c0dd87655e7`
- `reports/domain_shift/class_gap.csv` : `8737a9fc94ca15f81a5eefbdab65239c70ab5ff79b0dbfae6061259fd1e72d43`
- `reports/domain_shift/country_comparison.csv` : `45dd4a14aabf935fa94d0ac35ca5db25fa73ce42e2d15dc5b6740fff6fd8d798`
- `reports/domain_shift/diagnostic_2_7A.md` : `3533435933bbd4b5ac4e6b7c0a69ba45043192143bf99b324c14f1cc1908fef5`
- `reports/domain_shift/missing_evidence.md` : `ac74b98e8fe8b9626e804eeb2f892b8a382d979739742f70e9091e1030343187`
