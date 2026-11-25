# Phase 2.7A — diagnostic quantitatif ID/OOD post hoc

## Périmètre et statut scientifique

Analyse descriptive des archives locales uniquement. Aucun entraînement, aucune
inférence, aucune ouverture d'image/annotation XML brute, aucun changement de
labels, de split ou d'hyperparamètres. B2 est retenu sur validation ID, selon le
contexte du projet ; les maxima sauvegardés ci-dessous soutiennent ce choix.
Czech avait été consulté avant B2 : **benchmark diagnostique post hoc**, pas un
nouveau test aveugle ni une base de choix de B3. Aucun classement de B3 n'est proposé.

Les valeurs de performance sont vérifiées comme **présentes dans les fichiers
locaux**, non recalculées : ni les prédictions ni les AP ne sont réévaluées.

## 1. Observations établies — artefacts et métriques

| Évaluation | État local | Chemin depuis la racine |
| --- | --- | --- |
| B0_test_id | saved_report | `artifacts/roadguard_final_evaluations/roadguard_final_evaluations/B0_test_id/metrics_summary.json` |
| B0_test_ood | saved_report | `artifacts/roadguard_final_evaluations/roadguard_final_evaluations/B0_test_ood/metrics_summary.json` |
| B1_test_id | saved_report | `artifacts/roadguard_final_evaluations/roadguard_final_evaluations/B1_test_id/metrics_summary.json` |
| B1_test_ood | saved_report | `artifacts/roadguard_final_evaluations/roadguard_final_evaluations/B1_test_ood/metrics_summary.json` |
| B2_test_id | saved_report | `artifacts/roadguard_B2_final_evaluations/B2_test_id/metrics_summary.json` |
| B2_test_ood | saved_report | `artifacts/roadguard_B2_final_evaluations/B2_test_ood/metrics_summary.json` |

### Réconciliation des valeurs B2 communiquées

- B2 test_id : valeur communiquée `0.222287166346195` ; JSON local `0.222287166346195` ; correspondance à 1e-12.
- B2 test_ood : valeur communiquée `0.05251620377498791` ; JSON local `0.05251620377498791` ; correspondance à 1e-12.

| Modèle | Métrique | ID | Czech | Écart ID−OOD (points) |
| --- | --- | --- | --- | --- |
| B0 | map50 | 0.43101592 | 0.13852923 | 29.2487 |
| B0 | map50_95 | 0.18832174 | 0.04496489 | 14.3357 |
| B1 | map50 | 0.44144063 | 0.12132535 | 32.0115 |
| B1 | map50_95 | 0.19313646 | 0.04037618 | 15.2760 |
| B2 | map50 | 0.48825613 | 0.14865593 | 33.9600 |
| B2 | map50_95 | 0.22228717 | 0.05251620 | 16.9771 |

Pour B2, le recul relatif mAP50-95 vaut 76.37 %.
`class_gap.csv` donne les valeurs globales/par classe, leur source et les
manques. Une cellule vide signifie indisponible, jamais zéro. Les écarts sont
ID−OOD ; écart en points de pourcentage = 100 × (mAP_ID − mAP_OOD).

| Classe B2 | mAP50-95 ID | mAP50-95 Czech | Écart (points) |
| --- | --- | --- | --- |
| D00 | 0.21248194 | 0.08662282 | 12.5859 |
| D10 | 0.14846791 | 0.05828449 | 9.0183 |
| D20 | 0.34330223 | 0.05256302 | 29.0739 |
| D40 | 0.18489658 | 0.01259448 | 17.2302 |

Les quatre AP de B2 sont disponibles et leur moyenne est cohérente avec chaque
mAP global (tolérance 1e-10). Les quatre classes sont présentes dans les deux
tests. Ce mAP est une macro-moyenne par classe, **pas une moyenne pondérée par
le nombre d'annotations** : un simple changement de proportions des classes
ne suffit donc pas à expliquer mécaniquement son recul. L'écart existe au sein
de chacune des quatre classes.

### Validation ID, poids et protocole sauvegardé

- B0 : 50 lignes d'époques ; maximum validation ID mAP50-95 `0.17778` à l'époque 50 (CSV arrondi, pas une métrique de test).
- B0_test_id : SHA enregistré `None` ; SHA local `6c5566625b5af74a71477558fe9ca673fa9401d05654c0d6556d97ec64728613` ; SHA absent du rapport : identité du poids évalué non démontrée.
- B0_test_ood : SHA enregistré `None` ; SHA local `6c5566625b5af74a71477558fe9ca673fa9401d05654c0d6556d97ec64728613` ; SHA absent du rapport : identité du poids évalué non démontrée.
- B1 : 50 lignes d'époques ; maximum validation ID mAP50-95 `0.18303` à l'époque 50 (CSV arrondi, pas une métrique de test).
- B1_test_id : SHA enregistré `None` ; SHA local `8a7c4b90868fd9bc6a2f729929ea4d20ab955b240390ca3f9427e3ed5204a1c1` ; SHA absent du rapport : identité du poids évalué non démontrée.
- B1_test_ood : SHA enregistré `None` ; SHA local `8a7c4b90868fd9bc6a2f729929ea4d20ab955b240390ca3f9427e3ed5204a1c1` ; SHA absent du rapport : identité du poids évalué non démontrée.
- B2 : 50 lignes d'époques ; maximum validation ID mAP50-95 `0.21214` à l'époque 49 (CSV arrondi, pas une métrique de test).
- B2_test_id : SHA enregistré `ba69e6f703a7a3bf4b08019ea6870bb6c2a9ddf500f0859f8723dc5f66819731` ; SHA local `ba69e6f703a7a3bf4b08019ea6870bb6c2a9ddf500f0859f8723dc5f66819731` ; identique.
- B2_test_ood : SHA enregistré `ba69e6f703a7a3bf4b08019ea6870bb6c2a9ddf500f0859f8723dc5f66819731` ; SHA local `ba69e6f703a7a3bf4b08019ea6870bb6c2a9ddf500f0859f8723dc5f66819731` ; identique.

Paramètres communs effectivement sauvegardés : `{"ultralytics_version": ["8.4.211"], "imgsz": ["640"], "batch": ["16"], "conf": ["0.001"], "iou_nms": ["0.7"]}`.
Les champs non archivés sont inventoriés dans missing_evidence.md. Une même
taille d'entrée et un même conf/IoU ne prouvent pas l'identité de tous les
paramètres d'évaluation. `images_expected` ne remplace pas un compteur images_seen.

## 2. Observations établies — composition et annotations

`raw_inventory` couvre toutes les images inventoriées ; `protocol_all` exclut
non_target_only selon le protocole figé. Les proportions d'images ont pour
dénominateur les images du pays/périmètre ; les proportions de classes ont
pour dénominateur les instances cibles **valides** du même pays/périmètre.
ID agrège India+Japan par les effectifs, sans moyenne non pondérée des pays.

| Pays | Images brutes | Images protocole | Sans cible protocole (%) | Objets hors cible bruts | Hors cible ignorés dans images retenues |
| --- | --- | --- | --- | --- | --- |
| India | 7706 | 7144 | 54.89 | 1372 | 602 |
| Japan | 10506 | 8694 | 9.13 | 8284 | 5482 |
| Czech | 2829 | 2829 | 62.11 | 0 | 0 |
| ID | 18212 | 15838 | 29.77 | 9656 | 6084 |

| Classe | India (valides) | Japan (valides) | Czech (valides) | Part B2 train ID (%) | Part Czech (%) |
| --- | --- | --- | --- | --- | --- |
| D00 | 1555 | 4049 | 988 | 24.32 | 56.62 |
| D10 | 68 | 3979 | 399 | 17.21 | 22.87 |
| D20 | 2021 | 6198 | 161 | 35.29 | 9.23 |
| D40 | 3187 | 2243 | 197 | 23.18 | 11.29 |

| Pays brut | Sans cible valide (%) | XML réellement vides (%) |
| --- | --- | --- |
| India | 58.18 | 50.88 |
| Japan | 24.80 | 7.56 |
| Czech | 62.11 | 62.11 |
| ID | 38.92 | 25.89 |

Sur les images positives des tests : 2.0739 objets/image en ID,
contre 1.6278 pour Czech. Les XML vides, non_target_only et
éventuels labels vides après retrait de boîtes invalides ne sont pas confondus.
L'instance D20 invalide de Japan est comptée dans le déclaratif brut, mais
exclue des comptes valides et des géométries conformément au protocole existant.

L'absence de classes hors cible déclarées en Czech ne démontre pas leur absence
visuelle. Dans les images mixed ID, ces objets sont ignorés par le détecteur
à quatre classes, donc susceptibles d'être traités comme arrière-plan pour ces
classes. Les fichiers non_target_only sont exclus, non recyclés en négatifs.
Les codes non cibles et leurs comptes sont détaillés dans country_comparison.csv,
sans inventer leur signification sémantique.

## 3. Observations établies — résolutions, échelle et géométrie

- India : 720x720: 7706 (100.00 %).
- Japan : 1024x1024: 147 (1.40 %); 1080x1080: 48 (0.46 %); 540x540: 124 (1.18 %); 600x600: 10187 (96.96 %).
- Czech : 600x600: 2829 (100.00 %).

Toutes ces dimensions proviennent du manifeste antérieur. Elles ne mesurent
ni le champ de vue ni la caméra. Une résolution Czech identique à la majorité
de Japan n'implique pas des scènes ou apparences identiques.

| Classe | Aire relative médiane train ID | Aire relative médiane Czech | Petites à 640 ID (%) | Petites à 640 Czech (%) | w/h médian ID | w/h médian Czech |
| --- | --- | --- | --- | --- | --- | --- |
| D00 | 0.0152 | 0.0112 | 5.95 | 2.02 | 0.6981 | 0.7675 |
| D10 | 0.0091 | 0.0101 | 5.61 | 0.75 | 5.1034 | 5.3333 |
| D20 | 0.0903 | 0.0327 | 0.12 | 0.00 | 1.4565 | 1.6271 |
| D40 | 0.0064 | 0.0040 | 17.93 | 24.37 | 1.6800 | 1.6800 |

Le CSV fournit aussi chaque pays, chaque split, p10/p50/p90 des aires/largeurs/
hauteurs relatives, ratio w/h et position verticale du centre. Les objets
valides sont issus des labels YOLO existants ; aucun objet n'est ajouté/retiré.
Ces mesures portent sur les rectangles d'annotation : elles ne mesurent ni
l'épaisseur réelle des fissures, ni l'aire segmentée, ni la taille physique des défauts.

Définitions descriptives fixées : aire relative = w*h (coordonnées normalisées),
aire standardisée = w*h*640², arrondie à 1e-6 pixel² uniquement aux frontières
des catégories ; petit <32², moyen [32²,96²), grand ≥96² ; autre seuil relatif
<1 % de l'image ; objet mince si min(w,h)*640<8 pixels (arrondi à 1e-8).
Les repères 32/96 sont inspirés de COCO, mais **ce n'est ni AP_small COCO ni
une reproduction de son protocole**. La projection carrée 640 est descriptive,
pas une trace vérifiée des tenseurs/letterbox du run. Aucun de ces seuils n'est
un hyperparamètre de détection et aucun n'est ajusté sur Czech.

### Distances descriptives sans modèle

Divergence Jensen-Shannon (base 2, bits, 0=identique, 1=supports disjoints) des
proportions de classes B2 train ID/Czech : **0.124487**.

| Classe | Distance KS des aires relatives train ID/Czech |
| --- | --- |
| D00 | 0.179956 |
| D10 | 0.059331 |
| D20 | 0.470527 |
| D40 | 0.230900 |

KS mesure la distance maximale entre CDF empiriques (0 à 1), sans p-value.
Ce sont des tailles d'effet descriptives. Les objets d'une même image et les
images proches ne sont pas indépendants ; aucun test de significativité ni
intervalle de confiance i.i.d. n'est présenté. Les populations de supports
différents ne sont pas rééchantillonnées pour améliorer artificiellement un score.

## Lecture synthétique des facteurs mesurés

- **Échelle non uniforme** : aire médiane Czech inférieure au train ID pour
  D00, D20, D40 ; supérieure ou égale pour
  D10. Pour D20 :
  9.03 % →
  3.27 % de l'image.
  Un unique effet « tous les objets OOD sont plus petits » n'est donc pas établi.
- **D40 mérite une décomposition descriptive des erreurs archivées** : sa part
  de petites boîtes à 640 vaut 17.93 %
  dans le train ID contre 24.37 % en Czech ;
  AP50-95 B2 ID/Czech = 0.18490 / 0.01259.
  Cette association ne prouve pas que l'échelle est la cause de ces erreurs.
- **Composition différente** : les images sans cible des tests représentent
  29.84 % en ID contre
  62.11 % en Czech.
  Leur contribution aux faux positifs reste inconnue sans prédictions numériques.
- **Le déséquilibre ne suffit pas comme explication arithmétique** : toutes les
  classes baissent en B2 ; la macro-moyenne ne pondère pas leur AP par leur fréquence.
  La rareté des exemples source peut influencer l'apprentissage, mais son effet
  est distinct du simple calcul du mAP et n'est pas isolé ici.
- **Apparence, annotation et capacité restent des hypothèses** : aucune mesure
  de couleur/texture/caméra, aucune revue inter-annotateurs et aucune comparaison
  contrôlée d'architectures ne permettent de classer causalement ces facteurs.

## 4. Hypothèses plausibles — confiance distincte de la causalité

| Hypothèse | Observation / soutien | Manques | Confiance qualitative | Vérification ultérieure admissible |
| --- | --- | --- | --- | --- |
| Échelle/forme des défauts | Médianes, quantiles, proportions petites/minces et KS ci-dessus, conditionnés par classe | AP par taille, prédictions individuelles, taille effective après prétraitement | Élevée sur les distributions mesurées ; modérée/faible sur leur rôle causal | Analyser les prédictions déjà archivées par taille/classe, si elles sont récupérées ; protocole fixé avant calcul, sans ajuster le modèle |
| Déséquilibre pays/classes | Counts et prévalences, notamment D10 rare en India ; JSD mesurée | Erreurs par pays ID et par strate ; dépendances entre covariables | Élevée sur le constat ; modérée sur la contribution à l'erreur | Décomposer descriptivement les erreurs archivées par classe/pays ; le mAP macro interdit d'attribuer toute la chute au mélange des classes |
| Conventions/qualité d'annotation | Conversion uniforme 0≤xmin<xmax≤W, sans +1 ; 1 boîte D20 invalide exclue ; profils hors cible différents | Consignes par pays, accord inter-annotateurs, exhaustivité des labels | Faible sur une différence de convention sémantique ; élevée sur la convention technique du pipeline | Revue indépendante et documentée d'un échantillon fixé, sans éditer les labels ni choisir B3 sur Czech |
| Scènes et prises de vue | Pays et distributions de résolutions distincts ; aucun trajet validé dans les métadonnées | Luminance, couleur, texture, météo, caméra, perspective, séquences | Plausible mais faible/non mesurée pour l'apparence | Étude descriptive préspécifiée d'images ou des mosaïques existantes ; toute optimisation future doit utiliser ID ou de nouveaux domaines indépendants |
| Défauts hors cible comme background | Counts réels d'objets non cibles ignorés dans mixed ; zéro hors cible déclaré en Czech | Sémantique harmonisée des codes, faux positifs/négatifs localisés sur ces objets | Élevée sur le traitement des labels ; faible/modérée sur son effet causal | Rapprocher annotations hors cible et prédictions déjà archivées si disponibles ; ne pas réétiqueter ou réentraîner ici |
| Capacité/généralisation de YOLO11n | Faible niveau absolu ID et recul OOD pour les trois expériences de même architecture | Comparaison contrôlée d'architectures, courbes d'apprentissage détaillées, contrefactuels | Faible : architecture/capacité non identifiée causalement | Étude future préenregistrée sur validation ID et un autre benchmark indépendant ; aucune sélection B3 par Czech |

Les gains B2/B0/B1 restent observationnels : taille du train, nombre de mises à
jour et variation hsv_v ne sont pas tous contrôlés entre chaque paire de runs.
Ni l'échelle, ni les négatifs, ni la capacité ne sont démontrés comme cause
unique. Les AP archivées ne permettent pas de séparer toutes ces explications.

## 5. Limitations et vérifications encore nécessaires

Voir missing_evidence.md pour les manques précis. Les PNG de matrices/courbes et
les mosaïques, lorsqu'ils sont archivés, ne remplacent pas des tableaux de confusion/PR ni
les prédictions numériques complètes. Aucune valeur n'est reconstruite par OCR.
Pas de nouvelle inférence, de nouvel entraînement, de réaudit des 21 041 images,
de test de causalité ou d'étude de luminosité. Aucun modèle de représentation
n'est utilisé. Les distributions d'annotations ne représentent pas directement
la distribution de tous les pixels ni la vérité exhaustive des dommages.

## Reproduction et provenance

Depuis la racine Windows du dépôt :

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m src.analysis.domain_shift
```

Le dossier de sortie doit être nouveau ; un dossier existant est refusé pour
préserver les rapports. Pour répéter : ajouter `--output reports/domain_shift_recheck`.
Chemins source relatifs à la racine du dépôt. CSV UTF-8 BOM ; aucune date ou
opération aléatoire. Quantiles interpolés à (n−1)*p ; tous les périmètres sont
explicités dans `scope` et tous les dénominateurs dans le CSV.

Labels YOLO non vides lus : 12195 ; boîtes valides : 25045.
Empreinte agrégée ordonnée `label_path + NUL + SHA256 + LF` : `989bf98195c4538bfb67d87ce0b7815b36bbb057d9107e80c914f1e44e51614e`.
Les labels vides sont comptés depuis le manifeste validé, sans relecture.

| Source lue | SHA-256 |
| --- | --- |
| `artifacts/B0_5k_yolo11n_seed42/roadguard_B0_5k_artifacts/results.csv` | 427dfc68ad9d23bd31125326c33910eec1f7705fbf3e2837427f0607ad937d98 |
| `artifacts/B0_5k_yolo11n_seed42/roadguard_B0_5k_artifacts/weights/best.pt` | 6c5566625b5af74a71477558fe9ca673fa9401d05654c0d6556d97ec64728613 |
| `artifacts/roadguard_B1_5k_artifacts/results.csv` | d71d394382f5231ae9ec4e9afe27733496d6ef9afbc9901e280d1363fa6a2605 |
| `artifacts/roadguard_B1_5k_artifacts/weights/best.pt` | 8a7c4b90868fd9bc6a2f729929ea4d20ab955b240390ca3f9427e3ed5204a1c1 |
| `artifacts/roadguard_B2_final_evaluations/B2_test_id/metrics_summary.json` | a997381920ccaec76a042dbee949c92723139b4e43186b30aace75f82cca6772 |
| `artifacts/roadguard_B2_final_evaluations/B2_test_ood/metrics_summary.json` | 858cb0565fc7661aebc2c2fa61178724cefe4214e29d6f448894ca0894c39460 |
| `artifacts/roadguard_B2_fulltrain_artifacts/results.csv` | 3da3e7edb50552f8ba63e05f028a2d614095b65ee5da24bb0aa3232868bf2c88 |
| `artifacts/roadguard_B2_fulltrain_artifacts/weights/best.pt` | ba69e6f703a7a3bf4b08019ea6870bb6c2a9ddf500f0859f8723dc5f66819731 |
| `artifacts/roadguard_final_evaluations/roadguard_final_evaluations/B0_test_id/metrics_summary.json` | 54d713379c25c3664fc90dc77c4aed0099025d50556842c595a9f615fd55bd50 |
| `artifacts/roadguard_final_evaluations/roadguard_final_evaluations/B0_test_ood/metrics_summary.json` | 8fd93e147ff8ca9a412c0af7c359f1a220c5ead6c41812984091bd3b1827db8d |
| `artifacts/roadguard_final_evaluations/roadguard_final_evaluations/B1_test_id/metrics_summary.json` | d62fdb42a9dac81492a04dc374a90e299afbf1a39da2c1cddd42e70f59a55501 |
| `artifacts/roadguard_final_evaluations/roadguard_final_evaluations/B1_test_ood/metrics_summary.json` | 718e572f1f02bb3b18594565d1a2026f66c33b8393bfa9f41500f3e9e45b3535 |
| `reports/data_preparation/manifest.csv` | 4f1f8a3f033e49a8920b069a960ad310546c1aedf60d7e09534caac03ca0dec8 |
| `reports/data_preparation/split_manifest.csv` | cf08831afee8c8f43971821bac9e0d4da55c6afe52a271ae9324b7df18d9524d |
| `reports/data_preparation/summary.json` | e1d5fdfcf6687b0dd32ed199dc409b17ef3c66de7cda055ee42dcd5848120a98 |
| `reports/eda/class_counts.csv` | 02a6ea996fdc477a365c8dfb72ba465e694fe5721d6b45408bfc2d92ee7ee058 |
| `reports/eda/country_summary.csv` | 6e25e0d1fffb08107b071c7323b73fd1e176e0e55e71bbd520313abe0a217abe |
| `reports/eda/dimension_statistics.csv` | 95d5a3b610d2b146d7c0b432428611007ff207929594765d949aaa24cf43ff2d |
| `reports/eda/summary.json` | 4f327eb19aac531f11269efd256a9aae12dd6ee121f991dc05edacdf035599b6 |

Références primaires de contexte : [RDD2022](https://arxiv.org/abs/2209.08538)
(dataset multinational, pas preuve de causalité de notre écart) ;
[COCOeval](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py)
(repères d'aire et IoU, pas une nouvelle évaluation COCO exécutée ici).
