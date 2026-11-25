# RoadGuard-OOD : synthèse scientifique finale du diagnostic ID/OOD

**Phase 2.7C — 18 novembre 2026.** B2 est retenu pour une démonstration expérimentale. Sa robustesse OOD n'est pas validée. Aucun entraînement B3 ni déploiement réel autonome n'est autorisé.

## 1. Périmètre et niveau de preuve

Cette synthèse exploite exclusivement les fichiers locaux sauvegardés : six évaluations Kaggle B0/B1/B2, les statistiques 2.7A et les sept résultats archivés de 2.7B2. Les AP sont des **valeurs archivées réconciliées**, pas des AP recalculées localement. Aucun modèle n'a été chargé et aucune inférence, aucun entraînement ou nouvel audit complet n'a été exécuté pour 2.7C.

Trois populations doivent rester distinctes :

| Population | Images | Usage |
| --- | ---: | --- |
| Validation ID, India + Japan | 1 583 | Sélection de B2 ; source des 16 images ID de la revue |
| Test ID, India + Japan | 1 582 | Évaluation globale archivée, sans sélection de modèle |
| Czech, `test_ood` | 2 829 | Benchmark diagnostique post hoc ; source des 16 images Czech de la revue |

Les 32 images sont sélectionnées à quotas par pays, classe, taille et présence de cible avec seed=42. **Les 16 images ID de cette revue viennent de la validation, pas du test ID.** L'échantillon ne permet ni d'estimer une mAP représentative, ni d'extrapoler un taux de faux positifs/négatifs aux domaines complets. Les statuts sont relatifs aux annotations disponibles, dont l'exhaustivité visuelle n'est pas démontrée.

## 2. Intégrité et traçabilité de 2.7B2

Archive source : `artifacts/roadguard_B2_visual_review/roadguard_B2_diagnostic_2_7B2.zip`, **5 020 821 octets**, SHA-256 `42d8e22a3c9f6a7fd24985273e8024512af42756cb089dc3c82cbbae5a55cb7b`.

Le contrôle CRC ne signale aucune erreur. L'archive contient exactement sept fichiers, sans entrée dupliquée, chemin d'évasion ou lien symbolique. Une copie de travail a été extraite sans écrasement dans `tmp/phase_2_7C_20261118/extracted/`, en conservant les sous-dossiers d'origine. Les résultats originaux n'ont pas été modifiés.

| Élément de provenance | Vérification locale |
| --- | --- |
| Manifeste approuvé 2.7B1 | SHA identique à `inference_run.json` et au manifeste empaqueté ; 8 India, 8 Japan, 16 Czech |
| Checkpoint B2 | SHA identique pour le `best.pt` original, la copie `B2_best.pt`, le run visuel et les deux JSON d'évaluation B2 |
| Protocole | JSON et SHA conformes au protocole figé ; seuils et options effectives contrôlés |
| Script d'inférence | SHA archivé conforme au script local et à sa copie transférable |
| Prédictions | SHA conforme au run ; identités, dimensions, classes, coordonnées, scores, indices et comptes vérifiés pour les 32 images |
| Diagnostic Markdown | Provenance JSON intégrée identique à `inference_run.json` ; SHA du script d'analyse conforme au fichier local |
| Erreurs et synthèse CSV | Chaque ligne d'erreur reproduite par l'appariement existant, puis les 12 lignes pays/classe réconciliées |
| Planches | Deux PNG décodés et examinés visuellement ; empreintes consignées en annexe |
| Préservation | 92 fichiers préexistants suivis par SHA dans le contrôle de travail ; aucune écriture dans les datasets ou checkpoints |

Empreintes de référence :

- Checkpoint : `ba69e6f703a7a3bf4b08019ea6870bb6c2a9ddf500f0859f8723dc5f66819731`.
- Manifeste : `078a54173909b1bbc7f7ca1803087b537db92843348cf6fd3a3525191cf61a89`.
- Protocole JSON : `93f3a15bb4acd602877320b16bf0e00dc84684dc088f177713ed40fdcd57bae6`.
- Script d'inférence : `60c487e9260211cfe9106d49c3616e02019a179214845a4e2c3458fb8922ad84`.
- Script d'analyse : `c5e5a0683a5e1d48271a53c8eb8f3af2fe42b037e7cb3e98db2c33207babfde2`.

Le run archivé déclare Ultralytics 8.4.211, Python 3.13.16, Torch 2.11.0+cu130, CUDA 13.0, cuDNN 92700, NumPy 2.1.3, Pillow 13.0.0 et un GPU Tesla T4. Il s'agit de métadonnées sauvegardées du runtime Kaggle, pas de composants installés ou exécutés sous Windows pour cette synthèse. Les SHA établissent une cohérence des fichiers ; ils ne constituent pas une signature d'authenticité indépendante de l'exécution distante.

## 3. Résultats expérimentaux globaux archivés

Les JSON sources font autorité sur les nombres arrondis du prompt. Les six valeurs mAP50-95 concordent avec les valeurs attendues à leur précision d'arrondi. Le tableau présente des fractions entre 0 et 1 ; les écarts sont exprimés en **points de pourcentage**, soit `100 × (ID − Czech)`.

| Modèle | Images train ID | `hsv_v` | mAP50 ID | mAP50 Czech | mAP50-95 ID | mAP50-95 Czech | Chute mAP50-95, points |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B0 | 5 000 | 0,40 | 0,4310159166 | 0,1385292267 | 0,1883217368 | 0,0449648852 | 14,3357 |
| B1 | 5 000 | 0,65 | 0,4414406298 | 0,1213253494 | 0,1931364623 | 0,0403761768 | 15,2760 |
| B2 | 12 673 | 0,40 | 0,4882561284 | 0,1486559296 | 0,2222871663 | 0,0525162038 | 16,9771 |

Les trois expériences utilisent YOLO11n initialisé depuis `yolo11n.pt`, 50 époques, imgsz=640, batch=16, AdamW, lr0=0.001, seed=42 et patience=10 selon leurs `args.yaml`. Les comptes de préparation et les configurations ne démontrent pas à eux seuls l'identité de tous les détails d'exécution.

### 3.1 Pourquoi B2 est retenu

Le choix repose sur la **validation ID**, sans utiliser les résultats Czech comme critère. Les journaux `results.csv` contiennent chacun 50 lignes d'époques :

| Modèle | Maximum validation ID mAP50-95 sauvegardé | Époque du maximum |
| --- | ---: | ---: |
| B0 | 0,17778 | 50 |
| B1 | 0,18303 | 50 |
| B2 | 0,21214 | 49 |

Ces valeurs arrondies soutiennent l'ordre de sélection annoncé. Elles ne reconstituent pas intégralement la fitness interne du framework ni l'époque exacte inscrite dans le checkpoint, qui n'a pas été désérialisé ici. Le test ID confirme ensuite un gain B2 de **3,3965 points** sur B0 et **2,9151 points** sur B1 en mAP50-95. Ces résultats de test sont une confirmation descriptive, pas la justification rétrospective du choix.

L'amélioration B2/B0 correspond à +18,04 % relatif sur le test ID. Elle ne prouve pas que l'augmentation du nombre d'images en est l'unique cause : le nombre de mises à jour change également et aucune réplication multi-seed n'isole les facteurs. B1 améliore légèrement ID tout en diminuant Czech ; cela ne constitue pas une preuve générale concernant l'augmentation photométrique.

### 3.2 Persistance du changement de domaine

Pour B2, les valeurs JSON exactes sont mAP50-95 ID `0.222287166346195` et Czech `0.05251620377498791`. La baisse vaut **16,9771 points**, soit **76,37 % relatif** : `100 × (ID − Czech) / ID`. La mAP50 chute de 0,4882561284 à 0,1486559296, soit **33,9600 points**.

B2 présente le meilleur mAP Czech global archivé parmi ces trois expériences, mais le niveau reste faible et l'écart persiste. Ce constat n'est pas un critère de sélection. B2 ne domine pas B0 dans toutes les classes Czech : AP50-95 D20 passe de 0,05361998 à 0,05256302 et D40 de 0,01451867 à 0,01259448.

### 3.3 B2 par classe

| Classe | AP50-95 ID | AP50-95 Czech | Chute, points | Chute relative |
| --- | ---: | ---: | ---: | ---: |
| D00 | 0,21248194 | 0,08662282 | 12,5859 | 59,23 % |
| D10 | 0,14846791 | 0,05828449 | 9,0183 | 60,74 % |
| D20 | 0,34330223 | 0,05256302 | 29,0739 | 84,69 % |
| D40 | 0,18489658 | 0,01259448 | 17,2302 | 93,19 % |

La moyenne des quatre AP est conforme au mAP global dans chaque domaine. Les quatre classes baissent, notamment D20 et D40. Le mAP est une macro-moyenne des classes : le changement de leur fréquence ne suffit pas à expliquer arithmétiquement toute la chute. Les AP50 par classe ne sont pas sauvegardées et ne sont pas reconstituées depuis les PNG.

## 4. Analyse des 32 images déjà inférées

### 4.1 Protocole effectivement vérifié

L'export provient de B2 figé, imgsz=640, conf prédiction=0.001, NMS IoU=0.7, max_det=300, agnostic_nms=False et augment=False. Les options complémentaires archivées sont batch=16, rect=False, quantize=32, device=0 et seed=42 avec déterminisme activé.

Le diagnostic conserve les prédictions de **score ≥ 0,25**. L'appariement est un-à-un, de même classe et d'**IoU ≥ 0,50** dans le repère original, continu sans +1. Les prédictions sont triées par score décroissant, puis par index ; chaque prédiction prend la GT libre de plus grand IoU, avec égalité départagée par l'index GT. Aucun seuil n'a été ajusté dans 2.7C.

L'archive contient **2 226 boîtes post-NMS** à conf ≥0,001, plus une ligne sentinelle pour `ID07` sans prédiction. **27 prédictions** atteignent 0,25. Les identités comptables sont vérifiées : `17 TP + 10 FP = 27` prédictions actives et `17 TP + 41 FN = 58` GT. Les 68 lignes de `errors_B2_32.csv` correspondent aux TP, FP et FN.

### 4.2 Comparaison des pays sur cet échantillon seulement

| Pays | Images | GT | TP | FP | FN | GT manquées, FN/GT |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| India, validation ID | 8 | 18 | 7 | 3 | 11 | 61,11 % |
| Japan, validation ID | 8 | 15 | 7 | 4 | 8 | 53,33 % |
| Czech, test diagnostique | 16 | 25 | 3 | 3 | 22 | 88,00 % |
| Total | 32 | 58 | 17 | 10 | 41 | 70,69 % |

Ces fractions décrivent uniquement les GT de ces images à quotas. Elles ne sont ni les rappels officiels des tests complets, ni des estimations comparables sans réserve entre pays. Les cinq images sans cible annotée — une India, une Japan, trois Czech — n'ont aucun FP à ce seuil ; ce constat limité ne démontre ni l'absence de dégradation ni une faible fréquence globale des fausses alertes.

| Classe | GT sur les 32 images | TP | FP | FN | FN/GT |
| --- | ---: | ---: | ---: | ---: | ---: |
| D00 | 16 | 5 | 3 | 11 | 68,75 % |
| D10 | 8 | 1 | 2 | 7 | 87,50 % |
| D20 | 17 | 7 | 3 | 10 | 58,82 % |
| D40 | 17 | 4 | 2 | 13 | 76,47 % |

D40 cumule le plus de GT manquées en nombre absolu (13), suivie de D00 (11), D20 (10) et D10 (7). D10 a la plus forte fraction manquée de cet échantillon, avec seulement huit GT. En Czech : D00 compte 9 FN/11 GT, D10 3/3, D20 5/6 et D40 5/5. Ces supports réduits interdisent une conclusion générale sur l'ordre des classes.

### 4.3 Relations géométriques et confiance

| Statut | Catégorie descriptive archivée | Nombre |
| --- | --- | ---: |
| FP | `localization_candidate` | 6 |
| FP | `competing_duplicate_candidate` | 2 |
| FP | `unmatched_background_or_unannotated` | 2 |
| FN | `below_fixed_diagnostic_confidence` | 29 |
| FN | `localization_candidate` | 4 |
| FN | `no_matching_detection` | 8 |

Les six FP candidats de localisation ont un chevauchement positif mais inférieur à 0,50 avec une GT de même classe ; les deux détections concurrentes chevauchent une GT déjà prise. Ces catégories décrivent des relations de boîtes, pas des causes indépendantes. Un FP de localisation peut être associé à une GT déjà appariée ; il ne doit pas être compté automatiquement comme un FN supplémentaire.

Pour 29 FN, le fichier signale au moins une prédiction exportée de même classe et d'IoU ≥0,50 mais de score <0,25. **Cela ne prouve pas qu'abaisser le seuil récupérerait 29 TP** : une même prédiction pourrait concerner plusieurs GT, et l'appariement devrait rester un-à-un. Les catégories sont attribuées selon une priorité heuristique, sans étude de calibration. Aucun ajustement de seuil sur Czech n'est proposé. Aucun `class_confusion_candidate` n'est signalé parmi les erreurs actives ; ce zéro ne démontre pas l'absence générale de confusion entre classes.

Le plafond max_det=300 est atteint par `ID08`, qui ne conserve que cinq prédictions à score ≥0,25 (3 TP, 2 FP). L'exhaustivité des détections à faible confiance est limitée par ce plafond. L'archive ne permet pas de certifier l'absence d'autres effets de limites de temps NMS ; les logs complets du notebook ne figurent pas parmi les sept fichiers. Aucun changement de max_det ou de seuil n'est effectué.

### 4.4 Exemples inspectés dans les planches sauvegardées

Les planches sont les fichiers originaux Kaggle : GT vert à gauche ; TP bleu et FP rouge sur les prédictions à droite ; FN orange sur les GT manquées.

| Image | Observation vérifiée dans les CSV et la planche | Interprétation limitée |
| --- | --- | --- |
| `ID02` | FP D00, score 0,4009, IoU associé 0,4762 | Détection de même classe proche de la frontière d'appariement ; pas de changement de seuil IoU |
| `ID08` | 3 TP, 2 FP, 2 FN ; FP D40 d'IoU 0,4618 et détection concurrente d'IoU 0,6138 | Plusieurs régions voisines et prédictions concurrentes ; exemple de localisation/association difficile |
| `ID10` | FP D10 de score 0,3432 et IoU 0,2980 ; autre prédiction concurrente | La présence d'une boîte ne suffit pas à satisfaire l'IoU et l'unicité |
| `CZ05` | Deux D20 manquées, avec candidats sous 0,25 d'IoU 0,5589 et 0,5482 | Scores insuffisants au seuil figé ; cause de ce niveau de confiance non démontrée |
| `CZ06` | FP D20, score 0,4087, IoU associé 0,4045 ; trois FN | Illustration Czech d'écart de localisation, malgré une confiance supérieure au seuil |
| `CZ07` et `CZ09` | Petites GT D40 manquées ; candidats faibles ou absence de détection compatible selon la GT | Difficulté plausible liée à l'échelle ou au contraste, sans preuve causale |
| `CZ16` | FP D00, score 0,2760, IoU associé 0,4388 | Une erreur géométrique proche d'une cible peut rester FP au protocole fixé |

Plusieurs vues Czech, notamment `CZ01`, `CZ05` et `CZ07`, présentent une trame visible en haut de l'image. Les planches ID montrent aussi des scènes, du trafic et des éclairages variés. L'origine de la trame, les paramètres caméra, les conditions météo et l'effet sur les erreurs ne sont pas mesurés. Ces observations qualitatives ne démontrent pas un biais causal du capteur ou du modèle.

## 5. Discussion scientifique du changement de domaine

### 5.1 Échelle et composition mesurées

Statistiques reprises de `country_comparison.csv`, sans réaudit :

| Classe | Instances train ID / Czech | Part des instances train ID / Czech | Aire relative médiane train ID / Czech | Petites à 640 train ID / Czech |
| --- | --- | --- | --- | --- |
| D00 | 4 535 / 988 | 24,32 % / 56,62 % | 0,015244 / 0,011192 | 5,95 % / 2,02 % |
| D10 | 3 209 / 399 | 17,21 % / 22,87 % | 0,009075 / 0,010111 | 5,61 % / 0,75 % |
| D20 | 6 579 / 161 | 35,29 % / 9,23 % | 0,090292 / 0,032683 | 0,12 % / 0,00 % |
| D40 | 4 322 / 197 | 23,18 % / 11,29 % | 0,006376 / 0,004050 | 17,93 % / 24,37 % |

Aire relative = largeur normalisée × hauteur normalisée. « Petite à 640 » signifie `round(w*h*640², 6) < 32²` ; cette définition descriptive n'est pas AP_small COCO et ne mesure ni la taille physique du défaut ni l'épaisseur des fissures.

D20 est beaucoup moins étendue en aire médiane Czech et présente la plus forte chute absolue d'AP50-95. Toutefois, **aucune des 161 GT D20 Czech n'est petite selon le critère ci-dessus**. Les deux quotas « petites D20 » de 2.7B1 ont donc utilisé explicitement le quart inférieur des aires D20, avec p25 ≈0,019656. Il serait incorrect de conclure que la baisse D20 s'explique simplement par des petits objets au sens de ce seuil.

D40 combine une aire médiane moindre, davantage de petites boîtes Czech et l'AP50-95 OOD la plus faible de B2. Le constat est compatible avec une sensibilité à l'échelle, mais ne sépare pas son effet de ceux de l'apparence, de l'annotation et de la confiance.

Les tests complets contiennent 472/1 582 images sans cible valide en ID (29,84 %) contre 1 757/2 829 en Czech (62,11 %). La résolution Czech est 600×600 ; 96,96 % des images Japan brutes ont également cette résolution. Une différence de résolution native ne suffit donc pas à expliquer l'écart. Les médianes D10 ne diminuent pas en Czech : tous les objets OOD ne sont pas uniformément plus petits.

### 5.2 Annotations et faux arrière-plan

Le protocole conserve target_only, mixed et les XML réellement vides ; non_target_only est exclu. Dans mixed, seules D00/D10/D20/D40 sont conservées. **6 084 instances hors cible sont ignorées dans les images ID retenues**, dont 623 dans le test ID selon 2.7A. Leur présence peut créer une ambiguïté d'arrière-plan pour le détecteur à quatre classes. Zéro instance hors cible déclarée en Czech ne prouve pas l'absence visuelle de tels objets.

La convention technique de conversion est uniforme, `0 ≤ xmin < xmax ≤ W`, `0 ≤ ymin < ymax ≤ H`, sans +1 ; une boîte D20 invalide de Japan a déjà été exclue. Cela ne démontre pas l'identité des consignes sémantiques ni l'exhaustivité des annotations entre pays. Les deux FP sans GT associée ne peuvent être qualifiés de « routes saines confondues avec un défaut » sans revue indépendante des annotations.

### 5.3 Hiérarchie des conclusions

| Hypothèse | Observation établie | Ce qui reste non vérifié | Confiance sur le mécanisme causal |
| --- | --- | --- | --- |
| Échelle des défauts | Distributions d'aires différentes, surtout D20/D40 ; exemples de FN et localisation | AP stratifiée par taille à autres facteurs constants ; effet d'une résolution supérieure | Plausible, non isolé |
| Composition/classes | Parts et prévalences différentes ; D10 rare en India ; baisse intra-classe B2 | Effet propre de chaque déséquilibre à entraînement contrôlé | Plausible ; explication arithmétique unique exclue par les AP intra-classe |
| Confiance/localisation | 29 FN associés à des candidats sous le seuil ; 6 FP géométriquement mal localisés | Calibration, annotations exhaustives, appariement contrefactuel complet | Relations mesurées ; cause non établie |
| Apparence et prise de vue | Différences qualitatives sur les planches, dont une trame dans plusieurs vues Czech | Couleur, texture, caméra, météo, perspective et contrôles indépendants | Faible, hypothèse qualitative |
| Annotations/background | Hors cible ignorés, nombreux labels vides, profils différents | Accord inter-annotateurs, recouvrement exact des FP avec les hors cible | Plausible, contribution non quantifiée |
| Capacité de YOLO11n | Les trois expériences emploient la même architecture et restent limitées OOD | Comparaison contrôlée d'architectures, répétitions et autre domaine externe | Non démontrée |

La corrélation entre un changement d'échelle et une baisse d'AP ne constitue pas une preuve de causalité. Les plans d'entraînement disponibles et les 32 images ne permettent pas d'attribuer une part du déficit à chaque facteur.

### 5.4 Pourquoi YOLO11s ou SAHI ne sont pas garantis OOD

Aucune expérience YOLO11s ou SAHI n'est archivée dans les preuves examinées. Leur efficacité dans ce protocole n'est donc pas établie. Une modification de capacité ou de traitement des images ne valide pas automatiquement l'harmonisation des annotations, la calibration ou le transfert d'apparence. Même une amélioration de certaines petites cibles ne suffirait pas à démontrer la robustesse sur toutes les classes et conditions Czech. Ces options restent des hypothèses de recherche futures ; elles ne justifient ni B3 ici, ni une optimisation sur Czech.

## 6. Limites de validité et preuves encore manquantes

1. **Czech est post hoc.** Les résultats Czech B0/B1 ont été consultés avant la conception de B2. L'indépendance du split est préservée, mais l'aveuglement scientifique n'est plus acquis. Les scores Czech ne permettent pas de revendiquer une validation externe aveugle ni de sélectionner B3.
2. **Échantillon à quotas.** Les 32 images ne sont pas un échantillon aléatoire représentatif. Les petits supports, les images multi-objets et leurs dépendances interdisent des conclusions populationnelles ou des intervalles i.i.d. non justifiés.
3. **Prédictions partielles à l'échelle du dataset.** 2.7B2 apporte des prédictions numériques pour ces 32 images seulement. Le manque signalé en 2.7A est partiellement levé ; les prédictions exhaustives des six tests complets restent absentes.
4. **Traçabilité historique incomplète.** Les évaluations B0/B1 ne contiennent pas de SHA du checkpoint évalué. Les AP50 par classe manquent pour tous les modèles, les AP50-95 ID par classe manquent pour B0/B1. Les anciens JSON ne consignent pas tous les champs `images_seen`, rect/letterbox, max_det, augment et précision ; le run visuel ne les prouve pas rétroactivement.
5. **Cap et logs.** ID08 atteint max_det=300 ; les logs NMS complets ne sont pas inclus dans le ZIP. Aucune garantie d'exhaustivité au-delà du plafond ni de déterminisme bit à bit entre matériels n'est apportée.
6. **Annotations et causalité.** Absence de contrôle inter-annotateurs, de vérité exhaustive des dommages, de mesures d'apparence et de groupes de trajets validés. Les boîtes représentent des rectangles d'annotation, pas des mesures physiques.
7. **Réplications et usage réel.** Aucun résultat multi-seed, calibration opérationnelle, étude de latence en conditions réelles ou validation de sûreté n'est fourni. Ces performances ne constituent pas une autorisation de conduite ou de maintenance autonome.

Le document historique `missing_evidence.md` reste inchangé. Les présentes conclusions distinguent ses manques historiques des nouvelles preuves limitées à 32 images.

## 7. Décision et recommandations

**B2 est le modèle de démonstration de RoadGuard-OOD à 640 pixels. Sa robustesse OOD n'est pas validée. Aucun nouvel entraînement B3 n'est engagé. Le déploiement réel autonome n'est pas autorisé.** Une intégration dans un prototype expérimental est possible avec examen humain, avertissements explicites et conservation de la provenance. Cette décision est détaillée dans [decision_modele_final.md](decision_modele_final.md).

Pour de futurs travaux séparément autorisés : obtenir un domaine externe réellement non consulté, documenter les consignes d'annotation et les acquisitions, puis préspécifier les comparaisons avant collecte des résultats. Une étude de calibration ou d'architecture doit utiliser ID pour le développement et un autre domaine indépendant pour l'évaluation externe. Les données Czech présentes peuvent servir à expliquer les limites observées, pas à sélectionner une amélioration.

## 8. E4 : protocole rappelé, non exécuté

E4 serait une comparaison du **même checkpoint B2 à 640 et 896 pixels sur la validation ID complète de 1 583 images**. Les données, labels, classes, splits, paramètres d'évaluation, version logicielle et règles de calcul resteraient identiques ; seul imgsz changerait. Conserver notamment conf=0.001, NMS IoU=0.7, max_det=300, batch=16 et les options de précision/prétraitement figées entre les deux bras. Le seuil visuel 0,25 ne doit pas remplacer le protocole de calcul des AP.

Il faudrait enregistrer AP globale/par classe, latence, mémoire, versions et SHA pour les deux résolutions, sans accès à Czech pour la sélection. Si une contrainte VRAM impose de changer le batch ou un autre paramètre, l'ablation « seule résolution différente » ne doit pas être revendiquée sans redéfinition explicite du protocole.

Le rapport des nombres de pixels est `(896/640)² = 1,96` ; ce n'est pas une mesure de latence ou de mémoire. Les inputs et le checkpoint existent localement, mais aucun créneau GPU, coût d'exécution mesuré ni temps restant avant échéance n'est établi dans les preuves. **La faisabilité sans retard MLOps n'est donc pas certifiée. E4 reste facultative et ne doit pas bloquer l'intégration du prototype B2 à 640.** Aucun pipeline, aucune inférence E4 et aucune modification MLOps n'ont été créés.

## 9. Sources et reproduction Windows

Les chemins ci-dessous sont relatifs à la racine du dépôt.

- `reports/domain_shift/diagnostic_2_7A.md`, `country_comparison.csv`, `class_gap.csv`, `missing_evidence.md` : métriques, statistiques, limites historiques.
- `reports/domain_shift/visual_review/sample_manifest.csv`, `visual_review_2_7B1.md`, `inference_protocol_2_7B2.md` : sélection et protocole approuvés.
- `reports/b2_fulltrain/summary.json` et les trois `args.yaml` des expériences : comptes et configurations sauvegardés.
- `artifacts/B0_5k_yolo11n_seed42/roadguard_B0_5k_artifacts/results.csv`, `artifacts/roadguard_B1_5k_artifacts/results.csv`, `artifacts/roadguard_B2_fulltrain_artifacts/results.csv` : maxima de validation.
- ZIP 2.7B2 ci-dessus, sous-dossiers internes `roadguard_B2_visual_diagnostic/` pour le run/prédictions et `roadguard_B2_error_analysis/` pour les cinq résultats d'analyse.

### 9.1 Les six évaluations : chemins exacts et SHA-256

| Évaluation | Chemin du JSON |
| --- | --- |
| B0 ID | `artifacts/roadguard_final_evaluations/roadguard_final_evaluations/B0_test_id/metrics_summary.json` |
| B0 Czech | `artifacts/roadguard_final_evaluations/roadguard_final_evaluations/B0_test_ood/metrics_summary.json` |
| B1 ID | `artifacts/roadguard_final_evaluations/roadguard_final_evaluations/B1_test_id/metrics_summary.json` |
| B1 Czech | `artifacts/roadguard_final_evaluations/roadguard_final_evaluations/B1_test_ood/metrics_summary.json` |
| B2 ID | `artifacts/roadguard_B2_final_evaluations/B2_test_id/metrics_summary.json` |
| B2 Czech | `artifacts/roadguard_B2_final_evaluations/B2_test_ood/metrics_summary.json` |

Les SHA complets de ces six fichiers sont consignés dans le contrôle de travail `tmp/phase_2_7C_20261118/verification.json`, avec les valeurs JSON originales non arrondies. `class_gap.csv` a été réconcilié cellule par cellule avec ces mêmes JSON, y compris les valeurs manquantes.

### 9.2 Empreintes des sept fichiers archivés

| Fichier interne, nom final | SHA-256 |
| --- | --- |
| `inference_run.json` | `8791fc9674d9fe6fe66e1ded193f105b599045f1c3a7a2db20397ea09986a672` |
| `predictions_B2_32.csv` | `20156bd6b550b8dd597804934980f051a3fb14b82706ded5f8500ae3166f46ea` |
| `diagnostic_2_7B2.md` | `fb767c73e983a60893c7765ff18a576ae6533c0c879499a4deab10fceb31a352` |
| `error_summary_32.csv` | `ef7180d47b7c996481817ff7fd3bac31da7b6ab82ab71e9af14aa616fe0dc8de` |
| `errors_B2_32.csv` | `b6057d21fb2e7c1b34b61d749c88633b319a9ef884dd1fcdeda2cd25bd83a221` |
| `visual_errors_ID.png` | `74cc43c816f3d56d0fac4736a268867fcf6f63f067640a044119e865d9aa388d` |
| `visual_errors_Czech.png` | `c2d9dc1123d15b078fe37a093578f9ac93867139ce6fe8e822151ca2499521ae` |

### 9.3 Commandes de vérification, sans inférence

Depuis `C:\Users\PC\Documents\ING5\projet dp_mlops\RoadGuard-OOD` :

```powershell
Get-FileHash -Algorithm SHA256 `
  artifacts/roadguard_B2_visual_review/roadguard_B2_diagnostic_2_7B2.zip

# CRC, SHA, package, 6 évaluations et recomptage via le code existant.
# L'extraction réutilise seulement des copies déjà identiques ; aucun écrasement différent.
.\.venv\Scripts\python.exe tmp/phase_2_7C_20261118/verify_evidence.py

.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Le script de contrôle est un support de vérification dans le dossier de travail, pas un pipeline E4 ou MLOps. Son calcul utilise uniquement les exports existants et les fonctions d'appariement déjà testées ; il ne charge aucun modèle. Les fichiers `protected_inputs_sha256.json` et `verification.json` du même dossier conservent les contrôles détaillés.
