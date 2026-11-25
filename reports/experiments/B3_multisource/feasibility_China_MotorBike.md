# China_MotorBike : audit réel et faisabilité B3

**Décision : GO technique conditionnel pour préparer un B3 contrôlé.** Contrairement à US, cette copie est accessible et exploitable sur les contrôles réalisés. **Aucun entraînement n'est autorisé par cet audit** : l'acceptation de la politique `Repair`, le traitement des groupes de similarité, l'identité de l'initialisation et le budget/calendrier doivent être validés humainement. À défaut, NO-GO avant soutenance et maintien de B2 à 640. Aucune amélioration OOD n'est démontrée.

## 1. Archive et périmètre vérifiés

Chemin exact :

```text
C:\RoadGuard-Datasets\RDD2022_released_through_CRDDC2022\RDD2022\China_MotorBike.zip
```

| Contrôle | Résultat |
| --- | --- |
| Nom / format | `China_MotorBike.zip` / ZIP lisible |
| Taille source | **192 030 116 octets**, soit environ 183,13 Mio |
| SHA-256 avant/après | `2acdc8b8527c9b36cce4ba97dfdd5be9090be32f588c31b769a08c1a41c0c274` |
| Intégrité | `ZipFile.testzip()` : aucune erreur CRC ; aucune entrée dupliquée, collision de casse, évasion de chemin, lien symbolique ou chiffrement détecté |
| Contenu | 4 454 fichiers et 6 entrées de répertoire ; 193 411 971 octets décompressés |
| Train | `China_MotorBike/train/images/` : **1 977 JPG** ; `train/annotations/xmls/` : **1 977 XML** |
| Test | `China_MotorBike/test/images/` : **500 JPG**, aucun XML ; exclus de l'audit d'annotations et de toute proposition de train |

Seul le train a été extrait, sans modification des octets, dans `tmp/china_motorbike_audit_01/extracted/`. Son volume est **154 458 628 octets**. Le test a seulement été inventorié et inclus dans le contrôle CRC de l'archive : ses images n'ont pas été décodées ou analysées. Le SHA calculé établit l'identité de cette copie, pas son authenticité par rapport à une empreinte publiée indépendante.

## 2. Images, associations et annotations

L'audit existant `src/data/audit.py` et le manifeste existant `src/data/build_manifest.py` ont été réutilisés. Leur registre ne connaît initialement que India/Japan/Czech : le contexte China_MotorBike a été enregistré **uniquement dans le processus de travail**, puis restauré. Aucun module de production n'a été modifié ; aucune affectation automatique de China à un split n'est créée.

| Mesure train | Résultat réel |
| --- | ---: |
| Images / XML / associations uniques correctes | **1 977 / 1 977 / 1 977** |
| Images sans XML / XML sans image / associations ambiguës | **0 / 0 / 0** |
| XML illisibles ou malformés / filenames incohérents | **0 / 0** |
| Images décodées Pillow / échecs | **1 977 / 0** |
| Fichiers train zéro octet | **0** |
| Dimensions image ≠ XML / dimensions invalides | **0 / 0** |
| Résolution décodée et XML | **512×512 pour les 1 977 images** |
| Objets totaux / objets des quatre classes / hors cible | **4 927 / 4 650 / 277** |
| Boîtes invalides, toutes classes | **0** |
| XML réellement sans objet | **0** |

### Classes et comparaison par pays

Tous les objets cibles comptés ci-dessous ont une boîte valide. India/Japan viennent de `reports/domain_shift/country_comparison.csv`, périmètre `protocol_all`, distinct du seul train B2.

| Classe | China_MotorBike réel | Part des cibles China | India archivé | Japan archivé |
| --- | ---: | ---: | ---: | ---: |
| D00 | **2 678** | 57,59 % | 1 555 | 4 049 |
| D10 | **1 096** | 23,57 % | 68 | 3 979 |
| D20 | **641** | 13,78 % | 2 021 | 6 198 |
| D40 | **235** | 5,05 % | 3 187 | 2 243 |
| Total cibles | **4 650** | 100 % avant arrondis | 6 831 | 16 469 |

Seule classe supplémentaire rencontrée : **`Repair`, 277 annotations**. Elle apparaît comme « inconnue » dans le compteur de l'audit à quatre classes, mais ce constat ne démontre pas une annotation erronée. Aucun autre code supplémentaire n'est trouvé.

| Catégorie existante | Images | Politique proposée, non appliquée |
| --- | ---: | --- |
| `target_only` | 1 754 | Inclure |
| `mixed`, cibles + Repair | 180 | Inclure les cibles ; documenter 231 objets Repair ignorés |
| `non_target_only`, Repair seul | 43 | Exclure ; ne pas transformer en négatifs |
| `empty_xml` | 0 | Aucun nouveau négatif annoté disponible |

**1 934 images sont donc techniquement candidates**, sans exclusion imposée par le contrôle de fuite ID. Ce nombre précède toute décision de dédoublonnage interne ou de politique sémantique plus restrictive. Les 43 images Repair seules contiennent 46 annotations Repair ; 231 restent dans les 180 images mixtes. Les ignorer dans les labels du détecteur peut créer du faux arrière-plan : cette limite exige une acceptation explicite, comme pour les autres objets hors cible du protocole historique.

## 3. Conventions et géométrie

Contrôle appliqué, identique au protocole ID : `0 ≤ xmin < xmax ≤ W`, `0 ≤ ymin < ymax ≤ H`, dimensions cohérentes et étendues `xmax−xmin`, `ymax−ymin`. **Aucun +1, clipping ou changement de label.**

Sur les 4 927 boîtes : aucune borne minimale à zéro, **1 334** avec xmin ou ymin égal à 1, **1 231** avec xmax ou ymax égal à 512, aucune égalité des deux bords. Ces valeurs sont compatibles avec les limites retenues et aussi avec une origine à 1 ; elles ne prouvent pas l'inclusivité des extrémités. La convention géométrique du projet est conservée pour comparer les sources, sans prétendre résoudre cette ambiguïté. Elle importe particulièrement pour les petites D40. Les drapeaux XML indiquent 2 140 objets `truncated=1` et 4 927 `difficult=0` ; ce dernier code ne garantit pas une détection facile.

### Aires relatives réelles, par classe

Aire relative = `(xmax−xmin)(ymax−ymin)/(WH)` ; quantiles interpolés à `(n−1)p` via la fonction déjà testée de `domain_shift.py`. Les pourcentages ci-dessous décrivent des rectangles annotés, pas l'aire physique du défaut.

| Classe | P10 aire/image | Médiane | P90 | Ratio w/h médian | Petites à 640 |
| --- | ---: | ---: | ---: | ---: | ---: |
| D00 | 0,542 % | 4,411 % | 19,875 % | 0,338 | 4,00 % |
| D10 | 0,618 % | 2,688 % | 14,088 % | 6,000 | 1,09 % |
| D20 | 2,618 % | 17,192 % | 52,860 % | 1,356 | 0,62 % |
| D40 | 0,063 % | 0,214 % | 3,933 % | 0,739 | **57,02 %** |
| Repair, hors cible | 1,027 % | 15,375 % | 66,355 % | 1,416 | 2,17 % |

« Petite à 640 » reprend `round(w*h*640²,6)<32²`, définition descriptive déjà utilisée, sans être AP_small COCO. D40 compte **134 petites boîtes sur 235**. Sa médiane d'aire est 0,214 % contre **0,869 % en India** et **0,467 % en Japan** ; leurs parts petites sont respectivement 14,21 % et 24,39 %. À l'inverse, D20 est plus étendue en China : médiane 17,192 %, contre 9,563 % et 8,732 %. Un unique effet « objets tous plus petits » serait incorrect.

## 4. Inspection visuelle réalisée et limites sémantiques

[Planche de 12 images avec original et toutes les GT](../../../tmp/china_motorbike_audit_01/visual_check_China_MotorBike.png), sélection déterministe seed=42. [Manifeste de l'échantillon](../../../tmp/china_motorbike_audit_01/visual_sample.csv). Les quatre classes sont représentées, avec des petites/grandes boîtes, une image Repair seule, une image mixte et une paire de similarité. Les couleurs identifient des classes GT, jamais des TP/FP/FN ; aucun modèle n'est utilisé.

Observations sur cet échantillon : vues souvent rapprochées et plongeantes de la chaussée, parfois presque sans horizon ; textures visuelles compatibles avec un revêtement bitumineux et présence de marquages. Les planches ID historiques montrent plus de contexte routier dans plusieurs vues. **Ni la pose caméra ni la composition physique du revêtement ne sont mesurées.** Ces impressions sur 12 images ne décrivent pas statistiquement tout le pays.

Les exemples `CM07` et `CM08` montrent des étendues D40 très différentes, dont de très petites régions et une boîte allongée. `CM09` confirme une annotation Repair sans cible ; `CM10` montre une annotation Repair dans une image mixte. L'alignement géométrique des exemples a été inspecté ; il ne constitue pas un contrôle inter-annotateurs de leur classe ou exhaustivité. La résolution 512 diffère de India 720×720 et de Japan majoritairement 600×600 ; un redimensionnement à 640 n'invente pas de détails absents.

## 5. Doublons et risque de fuite

Les SHA/dHash China ont été comparés aux **18 212 références India/Japan** du manifeste certifié, y compris les images exclues pour préserver les ponts de similarité. Les images ID n'ont pas été redécodées ou reconstruites. Czech a été exclu de l'index et des composantes.

| Contrôle | Résultat |
| --- | ---: |
| Groupes SHA-256 exacts impliquant China, internes ou croisés | **0** |
| Paires dHash China ↔ India/Japan, distance ≤4 | **0** |
| Images China reliées à val/test ID par composantes détectées | **0** |
| Paires dHash internes China | **481** |
| Dont même dHash mais SHA différents | **21** |
| Composantes internes non singleton | **158**, impliquant **484 images** |
| Plus grande composante China | **15 images** |

Réutilisation de `near_pairs` : hash horizontal 64 bits, LANCZOS 9×8, sans rotation EXIF, Hamming ≤4, index de cinq bandes, puis distance exacte. Les composantes existantes sont réutilisées comme contrôle, **pas pour refaire les splits**. Aucun regroupement de trajet validé n'est fourni par les XML/EXIF/sidecars.

La paire `China_MotorBike_001048.jpg` / `001769.jpg` (`CM11/CM12`, distance 3) présente des motifs de chaussée très proches et des coordonnées d'annotation légèrement différentes, par exemple D10 `[227,274,512,321]` contre `[231,273,512,316]`. C'est un candidat à revue, pas une preuve d'identité de fichier. **Aucune image n'est supprimée automatiquement.**

Les 481 paires internes ne créent pas à elles seules une fuite vers la validation ID, puisque China serait uniquement en train ; elles peuvent néanmoins surpondérer des scènes similaires. L'absence de lien détecté avec ID ne prouve pas l'indépendance totale : cadrage, transformations et ressemblances non capturées par dHash restent des limites. Aucun accès aux images Czech, entraînement ou sélection sur Czech n'est effectué.

## 6. Effet attendu sur les effectifs, sans produire de dataset B3

Scénario : conserver les 12 673 images train B2, ajouter les **1 934 candidates** et leurs 4 650 objets cibles, sans dédoublonnage/pondération supplémentaire. Le train atteindrait **14 607 images** et **23 295 objets** ; val ID 1 583 et test ID 1 582 resteraient intacts.

| Classe | Train B2 actuel | Ajout China | Total scénario | Part B2 → scénario |
| --- | ---: | ---: | ---: | --- |
| D00 | 4 535 | 2 678 | 7 213 | 24,32 % → 30,96 % |
| D10 | 3 209 | 1 096 | 4 305 | 17,21 % → 18,48 % |
| D20 | 6 579 | 641 | 7 220 | 35,29 % → 30,99 % |
| D40 | 4 322 | 235 | 4 557 | 23,18 % → 19,56 % |

D20/D40 augmentent en nombre mais diminuent en proportion. D40 reste peu fournie dans l'ajout et souvent petite. L'augmentation géographique n'est donc pas une garantie d'amélioration des défauts prioritaires ou de la généralisation Czech. À nombre d'époques constant, le nombre de mises à jour augmente aussi : l'effet de la seule diversité n'est pas isolé causalement.

### Besoins et compatibilité

- **Stockage mesuré :** archive déjà présente ; extraction train 154,46 MB ; images candidates 149,88 MB. La copie B2 train/val existante occupe environ 1,074 GB. Un nouveau dérivé complet et son ZIP demanderaient un ordre de grandeur de **2,5–3 GB supplémentaires**, selon les métadonnées et artefacts conservés ; aucun dérivé YOLO n'est créé ici.
- **Préparation nécessaire :** décision sur Repair et les répétitions, conversion XML→YOLO des seuls ajouts avec fonctions existantes, manifestes/SHA et vérification des copies. Ne pas relancer `assign_id_groups` ni la préparation globale ID : les générateurs historiques figent trois pays et les effectifs B2. Un adaptateur additif limité et des tests de non-régression seraient nécessaires.
- **Budget GPU indicatif :** 14 607/12 673 = 1,153× les images B2. Depuis les 5 420,64 s du CSV B2, une extrapolation linéaire donne environ **6 248 s, soit 1 h 44**, pour 50 époques à environnement comparable. Ce n'est pas un benchmark B3 ; densité d'objets, I/O, validation, GPU et quota peuvent changer le coût. La marge avant soutenance n'est pas vérifiée.
- **Protocole futur proposé :** YOLO11n à 640, même initialisation préentraînée `yolo11n.pt` que B2, seed=42 et configuration B2 conservée (AdamW, lr0=0.001, batch=16, epochs=50, patience=10, hsv_v=0.40, Ultralytics 8.4.211). Ne pas initialiser depuis `B2 best.pt` par inadvertance. L'artefact préentraîné et son SHA restent à identifier ; aucun téléchargement n'est effectué. Validation India/Japan inchangée, même évaluateur ; Czech exclu de toute décision.

## 7. Décision et preuves conservées

**GO technique conditionnel** : intégrité, décodage, associations et boîtes passent ; 1 934 images candidates et aucune fuite ID détectée au protocole fixé. Le blocage d'acquisition rencontré pour US ne s'applique pas à cette copie.

**Avant tout lancement B3**, valider explicitement : (1) traitement de Repair et limites de faux arrière-plan ; (2) stratégie de conservation des groupes internes sans suppression automatique ; (3) initialisation et critères d'adoption sur validation ID, figés avant entraînement ; (4) créneau GPU et temps de préparation/intégration. Sans ces validations à temps : **NO-GO opérationnel avant soutenance**, conserver B2. Aucune inférence ou garantie OOD ne découle de cet audit.

Preuves locales : `tmp/china_motorbike_audit_01/results.json`, `audit/summary.json`, `audit/anomalies.csv`, `manifest_China_MotorBike.csv`, `exact_duplicates_with_China.csv`, `near_duplicate_candidates_with_China.csv`, `similarity_components_China.csv`, planche et échantillon. Les SHA image/XML extraits ont été recomparés aux octets des entrées ZIP ; archive, manifestes/splits ID, rapports antérieurs et checkpoint B2 sont inchangés. Les copies de travail sont locales et ne doivent pas être committées.

Reproduction depuis la racine Windows, sans modèle :

```powershell
Get-FileHash -Algorithm SHA256 -LiteralPath `
  'C:\RoadGuard-Datasets\RDD2022_released_through_CRDDC2022\RDD2022\China_MotorBike.zip'
.\.venv\Scripts\python.exe tmp/china_motorbike_audit_01/run_audit.py
.\.venv\Scripts\python.exe tmp/china_motorbike_audit_01/visual_check.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Les scripts de travail réutilisent les fonctions existantes ; aucune nouvelle dépendance ni pipeline B3 de production n'est ajouté. L'extraction refuse d'écraser une copie différente. Les 159 tests existants ont été exécutés avec succès pendant l'audit ; leur bilan final est communiqué avec le livrable. Arrêt avant toute préparation YOLO ou entraînement, dans l'attente de validation humaine.
