# B4 — audit scientifique des combinaisons de pays

**Décision proposée : NO-GO pour entraîner B4 maintenant ; conserver B2.**
Les sources US sont désormais disponibles et les trois quotas sont techniquement
réalisables. Cela lève l'ancien blocage d'acquisition, sans démontrer un gain
de détection. L'audit confirme des écarts visuels, mais révèle aussi un doublon
US à annotations différentes et le changement important de distribution des
négatifs qu'impliquerait C. Aucun score de test ou OOD n'intervient dans cette
décision. Aucun entraînement B4 n'est autorisé par ce rapport.

Le résultat central est double : **supprimer totalement India serait très
défavorable à la couverture D40** ; **réduire India à 3 964 images peut préserver
toutes ses annotations cibles**, si l'on retire uniquement 1 754 XML vides en
respectant les groupes. Cette seconde possibilité ne constitue pas une preuve
que retirer ces négatifs améliore l'apprentissage ou la généralisation.

## 1. Périmètre, ressources et provenance

Sources, en lecture seule :

```text
C:\RoadGuard-Datasets\RDD2022_released_through_CRDDC2022\RDD2022\
    India.zip
    Japan.zip
    China_MotorBike.zip
    United_States.zip
    Norway.zip
```

| Archive | Octets ZIP | Images train / XML dans l'index | Contrôle effectué maintenant |
|---|---:|---:|---|
| India | 526 709 145 | 7 706 / 7 706 | Tous XML, SHA XML historiques, images de l'échantillon |
| Japan | 1 072 598 857 | 10 506 / 10 506 | Tous XML, SHA XML historiques, images de l'échantillon |
| China_MotorBike | 192 030 116 | 1 977 / 1 977 | Tous XML, SHA XML historiques, politique Repair, échantillon |
| United_States | 444 335 958 | 4 805 / 4 805 | Tous XML et toutes les images train décodées, SHA/dHash |
| Norway | 10 611 186 814 | 8 161 / 8 161 | **Index ZIP seulement**, aucun XML/image ouvert |

Les quatre pays audités n'ont aucune association absente ou ambiguë, aucun XML
malformé, aucune incohérence de filename et aucun fichier image train de zéro
octet détecté. Pour US, les 4 805 décodages et dimensions image/XML passent.
Pour ID/China, les contrôles de décodage complets **historiques** sont réutilisés ;
seules les images examinées sont redécodées maintenant. Ne pas interpréter cela
comme un nouveau test de décodage exhaustif des autres pays.

Les lectures de membres vérifient leurs CRC. Pas de `testzip()` intégral sur
les archives, ni lecture des images test officielles sans annotations. Les SHA
des quatre ZIP sont identiques avant/après ; les 11 fichiers historiques
utilisés sont également inchangés. Détails : [results.json](evidence/results.json).
Ces empreintes établissent l'identité locale ; leur correspondance à un SHA
officiel publié indépendamment n'a pas été établie ici. Norway n'est ni hashé
intégralement ni déclaré intègre sur la seule foi de son index.

L'ancien `feasibility_US.md` reste intact : son NO-GO reflétait les ressources
disponibles à l'époque. L'archive US présente aujourd'hui permet cet audit.
Les scripts du dépôt et rapports B2/B3 ont été examinés et réutilisés ; aucun
module de production, dataset, checkpoint, split, service ou configuration
MLflow n'a été modifié. Aucune dépendance installée pour cet audit.

## 2. Distribution brute : ne pas la confondre avec le train retenu

Comptages dans le **train annoté de chaque archive**, avant les exclusions du
protocole. Instances géométriquement valides ; présence = images avec au moins
une boîte valide de la classe. Les présences ne s'additionnent pas en nombre
d'images, car les classes coexistent.

| Pays | Images appariées | D00 instances / présence | D10 instances / présence | D20 instances / présence | D40 instances / présence |
|---|---:|---:|---:|---:|---:|
| India | 7 706 | 1 555 / 1 109 | 68 / 60 | 2 021 / 1 758 | 3 187 / 1 530 |
| Japan | 10 506 | 4 049 / 2 797 | 3 979 / 2 240 | 6 198 / 4 714 | 2 243 / 1 390 |
| China_MotorBike brut | 1 977 | 2 678 / 1 419 | 1 096 / 738 | 641 / 486 | 235 / 164 |
| United_States | 4 805 | 6 750 / 3 907 | 3 295 / 2 342 | 834 / 739 | 135 / 116 |

Japan a **6 199 D20 déclarées**, dont **6 198 valides**. La seule boîte invalide
retrouvée est celle déjà connue : `Japan_001265.xml`, D20 `[198,474,198,475]`,
largeur nulle. Le protocole B2/B3 l'exclut déjà, sans supprimer l'image ni réparer
le XML. Les autres pays n'ont pas de boîte géométriquement invalide détectée.

Règle commune : coordonnées XML entières,
`0 <= xmin < xmax <= largeur`, `0 <= ymin < ymax <= hauteur`, étendues
`xmax-xmin` et `ymax-ymin`, **aucun +1 et aucun clipping**. Des coordonnées de
bord à 1 ou à la dimension ne prouvent pas l'inclusivité sémantique des pixels.

| Pays brut | target_only | mixed | non_target_only | XML vraiment vides |
|---|---:|---:|---:|---:|
| India | 2 729 | 494 | 562 | 3 921 |
| Japan | 4 133 | 3 767 | 1 812 | 794 |
| China_MotorBike | 1 754 | 180 | 43 | 0 |
| United_States | 4 805 | 0 | 0 | 0 |

Hors taxonomie, brut : India **1 372 objets** (`D44=1062`, `D01=179`, `D11=45`,
`D50=28`, `D43=57`, `D0w0=1`) ; Japan **8 284** (`D44=3995`, `D43=736`,
`D50=3553`) ; China **277 Repair** ; US aucun code supplémentaire rencontré.
`D0w0` ressemble à un code atypique, mais aucune correction vers D00 n'est
appliquée. « Hors taxonomie » ne signifie ni annotation fausse ni vrai négatif.

China reprend **exactement les 223 exclusions B3** : 180 images mixed et 43
Repair-only, vérifiées par leurs noms contre le manifeste d'exclusion.
Les 727 objets cibles co-présents sont ainsi écartés avec leurs images ; Repair
n'est jamais renommé ni ignoré silencieusement dans une image chinoise retenue.

Les cooccurrences complètes et combinaisons de classes sont dans `results.json`
et [cooccurrence.csv](evidence/cooccurrence.csv), pas estimées depuis les seules
distributions marginales. Exemple dans les pools candidats : D00+D10 apparaît
dans 27 images India, 698 Japan, 404 China filtré et 1 734 US ; D20+D40 dans
437, 656, 7 et 29 respectivement.

## 3. Pools effectivement autorisés pour les scénarios

India/Japan : **uniquement les images train B2 figées**, sans val/test ID.
China : uniquement les 1 754 images B3 sans Repair. US : train annoté audité,
avant une éventuelle sélection de 1 754 images. Aucun nouveau split n'est créé.

| Pool | Images | D00 instances / présence | D10 instances / présence | D20 instances / présence | D40 instances / présence | XML vides |
|---|---:|---:|---:|---:|---:|---:|
| India train B2 | 5 718 | 1 246 / 887 | 52 / 48 | 1 618 / 1 405 | 2 552 / 1 224 | 3 135 |
| Japan train B2 | 6 955 | 3 289 / 2 237 | 3 157 / 1 792 | 4 961 / 3 771 | 1 770 / 1 112 | 636 |
| China B3 sans Repair | 1 754 | 2 394 / 1 270 | 934 / 661 | 488 / 393 | 107 / 77 | 0 |
| US complet avant curation | 4 805 | 6 750 / 3 907 | 3 295 / 2 342 | 834 / 739 | 135 / 116 | 0 |

Source exploitable : [country_classes.csv](evidence/country_classes.csv).
India a **2 583 images avec cibles** et 3 135 XML vides ; Japan 6 319 et 636.
Dans le train historique, 402 images India et 2 985 Japan sont mixed. Leurs
**489 et 4 360 objets hors cible** restent visibles dans les pixels, alors que
les labels YOLO historiques ne contiennent que les quatre classes : risque de
faux arrière-plan, conservé et signalé. L'audit ne modifie pas cette politique.

India apporte **59,05 % des D40 de B2** (2 552/4 322). US apporte surtout D00/D10 :
6 750+3 295 = **91,20 %** de ses instances, contre **1,23 % D40**. Il ne remplace
donc pas quantitativement la couverture D40 d'India. China filtré n'a que 107
D40 ; l'exclusion Repair retire 128 des 235 D40 chinoises brutes.

## 4. Échelle des annotations et comparaison visuelle

Résolutions XML : India 720² ; China 512² ; US 640². Japan brut : 10 187 images
600², 147 de 1024², 124 de 540², 48 de 1080². Dans son train B2 : 6 698, 120,
98 et 39 respectivement. À 640, les images 512/600 sont agrandies ; aucun détail
photographique absent n'est créé.

Boîtes cibles des pools de la section 3 :

| Pays | Classe | Aire relative médiane | Aire médiane projetée à 640, px² | Part aire640 < 32² |
|---|---|---:|---:|---:|
| India | D00 | 1,733 % | 7 096,89 | 3,13 % |
| India | D10 | 2,142 % | 8 771,95 | 0,00 % |
| India | D20 | 9,632 % | 39 454,81 | 0,00 % |
| India | D40 | 0,861 % | 3 526,32 | 13,99 % |
| Japan | D00 | 1,436 % | 5 882,31 | 7,02 % |
| Japan | D10 | 0,894 % | 3 663,64 | 5,70 % |
| Japan | D20 | 8,701 % | 35 640,89 | 0,16 % |
| Japan | D40 | 0,475 % | 1 946,74 | 23,62 % |
| China sans Repair | D00 | 5,097 % | 20 878,91 | 2,63 % |
| China sans Repair | D10 | 3,392 % | 13 895,31 | 0,43 % |
| China sans Repair | D20 | 22,158 % | 90 760,16 | 0,82 % |
| China sans Repair | D40 | 0,480 % | 1 965,62 | 34,58 % |
| US complet | D00 | 1,891 % | 7 744,50 | 4,86 % |
| US complet | D10 | 1,152 % | 4 719,00 | 2,97 % |
| US complet | D20 | 6,802 % | 27 859,00 | 0,24 % |
| US complet | D40 | 0,195 % | 799,00 | **64,44 %** |

Les quantiles P10/P50/P90, ratios largeur/hauteur et nombres de boîtes dont le
petit côté projeté est <8 pixels sont dans [box_geometry.csv](evidence/box_geometry.csv).
Ce sont des rectangles GT, **pas la largeur réelle d'une fissure**, ni AP_small
COCO. Le seuil petit objet est descriptif, fixé identiquement à l'audit existant.
Les D40 US sont rares et majoritairement petites ; China ajoute surtout de
grandes étendues D00/D20. « Plus net » ne signifie donc pas « mêmes défauts à
la même échelle ».

### Échantillon inspecté

[Galerie HTML de comparaison originale/GT](evidence/gallery.html), **64 images**,
16 par pays, seed=42. Les exemples India/Japan viennent tous du train B2 ; China
du pool sans Repair ; US de son train annoté. Ni Czech ni Norway. Quotas par
classe, XML vides/mixed lorsque disponibles, petites/grandes boîtes et forte
densité ; remplissage par ordre pseudo-aléatoire stable issu de SHA-256(seed,nom),
avant calcul de netteté. Aucun choix depuis les images les plus nettes.

| Échantillon | Présence D00 / D10 / D20 / D40 | Objets cibles |
|---|---:|---:|
| India, 16 images | 8 / 2 / 7 / 6 | 52 |
| Japan, 16 images | 4 / 8 / 8 / 4 | 45 |
| China, 16 images | 9 / 4 / 6 / 4 | 37 |
| US, 16 images | 10 / 8 / 8 / 3 | 49 |

Descripteurs mesurés **sur cet échantillon stratifié seulement**, après ajustement
bilinéaire dans 640, contenu non paddé, luminance Pillow L 0–255 :

| Pays | Variance laplacienne médiane | Contraste local médian, blocs 16 px | Luminance moyenne, médiane des images |
|---|---:|---:|---:|
| India | 122,50 | 7,80 | 145,96 |
| Japan | 1 501,10 | 23,77 | 113,29 |
| China_MotorBike | 1 112,90 | 15,79 | 151,61 |
| United_States | 2 644,57 | 15,09 | 162,61 |

Les étendues P10/P90 et l'entropie des intensités sont dans `results.json` ; les
mesures individuelles et empreintes dans [sample_manifest.csv](evidence/sample_manifest.csv).
L'entropie/contraste décrivent l'image, **pas un nombre de textures physiques ou
une mesure de diversité géographique indépendante**. Ces statistiques ne sont
ni pondérées pour représenter les pays, ni corrigées des scènes similaires.

**Observations visuelles établies sur les planches examinées :**

- India : plusieurs vues avec capot/horizon, contre-jour et contraste de chaussée
  réduit ; présence aussi de détails nets et de nids-de-poule de tailles variées
  (`India_10`, `_13`, `_14`). Les 13 D40 de `_14` illustrent une scène difficile,
  non remplacée par une image facile. Deux D10 rares sont représentées.
- Japan : texture de revêtement et marquages souvent plus contrastés ; alternance
  de rues, végétation, ombres et vues rapprochées. La texture fine contribue au
  score laplacien ; il ne mesure pas seulement le flou optique.
- China : vues plus plongeantes de chaussée, souvent sans horizon ; marquages
  dominants dans certaines images et fissures proches des bandes peintes.
  Répétitions de scène visibles, notamment autour des petites D40 ; l'apport de
  1 754 fichiers n'est pas celui de 1 754 scènes indépendantes.
- US : contexte urbain, fort soleil, façades, véhicules et ombres ; logo Google
  visible sur les images examinées. Les bords des bâtiments/objets contribuent
  fortement au score global, sans prouver une meilleure visibilité des fissures.

**Interprétation prudente :** l'hypothèse d'un contraste/détail apparent plus
faible pour India est soutenue dans cet échantillon ; son origine (prise de vue,
pare-brise, compression, éclairage, flou) et son effet causal sur l'apprentissage
ne sont pas identifiés. La composition physique du revêtement, la pose caméra
et les trajets ne sont pas certifiés par ces images.

**Annotations à faire relire :** les XML vides `India_06`/`India_08` et
`Japan_12`/`Japan_15` ne prouvent pas une chaussée sans dégradation. Les joints,
variations de texture, bords et marquages visibles doivent être distingués des
quatre défauts cibles par une revue humaine. Les boîtes D00/D20 parfois larges
ou superposées dans les exemples China ne prouvent ni exhaustivité ni erreur
de classe. Aucun taux d'omission n'a été mesuré et aucune annotation n'est
corrigée. Les noms source exacts sont dans le manifeste de la galerie.

## 5. Doublons, incohérence US et protection des partitions

Index combiné : **24 994 images** = 18 212 India/Japan brutes + 1 977 China +
4 805 US. Les images hors protocole restent des ponts de similarité, sans devenir
éligibles au train. Czech/Norway sont entièrement exclus de cet index.
Réutilisation de dHash horizontal 64 bits, LANCZOS 9×8 sans rotation EXIF,
distance de Hamming **<=4**, cinq bandes puis distance exacte. 2 033 940
comparaisons entre hashes contre 311 588 166 comparaisons exhaustives possibles.

| Candidats perceptuels | Paires |
|---|---:|
| India internes | 833 |
| Japan internes | 91 |
| India–Japan historiques | 5 |
| China internes, avant Repair | 481 |
| US internes, hors doublons SHA identiques | 44 |
| India–US | **12** |
| US–Japan / US–China | 0 / 0 |

Un groupe exact US de deux fichiers :
`United_States_001623.jpg` et `United_States_003917.jpg`, SHA
`1dbf9599919d661531f14b7070bc05d4db19198956cb8735176c54dae69fbc4e`.
Les pixels sont identiques et les classes identiques (3 D00, 1 D10), **mais deux
rectangles diffèrent** : D00 `[429,456,488,557]` contre `[431,465,482,557]` ;
D10 `[236,449,603,479]` contre `[253,454,626,477]`.
[Comparaison annotée](evidence/gallery/exact_US_annotations.jpg),
[preuve XML structurée](evidence/exact_duplicate_annotation_check.json).
C'est une incohérence géométrique d'annotation, sans preuve de classes
contradictoires ou de dégradation massive de toute la source US.

**Politique proposée avant un éventuel dataset : mise en quarantaine des deux
exemplaires pour adjudication humaine, sans suppression automatique.** Cela
laisserait **4 803 images**, avec D00=6 744, D10=3 293, D20=834, D40=135.
Il s'agit d'un calcul prospectif ; aucun fichier n'est déplacé ou supprimé.

[Les 12 paires India–US ont été inspectées](evidence/similarity_review.html).
Les vues sont visuellement différentes ; une disposition similaire de route,
végétation/bâtiments et contre-jour explique plausiblement les faibles distances.
Aucune duplication réelle n'y est confirmée. Les composantes restent conservées
par prudence ; aucune arête n'est effacée sur la seule base de cette revue.

Les **3 165 images protégées** (val ID 1 583 + test ID 1 582) sont incluses comme
références de fuite, sans consultation de scores modèle. **Aucune image US n'est
reliée à leur composante**, directement, transitivement ou par SHA détecté.
Les paires croisées visibles touchent du train India. Les liaisons transitives
aboutissent à un groupe contenant 14 images US à conserver ensemble avec ses
membres ID retenus. Pas de fuite détectée dans ce protocole ; rotations, crops,
réencodages, séquences inconnues et similarités non capturées restent des limites.

## 6. Faisabilité des quotas et comparaison A/B/C

### C peut préserver toutes les cibles d'India

Dans les 5 718 images India train : **2 583 positives + 3 135 XML vides**.
Les groupes nécessaires pour conserver toutes les positives et les ponts vers
Japan imposent **2 703 images India**, dont 120 XML vides. Il reste à ajouter
**1 261 images** depuis 2 936 groupes optionnels de négatifs pour atteindre
exactement 3 964. Un calcul d'accessibilité par bitset confirme ce cardinal.

En incluant aussi les composantes US combinées et la quarantaine prospective,
les deux quotas **India=3 964 et US=1 754 sont conjointement réalisables** :
backbone India=2 703, US=14 forcées, puis 1 261 négatifs India et 1 740 US
supplémentaires accessibles par groupes indépendants. A et B passent également.
[Preuve de faisabilité après quarantaine](evidence/prospective_quarantine_feasibility.json).
**Aucune liste de sélection, partition ou copie dataset n'est produite.**

C peut donc conserver D00=1 246, D10=52, D20=1 618, D40=2 552 d'India et leurs
présences, avec **1 381 négatifs India** au lieu de 3 135. Cela préserve les
48 images India contenant D10, mais pas l'ensemble de la diversité des scènes
négatives. L'indépendance par trajet et la fiabilité sémantique des négatifs
n'étant pas établies, un quota de négatifs n'est pas une garantie de couverture.

### Comptages des scénarios : bornes, pas sous-ensembles fictifs

US=1 754 n'a pas été sélectionné. Il serait incorrect de lui attribuer des
instances exactes par simple règle de trois. Les intervalles suivants sont des
**bornes conservatrices**, obtenues en triant les compteurs individuels des
4 803 US potentiellement disponibles après quarantaine et en prenant les
1 754 plus petits/grands pour chaque classe séparément. Ils **relâchent les
groupes** : les bornes ne sont ni une espérance ni des extrêmes simultanément
réalisables. Les quotas eux-mêmes ont, séparément, une preuve par groupes.

| Scénario | Images train | D00 | D10 | D20 | D40 | XML vides |
|---|---:|---:|---:|---:|---:|---:|
| A : India 5 718 + Japan 6 955 + US 1 754 | 14 427 | 5 391–9 023 | 3 209–5 916 | 6 579–7 413 | 4 322–4 457 | 3 771 |
| B : Japan 6 955 + China 1 754 + US 1 754 | 10 463 | 6 539–10 171 | 4 091–6 798 | 5 449–6 283 | 1 877–2 012 | 636 |
| C : India 3 964 + Japan 6 955 + China 1 754 + US 1 754 | 14 427 | 7 785–11 417 | 4 143–6 850 | 7 067–7 901 | 4 429–4 564 | 2 017 |

C suppose explicitement la conservation de **toutes** les positives India.
Les premières bornes dans `results.json` / `scenario_comparison.csv` précèdent
la quarantaine et ont une borne haute D00 supérieure de 2 ; le tableau final
ci-dessus utilise les bornes actualisées du JSON de quarantaine. Aucun résultat
précédent n'a été écrasé pour masquer cette étape de curation prospective.

### Matrice scientifique et opérationnelle

| Critère | A | B | C avec toutes les positives India |
|---|---|---|---|
| Quotas réalisables par groupes | Oui, 14 427 | Oui, 10 463 | Oui, 14 427 |
| Couverture D40 B2 | >=100 % en instances | **43,43–46,55 % seulement** | >=102,48 % en instances |
| Domaines train | India/Japan/US | Japan/China/US | India/Japan/China/US |
| Sens de validation India/Japan | Domaines vus en train | **Japan vu / India non vue en train** | Domaines vus en train |
| Qualité visuelle présumée | Conserve toutes les images India | Retire toute l'apparence India, bénéfice non démontré | Conserve les positives India, retrait de négatifs seulement |
| Annotation | Mixed ID historique + adjudication US | Mixed Japan + adjudication US ; Repair exclu | Mixed ID historique + adjudication US ; Repair exclu |
| Proportion de XML vides | 26,14 % | 6,08 % | 13,98 % |
| Fuite détectée vers val/test ID | Aucune au seuil fixé ; limites dHash | Même contrôle | Même contrôle et ponts multi-pays conservés |
| Préparation future | Ajout US, source B2 intacte | Retrait India + ajout US, protocole de validation à reformuler | Sous-échantillonnage de groupes négatifs India + US, sans toucher aux historiques |
| Coût indicatif 50 époques | ~1 h 43–1 h 44 | ~1 h 15 | ~1 h 43–1 h 44 |
| Comparabilité B2/B3 | Meilleure continuité du train ID, ajout US au lieu de China à N égal B3 | Réduction de N et changement des domaines ID | N constant avec A/B3, mais géographie et ratio positif/négatif changent |

Estimations GPU : temps cumulé **observé** des CSV, B2 5 420,64 s pour 12 673
images, B3 6 209,28 s pour 14 427, chacun 50 époques. Projection linéaire par
nombre d'images, sous hypothèse d'environnement/batch/résolution comparables.
Les deux baselines donnent une plage indicative, **pas un intervalle statistique
ni un benchmark B4**. Validation de taille fixe, densité d'objets, I/O, quota et
disponibilité GPU peuvent changer le coût. Le temps de curation, transfert,
réexécution contrôlée et revue peut dépasser le seul coût GPU ; il n'est pas
mesuré. Le créneau réel avant soutenance n'est pas établi.

**A contre C à effectif constant est faisable**, avec le même futur sous-ensemble
US figé. Mais C échange 1 754 négatifs India contre 1 754 positives China, ajoutant
exactement 2 394 D00, 934 D10, 488 D20 et 107 D40. Le contraste ne peut pas être
attribué causalement à la seule diversité géographique ou à la netteté. À 50
époques, le nombre d'images/mises à jour est comparable, pas la densité d'objets
ni le signal de background. Retirer les images India les plus floues sans
contrainte de classe/groupe n'est pas justifié par cet audit.

## 7. Recommandation et conditions de réexamen

**NO-GO opérationnel pour lancer un B4 dans le périmètre actuel. B2 reste le
modèle de démonstration.** Le gain validation ID B3 est +0,00304 (0,21518 contre
0,21214 pour B2), sous le seuil prédéfini de +0,010. Ces valeurs sont les maxima
des CSV, pas une nouvelle évaluation des checkpoints et pas une estimation de
variance. Le seul constat de netteté ne prédit pas une hausse de mAP.

Le scénario B est écarté : perte d'au moins 53,45 % des D40 de B2, suppression
d'un domaine, et changement du sens de la validation. A est un ajout US plus
simple à interpréter, mais apporte surtout D00/D10 et ne résout pas la question
des négatifs India. C préserve le mieux les cibles tout en diversifiant les
sources, mais transforme fortement les négatifs et ne retire pas les positives
India possiblement difficiles. **Aucun de ces compromis n'a une amélioration
validée permettant de justifier aujourd'hui un entraînement supplémentaire.**

Avant de reconsidérer une seule expérience, il faudrait une décision humaine
sur le doublon US et ses labels, une revue de négatifs/annotations et des
liaisons perceptuelles, un budget réel compatible avec la soutenance, une
initialisation tracée, et un protocole ID fixé avant lancement. La suppression
des négatifs ne doit pas être motivée par leur faible netteté seule ; il faut
préserver éclairages, contextes et scènes difficiles, avec groupes indivisibles.
Le SHA de l'initialisation B3 est archivé ; l'identité binaire avec le fichier
initial historique B2 n'est toujours pas prouvée par le seul nom `yolo11n.pt`.

Le critère de promotion reste +0,010 en mAP50-95 validation ID sous protocole
comparable. Il ne garantit ni amélioration D40 ni robustesse externe. Test ID
reste hors sélection ; Czech n'est ni lu comme preuve de performance ici ni
utilisé pour choisir le scénario. Norway reste réservé comme candidat
d'évaluation externe **après** une éventuelle sélection humaine B4 ; ses labels
n'ont pas été exploités pour composer le train et aucune inférence n'a lieu.

## 8. Reproduction et limites restantes

Tous les fichiers nouveaux se trouvent sous ce dossier de rapport. Les scripts
`audit_b4.py` et `complete_audit.py` utilisent Pillow/NumPy déjà installés et les
fonctions existantes d'audit, géométrie, dHash et composantes. Aucun pipeline
d'entraînement ou export YOLO n'est créé. Les images de galerie sont des
illustrations dérivées dans le rapport, jamais des modifications du brut.

Depuis la racine Windows :

```powershell
# Vérifier les nouveaux calculs synthétiques
& .\.venv\Scripts\python.exe -m unittest discover `
  -s reports/experiments/B4_country_audit -p test_audit_b4.py -v

# Suite existante inchangée
& .\.venv\Scripts\python.exe -m unittest discover -s tests -v

# Ouvrir les preuves visuelles locales
Start-Process '.\reports\experiments\B4_country_audit\evidence\gallery.html'
Start-Process '.\reports\experiments\B4_country_audit\evidence\similarity_review.html'

# Recalcul complet dans un NOUVEAU dossier ; refuser tout chemin déjà existant
$preuveB4 = 'reports/experiments/B4_country_audit/recheck_01'
& .\.venv\Scripts\python.exe reports/experiments/B4_country_audit/audit_b4.py --output $preuveB4
& .\.venv\Scripts\python.exe reports/experiments/B4_country_audit/complete_audit.py --evidence $preuveB4
```

Validations réellement exécutées : **231 tests existants réussis** en 123,727 s ;
**10 tests synthétiques B4 réussis**, dernière exécution 0,034 s. Couverture :
géométrie, distinction présence/instances, XML, mesures descriptives et
préservation des pixels, reproductibilité des strates, quotas impossibles,
préservation des groupes India/Japan et faisabilité conjointe India/US.
Les erreurs attendues dans certains tests API/sources synthétiques ne sont pas
des anomalies des données réelles. Aucun échec de test final.

Limites : pas de vérité terrain indépendante pour juger l'exhaustivité/classe ;
échantillon stratifié non représentatif au sens statistique ; pas de masque
chaussée/défaut pour les descripteurs ; absence de groupes de trajets certifiés ;
pas de test CRC intégral des ZIP ; authenticité externe des SHA non établie ;
quotas US non sélectionnés donc instances présentées en bornes ; dépendance
aux audits historiques pour les images ID/China non redécodées ; variabilité
entre graines et bénéfice modèle inconnus. Les descripteurs ne sont jamais
utilisés pour sélectionner automatiquement les images.

**Arrêt après l'audit. Aucun entraînement, nouveau split, export B4, téléchargement,
modification de modèle/application/MLflow, commit ou push. Validation humaine
requise pour reconsidérer une étape ultérieure.**
