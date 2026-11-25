# Politique de préparation avant partitions — RoadGuard-OOD

Inventaire déterministe en lecture seule. Aucun split, filtrage, déplacement,
suppression, conversion YOLO ou entraînement n'est effectué. Aucun tirage aléatoire.
Les chemins image/XML sont relatifs à la racine RDD2022 et utilisent `/`.

## Catégories : images, pas instances

| Pays | Images | Cibles seules | Mixed | Hors cible seules | XML sans objet | Annotation inexploitable |
|---|---:|---:|---:|---:|---:|---:|
| Czech | 2829 | 1072 | 0 | 0 | 1757 | 0 |
| India | 7706 | 2729 | 494 | 562 | 3921 | 0 |
| Japan | 10506 | 4133 | 3767 | 1812 | 794 | 0 |

`target_only` : au moins un objet cible et aucun autre ; `mixed` : les deux ;
`non_target_only` : objets exclusivement hors cible ; `empty_xml` : XML PASCAL VOC
analysé avec zéro objet. Une annotation manquante, ambiguë ou invalide est
`unusable_annotation`, jamais un XML vide. Les catégories comptent les objets
déclarés, même si leur boîte est invalide ; consulter `valid_target_count`,
`invalid_target_box_count`, `xml_status` et `issues` avant toute utilisation.
`classes_present`, `non_target_counts`, métadonnées et `issues` sont du JSON dans
les cellules CSV. Les dimensions `width/height` sont celles décodées de l'image ;
`xml_width/xml_height` sont celles déclarées. Classes : D00=0, D10=1, D20=2, D40=3.

## Doublons et risques de fuite

- SHA-256 des octets complets : 0 groupes, 0 images
  membres, 0 copies au-delà d'un représentant par groupe,
  0 paires. Le CSV exact contient une ligne par membre de groupe.
- Groupes exacts reliant India/Japan à Czech : 0 ;
  paires exactes ID/OOD : 0.
- Candidats perceptuels : 984 paires d'octets différents,
  dont 0 reliant ID à Czech. Le CSV near contient une
  ligne par paire non ordonnée ; les doublons SHA-256 en sont exclus.
- Les colonnes `cross_id_ood` signalent séparément les liens India/Japan–Czech.
  Les nombres de groupes, membres, copies et paires ne sont pas interchangeables.

dHash64 : image telle que stockée (sans correction d'orientation EXIF), conversion
en niveaux de gris, redimensionnement LANCZOS à 9×8, 64 comparaisons horizontales
gauche > droite, bits dans l'ordre des lignes. Distance de Hamming <= 4.
L'index utilise 5 bandes disjointes : toute paire à cette distance
partage au moins une bande. Les distances sont ensuite vérifiées exactement.
Recherche sur les hashes distincts, sans balayage exhaustif N² ; les buckets
très denses et le volume des paires réellement candidates peuvent toutefois être
quadratiques dans des cas dégénérés. Comparaisons complètes observées :
1544560 contre 221035825 paires de hashes distincts possibles.

Le seuil 4 est un choix conservateur de présélection, pas un seuil validé sur
RDD2022. Il peut rater un recadrage, une rotation, un déplacement de caméra ou
deux frames proches ; des routes sans texture peuvent produire des collisions.
Une distance zéro ne prouve pas l'identité. Aucune paire perceptuelle n'autorise
une suppression ou un regroupement automatique.

## Recommandations à valider humainement pour B0

1. India/Japan restent sources ID ; Czech reste réservé au test OOD final.
   Aucun apprentissage, augmentation, réglage ou choix de modèle sur Czech.
2. Commencer l'examen par les liens exacts ou perceptuels ID/OOD. Un doublon
   confirmé ne doit pas traverser apprentissage et évaluation. Vérifier la
   provenance ; prévoir l'exclusion d'un représentant ID des futurs manifestes
   dérivés ou une quarantaine du composant ambigu, avec journal de décision.
   Ne pas altérer les bruts et ne pas décider à partir de scores de modèles.
3. Garder les copies exactes confirmées dans une même unité de partition.
   Examiner aussi leurs annotations ; des XML de noms différents peuvent avoir
   des SHA différents sans contradiction sémantique.
4. Revoir visuellement les candidats perceptuels avant de décider des groupes.
   Une chaîne A–B–C ne prouve pas que A et C représentent la même scène.
5. `target_only` avec annotations cohérentes : candidats prioritaires pour B0.
   `mixed` : conserver les cibles valides seulement après décision explicite de
   taxonomie et vérification des annotations. Ne pas transformer une image mixed
   en image négative. Les labels hors cible ne sont jamais remappés implicitement.
6. `non_target_only` : écarter provisoirement de B0, sans suppression, en attendant
   une revue de complétude. Ce ne sont pas automatiquement des négatifs cibles.
   `empty_xml` : n'admettre comme négatifs qu'après revue d'échantillons et
   validation de la politique ; zéro objet XML ne prouve pas zéro dommage.
7. Annotations inexploitables ou boîtes invalides : revue séparée. Cet inventaire
   compte 1 boîte(s) cible(s) invalide(s), à examiner via le manifeste.
   Toute exclusion/correction future sera appliquée seulement à une copie dérivée
   et tracée, sans éliminer arbitrairement les autres objets valides de l'image.
8. Après ces décisions seulement : figer les unités de séparation, les manifestes
   train/validation/test ID et le périmètre OOD, avant toute conversion/expérience.
   L'absence de candidat détecté n'est pas une preuve d'indépendance.

## Trajets et séquences

Aucun groupe par trajet/séquence n'est inventé. `sequence_metadata` du JSON décrit
les tags XML, champs explicites de séquence/temps/GPS, champs EXIF contextuels et
éventuels fichiers annexes trouvés. Les champs XML explicites sont conservés dans
`xml_sequence_metadata` ; leur sémantique reste à valider. Des numéros voisins
dans les noms ne prouvent ni un trajet commun ni une indépendance.

Constats de cette exécution :
- Tags XML de premier niveau (nombre de XML) : `{"filename":21041,"folder":21041,"object":14569,"segmented":14354,"size":21041}`.
- Champs XML de contexte (nombre d'images par champ) : `{}`.
- Champs EXIF de contexte (nombre d'images par champ) : `{"DateTime":6018}`.
- Annexes potentielles à examiner : `[]`.

Ces contrôles ne fournissent aucun regroupement par trajet validé. En l'absence
d'identifiants explicites vérifiables, signaler cette limite dans l'étude ID/OOD
et ne pas prétendre que des noms distincts assurent l'indépendance des images.

## Reproductibilité et limites

Ordre des chemins, groupes et paires fixé, sérialisation JSON stable, aucune date
variable ni chemin absolu dans les rapports. Versions Python/Pillow et SHA-256
des quatre autres livrables figurent dans summary.json. XML et images ont aussi
leurs hashes dans le manifeste. Relancer avec les mêmes octets, versions et seuil
doit produire les mêmes fichiers. Le décodage ne certifie pas l'exhaustivité des
annotations, les groupes de trajets ou l'absence de toutes les fuites possibles.
