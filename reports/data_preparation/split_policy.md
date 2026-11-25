# RoadGuard v1 — protocole de préparation et limites

Seed 42. Sources ID : India/Japan. Czech = test_ood exclusivement.
Les 984 liens de la phase 2.1
sont contrôlés structurellement ; `similarity_review.html` présente toutes les
paires pour inspection humaine, notamment les liens India/Japan. Aucune paire
n'est certifiée doublon réel par cette préparation.

## Groupes et stratification

Composantes connexes construites AVANT filtrage, avec les images exclues comme
ponts éventuels ; les identités SHA-256 sont également réunies. Les composantes
de similarité restent indivisibles, même en présence de faux positifs ou d'un
effet de chaîne A–B–C. Elles ne constituent pas une preuve de trajet commun.
Un composant reliant ID à Czech bloque la préparation pour décision humaine.
Les noms différents ne sont pas une garantie d'indépendance.

Découpage ID visé 80/10/10 : affectation gloutonne des groupes, gros groupes
d'abord, objectif d'écart quadratique divisé par l'effectif cible de chaque
split/variable (pour ne pas remplir le train avant les autres), sur les images, le pays,
la présence de chaque classe PAR PAYS et les XML vides par pays. Les poids pays
valent 2, les autres 1. Random(42) départage les égalités. Aucune information
de Czech ne participe à l'objectif ID. Les écarts réels sont consignés dans
stratification.csv ; un écart > 2 points est signalé, sans modifier le test OOD.

## Politique autorisée à l'étape 2.2

- target_only : inclure. mixed : inclure mais retirer les objets hors D00/D10/D20/D40.
- Les objets hors cible des images mixed sont donc ignorés par le détecteur à
  quatre classes ; ils peuvent être vus comme arrière-plan pour ces classes.
  Aucun remappage n'est effectué. Cette décision ne prouve pas la complétude
  sémantique des labels et ne constitue pas une détection open-set.
- non_target_only : exclure du protocole principal, sans supprimer les fichiers.
- empty_xml : inclure comme négatifs annotés selon la politique humaine demandée.
  Leur nombre/proportion reste séparé des autres labels vides. Cela ne prouve pas
  qu'une image soit sans dommage : des annotations incomplètes peuvent introduire
  de faux négatifs. Aucun échantillonnage n'est ajusté à des résultats de modèle.
- Boîte cible invalide : retirer seulement cet objet ; garder les autres objets
  et l'image. Un label devenu vide est signalé séparément. Un XML illisible ou
  manquant bloque la préparation : il n'est jamais transformé en négatif.

## Conversion et Windows

RDD2022 : 0 <= xmin < xmax <= W et 0 <= ymin < ymax <= H. Centre =
((xmin+xmax)/(2W), (ymin+ymax)/(2H)) ; taille = ((xmax-xmin)/W, (ymax-ymin)/H).
Aucun +1, clamp, augmentation ou réencodage des images. IDs D00=0/D10=1/D20=2/D40=3.
Les fichiers image sont copiés indépendamment, sans lien symbolique ou hardlink.
2 copie(s) de négatifs empty_xml portent une orientation EXIF différente
de 1, détaillées dans negative_exif_orientations du résumé. Elles restent copiées
octet pour octet : une auto-orientation par le futur loader ne déplace aucune
boîte puisqu'il n'y a aucun objet XML. Toute image annotée avec une telle
orientation bloque l'export jusqu'à définition explicite du repère des boîtes.

data.yaml et data_ood.yaml sont sérialisés en JSON, sous-ensemble valide de YAML
1.2. POSIX relatif ; clé path omise pour résolution depuis le parent du YAML.
data.yaml : train/val ID et test=test_id. data_ood.yaml garde train/val ID et
test=test_ood ; réservé à l'évaluation FINALE, jamais au tuning. Passer au futur
loader le chemin ABSOLU du YAML pour éviter toute ambiguïté de répertoire courant.
Références vérifiées : https://docs.ultralytics.com/datasets/detect/ et
https://github.com/ultralytics/ultralytics/blob/main/ultralytics/data/utils.py
(check_det_dataset : fallback sur le parent de yaml_file lorsque path est absent).
Ultralytics n'est pas installé/exécuté à cette étape ; la validation est notre
contrôle structurel et numérique. Revalider avec la version épinglée lors de B0.

## Reproduction, validation et limites

Inventaire, candidats et politique d'entrée sont verrouillés par leurs SHA-256.
Les XML et images brutes sont comparés au manifeste avant/après export ; les
copies sont vérifiées octet par octet via SHA-256. Les rapports antérieurs sont
préservés. Une destination non vide est refusée ; une interruption laisse ses
fichiers partiels, sans suppression automatique, et ne produit pas de validation
réussie. Pour une nouvelle préparation utiliser un nouveau nom de version.

Validation sans entraînement ni téléchargement :
`.venv/Scripts/python.exe -m src.data.prepare_yolo --validate-only --input data/raw/RDD2022 --output data/processed/roadguard_v1`

Les contrôles prouvent l'absence de chevauchement et de lien détecté traversant
les splits, PAS l'élimination de tous les risques de fuite. Le dHash peut manquer
des recadrages, changements de point de vue ou frames proches et produire des
collisions. Les 6018 champs DateTime précédemment observés ne sont pas des
identifiants de trajets validés. Aucune indépendance de séquences n'est certifiée.
