# B4 YOLO11s — faisabilité et comparaison contrôlée avec B2

**Décision : GO pour la préparation ; lancement GPU conditionnel, non exécuté.**
Les données ID et la configuration B2 sont disponibles et vérifiées. La session
Kaggle, le pretrained téléchargé et le stockage privé distant restent à valider.
B2 demeure champion ; aucun changement de React, FastAPI, ONNX ou MLflow.
Le NO-GO de `../B4_country_audit/audit_scientifique_B4.md` concernait les mélanges
de pays : cette expérience distincte ne change aucun pays ni split.

## 1. Sources authentiques et vérification effectuée

| Ressource | Chemin depuis le dépôt | État |
|---|---|---|
| Arguments B2 réels | `artifacts/roadguard_B2_fulltrain_artifacts/args.yaml` | 115 arguments lus ; comparés au JSON de préparation |
| Journal B2 | `artifacts/roadguard_B2_fulltrain_artifacts/results.csv` | 50 époques ; maximum ID à l'époque 49 |
| Checkpoint B2 | `artifacts/roadguard_B2_fulltrain_artifacts/weights/best.pt` | SHA-256 conforme |
| Données B2 | `data/processed/roadguard_b2_fulltrain/` | 28 512 fichiers image/label vérifiés SHA-256 |
| Référence des identités | `reports/b2_fulltrain/manifest.csv` | Ensemble historique complet, pas un nouvel échantillon |
| Train/val/test ID historiques | `reports/data_preparation/{train_id,val_id,test_id}.csv` | Manifestes et groupes conservés ; test utilisé uniquement pour l'anti-recouvrement |
| Copie réutilisable B3 | `data/processed/roadguard_b3_china_no_repair_v1/` | Sous-ensemble India/Japan identique à B2, champs du manifeste compris |
| Package B3 | `artifacts/roadguard_B3_china/roadguard_B3_china_train_val.zip` | SHA conforme au reçu, CRC complet, 32 026 entrées |
| Réévaluation ID B2 archivée | `artifacts/RoadGuard_E4_Results/roadguard_E4_resolution/E4_B2_640/e4_metrics.json` | Mesures réellement sauvegardées, distinctes du maximum du CSV |

Le ZIP B3 réel pèse **1 125 413 174 octets** et son SHA-256 est
`d01bef4bf7f94684a481a9b2b96b9b8cb95ec994b1a0bb10640088a1a8b9885f`.
Le ZIP B2 existe aussi : `data/processed/roadguard_b2_fulltrain.zip` ; le reçu
historique est `reports/b2_fulltrain/zip_receipt.json`. Son contenu extrait a
été vérifié maintenant ; son ZIP n'a pas subi un nouveau test CRC dans cette tâche.

SHA-256 B2 best.pt :
`ba69e6f703a7a3bf4b08019ea6870bb6c2a9ddf500f0859f8723dc5f66819731`.
Les autres empreintes et résultats exacts sont dans `inspection.json`.

L'ancien notebook B2 a été retrouvé dans
`C:\Users\PC\Downloads\roadguard-ood-b2.ipynb`. Sa sortie sauvegardée indique
Ultralytics 8.4.211, Python 3.13.16, Torch 2.11.0+cu130 et Tesla T4 14 912 MiB.
Voir `B2_notebook_environment.json`. Ce n'est pas une observation de la session
Kaggle actuelle. Le binaire initial exact yolo11n.pt de B2 n'a pas été archivé
indépendamment avec son empreinte : le nom et l'origine officielle sont établis,
pas son identité binaire initiale. B2 best.pt n'est jamais une initialisation B4.

## 2. Données B4 : aucune nouvelle partition

| Partition | India | Japan | Total | Labels vides |
|---|---:|---:|---:|---:|
| Train | 5 718 | 6 955 | **12 673** | 3 771 |
| Validation ID | 713 | 870 | **1 583** | 472 |

| Classe / identifiant | Train | Validation ID |
|---|---:|---:|
| D00 / 0 | 4 535 | 529 |
| D10 / 1 | 3 209 | 428 |
| D20 / 2 | 6 579 | 825 |
| D40 / 3 | 4 322 | 571 |

Dans le package B3, **1 754 lignes China_MotorBike sont exclues des listes**.
Aucune image n'est supprimée du package source. Chaque ligne India/Japan est
comparée à tous les champs historiques B2 : chemins, SHA image/label/XML,
groupe, catégorie et compteurs. Les hashes et les boîtes YOLO sont ensuite
vérifiés sur les fichiers réels, dans B2 puis dans B3. Les classes et bornes
normalisées sont conformes. Aucun nouveau décodage exhaustif Pillow n'est
annoncé : les empreintes correspondent aux données déjà auditées.

Les groupes et SHA ne traversent pas train/val ni le test ID historique.
Cela ne prouve pas l'indépendance de tous les trajets/scènes : les limites
historiques de dHash et des métadonnées restent applicables. Aucun calcul sur
Czech ou Norway ne sert à cette sélection.

Sur Kaggle, deux petits fichiers texte listent les chemins absolus des images
train/val sélectionnées. Ultralytics en déduit les labels correspondants.
Les fichiers restent dans `/kaggle/input`, en lecture seule ; aucun nouveau
dataset d'images ni conversion YOLO n'est construit. Les caches éventuellement
non inscriptibles ne justifient pas une copie des images.

Les négatifs et images mixed conservent strictement la politique B2 : objets
hors taxonomie ignorés dans les labels historiques, avec risque de faux
arrière-plan déjà documenté. Aucun filtrage opportuniste supplémentaire.

## 3. Configuration scientifique

Nom unique : **B4_yolo11s_ID_control_seed42**. GPU 0 uniquement, comme B2 ;
pas de DDP sur les deux T4. Ultralytics **8.4.211**.

| Paramètre | B2 et B4 |
|---|---|
| Époques maximum / patience | 50 / 10 |
| imgsz / batch / nbs | 640 / 16 / 64 |
| seed / deterministic | 42 / true |
| Optimiseur | AdamW |
| lr0 / lrf / cos_lr | 0,001 / 0,01 / false |
| momentum / weight_decay | 0,937 / 0,0005 |
| warmup_epochs / momentum / bias_lr | 3 / 0,8 / 0,1 |
| hsv_h / hsv_s / hsv_v | 0,015 / 0,7 / 0,4 |
| translate / scale / fliplr | 0,1 / 0,5 / 0,5 |
| degrees / shear / perspective / flipud / bgr | 0 / 0 / 0 / 0 / 0 |
| mosaic / close_mosaic | 1 / 10 |
| mixup / cutmix / copy_paste | 0 / 0 / 0 |
| box / cls / dfl | 7,5 / 0,5 / 1,5 |
| amp / rect / fraction / workers / cache | true / false / 1 / 2 / false |
| Validation | val=true, split=val ; politique d'entraînement B2 conservée |

Les 115 arguments réels figurent dans `kaggle_toolkit/b2_args.json`. Le générateur
conserve tous les paramètres hors différences explicitement consignées dans
`kaggle_toolkit/protocol.json` : architecture `yolo11n.pt` vers `yolo11s.pt`,
chemins/noms de sortie, et **save_period=5 vers 1**, changement de sauvegarde
demandé. Aucun hyperparamètre de calcul n'est modifié silencieusement.
Un callback contrôle également les arguments effectifs après initialisation.

Ultralytics 8.4.211 peut réduire le batch après une OOM au premier passage.
Le garde-fou B4 intervient à chaque début d'époque pour empêcher cette reprise
automatique ; un batch autre que 16 provoque aussi un arrêt. **OOM = blocage**,
pas permission de passer à 8. Toute adaptation exige un protocole validé et
ne serait plus la comparaison B4 exacte préparée ici.
[Source du trainer versionnée](https://github.com/ultralytics/ultralytics/blob/v8.4.211/ultralytics/engine/trainer.py).

## 4. Initialisation YOLO11s

Source officielle :
[asset yolo11s.pt v8.4.0](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11s.pt).
Métadonnées réellement récupérées depuis l'API GitHub dans
`pretrained_official_metadata.json` :

- identifiant d'asset : 340060754 ;
- taille : **19 313 732 octets** ;
- SHA-256 annoncé par GitHub :
  `85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5`.

**Poids non téléchargés et non chargés localement.** Cette empreinte est celle
annoncée par la source officielle, pas une mesure d'un fichier présent sur ce PC.
Sur Kaggle, attacher le fichier ou activer explicitement le téléchargement
optionnel ; la comparaison SHA des octets reçus est obligatoire avant usage.
Un yolo11s.pt différent est refusé, même s'il porte le bon nom.

Les deux modèles utilisent l'intention de préentraînement officiel COCO, mais
des architectures et tenseurs d'initialisation distincts. Une expérience avec
une graine ne permet pas d'attribuer statistiquement tout écart à la seule
capacité du réseau. Consigner aussi les différences Torch/CUDA/cuDNN/matériel.

## 5. Kaggle : ce qui est disponible et ce qui ne l'est pas

Le toolkit local `B4_yolo11s_toolkit.zip` contient scripts, configuration,
manifeste ID et métadonnées anti-fuite, **zéro image et aucun poids**. Il pèse
environ **2,10 Mo**. Son reçu exact est dans `inspection.json`.
Il suffit de l'ajouter à un petit Dataset privé, puis d'attacher le dataset
B2 train/val déjà disponible **ou** B3 train/val. Ne pas retéléverser les images.

Le montage exact des inputs Kaggle n'est pas connu localement. Les cellules
cherchent les manifestes par empreinte et refusent zéro ou plusieurs candidats.
Les chemins sous `/kaggle/input/datasets/...` vus dans les anciens args.yaml
sont historiques, pas des inputs présumés attachés aujourd'hui.

Aucun connecteur Kaggle, client Kaggle installé ou credential local n'est
disponible dans cet environnement. L'accès privé, le quota et le GPU actuels
ne sont donc **pas vérifiés**. Le client **kaggle 2.2.5** a été identifié sur
PyPI, sans installation locale. Les cellules installent uniquement sur Kaggle
ce client et Ultralytics versionnés ; elles ne réinstallent pas Torch.

## 6. Sauvegarde et reprise

Destination séparée : **hadirfelli/roadguard-b4-yolo11s-backups-seed42**.
Créer ce Dataset **privé** avec un README minimal et une licence appropriée.
Le code ne crée pas de Dataset public et ne stocke pas de secret dans les sorties.
Utiliser Kaggle Secrets, clé `KAGGLE_API_TOKEN`, sans afficher sa valeur.

La configuration B3 finale confirme `save_period=1`. Son notebook/script de
sauvegarde qui avait fonctionné n'a pas été retrouvé dans les artefacts ni
dans les notebooks RoadGuard locaux inspectés : **le transport préparé ici est
nouveau, et non une reprise prétendument vérifiée de ce code absent**.

Le processus préparé exige un Dataset reconnu privé, puis réalise un véritable
upload de version et une relecture du reçu et du ZIP, avec SHA-256 et CRC,
**avant le chargement CUDA**. Si le SDK ne permet pas de confirmer le caractère
privé, si le Dataset n'existe pas, si l'archive est transformée par le service,
ou si upload/relecture échouent, arrêter. Ce test doit réussir réellement sur
Kaggle avant le lancement ; les tests locaux utilisent seulement un simulateur.
[API Kaggle officielle](https://github.com/Kaggle/kaggle-api).

Chaque sauvegarde modèle d'époque contient best.pt, last.pt non dépouillé,
results.csv, args.yaml, status.json, configuration, provenance et métadonnées
d'entrée. Les checkpoints périodiques restent aussi dans le run local ; les
versions privées conservent l'état de chaque époque sans suppression des
anciennes versions. Les doublons temporaires upload/relecture sont nettoyés
dans leurs dossiers temporaires propres, pas dans les sources.

Si une sauvegarde B4 d'entraînement existe, le mode neuf est refusé. Passer en
mode reprise avec **le dernier ZIP vérifié et son reçu correspondant**.
La reprise contrôle le protocole, l'architecture s, la graine, les arguments,
l'optimiseur, l'époque et les empreintes. Un best.pt final/last.pt dépouillé
ne remplace pas un checkpoint de reprise. Les sauvegardes de fin entraînement
sont marquées terminées et ne relancent pas une seconde expérience depuis zéro.

Un snapshot pris juste avant finalisation à la fin des 50 époques n'a plus de
budget d'entraînement : arrêter et conserver ses résultats, sans prolongation.
La reprise Ultralytics restaure les états disponibles ; elle ne prouve pas une
trajectoire aléatoire bit-identique à une session jamais interrompue. Archiver
les interruptions, environnements et temps, et le signaler dans la comparaison.

## 7. Validation et promotion

Maximum CSV B2 : **mAP50–95 0,21214**, époque 49 ; mAP50 0,48208.
La réévaluation B2 E4 640 archivée est distincte :

| Mesure B2 réévaluée sur validation ID | Valeur réelle |
|---|---:|
| mAP50 | 0,4807334277 |
| mAP50–95 | 0,2115190674 |
| Précision | 0,5311845193 |
| Rappel | 0,4766377511 |
| AP50–95 D00 | 0,1848115350 |
| AP50–95 D10 | 0,1408435087 |
| AP50–95 D20 | 0,3347298954 |
| AP50–95 D40 | 0,1856913305 |

Après entraînement, le best.pt B4 est gelé avec son SHA. La cellule de validation
est séparée, désactivée par défaut, et réévalue **B2 et B4** sur la validation
ID identique : 640, batch 16, conf=0,001, NMS IoU=0,7, max_det=300, seed=42,
device=0, sans augmentation ni NMS interclasse. Les fonctions d'extraction et
de contrôle de l'évaluateur E4 existant sont réutilisées. Les sorties natives,
métriques globales et par classe, vitesse GPU et tableau CSV seront archivés.
Seules les valeurs réellement retournées par l'évaluateur sont exportées.

Rapporter séparément : maximum du CSV B4, réévaluation B4 best.pt, réévaluation
appariée B2 et écart avec le maximum historique B2. Si B2 diverge sensiblement
du contrôle E4 archivé, examiner les chemins, versions et options avant toute
conclusion. Analyser D00/D10/D40 et ne pas masquer une régression de D20.

Le gain pratique fixé est **>= 0,010 mAP50–95** ; ce n'est pas un test de
significativité statistique. Le seuil numérique de « dégradation majeure par
classe » et le budget de latence acceptable n'ont pas été spécifiés par la
mission : les figer humainement avant d'examiner B4. Proposition à valider :
baisse maximale 0,010 AP50–95 par classe, latence CPU <=2 fois B2 sur la même
machine cible, sans remplacer une éventuelle limite absolue de démonstration.

Le code **ne promeut aucun modèle automatiquement**. Une amélioration GPU
ne suffit pas pour autoriser le déploiement. La latence CPU/ONNX n'est pas
mesurée dans cette préparation et son intégration n'est pas commencée.
Test ID/Czech uniquement après sélection et gel, sur autorisation séparée.
Czech est diagnostique post hoc, jamais utilisé pour régler B4 ; Norway reste
réservé à une évaluation externe ultérieure sans adaptation.

## 8. Budget et risques

Le journal B2 contient 5 420,64 s jusqu'à l'époque 50, environ 1,51 h dans son
ancien environnement, **sans coût des nouvelles sauvegardes distantes B4**.
Les références officielles COCO donnent environ 2,6 M paramètres/6,5 GFLOPs
pour n et 9,4 M/21,6 GFLOPs pour s ; ce ne sont pas les mesures du modèle
quatre classes ni une garantie de débit T4.
[Table officielle YOLO11](https://docs.ultralytics.com/models/yolo11/).

Budget de planification prudent, non mesuré : **3–6 h de calcul** pour 50
époques, plus upload/relecture des checkpoints et préparation. Une early stop
peut arrêter plus tôt. Le batch 16 sur T4 doit être confirmé par le run contrôlé,
sans promettre qu'il tiendra. Aucun dry-run GPU ou benchmark B4 n'est exécuté ici.

Réserver prudemment 10–15 Go de working pour checkpoints périodiques, snapshots
et figures, et plusieurs Go pour les versions privées ; ce sont des marges de
planification à ajuster aux octets réellement sérialisés et au quota du compte.
Pas de copie des ~1 Go d'images ID. Vérifier le quota horaire GPU, l'Internet,
le stockage privé et le temps avant soutenance. Les sauvegardes bloquantes
peuvent dominer le temps si le réseau est lent. Sans marge suffisante : NO-GO,
conserver B2 et ne pas retarder l'application/MLOps.

## 9. Commandes et exécution humaine

Cellules exactes : **`kaggle_cells.py`**, sections `# %%` à copier séparément.

1. Installer/vérifier les versions dans Kaggle uniquement.
2. Découvrir le toolkit et l'unique source de données B2 ou B3 par empreinte.
3. Attacher/télécharger explicitement le pretrained officiel, puis vérifier les
   fichiers et produire les listes ID.
4. Tester le backup privé, mode `new`. En reprise, choisir `MODE="resume"` et
   conserver le snapshot distant sans publier un précheck vide par-dessus.
5. **Après validation humaine seulement**, activer la cellule de lancement neuf.
   Elle vérifie de nouveau le stockage distant avant de charger CUDA.
6. Alternative à 5 : reprise approuvée et chemins réels ZIP/reçu renseignés.
7. Après gel du best.pt : validation ID appariée séparément approuvée, archive
   finale avec métriques, figures, configuration, best/last et SHA-256.

Les trois drapeaux d'exécution restent `False`. Ne pas lancer « Run All » avec
ces drapeaux modifiés : choisir explicitement entraînement neuf **ou** reprise.
Aucune de ces cellules n'a été exécutée sur Kaggle par Codex.

Depuis la racine du dépôt, PowerShell :

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_b4_yolo11s -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
# Relecture complète, sans reconstruction ni entraînement :
.\.venv\Scripts\python.exe -m src.analysis.b4_prepare --verify-only
Get-FileHash .\reports\experiments\B4_yolo11s\B4_yolo11s_toolkit.zip -Algorithm SHA256
Get-Content .\reports\experiments\B4_yolo11s\kaggle_cells.py -Encoding UTF8
```

La préparation initiale a été exécutée par
`python -m src.analysis.b4_prepare`. Une seconde préparation refuse d'écraser
un toolkit existant ; utiliser la vérification ci-dessus, ou un nouveau dossier
de rapport contenant une copie des métadonnées officielles si une reproduction
indépendante est nécessaire. Aucun nouveau dataset d'images n'est créé.

Tests : **243 tests Python réussis**, dont 12 nouveaux tests synthétiques B4.
Les garde-fous B4 ont été revalidés après les derniers ajustements de code.
La disponibilité Kaggle et le transport de sauvegarde réel restent des
préconditions bloquantes, même avec ces tests locaux réussis.

## 10. Arrêt

Les données locales permettent cette comparaison. Le lancement effectif reste
**NO-GO tant que les quatre préconditions de `inspection.json` ne sont pas
levées dans la session Kaggle et que l'humain n'a pas validé**. Aucun entraînement
B4, aucune nouvelle inférence B4, aucun transfert privé, aucune modification
du champion ou des anciens artefacts, aucun commit/push. Ne pas commencer
DVC, Docker ou CI dans cette mission.
