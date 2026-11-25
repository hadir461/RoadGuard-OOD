# Comparaison scientifique B2 / B4 — préparation vérifiée

## Décision de faisabilité

**Préparation faisable et terminée. Exécution Kaggle non effectuée.** Les deux
checkpoints et les données sont présents. Le chargement natif des modèles reste
à vérifier dans Kaggle, sans installer PyTorch dans l'environnement API.

**Anomalie de provenance à reconnaître avant le GO :** le CSV B4 a exactement
50 lignes d'époques 1 à 50 et son maximum `0.22894` se trouve à l'époque **48**.
À l'époque 49, il indique `0.22806`. `archive_manifest.json` et le contexte fourni
annoncent « meilleure époque 49 ». Ces preuves ne concordent pas. Il ne faut pas
présenter ce point comme résolu par un simple changement d'index. Aucun fichier
original n'a été corrigé. Le checkpoint physique reste figé par son SHA ; sur
Kaggle, son score de validation interne, s'il existe, sera confronté au maximum
du CSV avant évaluation. En cas de désaccord, le script s'arrête sans choisir un
autre checkpoint au moyen des résultats de test.

## Ressources et intégrité locales

Chemins relatifs ci-dessous, depuis :
`C:\Users\PC\Documents\ING5\projet dp_mlops\RoadGuard-OOD`.

| Modèle | Checkpoint utilisé | Taille | SHA-256 |
|---|---|---:|---|
| B2, YOLO11n | `artifacts/roadguard_B2_fulltrain_artifacts/weights/best.pt` | 5 507 034 octets | `ba69e6f703a7a3bf4b08019ea6870bb6c2a9ddf500f0859f8723dc5f66819731` |
| B4, YOLO11s | `artifacts/RoadGuard_B4_YOLO11s_Final/weights/best.pt` | 19 180 698 octets | `b3aabd54eeb8f3be46f5d69a3009a7d7657b6d82c72801d52a7a413ad7c2483a` |

- Les 15 entrées du manifeste d'archive B4 ont été comparées aux fichiers locaux.
  Le statut final confirme le SHA du meilleur checkpoint. Les deux conteneurs
  PyTorch ZIP ont passé leur CRC, **sans désérialiser de pickle**.
- `args.yaml`, `results.csv`, protocole, preflight et environnement B4 sont lus.
  Les paramètres scientifiques d'entraînement B2/B4 enregistrés concordent.
  Différences : architecture, chemins, nom, fréquence de sauvegarde et reprise B4.
- Le preflight B4 décrit uniquement India/Japan : 12 673 train, 1 583 validation.
  Le nom du montage B3 utilisé à l'époque ne signifie pas que China était entraîné :
  les références B2 et leurs effectifs sont enregistrés dans ce preflight.
- B4 a été repris, puis terminé ; ce fait est conservé dans l'inspection. Le
  `last.pt` local diffère du SHA de la sauvegarde complète référencée. Il n'est
  pas utilisé pour cette évaluation, qui ne prend que les deux `best.pt` fixés.
- La provenance locale prouve une intégrité cohérente avec les preuves archivées,
  pas une signature externe du fournisseur ni le contenu sémantique des pickles.
  Échelle n/s, classes, stride, version et métadonnées natives sont contrôlés lors
  du chargement Kaggle. Le SHA de l'initialisation B2 d'origine n'était pas
  indépendamment archivé ; cela ne change pas l'identité du `best.pt` évalué.

### Cohortes historiques, sans nouveau split

| Cohorte | Images / labels | Pays | D00 | D10 | D20 | D40 | Labels vides |
|---|---:|---|---:|---:|---:|---:|---:|
| test ID | 1 582 / 1 582 | India 713, Japan 869 | 540 | 410 | 815 | 537 | 472 |
| Czech diagnostique | 2 829 / 2 829 | Czech 2 829 | 988 | 399 | 161 | 197 | 1 757 |

Test ID : **2 302 objets** ; Czech : **1 745 objets**.

Sources canoniques : `data/processed/roadguard_v1/images/test_id/` et
`labels/test_id/`. Manifestes : `reports/data_preparation/test_id.csv` et
`test_ood.csv`. Le paquet déjà préparé, réutilisé pour Kaggle, est
`data/processed/roadguard_tests_v1/` : les identités ID y ont été vérifiées contre
la source canonique. Les images ne sont ni réencodées, ni repartitionnées.

SHA des manifestes :

- ID : `f9dccfd39f2c032343fd58609968369068f38bc43e9060e0c2c07a25239acb44`.
- Czech : `72e99b9752bee1cb0465255e4e6871cc9c930d5b2593ad9068ab6c7b4e58de90`.

Le contrôle du paquet existant a vérifié 4 411 associations, leurs SHA, les classes,
les bornes normalisées et l'absence de fichiers train/val dans le paquet. Les
comptages concordent avec le résumé historique. Aucun décodage complet d'images
ni audit XML n'est prétendu par ce contrôle ; il réutilise les fichiers validés.

## Protocole figé avant exécution

| Élément | Valeur commune |
|---|---|
| Poids | Deux `best.pt` aux SHA ci-dessus ; aucune recherche de checkpoint |
| Évaluateur | Ultralytics 8.4.211, mêmes fichiers Python dans un seul processus |
| Images / labels | Cohorte complète historique ; empreintes et associations contrôlées |
| Classes | D00=0, D10=1, D20=2, D40=3 |
| Résolution / batch | imgsz=640 ; batch=16, sans réduction automatique |
| Appel | `model.val`, `split="test"` ; aucun appel `train` |
| Confiance / NMS | conf=0.001 ; NMS IoU=0.7 ; max_det=300 |
| Augmentation | augment=False ; classes=None ; single_cls=False ; agnostic_nms=False |
| Prétraitement | rect=True, stride 32 contrôlé pour les deux architectures |
| Calcul | FP32 (`quantize=32`, pouvant être normalisé à `None`), Tesla T4 GPU 0 |
| Reproductibilité | seed=42 ; deterministic=True ; workers=2 ; fraction=1 ; cache=False ; compile=False ; tile=False |
| Exports | plots, save_json, save_txt, save_conf activés ; sorties natives conservées |
| Ordre | B2 puis B4, réinitialisation de la graine et libération du cache entre runs |

Les arguments sont repris de l'évaluateur E4 existant, avec le split `test` et
640 uniquement. **Ni E4 896, ni entraînement, ni nouvelle inférence locale ne
sont lancés.** Les fonctions d'intégrité et d'extraction `DetMetrics` existantes
sont réutilisées, sans réécrire les modules fonctionnels.

Le callback de démarrage vérifie les fichiers réellement pris par le dataloader,
le batch et le dtype FP32. Le callback final vérifie 1 582 images vues et les
quatre effectifs GT. L'ordre des images est empreinté et doit correspondre entre
modèles. Les arguments effectifs, versions Python/Torch/CUDA/cuDNN, GPU et mémoire,
SHA des sources du validateur et du calcul de confusion sont enregistrés.
Le dossier de sortie est explicitement fixé, doit être nouveau et est contrôlé.
Après chaque run, les empreintes des entrées sont revérifiées.

En cas d'OOM, d'argument différent, de classe absente, de cohorte tronquée ou de
SHA incohérent : arrêt avec `failure.json`, conservation des sorties partielles,
aucun ajustement automatique. Le batch commun reste 16 ; toute adaptation
nécessiterait un nouveau protocole explicite, pas un changement pour un seul run.

### Interprétation des métriques

Les AP sont lues des vrais objets `DetMetrics.box`, indexées par classe évaluée,
sans substituer une moyenne à une classe manquante. La mAP50–95 utilise les seuils
AP natifs 0,50 à 0,95 ; **0,7 désigne le NMS**, pas le critère AP. Precision et
rappel natifs correspondent au point choisi par le calcul F1 de l'évaluateur,
pas à une mesure de déploiement à confiance fixe 0,25. Aucun seuil de l'application
n'est choisi à partir des tests. Voir les [calculs officiels 8.4.211](https://github.com/ultralytics/ultralytics/blob/v8.4.211/ultralytics/utils/metrics.py).

La matrice native, si disponible, est exportée en CSV 5×5, lignes prédites,
colonnes vraies, avec background. Ses totaux GT sont vérifiés. Elle n'est pas le
calcul AP ; sa signature native et le SHA du code sont conservés pour préciser
ses seuils effectifs. Les PNG bruts et normalisés restent ceux de l'évaluateur.
Le [validateur de détection](https://github.com/ultralytics/ultralytics/blob/v8.4.211/ultralytics/models/yolo/detect/val.py)
alimente ces sorties et ses profils temporels.

La latence rapportée est la moyenne GPU native `speed['inference']`, séparée des
temps de pré/posttraitement et du temps mural comprenant warmup, chargements et
exports. Le [validateur général](https://github.com/ultralytics/ultralytics/blob/v8.4.211/ultralytics/engine/validator.py)
effectue son warmup natif avant les profils de boucle. Les deux GPU T4 ne sont
pas agrégés : seul device 0 est utilisé. Cette observation séquentielle dépend
de la charge, des clocks et de l'ordre ; **ce n'est pas un benchmark CPU/ONNX**
ni une autorisation de déploiement. Les autres processus GPU doivent être absents.

## Résultats disponibles et tableau scientifique

| Source et domaine | B2 mAP50–95 | B4 mAP50–95 | Écart B4−B2 | Variation relative |
|---|---:|---:|---:|---:|
| Validation ID, maxima des CSV archivés | 0,21214, époque 49 | 0,22894, époque **48 du CSV** | +0,01680, soit +1,680 point | +7,919 % |
| Test ID historique archivé | 0,222287166346195 | **Non disponible** | Non calculable | Non calculable |
| Nouveau test ID apparié | À exécuter | À exécuter | À calculer après les deux runs | À calculer |
| Czech historique B2 | 0,05251620377498791 | **Non disponible** | Non calculable | Non calculable |

Cette amélioration de validation ne prouve aucun gain sur le test ID ou sur Czech.
Le champ « époque 49 » de l'archive B4 est signalé séparément, jamais substitué
au contenu du CSV. Les JSON historiques B2 confirment la version, le batch 16,
640, conf=0,001 et NMS=0,7. Ils ne consignent pas tous les champs rect, dtype,
GPU, ordre des images, sources de l'évaluateur, augment et max_det. Il serait
incorrect de comparer directement un futur B4 à ce seul ancien B2 comme si toutes
les conditions étaient prouvées identiques : **les deux modèles sont réévalués**.

Réconciliation B2 : un écart absolu de mAP50–95 supérieur à 0,005 vis-à-vis du
test ID historique arrête la séquence après B2, avant B4. Cette tolérance de
contrôle, reprise du principe E4 et figée avant calcul, n'est pas un intervalle
de confiance. Examiner alors version, prétraitement, précision, checkpoint et
cohorte ; ne pas retoucher les seuils pour retrouver le nombre historique.

Le nouveau `comparison.csv` sera calculé exclusivement après deux reçus complets
et concordants : B2, B4, delta absolu, delta en points pour les probabilités et
variation relative `100*(B4-B2)/B2`. Dénominateur nul : valeur relative manquante,
pas zéro inventé. Pour la latence, une hausse est défavorable ; cette direction
est explicitement inscrite. **`test_comparison_pending.csv` est actuellement vide
de nouvelles métriques**, avec statut `not_executed`.

## Czech et limites scientifiques

Le test ID a déjà été consulté historiquement ; ce n'est pas un nouveau test aveugle.
Czech a été consulté avant B4 et reste diagnostique post hoc. Le script Czech
exige des reçus ID complets du même protocole, **sans exiger que B4 gagne sur ID**.
Il réemploie exactement les poids, seuils, calculs et paramètres pour les deux
architectures, dans un dossier distinct et après une approbation indépendante.
Aucune valeur Czech ne sélectionne un hyperparamètre, un checkpoint ou un champion.

Une graine et deux checkpoints ne fournissent ni significativité statistique ni
preuve causale générale de supériorité architecturale. Les objets hors cible des
images mixed restent ignorés selon les labels historiques ; les labels vides ne
prouvent pas une chaussée sans défaut. L'indépendance totale des trajets n'est pas
garantie par les groupes/doublons connus. Aucune nouvelle politique de données.
B2 reste champion MLflow et modèle ONNX de FastAPI ; aucune promotion automatique.

## Fichiers et transfert Kaggle

Sources créées :

- `src/analysis/compare_b2_b4.py` : préflight, paire ID, exports natifs, comparaison,
  puis diagnostic Czech indépendant. Pas d'import Torch au chargement du module.
- `src/analysis/prepare_b2_b4_evaluation.py` : inspection et bundle reproductible.
- `tests/test_compare_b2_b4.py` : 12 scénarios synthétiques ciblés.

Livraison : ce dossier, `inspection.json`, protocole dans `toolkit/`, cellules
exactes `kaggle_cells.py`, rapport d'intégrité, tableau en attente et ZIP privé.
Les fichiers E4, les scripts existants, datasets, checkpoints et rapports antérieurs
ne sont pas modifiés.

**Nouveau bundle privé** :
`reports/experiments/B2_B4_evaluation/B2_B4_evaluation_toolkit.zip`,
23 179 994 octets. SHA-256 :
`617e4ee44a8e66c74de1cf17afeebd1c9031e575a1472f69c90dc1a385015757`.

Il contient 19 fichiers : scripts, deux manifestes, copies indépendantes des deux
`best.pt`, preuves d'origine sélectionnées et protocole. Aucune image ni split
reconstruit. Les poids et ZIP sont déjà exclus de Git par les règles existantes.

**Paquet de données déjà existant**, à réutiliser :
`data/processed/roadguard_tests_v1.zip`, 313 698 507 octets, SHA vérifié :
`d4d599e42ac0b04e05c4bb01031cdd489e2294eb5976e4d0842d6cf8e5bb3ede`.

1. Téléverser le nouveau bundle vers un Dataset Kaggle **privé**, par exemple
   `roadguard-b2-b4-paired-evaluation`. Réutiliser le Dataset privé des tests s'il
   existe ; aucun input n'est supposé attaché automatiquement.
2. Notebook Kaggle, GPU Tesla T4, Ultralytics 8.4.211. Ajouter les deux inputs.
   Les ZIP Dataset peuvent être extraits par Kaggle : c'est voulu ici.
3. Copier les sections `# %%` de `kaggle_cells.py` dans des cellules séparées :
   environnement/toolkit → intégrité ID → GPU → évaluation ID désactivée → archive
   de résultats → préflight Czech → diagnostic Czech séparément désactivé.
4. La découverte utilise les SHA réels, pas un chemin de montage inventé. Le
   protocole attendu est
   `922246d08005fb1bddaaadf4c742d8549cca93d0ffc18a8ec4e2f5098dcd6900`.
5. Après GO explicite et reconnaissance de l'écart d'époque, activer uniquement
   `APPROVE_ID_EVALUATION`. `APPROVE_CZECH_DIAGNOSTIC` reste False jusqu'à son GO.
   Aucun script n'appelle `model.train()` ni une API de publication/registre.
6. Télécharger `B2_B4_test_id_results.zip` et son SHA affiché. Conserver toutes les
   sorties natives : matrices, courbes, prédictions, JSON par modèle et tableau.
   Les résultats Czech auront leur propre archive et leur propre domaine.

## Tests et commandes PowerShell

**285 tests Python réussis**, zéro échec et zéro erreur, dont les 12 nouveaux tests
synthétiques ; journal `tests_full.txt`. Les contrôles portent notamment sur
cohortes, pays, classes, boîtes, empreintes, gains/relatifs, conditions communes,
confusion et séparation ID/Czech. Aucune évaluation YOLO n'a été exécutée localement.
Les tests API/ONNX préexistants restent dans la suite ; ils ne sont pas une
évaluation B2/B4 des 1 582 images. Les 96 fichiers protégés contrôlés sont inchangés.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v

# Vérification seule : pas de --execute, donc aucun chargement Torch/inférence.
.\.venv\Scripts\python.exe -m src.analysis.compare_b2_b4 `
  --toolkit reports/experiments/B2_B4_evaluation/toolkit `
  --root data/processed/roadguard_tests_v1 `
  --b2 artifacts/roadguard_B2_fulltrain_artifacts/weights/best.pt `
  --b4 artifacts/RoadGuard_B4_YOLO11s_Final/weights/best.pt

Get-FileHash -Algorithm SHA256 reports/experiments/B2_B4_evaluation/B2_B4_evaluation_toolkit.zip
Get-Content reports/experiments/B2_B4_evaluation/kaggle_cells.py
```

Pour reproduire le builder :
`python -m src.analysis.prepare_b2_b4_evaluation --output <nouveau_dossier>`.
Il refuse d'écraser un toolkit existant. Pas d'installation PyTorch locale,
pas de commit/push, pas de modification MLflow/FastAPI ou des données.
