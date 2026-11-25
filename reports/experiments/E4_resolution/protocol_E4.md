# E4 finale : B2 à 640 contre 896 pixels sur validation ID

**Statut : préparation uniquement. E4 n'a pas été exécutée.** Aucun entraînement, aucune architecture supplémentaire, aucun SAHI, B3, réglage sur Czech, export ONNX ou configuration MLflow n'est engagé. Le modèle de démonstration reste B2 à 640 en attendant les preuves et la validation humaine.

## 1. Hypothèse et périmètre

Une augmentation de la résolution d'inférence pourrait améliorer la représentation et la localisation de certaines cibles sur validation India/Japan, au prix d'un coût de calcul supérieur. **L'agrandissement ne crée pas de détails photographiques absents de l'image originale.** Un éventuel gain ID ne démontrerait pas une résolution du changement de domaine OOD.

E4 comprend exactement deux configurations, dans cet ordre : B2 à imgsz=640 puis B2 à imgsz=896. Aucun entraînement, nouveau split, rééchantillonnage ou changement de labels. La baseline de validation historique ne doit pas être confondue avec la mAP50-95 du test ID, ni avec le diagnostic à 32 images.

## 2. Ressources existantes vérifiées

| Ressource | Chemin depuis la racine du dépôt |
| --- | --- |
| B2 final | `artifacts/roadguard_B2_fulltrain_artifacts/weights/best.pt` |
| Copie B2 identique | `artifacts/roadguard_B2_visual_review/B2_best.pt` |
| Configuration et courbes | `artifacts/roadguard_B2_fulltrain_artifacts/args.yaml`, `results.csv`, `results.png` |
| Validation source | `data/processed/roadguard_v1/images/val/`, `labels/val/` |
| Copie existante transférable B2 | `data/processed/roadguard_b2_fulltrain/images/val/`, `labels/val/` |
| Manifeste validé | `reports/data_preparation/val_id.csv` |
| Références scientifiques | `reports/domain_shift/diagnostic_2_7A.md`, `visual_review/visual_review_2_7B1.md`, `diagnostic_final_2_7C.md`, `decision_modele_final.md` |
| Réutilisation du code Kaggle | `src/data/kaggle_test_runtime.py` : SHA, chemins sûrs, classes et validation des labels |

Checkpoint SHA-256 attendu :
`ba69e6f703a7a3bf4b08019ea6870bb6c2a9ddf500f0859f8723dc5f66819731`.

Manifeste validation SHA-256 :
`d01701c526d1277ccbfaccf70c83186d762ce5539d2b6e6430572c0dd87655e7`.

Les deux racines locales ci-dessus sont vérifiées par leurs empreintes image/label, associations, IDs, coordonnées et comptes. La validation contient **1 583 images : 713 India, 870 Japan ; 472 labels vides ; 2 353 objets** (D00=529, D10=428, D20=825, D40=571). Ces contrôles d'empreintes ne constituent pas un nouveau décodage complet des images. Les données ne sont pas copiées ou reconstituées par E4.

Le notebook réutilisera un dataset déjà disponible, par exemple le package B2 complet contenant train/val ; seul son sous-dossier val est ouvert par le script. Le YAML runtime n'expose aucune donnée de test et a `train: ""`. Aucune évaluation train, test ID ou Czech n'est lancée. L'existence d'un montage Kaggle n'est pas présumée : la première cellule découvre et contrôle les inputs, ou échoue explicitement.

Les anciennes évaluations restent archivées sous `artifacts/roadguard_B2_final_evaluations/`. Elles ne fournissent pas une baseline E4 de validation : leurs JSON portent sur test_id/test_ood. Les options du diagnostic visuel `predict` ne remplacent pas non plus l'évaluateur `val` utilisé ici.

## 3. Lecture des courbes B2 sauvegardées

Le CSV contient 50 époques ; les deux maxima de validation sont à l'**époque 49** : mAP50=**0,48208**, mAP50-95=**0,21214**. Cela ne prouve pas à lui seul l'époque exacte inscrite dans `best.pt` ni la règle complète de fitness du framework. Aucun checkpoint n'est désérialisé localement pour reconstruire son historique.

| Mesure | Époque 1 | Époque 40 | Époque 49 | Époque 50 |
| --- | ---: | ---: | ---: | ---: |
| train/box_loss | 2,17721 | 1,68430 | 1,65656 | 1,64655 |
| train/cls_loss | 3,09278 | 1,77921 | 1,62483 | 1,61421 |
| train/dfl_loss | 2,01127 | 1,55627 | 1,58443 | 1,58230 |
| val/box_loss | 2,48173 | 1,85125 | 1,84760 | 1,84441 |
| val/cls_loss | 3,73350 | 1,82322 | 1,77547 | 1,77448 |
| val/dfl_loss | 2,44584 | 1,71298 | 1,71399 | 1,71065 |
| Validation mAP50 | 0,07005 | 0,46867 | 0,48208 | 0,48026 |
| Validation mAP50-95 | 0,02449 | 0,20707 | 0,21214 | 0,21161 |

**Constats :** pertes train et validation globalement décroissantes ; gains de mAP plus modestes en fin de run, avec seulement +0,00507 de mAP50-95 entre 40 et 49 ; légère baisse à 50. Aucun signe de divergence soutenue des pertes de validation dans les 50 points. `results.png` a été inspecté visuellement et concorde avec cette lecture du CSV.

**Hypothèses :** un plateau de fin d'entraînement est plausible, sans preuve que davantage d'époques aideraient. La remontée ponctuelle de train/dfl après 40 est contemporaine de la fermeture de mosaic attendue avec `close_mosaic=10` sur 50 époques ; ce lien n'est pas établi causalement. Aucune nouvelle durée d'entraînement n'est proposée.

## 4. Protocole figé

| Paramètre | Valeur commune |
| --- | --- |
| Modèle | B2 best.pt uniquement, SHA contrôlé avant/après chaque validation |
| Ultralytics | 8.4.211 exactement |
| Dataset / split | Les 1 583 paires du manifeste ID ; `split="val"` |
| Seule variable d'intérêt | imgsz=640 ou imgsz=896 |
| conf / NMS iou | 0.001 / 0.7 |
| max_det | 300 |
| augment / agnostic_nms / single_cls | False / False / False |
| classes | Toutes les quatre classes, aucun filtre |
| seed / deterministic / device | 42 / True / 0 |
| Batch | **16 par défaut, une seule valeur positive commune aux deux runs** |
| Précision | FP32, `quantize=32` demandé ; le validateur 8.4.211 consigne effectivement `quantize=None` pour FP32 |
| Prétraitement | `rect=True`, identique pour les deux runs ; letterbox de validation, pas de recadrage supplémentaire |
| Autres options | workers=2, fraction=1.0, cache=False, compile=False, tile=False |
| Sorties natives | plots=True, save_json=True, save_txt=True, save_conf=True ; conserver tous les fichiers |

Le validateur contrôle le nombre d'images réellement vues, les comptes GT par classe et les arguments effectifs. Un désaccord bloque les résultats. La mAP est une macro-moyenne des quatre AP ; le script exige la présence des quatre classes et extrait leurs valeurs depuis `DetMetrics.box` et ses indices réels, sans utiliser de moyenne de remplacement pour une classe absente.

La validation pendant l'entraînement B2 utilisait `amp=True`, alors qu'E4 fige FP32. La précision, le prétraitement rect/letterbox, les dépendances GPU et la sélection exacte de `best.pt` sont donc des points à examiner si la baseline historique n'est pas retrouvée. Les arguments effectifs et versions des deux nouveaux runs seront archivés ; ils ne sont pas encore mesurés dans cette préparation.

### Contrôle obligatoire de la baseline 640

Référence préétablie : mAP50=0,48208 et mAP50-95=0,21214, maximum du CSV à l'époque 49.

Tolérances de cohérence fixées **avant exécution** : écart absolu ≤0,01 pour mAP50 et ≤0,005 pour mAP50-95. Ce sont des garde-fous de comparaison, pas des intervalles d'incertitude ni une preuve d'identité numérique.

Si une tolérance est dépassée, le script conserve le run 640, écrit son état et **s'arrête avant 896**. Examiner le SHA, le manifeste, les images vues, la précision FP32/AMP, le letterbox, la version et la sélection historique. Ne pas conclure à un effet de résolution tant que l'écart n'est pas expliqué. Ne pas élargir les tolérances après lecture des résultats pour obtenir un verdict favorable.

### Batch et erreurs mémoire

Le même batch est transmis aux deux validations et sa valeur effective est vérifiée. Aucun auto-batch ou retry n'est exécuté. En cas d'OOM, conserver `E4_failure.json`, les logs et les sorties partielles. Une adaptation nécessaire autorise une seule nouvelle paire complète avec un batch inférieur commun, dans un **nouveau** dossier de sortie. Ne jamais comparer un run 640 à batch=16 et un run 896 à batch=8. Aucun balayage de batches ou autre variante de résolution n'est prévu.

## 5. Mesures et sorties prévues, encore absentes

Chaque dossier `E4_B2_640/` et `E4_B2_896/` conservera les sorties originales Ultralytics : courbes, matrices de confusion, mosaïques, prédictions JSON/TXT et autres fichiers effectivement produits. Un `e4_metrics.json` supplémentaire exportera depuis l'objet de validation réel :

- Precision, Recall, mAP50, mAP50-95 globales ; AP50 et AP50-95 D00/D10/D20/D40.
- Compteur d'images réellement vues, comptes GT, options effectives, SHA du checkpoint/manifeste/protocole/script et versions.
- `result.speed` en ms/image pour prétraitement, inférence et post-traitement, durée murale synchronisée de la validation, pic CUDA alloué et réservé par run.
- Empreintes des sorties natives et contrôle de la baseline 640.

Les P/R sont ceux calculés par Ultralytics à son point de fonctionnement ; conf=0,001 est le filtre d'entrée des candidats, pas un seuil opérationnel validé. La latence d'inférence par image rapportée par l'évaluateur correspond à son traitement GPU en batch, pas à une latence CPU ni au temps de réponse complet d'une future API. La durée murale inclut les autres coûts de validation et les sorties graphiques. Les pics CUDA sont ceux du processus pour cette validation, pas une mesure de toute la mémoire occupée sur le GPU.

Le comparateur produira `E4_comparison.csv`, `E4_decision.json` et `E4_comparison.md` uniquement à partir des deux reçus complets, après contrôle des sorties natives. Il refuse les incohérences de checkpoint, dataset, batch, versions, GPU, script et options effectives autres que imgsz et les noms/chemins de sortie.

## 6. Critères GO/NO-GO préétablis

Les gains sont `métrique896 − métrique640`, en fractions 0–1, pas en pourcentages relatifs :

1. Gain global mAP50-95 **≥0,015** (1,5 point de pourcentage).
2. Gain AP50-95 **≥0,01 pour au moins une de D20 ou D40**.
3. Aucune classe avec une baisse AP50-95 **>0,01** ; exactement −0,01 reste admissible.
4. Modèle, labels et partitions inchangés, et baseline 640 compatible.
5. Faisabilité ONNX et **latence CPU ≤2× la baseline**, à vérifier ultérieurement sur la machine cible, avec prétraitement et mesure comparables.

Si les critères de performance ne passent pas : `NO_GO_896_KEEP_640`. S'ils passent : **`CANDIDATE_896_PENDING_TARGET_CPU_ONNX`**, sans changement de la résolution de démonstration. Le critère 5 reste `NOT_VERIFIED_IN_THIS_MISSION` ; aucun gain GPU ne peut l'acquitter. Le comparateur n'exporte pas ONNX et n'effectue aucune inférence CPU. **La résolution 640 reste active tant que toutes les conditions et la validation humaine ne sont pas réunies.**

## 7. Kaggle : préparation et cellules exactes

### Fichiers à joindre sans reconstruire le dataset

1. Réutiliser le Dataset privé B2 déjà créé, avec ses sous-dossiers `images/val` et `labels/val`, ou une autre copie existante strictement identique. Aucune image n'est incluse dans les nouveaux outils E4.
2. Attacher le checkpoint B2 existant et conforme au SHA, nommé `best.pt` ou `B2_best.pt`.
3. Importer `reports/experiments/E4_resolution/E4_kaggle_toolkit.zip` comme petit Dataset privé d'outils, puis l'attacher. Il contient seulement les deux nouveaux scripts, le helper réutilisé, le manifeste validation et `e4_protocol.json`.
4. Choisir GPU device=0. Ne pas attacher de données de test au notebook. Si plusieurs inputs val ou B2 identiques sont présents, les cellules s'arrêtent pour qu'une seule source soit retenue explicitement.

Si nécessaire dans Kaggle uniquement : `%pip install --no-deps ultralytics==8.4.211`, à condition que le runtime GPU possède déjà ses dépendances. Aucune installation Torch/CUDA n'est faite sur Windows. Aucun accès Kaggle n'est configuré ou présumé ici.

**Cellules prêtes à copier : [kaggle_cells.py](kaggle_cells.py)**, trois blocs `# %%` : découverte et intégrité, validations après `HUMAN_APPROVED=True`, puis comparaison des résultats réels. Le bloc d'exécution laisse volontairement `HUMAN_APPROVED=False`. Les cellules ne sont pas exécutées pendant la préparation.

Les commandes appelées sont exactement :

```python
# Variables TOOLS, DATA, WEIGHTS, RUNS et BATCH définies dans les cellules.
# UNIQUEMENT après validation humaine :
subprocess.run([sys.executable, str(TOOLS / 'e4_validate.py'),
    '--toolkit', str(TOOLS), '--root', str(DATA), '--checkpoint', str(WEIGHTS),
    '--output', str(RUNS), '--batch', str(BATCH), '--approved'], check=True)

subprocess.run([sys.executable, str(TOOLS / 'e4_compare.py'),
    '--run640', str(RUNS / 'E4_B2_640/e4_metrics.json'),
    '--run896', str(RUNS / 'E4_B2_896/e4_metrics.json'),
    '--output', '/kaggle/working/roadguard_E4_comparison'], check=True)
```

Le fichier de cellules conserve en plus stdout/stderr dans `/kaggle/working/E4_console.log`. Télécharger ce log, **tous** les dossiers natifs et la comparaison. Les scripts refusent tout écrasement de sorties antérieures. Une comparaison après téléchargement peut également être exécutée localement, sans Torch, avec `python -m src.analysis.e4_compare` et les mêmes arguments pointant vers les deux reçus téléchargés.

## 8. Vérification locale, sans évaluer le modèle

Depuis la racine Windows du dépôt :

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v

.\.venv\Scripts\python.exe -m src.analysis.e4_validate `
  --toolkit reports/experiments/E4_resolution/kaggle_toolkit `
  --root data/processed/roadguard_v1 `
  --checkpoint artifacts/roadguard_B2_fulltrain_artifacts/weights/best.pt `
  --verify-only
```

`inspection.json` conserve les valeurs des courbes, les empreintes des ressources et les contrôles réalisés. Les versions Torch/CUDA/Kaggle futures seront enregistrées lors des validations, pas inventées dans ce fichier. Le code existant d'audit, préparation, diagnostic et les rapports scientifiques antérieurs restent inchangés.

## 9. Limites et références

Une seule exécution appariée ne mesure pas la variabilité multi-seed ni celle de la latence selon le matériel, le cache et la charge GPU. `(896/640)²=1,96` est un rapport de nombres de pixels, pas une prédiction de latence ou mémoire. Le seuil max_det=300 et ses éventuels avertissements doivent être conservés, sans réglage postérieur sur les tests. Les ambiguïtés d'annotation du protocole à quatre classes restent présentes.

E4 reste exclusivement une étude sur validation ID déjà utilisée pour sélectionner B2. Ni la résolution 896, ni un gain ID ne rétablissent un test Czech aveugle ou ne valident la robustesse OOD. Aucun résultat E4 n'est disponible à ce stade et aucun déploiement autonome n'est autorisé.

API vérifiée dans les sources officielles épinglées : [validateur 8.4.211](https://github.com/ultralytics/ultralytics/blob/v8.4.211/ultralytics/engine/validator.py), [validation détection](https://github.com/ultralytics/ultralytics/blob/v8.4.211/ultralytics/models/yolo/detect/val.py), [métriques](https://github.com/ultralytics/ultralytics/blob/v8.4.211/ultralytics/utils/metrics.py). Cette inspection de l'API ne remplace pas un test d'exécution GPU, encore non effectué.
