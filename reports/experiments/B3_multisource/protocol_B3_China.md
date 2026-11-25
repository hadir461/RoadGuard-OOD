# B3 China sans Repair : protocole et préparation contrôlée

**Dataset prêt ; entraînement NON autorisé.** B2 reste le modèle de démonstration. Aucun téléchargement, entraînement, inférence ou lancement Kaggle.

Candidat : `C:\Users\PC\Documents\ING5\projet dp_mlops\RoadGuard-OOD\data\processed\roadguard_b3_china_no_repair_v1`. YAML relatif `data.yaml`, quatre classes D00=0, D10=1, D20=2, D40=3.
Toutes les images chinoises contenant Repair sont exclues EN ENTIER avant conversion. Ni renommage de Repair, ni négatifs artificiels, ni suppression silencieuse de ses boîtes dans une image mixte.
Source : 1977 images ; exclues : 223 (180 mixed, 43 Repair-only), avec 277 Repair et 727 objets cibles perdus ; retenues : 1754.

| Classe | B2 train inchangé | China filtré | Train B3 |
| --- | ---: | ---: | ---: |
| D00 | 4535 | 2394 | 6929 |
| D10 | 3209 | 934 | 4143 |
| D20 | 6579 | 488 | 7067 |
| D40 | 4322 | 107 | 4429 |

Train : **14427 images**, dont 12673 India/Japan inchangées ; validation : **1583** inchangées. Aucune donnée test/Czech. Aucune nouvelle image chinoise sans cible. Les négatifs ID historiques sont conservés.
Les images et labels ID sont des copies indépendantes identiques SHA-256 ; aucun lien, réencodage, nouveau split ou nouvelle conversion ID. Les images chinoises sont copiées depuis les entrées train du ZIP ; seuls leurs XML retenus sont convertis avec les fonctions existantes, sans +1 ni clipping.

## Anti-fuite et groupes

```json
{
  "ID_reference_images": 18212,
  "Czech_used": false,
  "hamming_threshold": 4,
  "exact_groups_involving_retained_China": 0,
  "protected_ID_component_overlaps": 0,
  "China_ID_near_pairs": 0,
  "China_pairs_before_Repair_filter": 481,
  "retained_China_direct_pairs": 429,
  "retained_China_groups": 1468,
  "retained_non_singleton_groups": 141,
  "retained_images_in_non_singleton_groups": 427,
  "largest_retained_China_group": 15,
  "policy": "full original components preserved, including excluded Repair bridges; no automatic perceptual deletion",
  "limitation": "No detected overlap under SHA/dHash protocol; not a guarantee of total scene independence"
}
```
Les composantes originales incluent les images Repair exclues servant de ponts. Le filtrage ne crée pas artificiellement une indépendance des groupes restants. Les similarités internes ne sont pas une preuve de duplication réelle et ne déclenchent aucune suppression supplémentaire. ID val/test protégés ; Czech exclu de l'index et de la sélection.

## Initialisation : blocage

```json
{
  "configured_name": "yolo11n.pt",
  "binary_identity_verified": false,
  "initial_sha256": null,
  "training_blocked": true,
  "status": "asset_origin_identified_but_original_binary_and_SHA_unverified",
  "final_B2_is_not_initialization": true,
  "notebook": "C:\\Users\\PC\\Downloads\\roadguard-ood-b2.ipynb",
  "notebook_sha256": "7136da9fa7277045d28132d3c3b138d716cf07588858a4e37c9addd3d6dc3284",
  "observed_asset_urls": [
    "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11n.pt"
  ],
  "note": "An asset URL/model name does not establish the SHA of the original B2 initialization."
}
```
Le notebook B2 sauvegardé mentionne un téléchargement de l'asset v8.4.0, pas un SHA de l'initialisation. Le hash imprimé/calculé pour best.pt concerne un modèle entraîné. Il ne doit jamais être utilisé comme preuve du poids préentraîné initial. Retrouver le fichier/cache d'origine et sa provenance, ou faire valider explicitement l'écart de traçabilité avant tout B3. Aucun téléchargement réalisé.

## Protocole futur figé, sans exécution

YOLO11n préentraîné depuis l'initialisation B2 vérifiée, 50 époques, imgsz=640, seed=42. Tous les hyperparamètres scalaires de B2 sont conservés dans b3_train_args.json ; seuls data/project/name et le retrait de save_dir dérivé changent. AdamW, lr0=0.001, batch=16, patience=10, hsv_v=0.40, Ultralytics 8.4.211, resume=False.
Sélection sur les 1583 images de validation India/Japan uniquement, même évaluateur/prétraitement/precision que la baseline B2. Test ID historique inchangé et non utilisé pour choisir B3. Czech exclu de la sélection. L'ajout de données ne garantit pas une meilleure OOD ; à 50 époques, il augmente aussi le nombre de mises à jour.

## Volumes et GPU

Fichiers candidat : 1212525723 octets. ZIP non créé : estimation [1091273150, 1217525723] octets, intervalle indicatif fondé sur des images déjà compressées ; pas une taille ZIP mesurée. Le package futur réutilisera ce seul candidat, sans reconstruire ID.
Coût extrapolé depuis B2 : 6170.9 s pour 50 époques à environnement comparable. Ce n'est pas un benchmark B3 ; I/O, densité d'objets, GPU, quota et délai réel restent à confirmer. Aucun besoin de changer d'architecture ou de résolution n'est établi.

## Preuves et reproduction

dataset_summary_B3.json : statistiques, géométrie par classe, contrôles et SHA. manifest_B3.csv / manifest.csv : une ligne par image, chemins relatifs, groupes, dimensions, classes et SHA. excluded_Repair_B3.csv : les 223 exclusions et les objets cibles perdus. groups_China_B3.csv conserve les membres exclus ; box_statistics_China_B3.csv contient les quantiles et seuils descriptifs.
La petite aire descriptive à 640 suit round(w*h*640²,6)<32², pas AP_small COCO. L'agrandissement 512→640 ne crée pas de détail photographique. Les limites d'annotation des quatre classes et de dHash persistent. Aucun runtime Ultralytics n'a été installé ou exécuté sous Windows.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m src.data.build_b3_china --validate-only
```

**GO pour disposer d'un candidat préparé ; NO-GO pour l'entraînement tant que l'identité de l'initialisation et l'approbation humaine ne sont pas levées.** Aucun changement de B2 ni déploiement autonome autorisé.
