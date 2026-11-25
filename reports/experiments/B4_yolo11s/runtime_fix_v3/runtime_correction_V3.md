# B4 YOLO11s — correctif V3, interface Kaggle 2.2.5

## Conclusion et cause racine

**Correctif préparé et testé localement ; aucun upload ni entraînement exécuté.**
Le runtime d'entraînement, ses callbacks, les données et tous les arguments
scientifiques sont identiques à V2. Aucune V4 n'a été créée.

Le notebook réel accepte `dataset_status(dataset) -> str`, sans `format`, et
`dataset_download_file(...)`, sans `unzip`. V2 utilisait ces deux mots-clés
supplémentaires. Les sources archivées et les mocks V2 ne reproduisaient donc pas
l'interface installée dans le notebook. Leur succès ne démontrait pas cette
compatibilité. Les signatures réellement observées par Hadir sont prioritaires.

La commande CLI `kaggle datasets status <dataset> --format json` a été validée
dans le notebook par Hadir : statut `ready`, version 2. Il s'agit d'une observation
fournie par l'utilisateur, **pas d'une vérification distante faite depuis ce PC**.
La nouvelle cellule de lecture seule redemandera ces valeurs au service.

## Corrections limitées à l'interface

`src/analysis/b4_backup.py` :

- `KaggleStatusCLI` résout un exécutable Kaggle installé en chemin absolu.
  `subprocess.run()` reçoit une liste, `shell=False`, `check=True`, un timeout de
  60 secondes et capture la sortie UTF-8. Aucun secret n'est ajouté aux arguments.
- Le parseur exige du JSON complet, sans clés dupliquées ni nombres non finis,
  un statut texte et une version **entière strictement positive**. Un booléen,
  une chaîne numérique ou un champ manquant sont refusés.
- `ready_version()` n'autorise la suite que pour `status == "ready"` et, lorsque
  demandé, la version exacte `expected`. Un numéro inférieur ou un statut en cours
  peuvent être attendus pendant au plus 36 interrogations espacées de 5 secondes.
  Un numéro supérieur indique un écrivain concurrent et bloque immédiatement.
  JSON invalide, erreur CLI ou timeout bloquent sans fabriquer de numéro.
- `download()` n'envoie plus `unzip`. Si le SDK écrit seulement une compression
  supplémentaire `<nom-demandé>.zip`, le runtime exige un ZIP sans lien, à membre
  unique portant exactement le nom demandé, et un CRC valide. Il décompresse ce
  seul niveau. Le ZIP **interne** `.rgckpt` reste opaque et est vérifié par `fetch()`.
- Les références historiques restent `owner/dataset/N`, avec `N` entier positif.
  Toute erreur d'une version historique est propagée ; aucun repli vers la dernière
  version. Une pagination cyclique est maintenant refusée.
- `api_contract()` lie les arguments aux signatures installées avec
  `inspect.signature(...).bind(...)`, sans requête. Toute incompatibilité détectée
  bloque la construction du gestionnaire avant publication.

### Inventaire exhaustif des appels Kaggle du runtime

| Appel | Arguments effectivement envoyés | Contrôle |
|---|---|---|
| `KaggleApi.authenticate()` | Aucun | Authentification existante, inchangée |
| CLI `datasets status` | Dataset, `--format json` | Exécutable absolu, code retour, timeout, JSON strict |
| `dataset_list` | `mine=True`, `search=<slug>` | Liaison de signature ; référence exacte et confidentialité `True` |
| `dataset_list_files` | `owner/dataset/N`, `page_token`, `page_size=100` | Liaison de signature ; pagination complète et version explicite |
| `dataset_download_file` | `owner/dataset/N`, nom, `path`, `quiet=True`, `force=True` | Liaison de signature ; aucun `unzip` ; fichier exact puis SHA/ZIP |
| `dataset_create_version` | Dossier, `version_notes`, `quiet=True`, `convert_to_csv=False`, `delete_old_versions=False` | Liaison de signature ; observation CLI de la nouvelle version, puis relecture |

`dataset_status()` Python, `dataset_view()` et `dataset_list_versions()` ne sont
pas appelés. Les signatures observées sont affichées et enregistrées dans l'audit
Kaggle de lecture seule. La [documentation officielle des datasets Kaggle](https://github.com/Kaggle/kaggle-cli/blob/main/docs/datasets.md)
décrit la référence `owner/dataset/version-number` pour les lectures historiques.
Cette documentation courante ne prouve pas à elle seule la conformité du notebook :
la restauration réelle de l'ancienne version reste obligatoire.

Le numéro `before + 1` utilisé lors d'une publication est une **attente**, jamais
une preuve locale : `ready_version(expected=...)` doit observer exactement cette
version distante avant de lister/télécharger ses fichiers et de confirmer le reçu.

## Protections V2 conservées

- `.rgckpt`, SHA-256 global, signature ZIP, CRC, liste exacte des membres et SHA
  internes ; nom distant et reçu externe exacts ; absence ou transformation = arrêt.
- Confidentialité vérifiée avant chaque publication ; aucune suppression de version.
- `require_fresh()` inspecte les versions 1 à N et leurs reçus. Le test historique
  `.zip` décompressé avec reçu `preflight` sans checkpoint est accepté et préservé.
  Un vrai checkpoint ou un état d'entraînement ancien interdit le départ à zéro,
  même si la dernière version ne contient qu'une sonde.
- Preuve `transport_proof.json` attachée aux empreintes du protocole et du code,
  avec relecture des deux versions ; aucun succès HTTP n'autorise seul le GPU.
- `last.pt` complet, contrôle de l'optimiseur/architecture/classes/époque, conservation
  du checkpoint périodique brut avant stripping final, chemins réservés et contrôlés,
  batch 16 sans réduction automatique, archives temporaires bornées.

Ces contrôles de checkpoint seront exercés sur les vrais poids produits par un
éventuel entraînement autorisé. Aucun checkpoint B4 entraîné n'existe à valider ici.

## Tests réellement exécutés

- Suite complète : **273 tests réussis, zéro échec, zéro erreur**, 115,039 secondes,
  Python 3.13.13 dans `.venv`. Journal : `tests_full.txt`.
- Tests B4 ciblés : **42 réussis**, dont **14 nouveaux scénarios V3**.
- Tests embarqués exécutés depuis le toolkit autonome : **14 réussis**.
- ZIP : **12 fichiers**, chemins uniques, CRC et SHA de chaque membre conformes.
  Syntaxe des scripts et des cellules vérifiée.

Les mocks reproduisent les signatures sans `format`/`unzip` et ne fournissent pas
`dataset_view` ou `dataset_list_versions`. Ils couvrent statut prêt/non prêt,
JSON incorrect, version manquante/non entière/inattendue, échec CLI, timeout,
pagination, lecture historique, fichier absent, archive corrompue, SHA incorrect,
compression de téléchargement et checkpoint historique empêchant un nouveau run.
Ces tests ne font aucune requête Kaggle ; les tests API/ONNX déjà présents dans la
suite restent inchangés. Aucun nouvel entraînement ou diagnostic B4 n'est exécuté.

`before_sha256.json` et `preservation_check.json` contrôlent **140 fichiers** :
la livraison V2, les artefacts B2/B3, le frontend, l'API et les sources MLflow
contrôlés sont préservés. Ce contrôle ne prétend pas re-hasher tout le dataset.

## Livraison et remplacement du toolkit privé

ZIP unique V3 :
`reports/experiments/B4_yolo11s/runtime_fix_v3/B4_yolo11s_toolkit_v3.zip`.

Taille : **2 114 143 octets**. SHA-256 :
`2130fa1782b837fd32978b84faa76c3b0c1f69b787fcc9150120deb27103f17c`.

SHA du protocole V3 :
`c5dd6dca265b1f038d1e0dbab6004ed5640d54c9a733fa551597c84d06e3bcdb`.

`toolkit_inventory.json` fournit toutes les empreintes, dont le ZIP V2 conservé.
Le ZIP V3 contient scripts, métadonnées et tests ; aucune image, aucun poids,
aucun secret. Les fichiers scientifiques V2 ont été copiés à l'identique.

1. Dans **`hadirfelli/b4-yolo11s-toolkit`**, créer une **nouvelle version privée**
   contenant ce ZIP V3. Ne pas créer un nouveau Dataset ni supprimer les versions
   précédentes. Ne pas confondre ce Dataset avec celui de sauvegarde.
2. Attendre le statut prêt. Actualiser l'input du notebook vers cette nouvelle
   version puis **redémarrer le kernel**. Les fichiers locaux ne se synchronisent
   pas automatiquement ; aucun upload depuis le PC n'a été effectué par Codex.
3. Le ZIP de toolkit peut être extrait par Kaggle : c'est voulu. La cellule 1
   recherche son `protocol.json` par le SHA V3 et refuse les modules déjà en cache.
4. Conserver un seul package B2 ou B3 train/val existant attaché et les poids
   officiels `yolo11s.pt`, SHA
   `85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5`.

### Cellules exactes, dans `kaggle_cells_v3.py`

| Cellule | Opération | Écriture distante |
|---|---|---|
| 1 | Environnement, toolkit V3 et SHA ; 14 tests synthétiques embarqués | Non |
| 2 | CLI réelle, confidentialité, signatures, versions 1 à N, reçus et `require_fresh()` | Non |
| 3 | **Une seule tentative** de `transport_probe` : deux petites versions successives | Oui, deux sondes uniquement |
| 4 | Télécharger/restaurer explicitement la première depuis son numéro historique | Non |
| 5 | Revérifier `transport_proof.json` et relire les deux versions | Non |
| 6 | `prepare_inputs()` sur les vrais inputs, SHA/labels/groupes/classes et vrai `get_save_dir()` | Non |
| 7 | Entraînement final avec `B4_GO=False` livré | **Désactivé**, GO humain obligatoire |

La cellule 3 réutilise un chemin fixe dans la session ; une seconde exécution
est refusée même après un échec partiel. Garder les preuves avant toute nouvelle
tentative. Le probe lui-même restaure déjà les deux sondes ; la cellule 4 rend
explicite et inspectable la récupération de la première après la seconde.

La cellule 6 exige 12 673 images train India/Japan, 1 583 images val, 28 512
assets image/label vérifiés, mêmes manifestes/classes et poids officiels. Elle
sélectionne les références B2 existantes sans China ni test ; elle ne crée pas de
split et ne copie pas de dataset. AdamW, lr0=0,001, imgsz=640, batch=16,
50 époques maximum et seed=42 restent figés.

**À faire sur Kaggle : cellules 1–6, puis arrêt pour GO explicite.** Aucun de ces
résultats distants ne doit être annoncé comme validé avant leur exécution réelle.
Si le service transforme encore `.rgckpt`, conserver l'arrêt et appliquer l'analyse
du fallback déjà documentée en V2 ; aucun contrôle ne doit être contourné.

## Fichiers et reproduction PowerShell

Modifiés : `src/analysis/b4_backup.py`, `src/analysis/b4_prepare.py`,
`tests/test_b4_yolo11s.py`, `tests/test_b4_runtime_fix.py`.
Créés : `tests/test_b4_kaggle_v3.py` et la livraison `runtime_fix_v3/`.
`src/analysis/b4_runtime.py` reste identique à V2.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
Get-FileHash -Algorithm SHA256 .\reports\experiments\B4_yolo11s\runtime_fix_v3\B4_yolo11s_toolkit_v3.zip
Get-Content .\reports\experiments\B4_yolo11s\runtime_fix_v3\toolkit_inventory.json
Get-Content .\reports\experiments\B4_yolo11s\runtime_fix_v3\kaggle_cells_v3.py
```

Builder reproductible, **destination nouvelle obligatoire** :
`python -m src.analysis.b4_prepare --kaggle-v3 --output <nouveau_dossier>`.
Il vérifie la livraison V2 et refuse toute divergence du runtime scientifique.
Les cellules se copient depuis le fichier fourni ; aucune commande locale ne
publie de Dataset. Pas de commit/push, pas de changement du champion MLflow.
