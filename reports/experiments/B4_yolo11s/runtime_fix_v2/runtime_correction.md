# B4 YOLO11s — correction du runtime Kaggle, version 2

## État et cause racine

Préparation locale uniquement. Aucun entraînement B4, aucune nouvelle inférence,
aucune publication Kaggle n'ont été effectués pendant cette correction.
Le test distant décrit ci-dessous reste obligatoire avant toute autorisation GPU.

Selon l'observation Kaggle fournie par Hadir, le service a décompressé le `.zip`
téléversé : les membres étaient présents sous `b4_snapshot_<id>/`, mais le fichier
`.zip` demandé par le runtime n'existait plus. Le HTTP 404 était donc cohérent.
L'ancien code confondait téléversement accepté et archive récupérable à l'identique.
Le blocage GPU était correct ; il ne faut pas le contourner.

L'ancien toolkit et son ZIP sont conservés, SHA-256 du ZIP :
`15ae30d0fc887abe5f638315da1165a53393a4cc64d4044150c1528899dfc70e`.

## Correctifs et parcours des fichiers

`src/analysis/b4_runtime.py` conserve la préparation des données et le protocole
scientifique. Le transport est isolé dans `src/analysis/b4_backup.py`, utilisable
aussi par le toolkit autonome, sans import de Torch ou du client Kaggle.

1. `snapshot()` crée des octets ZIP sous un nom unique `b4_snapshot_<id>.rgckpt`.
   Le reçu interne décrit exactement les membres et leurs SHA-256. Le reçu externe
   ajoute le nom, le SHA-256 global et la version Kaggle attendue.
2. `KaggleBackup.publish()` confirme `private=True` et la version courante prête,
   crée une nouvelle version avec `convert_to_csv=False`, `delete_old_versions=False`,
   puis attend sa disponibilité. Un autre écrivain concurrent bloque le processus.
3. `fetch()` consulte la liste de **cette version** et exige le nom exact de
   l'archive et du reçu. Il télécharge les deux, compare le reçu, le SHA global,
   la signature `PK`, le CRC, la liste exacte des membres, le reçu interne et
   toutes les empreintes internes. Chemins dangereux, liens et doublons de noms
   sont refusés. Une archive décompressée ou absente provoque un arrêt explicite.
4. `restore_snapshot()` refait ces vérifications et extrait dans un dossier nouveau.
   Aucun ancien dossier de run n'est réutilisé ou effacé.

**Une extension opaque ne prouve pas que Kaggle conservera le fichier.** Le test
réel à deux versions doit le démontrer dans la session actuelle. Un succès simulé
local ne remplace pas cette preuve.

Le SDK Kaggle 2.2.5 accepte `owner/slug/N` pour lister et télécharger une version
précise. Ce n'est pas le chemin Web `owner/slug/versions/N`. Le statut est demandé
avec `dataset_status(..., format="json")` pour obtenir le numéro de version.
`unzip=True` dans le téléchargement retire uniquement une éventuelle compression
supplémentaire du serveur (`nom.rgckpt.zip`), selon le code de ce SDK ; le fichier
logique `.rgckpt` doit toujours exister et ses octets doivent être identiques.

### Historique et reprise

La dernière version ne contient pas nécessairement les fichiers précédents.
`require_fresh()` parcourt **toutes les versions de 1 à N**, sans suppression.
Un checkpoint `.pt`, un reçu de démarrage/entraînement, une archive non classée
ou un historique inaccessible empêche un nouveau départ à zéro.
Les anciens reçus `preflight` et les sondes `transport_probe` sans poids sont
acceptés ; une sonde n'est jamais présentée comme un entraînement.

Le test réel publie deux sondes différentes puis télécharge et restaure la
première depuis sa version historique, après la seconde publication. Le train
exige le fichier `transport_proof.json`, son identité de protocole/code et une
nouvelle relecture distante des deux sondes avant de continuer.

Une reprise exige le reçu exact et l'archive d'une version identifiée, un état
`running` ou `interrupted`, puis une comparaison avec les octets distants.
Le chargement CPU du checkpoint vérifie : optimiseur présent, époque non négative,
budget d'époques restant, version 8.4.211, échelle `s`, quatre classes dans l'ordre
attendu, nom B4 et paramètres scientifiques B2 inchangés. `best.pt` ne sert pas
de nouvelle initialisation pour contourner une reprise.

### Répertoire effectif et callbacks

Dans Ultralytics 8.4.211, `get_save_dir()` appelle `increment_path()` si `save_dir`
n'est pas explicitement renseigné. Créer le dossier avant `model.train()` avec
seulement `project/name` et `exist_ok=False` exposait donc au dossier suffixé.

Le correctif fournit **un `save_dir` absolu explicite**, conserve `exist_ok=False`,
réserve exclusivement le nouveau dossier et y écrit un jeton propre à la session.
Il vérifie `get_save_dir()` avant l'appel d'entraînement. Le callback
`on_pretrain_routine_start` vérifie le jeton, `trainer.save_dir`, `args.save_dir`,
`wdir`, `last` et `best`, avant le chargement des données/configuration du modèle
dans le trainer. Son constructeur a déjà sélectionné le périphérique et écrit
`args.yaml` : ce garde-fou précède les calculs d'entraînement, pas tout accès CUDA.

Le callback `on_model_save` utilise le dossier **effectif** validé du trainer.
Le callback d'époque conserve batch=16 et désactive la réduction automatique après
OOM de cette version ; un OOM impose un arrêt, pas une expérience différente.

### Checkpoints complets et espace disque

Chaque sauvegarde d'entraînement exige `weights/last.pt`, `results.csv`,
`args.yaml`, `status.json`, le protocole et la provenance du pretrained.
`best.pt` est inclus dès qu'il existe ; les autres preuves et figures du run
sont également conservées. Le dernier checkpoint est chargé sur CPU et contrôlé
avant publication ; aucun fichier synthétique ne remplace ce contrôle en production.

`save_period=1` fournit aussi `epoch<index>.pt`. Le callback vérifie son égalité
avec le `last.pt` complet avant publication. Les checkpoints périodiques restent
locaux ; ils ne sont pas tous réemballés à chaque époque.

Ultralytics retire l'optimiseur de ses `last.pt` et `best.pt` à la fin du run.
Pour l'archive terminale, le dernier checkpoint périodique complet est enregistré
sous `weights/last.pt`, et le `last.pt` natif final est préservé sous
`weights/last_inference.pt`. Le reçu documente cette source. Les fichiers natifs
ne sont pas modifiés. Un état terminal n'autorise pas à prolonger les 50 époques,
même si le checkpoint complet conserve l'optimiseur.

Le transport conserve un seul snapshot local confirmé et, en cas d'échec, un
snapshot en attente avec reçu. Les copies temporaires de staging/relecture sont
nettoyées ; les checkpoints locaux ne sont jamais supprimés. Un second essai avec
une archive en attente est bloqué. Un contrôle d'espace réserve le coût de trois
copies temporaires plus 256 Mio. Les poids périodiques, l'historique distant et
les transferts restent à budgéter : 50 publications peuvent coûter plusieurs Go
et du temps réseau. Les 16,93 Go libres indiqués par l'utilisateur ne sont pas
une mesure de la session actuelle. Ne pas activer plusieurs notebooks écrivains.

## Nouveau toolkit et mise à jour Kaggle

Archive à téléverser :
`reports/experiments/B4_yolo11s/runtime_fix_v2/B4_yolo11s_toolkit_v2.zip`.
Taille : **2 108 902 octets**. SHA-256 :
`7834aed7b9341f8b3d84e5ac1ceb5443465dfafbd8fc82edb45005aff9c77d83`.

Protocole :
`de6bd280fc03bb0a18c10e803d40d3518759337c801304fff64f6dd4b2bea8d2`.
L'inventaire intégral des **11 fichiers** est dans `toolkit_inventory.json`.
Le ZIP contient seulement scripts et métadonnées, aucune image et aucun poids.
Il a été relu : CRC, unicité des chemins, SHA de chaque membre, égalité aux
sources livrées, syntaxe Python et import autonome sans Torch/Kaggle.

1. Ouvrir le Dataset **privé** `hadirfelli/b4-yolo11s-toolkit`, puis **New Version**.
2. Téléverser ce nouveau ZIP. Conserver le Dataset privé ; ne pas modifier ou
   supprimer le Dataset distinct de sauvegarde. Les fichiers locaux ne sont pas
   synchronisés automatiquement avec Kaggle.
3. Attendre que la nouvelle version soit prête, puis actualiser l'input du Notebook
   vers cette version. Kaggle peut extraire ce ZIP de toolkit : c'est voulu ici.
4. Redémarrer le kernel pour éliminer l'ancien module importé. La cellule 2 refuse
   un module en cache et recherche le **nouveau SHA du protocole**, sans supposer
   un nom de montage. Garder un seul package de données B2 ou B3 attaché.
5. Attacher le `yolo11s.pt` officiel déjà vérifié, Internet et le secret API requis.
   Le téléchargement optionnel des anciennes cellules reste désactivé.

Les cellules exactes sont dans **`kaggle_cells_v2.py`**, sections `# %%` :

| Cellule | Action | Entraînement |
|---|---|---|
| 1 | Versions Kaggle 2.2.5 et Ultralytics 8.4.211, installation seulement dans Kaggle si nécessaire | Non |
| 2 | Inputs réels, nouveau toolkit, tous ses SHA | Non |
| 3 | Pretrained SHA, `prepare_inputs()`, 12 673 train / 1 583 val, labels/SHA/groupes/test ID, résolution du vrai `get_save_dir()` | Non |
| 4 | Vrai `KaggleBackup`, Dataset privé, deux versions de sonde, SHA/ZIP/restauration de l'ancienne, preuve JSON | Non |
| 5 | Train neuf, uniquement après validation humaine ; drapeau `False` livré | Désactivé |
| 6 | Alternative de reprise, version/reçu explicites ; drapeau `False` livré | Désactivé |

La cellule 3 sélectionne les lignes historiques B2 depuis le manifeste B2/B3,
jamais les lignes China. Elle vérifie les 28 512 assets image/label, les classes,
les groupes et empreintes protégés du test ID ; elle ne reconstruit pas le dataset.
Cette correction a réconcilié localement les métadonnées historiques, sans refaire
l'audit complet des images. **Son exécution réelle dans Kaggle reste à effectuer.**

### Fallback si `.rgckpt` est encore décompressé

Arrêt sans GPU. Conserver la version de sonde et ses preuves, ne pas désactiver
les contrôles et ne pas essayer plusieurs entraînements. Le fallback à préparer
serait une publication de fichiers individuels (`last.pt`, `best.pt` disponible,
CSV, YAML, statut et provenance), avec un manifeste SHA-256 externe et un numéro
de version fixé. La relecture doit télécharger chaque nom exact, vérifier tous
les SHA, reconstruire un nouveau dossier local et contrôler la reprise CPU depuis
`last.pt`. Les fichiers `.pt` ne doivent pas être emballés dans un ZIP d'upload.
Il faut également tester réellement leur conservation par Kaggle : si le service
transforme aussi ces binaires, le transport reste **NO-GO** jusqu'à une solution
vérifiée. Ce fallback est une proposition, pas un backend prétendument validé.

## Tests, preuves et limites

Les 12 scénarios B4 initiaux sont conservés, avec un faux SDK désormais conscient
des versions. Les nouveaux tests couvrent transport opaque, SHA/signature/CRC,
membres/reçus incohérents, auto-extraction, refus d'upload, conservation locale,
historique ancien, manque d'espace, preuve périmée, chemins du trainer, optimiseur,
classes et budget de reprise. Les tests utilisent explicitement des données
synthétiques et des mocks ; ils ne valident pas le comportement réel du serveur.

Le test de chemin exécute uniquement l'AST de la fonction officielle `get_save_dir`
archivée et vérifiée par SHA, sans importer Torch. Un `increment_path` simulé
reproduit le risque ; la cellule 3 vérifie ensuite le vrai comportement installé.

Sources consultées et archivées, sans installer ces bibliothèques localement :

- [Code cfg Ultralytics 8.4.211](https://github.com/ultralytics/ultralytics/blob/v8.4.211/ultralytics/cfg/__init__.py)
- [Trainer Ultralytics 8.4.211](https://github.com/ultralytics/ultralytics/blob/v8.4.211/ultralytics/engine/trainer.py)
- [SDK Kaggle 2.2.5 sur PyPI](https://pypi.org/project/kaggle/2.2.5/)

`ultralytics_source_provenance.json` et `api_source_provenance.json` contiennent
les URL et SHA des sources exactes inspectées. `before_sha256.json` et
`preservation_check.json` vérifient les fichiers protégés, dont l'ancien toolkit,
les artefacts B2/B3, le frontend, l'API et le code MLflow. Ces inventaires ne
prétendent pas re-hasher toutes les images brutes ou la base SQLite MLflow.

Validation complète finale : **259 tests réussis en 80,205 s, zéro échec et zéro
erreur**, sous `.venv`, Python 3.13.13. Les 243 tests précédents sont complétés
par 16 nouveaux scénarios. Voir `tests_full.txt` et `validation.json`.
Les tests préexistants peuvent exercer l'ONNX B2 déjà installé ; aucune nouvelle
inférence expérimentale B4 n'a été exécutée et aucun modèle n'a été entraîné.

## Vérification PowerShell

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
Get-FileHash -Algorithm SHA256 .\reports\experiments\B4_yolo11s\runtime_fix_v2\B4_yolo11s_toolkit_v2.zip
Get-Content .\reports\experiments\B4_yolo11s\runtime_fix_v2\toolkit_inventory.json
Get-Content .\reports\experiments\B4_yolo11s\runtime_fix_v2\kaggle_cells_v2.py
git diff --stat
git status --short
```

Pour reproduire le builder sans écraser cette livraison, utiliser une destination
nouvelle, par exemple `--output reports/experiments/B4_yolo11s/runtime_reproduction` :
`python -m src.analysis.b4_prepare --runtime-fix --output <nouveau_dossier>`.
Le builder réutilise les références historiques authentifiées ; il ne reconstruit
ni les images ni les partitions. Aucun changement scientifique : batch=16,
epochs=50, seed=42, imgsz=640, YOLO11s officiel au SHA imposé. Les modifications
opérationnelles sont décrites dans `protocol.json`.

**Décision actuelle : prêt pour le preflight Kaggle, entraînement non autorisé.**
La suite dépend de la réussite réelle des cellules 1–4 et de la validation humaine.
