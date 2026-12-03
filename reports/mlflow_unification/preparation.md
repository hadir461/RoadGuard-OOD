# Unification MLflow — préparation pour validation humaine

**Aucune migration réelle exécutée. L'expérience cible RoadGuard-OOD n'est pas créée.**
La préparation et ses contrôles ont utilisé le serveur local MLflow 3.18.0 en
lecture seule. Les copies/sauvegardes exécutées par les tests utilisent uniquement
des bases et fichiers synthétiques dans des dossiers temporaires indépendants.

## Inventaire réellement vérifié

| Variante | Expérience source | ID du run original | Époques | Points de métrique | Artefacts |
|---|---|---|---:|---:|---:|
| B0 | 1 · RoadGuard-OOD-YOLO11n | 63adb5f9dbe14ab5940822375791a1ad | 50 | 717 | 14 |
| B1 | 1 · RoadGuard-OOD-YOLO11n | ec8ec59292bd4811872dd64983f7ef1d | 50 | 717 | 13 |
| B2 | 1 · RoadGuard-OOD-YOLO11n | 35512ce34e7e47c9b997f623549c65c6 | 50 | 745 | 23 |
| B3 | 1 · RoadGuard-OOD-YOLO11n | 44110bdd30a1482fad588ea194db75e9 | 50 | 705 | 19 |
| B4 | 1 · RoadGuard-OOD-YOLO11n | 2739cf915a064ac081f55d19d8f62014 | 50 | 739 | 45 |
| B5-Control | 3 · RoadGuard-OOD-YOLO11s-B5-OOD | bf993e389d154fba95ab545b2356a146 | 50 | 677 | 6 |
| B5-DG | 3 · RoadGuard-OOD-YOLO11s-B5-OOD | 204289cd178847c8a1d0b141ca25b471 | 50 | 677 | 7 |

Total : **350 époques, 4 977 points et 127 fichiers d'artefacts**, représentant
**167 443 628 octets** (167,44 Mo décimaux). Tous les paramètres, tags, valeurs
instantanées et historiques des sept sources figurent dans `reviewed_plan.json`.
Chaque artefact a été téléchargé via l'API et haché. Les SHA déclarés des sept
checkpoints `best` correspondent à ceux des fichiers recensés. Aucun poids n'a
été désérialisé. Les cases `target_run_id` de `source_inventory.csv` sont vides :
aucun futur ID n'est inventé avant une copie autorisée.

L'expérience 2 `RoadGuard-OOD-YOLO11s` et son ancien B4 étaient déjà supprimés
logiquement avant cette mission. Leur état n'a pas été changé. Ils ne sont pas
comptés parmi les sept sources actives, mais leurs artefacts restent dans le
stockage complet à sauvegarder.

## Dépendance Registry protégée

`RoadGuard-OOD-Detector`, version 1, alias `champion`, pointe sur le B2 ORIGINAL
`35512ce34e7e47c9b997f623549c65c6` et sur :

```text
mlflow-artifacts:/1/35512ce34e7e47c9b997f623549c65c6/artifacts/onnx_model
```

Les octets de `onnx_model/model.onnx` ont le SHA attendu :

```text
741b6d5de32119a7b34110948e933671e186bfb89d1d3b3bb211dff0104cefc3
```

Le Registry complet, ses versions, tags, dates et alias sont capturés dans le
plan. Une lecture finale confirme son égalité avec cet instantané. Le parent B2
ne sera jamais remplacé par l'ID de la future copie. Aucun modèle n'est exporté,
chargé en inférence ou déployé dans cette mission.

## Hypothèses fixes identifiées et traitement

| Emplacement | Dépendance existante | Décision |
|---|---|---|
| `src/mlops/history.py` | `EXPERIMENT=RoadGuard-OOD-YOLO11n`, `MODEL_NAME`, SHA B2/PT et ONNX | Conservés comme références historiques |
| `src/mlops/tracking.py` | Import et vérification B0-B3, quatre runs filtrés, Registry parent B2 et alias champion | Inchangé ; l'unification n'appelle pas `register_b2` |
| `src/mlops/b4_history.py` | Source B4 dans l'expérience historique et recherche globale avec protection contre les doublons | Recherche adaptée pour distinguer une copie logique liée à l'original ; doublon étranger toujours refusé |
| `src/mlops/migrate_b4.py` | Ancienne procédure B4 avec suppression logique après copie et cinq runs dans la source commune | Inchangée ; ne pas l'utiliser pour cette nouvelle migration |
| `src/mlops/__main__.py` | Actions historiques et URLs du serveur local | Inchangé ; nouveau module CLI indépendant |
| `scripts/import_b5_mlflow.py` | Nom source B5, exactement deux runs, codes avec underscores, SHA et freeze Norway | Inchangé ; les codes historiques restent tels quels dans les copies |
| `docs/mlflow_step4.md` et tests historiques | Sources historiques, URLs et identité du champion | Préservés ; nouvelle procédure documentée séparément |
| Frontend et API | Liens aux anciens IDs, B2 ONNX local et contrat d'inférence | Aucun changement ni redirection automatique |

L'inspection des signatures MLflow 3.18.0 confirme l'absence de `move_run` et
l'absence de paramètre `experiment_id` dans `update_run`. Le nouveau module
copie via `create_run`, `log_batch`, `log_artifact` et les API publiques de lecture,
sans mise à jour SQL, renommage, suppression ou écriture dans le Registry.

## Convention et limites scientifiques

Les tags `roadguard.*` proposés sont documentés dans
[`docs/mlflow_unification.md`](../../docs/mlflow_unification.md). Ils distinguent
architecture, phase, pays d'entraînement, rôle, source et copie vérifiée.
Les informations expérimentales sont dérivées des paramètres existants ; les
phases et rôles constituent une convention d'organisation explicite. Les noms
et tags originaux sont conservés, y compris les codes `B5_Control` et `B5_DG`.

Les clés de métriques restent inchangées. Pas de métrique harmonisée ambiguë,
pas de moyenne ajoutée, pas de score manquant remplacé par zéro.

Norway DEV sélectionne B5-Control à 960 : les scores enregistrés sont
0.049864327292069535 pour Control et 0.04866435920411433 pour DG.
Sur Czech à 960, DG obtient 0.053111736580070915 contre 0.04590421349812628 pour
Control. Ces deux comparaisons ne sont pas fusionnées en un critère de promotion.
Czech a déjà été consulté antérieurement et B2 reste champion applicatif.
Les versions/résolutions/protocoles des anciennes expériences restent distincts.

Les associations de datasets/modèles non prises en charge ou une identité
utilisateur non reproductible via les API provoquent un arrêt, sans perte de
données. Aucun cas bloquant de ce type n'a été détecté dans ces sept sources.

## Sauvegarde et volume à prévoir, pas encore exécutés sur le projet

Le stockage complet contient **172 fichiers, 214 392 856 octets**. Le fichier
principal SQLite observé fait **3 117 056 octets** ; une sauvegarde SQLite en
ligne peut aussi inclure des transactions engagées dans le WAL.

Avant la première écriture autorisée : sauvegarde SQLite cohérente via
`Connection.backup()`, connexion source en lecture seule, contrôle SQLite,
copie indépendante de tous les artefacts et comparaison des SHA-256. Les IDs
de la base et les fichiers locaux doivent correspondre aux sources servies.
Le dossier de sauvegarde est neuf, hors Git, et jamais écrasé.
Une écriture concurrente ou un fichier modifié invalide la procédure avant toute
création cible. Les copies terminées sont vérifiées sans nouvelle écriture.

L'accroissement permanent sera d'environ **385 Mo** pour une sauvegarde brute
et les sept copies, hors léger accroissement SQLite. Les caches temporaires de
vérification augmentent le pic : prévoir **au moins 2 Go libres**. Aucun espace
supplémentaire de ce volume n'a été alloué durablement pendant cette préparation.
Les téléchargements de vérification étaient temporaires ; seules les preuves
JSON/CSV/Markdown sont conservées, sans sauvegarde réelle ni copie de run créée.

Retour arrière : revenir aux expériences/IDs originaux, sans supprimer les copies
ni restaurer par-dessus la base active. Le Registry et l'application restent liés
aux originaux. Une restauration de sinistre demanderait une validation distincte.

## Validation réalisée

- **25 tests MLflow/SQLite : OK**, 218.228 s, dont dix tests nouveaux d'unification.
- **20 tests de lecture des preuves : OK**, 1.512 s.
- Total : **45 tests pertinents réussis**.
- Tests : plan sans écriture, approbation obligatoire, SHA de plan modifié,
  sources/Registry modifiés après revue, copie complète, intégrité de sauvegarde,
  reprise après perte d'accusé de réception, idempotence sans aucune écriture,
  timestamps, corruption de copie, commit concurrent pendant backup et compatibilité B4.
- `git diff --check` : aucun défaut d'espacement ; avertissement Git LF/CRLF sur
  le fichier Python adapté, sans effet fonctionnel.

Les premiers tests ont révélé une différence int/str pour les IDs SQLite et
une fermeture de connexion insuffisante sous Windows. Corrigées avant le dernier
passage. L'avertissement SQLAlchemy `noload` déjà observé reste non bloquant.

Lecture finale du serveur : sept sources actives aux mêmes IDs, paramètres, tags
et métriques ; Registry identique ; cible `RoadGuard-OOD` absente.

## Revue et autorisation attendues

SHA-256 canonique du plan préparé :

```text
b00df6a6d412e344bcdf7c062e54c76bbde736733133605941b0502505c1ef71
```

Le plan complet est `reviewed_plan.json` et l'inventaire lisible est
`source_inventory.csv`. La procédure future et les commandes PowerShell sont dans
[`docs/mlflow_unification.md`](../../docs/mlflow_unification.md).
La migration réelle reste interdite jusqu'à autorisation humaine explicite,
conformément à la section 4 de la demande. La pièce jointe étant tronquée à la
fin de la section 9, toute consigne complémentaire devra être revue avant exécution.
