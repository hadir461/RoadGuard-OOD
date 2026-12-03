# Préparation : expérience principale RoadGuard-OOD

**La migration réelle n'est pas autorisée et n'a pas été exécutée.**
La commande par défaut prépare seulement un plan en lecture seule pour MLflow.
Les copies réelles exigent une validation humaine du plan et son SHA-256 explicite.
Les deux expériences sources restent présentes, actives, avec tous leurs runs.
La pièce jointe de la mission s'arrête au milieu de sa dernière phrase (section 9) ;
aucune consigne manquante n'est supposée.

## Organisation et références immuables

Cible future : **RoadGuard-OOD**, avec sept copies logiques B0, B1, B2, B3, B4,
B5-Control et B5-DG. Les sources sont :

- `RoadGuard-OOD-YOLO11n` : B0-B4 ;
- `RoadGuard-OOD-YOLO11s-B5-OOD` : `B5_Control`, `B5_DG`.

Les clés historiques avec underscores des B5 sont conservées ; les variantes
canoniques avec tirets sont ajoutées dans `roadguard.experiment_code`.
L'expérience séparée B4 déjà supprimée avant cette mission n'est ni restaurée
ni modifiée. Ses preuves sont incluses dans la future sauvegarde du stockage complet.

Le Registry **RoadGuard-OOD-Detector**, version **1**, alias **champion**,
reste lié au run B2 ORIGINAL `35512ce34e7e47c9b997f623549c65c6` et à sa source
`mlflow-artifacts:/1/35512ce34e7e47c9b997f623549c65c6/artifacts/onnx_model`.
Son SHA-256 ONNX doit rester :

```text
741b6d5de32119a7b34110948e933671e186bfb89d1d3b3bb211dff0104cefc3
```

La future copie B2 porte le rôle `application_champion_reference` : elle n'est
pas le parent du modèle enregistré et ne devient pas un nouveau déploiement.
Les liens React/FastAPI et les rapports historiques ne sont pas redirigés.

## APIs et copie

Signatures inspectées dans l'environnement MLflow **3.18.0** :

- `create_run(experiment_id, start_time=None, tags=None, run_name=None)` ;
- `update_run(run_id, status=None, name=None)` : pas de paramètre d'expérience ;
- aucune méthode publique `move_run` ;
- `search_experiments`, `search_runs` : pagination explicite ;
- `get_metric_history`, `log_batch`, `list_artifacts`, `download_artifacts`,
  `log_artifact` : utilisés pour les copies et vérifications.

Aucune modification SQL des runs, aucun renommage d'expérience, aucune suppression,
aucune création de version Registry et aucun changement d'alias. La lecture SQLite
sert uniquement à vérifier la base locale et à produire une sauvegarde en ligne.

Les paramètres, tags originaux, noms et dates de runs sont conservés. Les nouveaux
IDs sont liés aux originaux par des tags et par le manifeste de correspondance.
Les dates originales sont déjà celles d'imports historiques, pas de nouveaux
entraînements. Une copie n'est jamais décrite comme le run d'entraînement original.

Les historiques conservent les valeurs, clés, steps et timestamps, sans lissage,
renommage de métrique ni valeur de remplacement. Les artefacts sont téléchargés
récursivement, hachés et copiés dans leurs chemins d'origine. Un cache distinct
préserve les fichiers portant le même nom dans différents dossiers. Les `.pt` et
`.onnx` sont lus comme octets seulement, jamais désérialisés.

Les associations de datasets/modèles enregistrées dans les inputs/outputs de run,
les identités utilisateur non reproductibles via l'API et les métriques associées
à d'autres entités exposées par l'API sont actuellement refusées : la préparation
ou copie concernée s'arrête, sans modification de la source. Aucun de ces cas n'a
été détecté dans le plan réel préparé.

## Tags communs ajoutés uniquement aux copies

`roadguard.project`, `roadguard.experiment_code`, `roadguard.architecture`,
`roadguard.phase`, `roadguard.dataset_domain`, `roadguard.model_role`,
`roadguard.provenance=historical_import`, `roadguard.source_run_id`,
`roadguard.source_experiment_id`, `roadguard.copy_kind=logical_copy`.

`roadguard.migration=pending_copy` devient `verified_copy` après comparaison
complète. Les tags de sélection et résolution sont repris des paramètres existants.
Un conflit avec un tag historique provoque un arrêt, pas un écrasement.

| Code | Phase | Rôle ajouté |
|---|---|---|
| B0 | baseline | baseline |
| B1 | augmentation | research_experiment |
| B2 | full_training | application_champion_reference |
| B3 | multisource | research_experiment |
| B4 | architecture | challenger |
| B5-Control | control | selected_on_Norway_DEV |
| B5-DG | domain_generalization | research_challenger |

Les architectures et pays proviennent des paramètres archivés. Une donnée absente
ou ambiguë n'est pas inventée ; les phases et rôles constituent une convention
d'organisation documentée, sans promotion ni nouvelle mesure.

Filtres MLflow après migration autorisée :

```text
tags.`roadguard.architecture` = 'YOLO11s'
tags.`roadguard.phase` = 'domain_generalization'
tags.`roadguard.experiment_code` = 'B5-Control'
tags.`roadguard.dataset_domain` = 'India,Japan,USA'
tags.`roadguard.migration` = 'verified_copy'
```

## Périmètres scientifiques

Les namespaces restent identiques, notamment :

- B0-B4 : `val_id.*`, `history.val_id.*`, `test_id.*`,
  `ood_diagnostic.Czech.*`, les évaluations E4 B2 disponibles ;
- B5 : `train.val_id.*`, `history.val_id.*`, `ood_dev.Norway_640.*`,
  `ood_dev.Norway_960.*`, `ood_final.Czech_960.*`.

Il n'y a **aucune harmonisation numérique** ajoutée. Une métrique absente reste
absente. Les AP par classe sont conservées uniquement lorsqu'elles existent.
L'unification des pages ne rend pas les protocoles identiques : B5 est évalué avec
Ultralytics 8.4.218, et les évaluations B2/B4 archivées avec 8.4.211. Les résolutions,
CPU/GPU et domaines doivent être filtrés avant comparaison.

Norway DEV sélectionne **B5-Control à 960**. Le meilleur score Czech du B5-DG à 960
ne remplace pas cette sélection. Czech a déjà été consulté dans des expériences
antérieures : il n'est pas présenté comme entièrement aveugle. B2 reste champion
applicatif, indépendamment de ces comparaisons de recherche.

## Sauvegarde obligatoire avant une future écriture

1. Faire valider le plan. Ne lancer aucun autre importeur, logging ou changement
   Registry simultanément ; le serveur peut rester accessible en lecture.
2. Vérifier que la base locale et ses identifiants correspondent aux sources et au
   Registry lus via l'API.
3. Créer un dossier neuf `.local/mlflow/unification_backups/<UTC_UUID>/`.
4. Ouvrir `tracking.db` avec `mode=ro`, puis utiliser `Connection.backup()` vers
   une nouvelle base et contrôler `PRAGMA quick_check`. Cela inclut les données
   WAL engagées, contrairement à une simple copie du fichier principal.
5. Copier tout le stockage d'artefacts dans un nouveau sous-dossier, sans écraser.
   Vérifier les SHA-256 du stockage et de la copie. Les octets servis pour les
   sept sources doivent correspondre à ceux du stockage local sauvegardé.
6. Refuser toute écriture concurrente détectée par `PRAGMA data_version`, toute
   modification d'artefact et toute différence des sources/Registry avant-après.
7. Conserver le manifeste de sauvegarde et les empreintes. Un dossier interrompu
   ou une sauvegarde refusée reste présent pour inspection, sans être déclaré valide.

La sauvegarde inclut l'état global, y compris les anciennes preuves supprimées
logiquement. Aucun serveur n'est arrêté automatiquement. Une absence d'exclusivité
de fait ou un stockage distant/non vérifiable impose un arrêt. Ces contrôles ne
constituent pas un verrou distribué : un seul opérateur à la fois.

## Commandes PowerShell

Depuis la racine du dépôt, dans `.venv-mlflow` existant, sans installation :

```powershell
# Préparation seule : lectures MLflow + nouveau rapport local. Pas de migration.
& .\.venv-mlflow\Scripts\python.exe -B -m src.mlops.unify_history plan `
  --output reports/mlflow_unification/reviewed_plan.json

# Tests : bases et artefacts synthétiques, indépendants du serveur réel.
& .\.venv-mlflow\Scripts\python.exe -B -m unittest discover -s tests_mlflow -v
```

Choisir un autre nom de rapport s'il existe déjà. Le SHA du plan couvre ses sept
sources complètes et le Registry, mais pas sa date de génération.

**Exemple futur uniquement, à ne pas exécuter sans autorisation humaine :**

```powershell
& .\.venv-mlflow\Scripts\python.exe -B -m src.mlops.unify_history apply `
  --plan reports/mlflow_unification/reviewed_plan.json `
  --approve-plan-sha256 '<SHA256_DU_PLAN_APPROUVE>' `
  --output reports/mlflow_unification/applied_mapping.json
```

L'absence d'approbation explicite, un SHA différent ou des sources modifiées
provoquent un refus. La copie peut reprendre après interruption : seuls les
points et artefacts manquants sont ajoutés. Les destinations contradictoires,
supprimées, étrangères ou dupliquées sont refusées. Un relancement terminé relit
les copies sans écrire ni produire une nouvelle sauvegarde inutile.

## Retour arrière non destructif

Revenir aux deux expériences sources et aux IDs originaux. Ne supprimer aucune
copie et ne restaurer automatiquement aucune base par-dessus la base active.
Le Registry, FastAPI et les liens frontend continuent de référencer les originaux.
En cas de copie partielle, la laisser identifiée `pending_copy` et examiner le
rapport avant reprise. Les sauvegardes sont une protection de récupération,
pas une autorisation de remplacer la base active. Une restauration de sinistre
nécessiterait un protocole et une validation distincts.

## Compatibilité historique

Les constantes des anciennes expériences ne sont pas remplacées par la cible.
`import-history`, `verify`, `import-b4`, `verify-b4` et le script B5 continuent
de travailler sur leurs sources. La découverte globale B4 ignore seulement les
copies logiques explicitement liées à son original, sans ignorer un doublon étranger.
L'ancienne commande `migrate-b4` a une politique de suppression logique issue de
la mission précédente : **ne pas l'utiliser pour cette unification non destructive**.
