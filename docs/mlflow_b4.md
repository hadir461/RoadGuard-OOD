# Import historique B4 YOLO11s

Les runs B0, B1, B2, B3 et B4 sont regroupés dans l'expérience existante
`RoadGuard-OOD-YOLO11n`, malgré son nom historique. L'architecture de chaque
run est décrite dans ses paramètres : B4 est YOLO11s. Son nom reste
`B4_yolo11s_ID_control_seed42`.
Il réutilise le serveur SQLite local et `.venv-mlflow` (MLflow 3.18.0).
Il ne charge pas les checkpoints comme modèles exécutables et ne crée aucune
version de modèle dans le Registry. B2 demeure champion et modèle applicatif.

## Commandes PowerShell

Depuis la racine du dépôt, avec le serveur existant sur `127.0.0.1:5000` :

```powershell
# Seulement si le serveur est arrêté, dans un terminal séparé :
& .\.venv-mlflow\Scripts\python.exe -m src.mlops serve

# Contrôle local des preuves, sans écrire dans MLflow :
& .\.venv-mlflow\Scripts\python.exe -m src.mlops inspect-b4

# Pour migrer l'ancien B4 séparé, si présent (commande idempotente) :
& .\.venv-mlflow\Scripts\python.exe -m src.mlops migrate-b4

# Un seul importeur à la fois. Réexécutable sans créer un deuxième run :
& .\.venv-mlflow\Scripts\python.exe -m src.mlops import-b4

# Lecture et vérification des métriques, séries, artefacts et champion :
& .\.venv-mlflow\Scripts\python.exe -m src.mlops verify-b4

# Tests sans MLflow, puis tests SQLite synthétiques dans l'environnement isolé :
& .\.venv\Scripts\python.exe -m unittest tests.test_mlflow_history tests.test_b4_mlflow_history -v
& .\.venv-mlflow\Scripts\python.exe -m unittest discover -s tests_mlflow -v
```

Les commandes B4 acceptent `--tracking-uri` et `--output nouveau.json`.
Un fichier de sortie existant est refusé. Les anciens exports, rapports et
imports B0-B3 restent inchangés. Les permissions Windows des dossiers temporaires
doivent permettre leur lecture/écriture ; un sandbox peut les bloquer.

## Preuves et interprétation

Les données d'origine sont lues dans :

- `artifacts/RoadGuard_B4_YOLO11s_Final/` : configurations réellement archivées,
  CSV de 50 époques, poids best/last, environnement, protocole, préflight et courbes ;
- `artifacts/RoadGuard_B2_B4_TestID_Final_Results/` : évaluations appariées ID ;
- `artifacts/RoadGuard_B2_B4_Czech_OOD_Final_Results/` : diagnostic apparié Czech ;
- `reports/data_preparation/test_id.csv` et `test_ood.csv` : manifestes historiques.

Chaque source importée a un SHA-256. Les empreintes déclarées dans les manifestes
des archives sont contrôlées avant écriture. L'identité du checkpoint B4 est :

```text
b3aabd54eeb8f3be46f5d69a3009a7d7657b6d82c72801d52a7a413ad7c2483a
```

Le paramètre `train.model` conserve le chemin de reprise réellement enregistré
dans `args.yaml` ; il n'est pas remplacé par `yolo11s.pt`. L'identité de
l'initialisation officielle est documentée séparément par le protocole et le
préflight archivés. Aucune vérification de ce préflight n'est présentée comme
un nouvel entraînement effectué localement.

Les tags incluent `historical_import=true`, `model_role=challenger` et
`deployment_status=not_deployed`. Les timestamps MLflow datent l'import,
pas l'entraînement. Les steps des séries conservent la colonne `epoch` du CSV.

| Namespace | Définition |
|---|---|
| `history.val_id.*` | Série réelle des 50 époques de validation ID |
| `val_id.best_logged_map50_95` | Maximum du journal : 0.22894 |
| `val_id.map50_at_best_logged_map50_95` | mAP50 à cette même époque, pas son maximum indépendant |
| `val_id.final_*` | Dernière époque, distincte du maximum |
| `test_id.*` | Évaluation des 1 582 images India/Japan : mAP50-95 0.23312605363645486 |
| `ood_diagnostic.Czech.*` | Diagnostic post hoc des 2 829 images Czech : mAP50-95 0.053144040984064875 |
| `*.class.D00/D10/D20/D40.*` | AP50 et AP50-95 réellement présentes dans les JSON de test |
| `*.speed_ms_per_image.*` | Temps GPU archivés, pas mesures CPU/API locales |

Les résultats par classe en validation sont absents du CSV : ils ne sont pas
inventés. Czech n'intervient dans aucune sélection. Les conditions des deux
architectures sont contrôlées sur les JSON appariés : images et ordre, manifestes,
protocole, sources de l'évaluateur, versions, GPU et paramètres figés.
Le correctif de callback utilisé sur Kaggle est conservé avec sa provenance.

### Divergence d'époque non résolue

Le maximum 0.22894 apparaît dans la ligne dont la colonne `epoch` vaut **48**.
`archive_manifest.json` déclare `best_epoch=49`. Les métriques du checkpoint
rapportées par les évaluations concordent avec la valeur 0.22894, mais le champ
d'époque du checkpoint exporté vaut -1. Cela ne résout pas la divergence.

`val_id.best_logged_epoch=48`, `provenance.csv_best_epoch=48` et
`provenance.manifest_best_epoch=49` sont conservés séparément, avec
`provenance.epoch_disagreement=true`. Aucune explication par indexation,
reprise ou décalage d'une époque n'est supposée.

## Idempotence et protection

La recherche couvre toutes les expériences et les runs supprimés avant import.
Un B4 trouvé ailleurs doit passer par `migrate-b4`, sans créer un autre import.
Un B4 cible supprimé, dupliqué, ou dont les sources/tags diffèrent provoque
un refus. Une reprise partielle garde l'ID et ne complète que les points
et artefacts manquants. Un import terminé est vérifié sans réécriture.

Avant et après chaque `import-b4`, un instantané protège les quatre runs B0-B3 :
métadonnées, paramètres, tags, chaque point de métrique avec son timestamp,
SHA-256 de tous leurs artefacts, modèles enregistrés, versions et alias.
Tout changement constaté provoque une erreur ; aucune restauration automatique
ou mutation du Registry n'est tentée. Ne pas lancer d'autres modifications MLflow
simultanément. La base et les artefacts MLflow sont locaux et restent hors Git.

### Migration de l'ancienne expérience YOLO11s

L'API ne déplace pas un run existant entre expériences. La commande copie donc
B4 avec un nouvel ID dans l'expérience B0-B3, en conservant les paramètres,
chaque tag original, tous les points de métrique avec leurs timestamps et
steps, les dates de début/fin, le statut et tous les artefacts, y compris ceux
qui ne figureraient pas dans le catalogue. Des tags `migration.source_run_id`,
`migration.source_experiment_id` et `migration.verified` conservent le lien.
Les chemins d'artefacts et leurs octets sont comparés par SHA-256 ; les fichiers
de même nom placés dans des sous-dossiers différents restent distincts.

Après vérification intégrale de la copie et de la préservation B0-B3/Registry,
l'original est supprimé **logiquement** avec `delete_run` : aucune purge de
fichier ou de ligne SQL n'est effectuée. L'expérience séparée n'est supprimée
logiquement que si elle ne contient aucun autre run (même supprimé), tag,
modèle associé ou élément supplémentaire détecté dans son stockage local.
En cas de stockage non vérifiable, elle est conservée. Les suppressions restent
réversibles par les mécanismes MLflow normaux.

Une interruption laisse la source intacte jusqu'à vérification de la copie.
La relance complète seulement les points/artefacts manquants, sans changer
leurs timestamps. Une destination contradictoire est refusée. Après migration,
la recherche accepte uniquement le tombstone de l'original explicitement lié
au run cible vérifié. `import-history` et `verify` continuent à traiter B0-B3
sans modifier B4 ; `import-b4` et `verify-b4` traitent B4 dans la même expérience.

Les preuves de migration sont des nouveaux fichiers `migration_*.json` dans
`reports/mlflow_B4/`. Les preuves de l'organisation précédente restent conservées.

Les preuves de l'exécution réelle de cette intégration sont stockées dans
`reports/mlflow_B4/`. React, FastAPI, les données et les ONNX n'ont aucun rôle
dans cet import et ne doivent pas être modifiés par ces commandes.
