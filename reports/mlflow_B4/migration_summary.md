# B0-B4 regroupés dans une seule expérience MLflow

La migration réelle et sa seconde exécution ont été vérifiées avec MLflow
3.18.0 dans `.venv-mlflow`. Les cinq runs actifs sont maintenant dans
**RoadGuard-OOD-YOLO11n**, expérience **1**. Le nom historique de l'expérience
est conservé ; le paramètre `architecture` distingue bien YOLO11s pour B4.

Page commune : <http://127.0.0.1:5000/#/experiments/1>.

| Run | Architecture | Maximum journalisé mAP50-95 validation ID | Rôle |
|---|---|---:|---|
| B0 | YOLO11n | 0.17778 | Historique |
| B1 | YOLO11n | 0.18303 | Historique |
| B2 | YOLO11n | 0.21214 | Champion Registry |
| B3 | YOLO11n | 0.21518 | Historique |
| B4 | YOLO11s | 0.22894 | Challenger, non déployé |

Les valeurs et identifiants sont exportés directement depuis MLflow dans
`migration_runs.csv`. Tous les runs sont `FINISHED` et `historical_import=true`.
Ces métriques sont celles de validation ID, pas celles des tests ID ou Czech.

## Copie vérifiée avant suppression logique

- Source B4 : expérience 2, run `d60c8bc5093b426cbb0ec2190f653e70`.
- Destination B4 : expérience 1, run `2739cf915a064ac081f55d19d8f62014`.
- 170 paramètres, chaque tag original, 739 points de métrique dont 700 points
  historiques sur 50 époques, et **45 artefacts** conservés intégralement.
- Les timestamps, steps, dates de début/fin et statut du run sont conservés.
- Les SHA-256 de tous les artefacts, chemins inclus, sont identiques.
- Trois tags de migration supplémentaires lient la copie à sa source et attestent
  la vérification. Les 43 sources du catalogue et les deux JSON de preuve MLflow
  sont conservés. Aucun checkpoint n'est chargé comme modèle exécutable.
- La divergence CSV **48** / manifeste **49** reste inchangée, sans explication
  inventée. Les namespaces validation ID, test ID et Czech diagnostique restent
  distincts.

L'ancien run B4 a été supprimé logiquement **après** ces contrôles. L'expérience
YOLO11s séparée ne contenait aucun autre run, tag, modèle associé ou élément
supplémentaire dans son stockage local : elle a ensuite été supprimée logiquement.
Aucune purge n'a été effectuée ; les données restent récupérables dans MLflow.

## Préservation et idempotence

Les quatre runs B0-B3 gardent leurs identifiants, métadonnées, paramètres, tags,
2 884 points de métrique avec timestamps et 69 artefacts, octet pour octet.
Le modèle `RoadGuard-OOD-Detector`, sa version 1 et l'alias `champion → B2`
restent inchangés. L'empreinte de cet état protégé correspond aussi à celle
mesurée avant la migration, lors de l'intégration historique initiale :

```text
00ba4a239a494f7f96c8b6f7f6b4b75bc717dc375c6daaf7b39fac7e1a0882f8
```

Les deux exécutions réelles de `migrate-b4` retournent le même run destination
et le même instantané source, sans nouvelle duplication. Empreinte source :

```text
cf3f3ad08ebad379ce595e7d5a24a12e9fceb02ab722dd4f062a1583899f77b3
```

Preuves : `migration_verified.json`, `migration_idempotence_verified.json` et
`migration_runs.csv`. Les rapports antérieurs sont conservés comme preuves de
l'organisation précédente ; ce document décrit l'organisation actuelle.

## Tests et vérification visuelle

- 20 tests d'archives/provenance : **OK**, 1.702 s.
- 15 tests MLflow/SQLite synthétiques : **OK**, 161.120 s.
- Ils couvrent copie exacte, timestamps, fichiers de même nom dans différents
  sous-dossiers, interruption/reprise, échec de vérification sans suppression,
  destination corrompue, preuves supplémentaires à préserver, idempotence et
  compatibilité des commandes historiques B0-B3.
- `git diff --check` : **OK**.

L'accès Computer Use à Google Chrome n'a pas été approuvé. Aucune capture ou
vérification visuelle de la page n'est revendiquée. La présence des cinq runs
est vérifiée via l'API MLflow et leur page commune est indiquée ci-dessus.

## PowerShell

```powershell
Start-Process 'http://127.0.0.1:5000/#/experiments/1'
& .\.venv-mlflow\Scripts\python.exe -m src.mlops verify-b4
# Relance idempotente de la migration, sans écraser les preuves existantes :
& .\.venv-mlflow\Scripts\python.exe -m src.mlops migrate-b4
```

React, FastAPI, ONNX, les checkpoints et datasets sources sont inchangés.
Aucun entraînement, inférence, commit ou push. La mission s'arrête à cette
correction de l'organisation MLflow.
