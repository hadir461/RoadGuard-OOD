# B4 : intégration historique MLflow vérifiée

Date : 23 novembre 2026. Environnement isolé `.venv-mlflow`, MLflow **3.18.0**.
Aucun entraînement, aucune inférence, aucune modification React/FastAPI/ONNX.

- Expérience : `RoadGuard-OOD-YOLO11s` (ID 2).
- Run : `B4_yolo11s_ID_control_seed42`.
- ID : `d60c8bc5093b426cbb0ec2190f653e70`.
- Statut : `FINISHED`, `historical_import=true`, `model_role=challenger`,
  `deployment_status=not_deployed`.
- 170 paramètres, 39 métriques de synthèse, 700 points sur les 50 époques,
  43 fichiers sources relus depuis MLflow et vérifiés par SHA-256.
- Pas de nouvelle version dans le Model Registry.

## Résultats réellement importés

| Périmètre | mAP50 | mAP50-95 |
|---|---:|---:|
| Validation ID, au maximum journalisé de mAP50-95 | 0.50271 | 0.22894 |
| Test ID, 1 582 images India/Japan | 0.509614098414221 | 0.23312605363645486 |
| Czech diagnostique post hoc, 2 829 images | 0.15650580180573728 | 0.053144040984064875 |

Les métriques sont séparées en `val_id.*`, `test_id.*` et
`ood_diagnostic.Czech.*`. Les AP par classe disponibles en test sont conservées.
Aucune AP par classe de validation n'est inventée. Les temps importés sont ceux
des évaluations GPU archivées, pas des mesures de l'application locale.

## Provenance

SHA-256 du checkpoint B4 `weights/best.pt` :

```text
b3aabd54eeb8f3be46f5d69a3009a7d7657b6d82c72801d52a7a413ad7c2483a
```

Empreinte du catalogue réellement importé :
`b976ea85408da2aa1171039d3d3750215f9b15666b14e4d8c328d75a1778a033`.

La colonne `epoch` du CSV place le maximum à **48** ; le manifeste déclare
**49**. Les deux valeurs sont stockées séparément. La cause reste inconnue :
aucune explication par indexation ou reprise n'est affirmée.
Le chemin `train.model` de reprise est conservé ; l'initialisation officielle
est décrite séparément à partir du protocole et du préflight historiques.

## Idempotence et préservation

Deux appels réels à `import-b4` ont retourné le même ID de run. Les scalaires
ont chacun un seul point et les séries gardent exactement leurs 50 steps.
La seconde exécution n'a ajouté aucun run ou point de métrique.

L'état protégé contient les quatre runs B0-B3, leurs paramètres/tags/métadonnées,
2 884 points historiques avec timestamps et les SHA-256 de leurs **69 artefacts**,
ainsi que les métadonnées du modèle enregistré, de sa version et de ses alias.
Les instantanés avant/après chaque import sont identiques. Leur empreinte est :

```text
00ba4a239a494f7f96c8b6f7f6b4b75bc717dc375c6daaf7b39fac7e1a0882f8
```

`RoadGuard-OOD-Detector`, version **1**, reste `champion → B2`, run parent
`35512ce34e7e47c9b997f623549c65c6`. Son artefact ONNX reste dans les octets
protégés. B4 n'est ni promu ni activé dans l'application.

## Tests

- 20 tests de parsing/provenance : **OK** (1.223 s).
- 8 tests MLflow sur SQLite et artefacts synthétiques : **OK** (50.298 s),
  dont les trois tests d'intégration B0-B3 existants.
- `git diff --check` : **OK**.

Les premiers essais dans le sandbox ont échoué sur les ACL Windows des
dossiers temporaires. L'exécution hors sandbox a résolu ce problème sans
changer les tests existants. Les tests synthétiques ont aussi révélé une
sérialisation Registry incorrecte ; elle a été corrigée via `to_proto()` avant
l'import réel. Un avertissement de dépréciation SQLAlchemy `noload` subsiste,
sans échec de test.

## Fichiers de preuve

- `inventory.json` : premier inventaire de 43 sources conservé.
- `inventory_final.json` : confirmation du même catalogue de 43 sources et de
  la même empreinte avant l'import réel.
- `import_verified.json` : premier import et instantané complet protégé.
- `idempotence_verified.json` : seconde exécution et même instantané protégé.
- `verification.json` : vérification indépendante après les deux imports.

Commandes reproductibles et limites : [docs/mlflow_b4.md](../../docs/mlflow_b4.md).
Un seul importeur à la fois ; les heures MLflow sont celles de l'import.
Czech reste exclusivement diagnostique. L'intégration frontend ou B4 ONNX
nécessite une validation distincte et n'a pas été commencée.
