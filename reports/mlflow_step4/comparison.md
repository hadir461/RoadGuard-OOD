# Comparaison historique ID — B2 reste champion

Sources : `results.csv` et `args.yaml` des quatre dossiers d'artefacts, manifestes
archivés et six `metrics_summary.json`. Les valeurs ci-dessous sont relues par
`python -m src.mlops inspect`. L'import n'est pas un nouvel entraînement.

| Run | Train | hsv_v | Époque du maximum AP50-95 val ID | AP50 à cette époque | AP50-95 val ID | AP50-95 dernière époque |
|---|---:|---:|---:|---:|---:|---:|
| B0 | 5 000 | 0,40 | 50 | 0,41308 | 0,17778 | 0,17778 |
| B1 | 5 000 | 0,65 | 50 | 0,41789 | 0,18303 | 0,18303 |
| B2 | 12 673 | 0,40 | 49 | 0,48208 | 0,21214 | 0,21161 |
| B3 | 14 427 | 0,40 | 48 | 0,47146 | 0,21518 | 0,21483 |

Maximum journalisé ≠ réévaluation de best.pt. La validation archivée compte
1 583 images India/Japan, identiques dans les quatre manifestes selon chemins,
empreintes images/labels, groupes, pays et compteurs des quatre classes.
B3 ajoute China_MotorBike en train. Gain absolu B3–B2 : **0,00304** ; critère
préétabli : **0,010**. Critère non atteint, **B2 reste champion initial**.
Cette comparaison descriptive ne constitue pas une estimation de variance :
une seule graine, aucune répétition indépendante ni intervalle de confiance.

| Modèle | Test ID AP50 | Test ID AP50-95 | Czech AP50 | Czech AP50-95 |
|---|---:|---:|---:|---:|
| B0 | 0,431015917 | 0,188321737 | 0,138529227 | 0,044964885 |
| B1 | 0,441440630 | 0,193136462 | 0,121325349 | 0,040376177 |
| B2 | 0,488256128 | 0,222287166 | 0,148655930 | 0,052516204 |
| B3 | absent | absent | absent | absent |

Les valeurs des tests sont **séparées de la sélection**. Czech est un benchmark
diagnostique post hoc déjà consulté avant B2, pas un test aveugle.

B2 a aussi une réévaluation de validation E4 640 sauvegardée : AP50
0,480733428 et AP50-95 **0,211519067**, compatible avec la tolérance archivée de
son contrôle de baseline, mais distincte du maximum CSV 0,21214. L'évaluation
896 et ses métriques sont conservées dans un espace de noms d'ablation séparé ;
896 reste rejeté et aucun nouveau calcul d'évaluation n'est exécuté ici.

## Lacunes et anomalies documentées

- Tests ID par classe absents pour B0/B1 ; tous les tests B3 absents.
- AP50 par classe absent des six résumés de test. AP50-95 par classe présent
  dans B2 ID et les trois diagnostics Czech ; AP50/AP50-95 par classe B2
  disponibles en validation dans les deux JSON E4 seulement.
- Versions d'entraînement B1/B3 et commit Git historique non établis.
- Initialisation B0/B1/B2 configurée `yolo11n.pt`, SHA original non établi.
  Le bundle pretrained B3 est disponible avec SHA vérifié, sans preuve
  indépendante d'identité avec les octets initialement utilisés par B2.
- B3 : `save_period=1` dans args.yaml final, 5 dans JSON préparatoire.
  Les paramètres importés suivent le fichier final et conservent les deux preuves.
- Provenance ONNX : test de parité numérique PT/ONNX encore non effectué.
- Import local daté du jour : ne fournit pas les dates originales des entraînements.

Preuves de l'intégration : `verification.json`, `verification_reimport.json`,
`training_version_evidence.json` et les artefacts `historical_evidence.json`
dans MLflow. Le second import doit conserver les quatre IDs et une seule
version de modèle, sans point supplémentaire dans les historiques.
