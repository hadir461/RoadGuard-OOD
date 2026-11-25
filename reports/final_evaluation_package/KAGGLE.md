# RoadGuard — package privé d'évaluation finale

Créer un nouveau Dataset Kaggle **privé** depuis roadguard_tests_v1.zip ;
l'attacher au Notebook avec Add Input. Les archives Dataset sont décompressées
en conservant leurs sous-dossiers. Ce package contient exclusivement les tests
ID/OOD et leurs labels, ainsi que les manifestes/configurations de contrôle.
Les poids B0/B1 restent séparés : les attacher comme entrées privées distinctes.

## Cellule 1 : contrôles et chemins absolus (aucune inférence)

```python
from pathlib import Path
import runpy

helpers = list(Path("/kaggle/input").rglob("prepare_kaggle.py"))
assert len(helpers) == 1, f"Choisir explicitement le package final : {helpers}"
namespace = runpy.run_path(str(helpers[0]))
prepared = namespace["prepare"](
    helpers[0].parent, Path("/kaggle/working/roadguard_final_eval"), progress=True
)
configs = prepared["configs"]
print(prepared)
```

Le script vérifie effectifs, fichiers attendus, SHA-256, associations, classes et
bornes YOLO. Il ne modifie pas les entrées Kaggle et crée deux YAML absolus dans
/kaggle/working/roadguard_final_eval. Aucun chemin Windows n'est embarqué.

## Cellule 2 : version et parseur natif (aucun modèle chargé)

```python
from importlib.metadata import version
assert version("ultralytics") == "8.4.211", "Utiliser exactement la version validée"
from ultralytics.data.utils import check_det_dataset

for split, yaml_path in configs.items():
    checked = check_det_dataset(yaml_path, autodownload=False, split="test")
    expected = helpers[0].parent.resolve() / "images" / split
    assert Path(checked["test"]).resolve() == expected
    assert not checked["train"] and not checked["val"]
    assert checked["names"] == {0: "D00", 1: "D10", 2: "D20", 3: "D40"}
print("Configurations test ID/OOD acceptées")
```

Ultralytics doit déjà être disponible en 8.4.211 ; ce package n'installe rien.
Son contrôle natif peut rechercher une police de tracé ; aucun poids ou dataset
n'est demandé par ces cellules. L'exécution native/GPU n'a pas été faite
localement : seules la préparation et les validations indépendantes sont livrées.

## Utilisation lors de la phase d'évaluation approuvée

Les clés train et val restent des chaînes vides : le parseur 8.4.211 exige leur
présence, sans exiger d'images correspondantes quand split="test" est demandé.
Chaque YAML désigne son propre test via la clé test. Aucun alias val vers les
tests, aucun dossier train/val, aucune copie de ces partitions n'est présent.
Il faut explicitement appeler la validation Ultralytics avec split="test" :
`model.val(data=configs["test_id"], split="test", **parametres_evaluation_valides)`
et séparément `model.val(data=configs["test_ood"], split="test", **parametres_evaluation_valides)`.
Ces exemples sont des instructions ; aucun appel d'évaluation n'est exécuté
par prepare_kaggle.py. Ne jamais appeler model.train sur ce package.

B1 est déjà sélectionné sur validation ID. Reprendre les paramètres d'évaluation
arrêtés AVANT les tests et les conserver pour les deux modèles/domaines ; ne
pas ajuster seuils, augmentations, poids ou protocole à partir des résultats.
Ne pas utiliser Czech pour sélectionner un modèle. Les tests sont complets,
sans échantillonnage. Labels et images sont copiés octet pour octet ; les objets
hors cible des images mixed restent ignorés suivant le protocole existant.
Les labels vides restent les négatifs annotés du protocole validé. Aucun
résultat expérimental n'est produit par cette préparation. Les contrôles de
groupes/doublons connus ne garantissent pas l'indépendance de tous les trajets.

Références vérifiées :
https://github.com/ultralytics/ultralytics/blob/v8.4.211/ultralytics/data/utils.py
(check_det_dataset : clés obligatoires et résolution du split demandé) ;
https://github.com/ultralytics/ultralytics/blob/v8.4.211/ultralytics/engine/validator.py
(passage explicite de self.args.split au parseur et au dataloader) ;
https://www.kaggle.com/docs/datasets .
