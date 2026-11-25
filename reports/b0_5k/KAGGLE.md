# RoadGuard B0 5k — transfert et contrôles Kaggle

Charger le ZIP comme nouveau Dataset Kaggle privé, puis l'ajouter au Notebook
avec Add Input. Les archives Dataset sont décompressées en conservant leurs
sous-dossiers. Ne transférer aucun dataset test_id/test_ood. Aucun entraînement
n'est lancé par ce package. Respecter la licence RDD2022 et les droits d'accès.

Le YAML local est du JSON, sous-ensemble de YAML ; aucune dépendance YAML n'est
requise pour créer la configuration absolue. Exécuter cette cellule après avoir
attaché ce seul package (les montages peuvent varier) :

```python
from pathlib import Path
import csv, hashlib, json, math

configs = list(Path("/kaggle/input").rglob("data.yaml"))
roots = [p.parent for p in configs if (p.parent / "selected_train.csv").is_file()
         and (p.parent / "manifest.csv").is_file()]
assert len(roots) == 1, f"Choisir explicitement le package B0 : {roots}"
root = roots[0].resolve()
config = json.loads((root / "data.yaml").read_text())
assert config == {"train": "images/train", "val": "images/val",
                  "names": ["D00", "D10", "D20", "D40"]}
with (root / "manifest.csv").open(encoding="utf-8-sig") as stream:
    rows = list(csv.DictReader(stream))
for row in rows:
    assert row["split"] in {"train_id", "val_id"}
    assert row["country"] in {"India", "Japan"}
    for key, digest in [("image_path", "image_sha256"), ("label_path", "label_sha256")]:
        path = (root / row[key]).resolve()
        assert path.is_relative_to(root)
        with path.open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == row[digest]
    for line in (root / row["label_path"]).read_text().splitlines():
        tokens = line.split()
        assert len(tokens) == 5 and tokens[0] in {"0", "1", "2", "3"}
        x, y, w, h = map(float, tokens[1:])
        assert all(math.isfinite(v) for v in [x, y, w, h])
        assert 0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1
        assert min(x-w/2, y-h/2) >= -1e-9 and max(x+w/2, y+h/2) <= 1+1e-9
counts = {s: sum(r["split"] == s for r in rows) for s in ["train_id", "val_id"]}
summary = json.loads((root / "summary.json").read_text())
assert counts == {"train_id": summary["selected_train"]["images"],
                  "val_id": summary["validation_id"]["images"]}
config["path"] = root.as_posix()
yaml_path = Path("/kaggle/working/roadguard_b0_5k.yaml")
yaml_path.write_text(json.dumps(config, indent=2) + "\n")
print(counts, yaml_path)
```

Cette cellule ne télécharge ni modèle ni bibliothèque. Elle ne démarre aucun
entraînement. Ultralytics n'a pas été exécuté localement : le contrôle natif sera
fait après validation humaine et disponibilité de la version épinglée.

## Protocole et limites

Seed 42 par défaut. Seul train_id intervient dans l'objectif de sélection.
Groupes validés indivisibles, y compris leurs ponts exclus lors de la phase 2.2.
Objectif glouton : pays, présence des classes par pays, catégories globales et
par pays, dimensions et instances par classe/pays. Les erreurs standardisées
protègent notamment D10 en Inde ; les égalités sont départagées par le seed.
Un calcul de sommes de tailles de groupes garantit l'effectif le plus proche
possible de la cible ; en cas d'égalité, le plus petit effectif est retenu.
Le seed effectif et les écarts sont dans summary.json et coverage.csv.

La diversité est approchée par ces strates et par les groupes ; aucune couverture
de trajets n'est démontrée. Pas de représentativité parfaite ni de garantie
d'absence de fuite résiduelle : dHash peut manquer des similarités ou produire
des faux positifs. Aucun résultat de modèle/test n'intervient. La validation ID
est intégrale et inchangée. Les labels mixed ignorent toujours les objets hors
cible ; empty_xml reste une catégorie de négatifs annotés avec risque
d'annotations incomplètes. Les rares orientations EXIF restent inchangées.
Les sources et les labels sont copiés octet pour octet, sans lien ni conversion.

Références : https://www.kaggle.com/docs/datasets et
https://www.kaggle.com/docs/notebooks ;
https://docs.ultralytics.com/datasets/detect/ .
