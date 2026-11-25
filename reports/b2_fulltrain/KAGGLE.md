# B2 Full Train — préparation Kaggle, sans lancement

Importer roadguard_b2_fulltrain.zip comme nouveau Dataset Kaggle privé et
l'attacher au Notebook avec Add Input. Ne pas attacher les datasets de test à
ce Notebook. Le package contient exactement le train et la validation ID
approuvés. Aucun échantillonnage ou nouveau split ; aucun label n'est changé.

## Cellule de contrôle et configuration uniquement

```python
from pathlib import Path
import csv, hashlib, json, math

roots = [p.parent for p in Path("/kaggle/input").rglob("b2_train_args.json")
         if (p.parent / "manifest.csv").is_file() and (p.parent / "data.yaml").is_file()]
assert len(roots) == 1, f"Choisir explicitement le package B2 : {roots}"
root = roots[0].resolve()
summary = json.loads((root / "summary.json").read_text())
for name, expected in summary["artifact_sha256"].items():
    with (root / name).open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == expected
with (root / "manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
    rows = list(csv.DictReader(stream))
for row in rows:
    assert row["split"] in {"train_id", "val_id"} and row["country"] in {"India", "Japan"}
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
assert counts == {s: summary["splits"][s]["images"] for s in counts}
data = json.loads((root / "data.yaml").read_text())
assert data == {"train": "images/train", "val": "images/val", "names": ["D00", "D10", "D20", "D40"]}
data["path"] = root.as_posix()
working = Path("/kaggle/working/roadguard_b2_fulltrain")
working.mkdir(parents=True, exist_ok=True)
yaml_path = working / "data.yaml"
yaml_path.write_text(json.dumps(data, indent=2) + "\n")
args = json.loads((root / "b2_train_args.json").read_text())
assert all(args[k] == v for k, v in summary["required_training_args"].items())
args["data"] = str(yaml_path.resolve())
args["project"] = "/kaggle/working/roadguard_runs"
args_path = working / "b2_train_args.json"
args_path.write_text(json.dumps(args, sort_keys=True, indent=2) + "\n")
print(counts, yaml_path, args_path)
```

Cette cellule ne charge aucun poids et ne lance ni entraînement ni évaluation.
La configuration future reprend tous les arguments scalaires B0 : seuls data,
project, name sont adaptés et save_dir, chemin de sortie dérivé, est retiré.
Les différences sont consignées dans summary.json. b0_reference_args.yaml est
une référence historique uniquement ; ne pas le lancer comme configuration B2.

Modèle futur : YOLO11n pré-entraîné depuis yolo11n.pt, pas depuis best.pt de B0
ou B1. imgsz=640, batch=16, epochs=50, AdamW, lr0=0.001, seed=42, patience=10,
hsv_v=0.40, même validation ID, resume=False. Conserver les autres paramètres
B0 et Ultralytics 8.4.211. Aucun modèle n'est téléchargé par ce package.

Quand Ultralytics est disponible sur Kaggle, ce contrôle ne lance aucun modèle :

```python
from importlib.metadata import version
assert version("ultralytics") == "8.4.211"
from ultralytics.data.utils import check_det_dataset
checked = check_det_dataset(str(yaml_path), autodownload=False)
assert Path(checked["train"]).resolve() == root / "images" / "train"
assert Path(checked["val"]).resolve() == root / "images" / "val"
```

## Traçabilité scientifique

Le test Czech a déjà été consulté avant B2. Décrire B2 comme expérience
supplémentaire postérieure à cette consultation ; ce test ne redevient pas
aveugle. Aucun résultat de test n'est lu ou utilisé par ce générateur. La
préparation dépend uniquement des manifestes ID, du résumé ID antérieur B0 et
de sa configuration d'entraînement. Ne pas ajuster B2 à partir des tests.

Les catégories, négatifs, exclusions antérieures et groupes restent inchangés.
Les objets hors cible des images mixed restent ignorés suivant le protocole
à quatre classes ; les XML vides restent des négatifs annotés, sans garantir
la complétude sémantique des annotations. Aucun nouveau contrôle ne garantit
l'indépendance de tous les trajets. Les statistiques sont des inventaires,
pas des métriques de modèle. Les sources, rapports B0/B1 et poids sont préservés.

Références : https://www.kaggle.com/docs/datasets et
https://github.com/ultralytics/ultralytics/blob/v8.4.211/ultralytics/engine/model.py .
