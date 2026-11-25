"""Build one additive B3 candidate, excluding EVERY Chinese Repair image.

No training, inference, download, new ID split, source mutation or test asset
copy. Reuse the certified ID loader, label conversion and similarity checks.
"""

import argparse
from collections import Counter, defaultdict
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import xml.etree.ElementTree as ET
import zipfile

from PIL import Image

from .audit import CLASSES, box_error, dimensions
from .build_b0_subset import CONFIG, describe, label_counts, verify_files
from .build_b2_fulltrain import load_id_records, read_b0_args
from .build_manifest import classify, dhash, near_pairs, write_csv
from .prepare_yolo import convert_annotation, inside, read_csv, sha, similarity_components, write_json
from src.analysis.domain_shift import geometry, quantile


ARCHIVE_SHA = "2acdc8b8527c9b36cce4ba97dfdd5be9090be32f588c31b769a08c1a41c0c274"
EXPECTED_CHINA = {"source_images": 1977, "repair_images": 223, "repair_instances": 277,
                  "retained_images": 1754, "retained_instances": {"D00": 2394, "D10": 934, "D20": 488, "D40": 107}}
REPORTS = ("protocol_B3_China.md", "dataset_summary_B3.json", "manifest_B3.csv",
           "excluded_Repair_B3.csv", "groups_China_B3.csv", "box_statistics_China_B3.csv")
DATA_META = {"manifest.csv", "data.yaml", "b3_train_args.json", "preparation_status.json"}


def scan_china(archive):
    """Derive policy independently from ORIGINAL XML, before label conversion."""
    archive = Path(archive)
    if sha(archive) != ARCHIVE_SHA:
        raise ValueError("China archive SHA differs from audited source")
    rows = []
    with zipfile.ZipFile(archive) as package:
        entries = package.infolist()
        names = [i.filename for i in entries]
        if len(names) != len(set(n.casefold() for n in names)) or package.testzip() is not None:
            raise ValueError("ZIP CRC or duplicate path/case error")
        for entry in entries:
            name = PurePosixPath(entry.filename)
            if name.is_absolute() or ".." in name.parts or "\\" in entry.filename or ":" in entry.filename or (entry.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError("Unsafe ZIP member")
        images, xmls = {}, {}
        for entry in entries:
            p = PurePosixPath(entry.filename)
            if entry.is_dir() or p.parts[:2] != ("China_MotorBike", "train"):
                continue
            if p.parts[2:-1] == ("images",) and p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                dest = images
            elif p.parts[2:-1] == ("annotations", "xmls") and p.suffix.lower() == ".xml":
                dest = xmls
            else:
                raise ValueError("Unexpected file in annotated China train")
            key = p.stem.casefold()
            if key in dest:
                raise ValueError("Ambiguous train association")
            dest[key] = entry.filename
        if not images or set(images) != set(xmls):
            raise ValueError("Missing image/XML association")
        for number, key in enumerate(sorted(images), 1):
            image_path, xml_path = images[key], xmls[key]
            content, annotation = package.read(image_path), package.read(xml_path)
            root = ET.fromstring(annotation)
            if root.tag != "annotation" or root.findtext("filename", "").strip() != PurePosixPath(image_path).name:
                raise ValueError("Invalid XML root/filename")
            with Image.open(BytesIO(content)) as image:
                image.load()
                size = image.size
                perceptual = f"{dhash(image):016x}"
                orientation = image.getexif().get(274, 1)
            if dimensions(root) != size or orientation != 1:
                raise ValueError("Image/XML dimensions or EXIF mismatch")
            objects = root.findall("object")
            counts = Counter(o.findtext("name", "").strip() for o in objects)
            if set(counts) - {*CLASSES, "Repair"}:
                raise ValueError("Unexpected Chinese class; human review required")
            if any(box_error(root, obj, "rdd2022") for obj in objects):
                raise ValueError("Invalid Chinese box; audited source changed")
            repair = counts["Repair"]
            label, converted, exclusions = "", dict.fromkeys(CLASSES, 0), []
            if not repair:
                label, converted, exclusions = convert_annotation(annotation, *size)
                if exclusions or not sum(converted.values()):
                    raise ValueError("Retained China image must have target-only valid annotations")
            target_count = sum(counts[c] for c in CLASSES)
            rows.append({"country": "China_MotorBike", "image_path": image_path, "xml_path": xml_path,
                         "sha256": hashlib.sha256(content).hexdigest(), "xml_sha256": hashlib.sha256(annotation).hexdigest(),
                         "dhash64": perceptual, "width": size[0], "height": size[1],
                         "category": classify(target_count, repair), "Repair": repair,
                         **{c: counts[c] for c in CLASSES}, "retained": not bool(repair), "label_text": label})
            if number % 1000 == 0:
                print(f"Original China XML/image verification: {number}/{len(images)}", flush=True)
    return rows


def anti_leak(id_inventory, china, historical_splits):
    """Keep excluded Chinese bridges in components; never reassign ID splits."""
    if any(r["country"] not in {"India", "Japan"} for r in id_inventory):
        raise ValueError("ID references must exclude Czech and other countries")
    combined = list(id_inventory) + list(china)
    stats = {}
    pairs = list(near_pairs(combined, 4, stats))
    groups, membership = similarity_components(combined, pairs, 4)
    protected = {r["source_image"] for r in historical_splits if r["split"] in {"val_id", "test_id"}}
    protected_hashes = {r["image_sha256"] for r in historical_splits if r["split"] in {"val_id", "test_id"}}
    retained = [r for r in china if r["retained"]]
    risky = [r["image_path"] for r in retained if protected.intersection(groups[membership[r["image_path"]]])]
    if risky or any(r["sha256"] in protected_hashes for r in retained):
        raise ValueError("Retained China component/exact image crosses protected ID validation/test")
    retained_names = {r["image_path"] for r in retained}
    china_names = {r["image_path"] for r in china}
    china_pairs = [p for p in pairs if {p["image_a"], p["image_b"]}.intersection(china_names)]
    filtered_pairs = [p for p in china_pairs if p["image_a"] in retained_names and p["image_b"] in retained_names]
    counts = Counter(membership[r["image_path"]] for r in retained)
    by_hash = defaultdict(list)
    for r in combined:
        by_hash[r["sha256"]].append(r["image_path"])
    exact = [v for v in by_hash.values() if len(v)>1 and retained_names.intersection(v)]
    group_rows = [{"source_image": r["image_path"], "retained": r["retained"],
                   "group_id": "china_"+membership[r["image_path"]],
                   "original_component_images": len(groups[membership[r["image_path"]]]),
                   "retained_China_images_in_group": counts[membership[r["image_path"]]]} for r in china]
    summary = {"ID_reference_images": len(id_inventory), "Czech_used": False, "hamming_threshold": 4,
               "exact_groups_involving_retained_China": len(exact), "protected_ID_component_overlaps": 0,
               "China_ID_near_pairs": sum(p["country_a"] != p["country_b"] for p in china_pairs),
               "China_pairs_before_Repair_filter": sum(p["country_a"] == p["country_b"] for p in china_pairs),
               "retained_China_direct_pairs": len(filtered_pairs), "retained_China_groups": len(counts),
               "retained_non_singleton_groups": sum(n>1 for n in counts.values()),
               "retained_images_in_non_singleton_groups": sum(n for n in counts.values() if n>1),
               "largest_retained_China_group": max(counts.values(), default=0),
               "policy": "full original components preserved, including excluded Repair bridges; no automatic perceptual deletion",
               "limitation": "No detected overlap under SHA/dHash protocol; not a guarantee of total scene independence"}
    return {r["image_path"]: "china_"+membership[r["image_path"]] for r in retained}, summary, group_rows


def initialization_evidence(notebook):
    result = {"configured_name": "yolo11n.pt", "binary_identity_verified": False, "initial_sha256": None,
              "training_blocked": True, "status": "original_initial_checkpoint_not_available",
              "final_B2_is_not_initialization": True, "notebook": str(notebook), "notebook_sha256": None,
              "observed_asset_urls": [], "note": "An asset URL/model name does not establish the SHA of the original B2 initialization."}
    if Path(notebook).is_file():
        value = json.loads(Path(notebook).read_text(encoding="utf-8"))
        result["notebook_sha256"] = sha(notebook)
        streams = []
        for cell in value.get("cells", []):
            for output in cell.get("outputs", []):
                streams.append("".join(output.get("text", [])))
        urls = sorted(set(re.findall(r"https://github\.com/ultralytics/assets/releases/download/[^\s'\"]+/yolo11n\.pt", "\n".join(streams))))
        result["observed_asset_urls"] = urls
        if urls:
            result["status"] = "asset_origin_identified_but_original_binary_and_SHA_unverified"
    return result


def box_statistics(rows):
    values = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if not row["retained"]:
            continue
        for line in row["label_text"].splitlines():
            cls, x, y, w, h = line.split()
            for key, value in geometry(float(w), float(h), float(x), float(y)).items():
                values[CLASSES[int(cls)]][key].append(value)
    return {c: {k: {"count": len(v), "min": min(v), "p10": quantile(v,.1), "median": quantile(v,.5),
                    "p90": quantile(v,.9), "max": max(v), "sum": sum(v)} for k,v in metrics.items()} for c,metrics in values.items()}


def check_dataset(root, records, base_source=None):
    root = Path(root).resolve()
    files, groups, hashes = set(), {}, {}
    total_boxes = 0
    for index, r in enumerate(records, 1):
        folder = {"train_id": "train", "val_id": "val"}.get(r["split"])
        if folder is None or r["country"] not in {"India", "Japan", "China_MotorBike"} or (r["country"] == "China_MotorBike" and r["split"] != "train_id"):
            raise ValueError("Unexpected country/split in B3")
        image = PurePosixPath(r["image_path"])
        if image.parts[:2] != ("images", folder) or len(image.parts) != 3 or r["label_path"] != image.with_suffix(".txt").as_posix().replace("images/", "labels/", 1):
            raise ValueError("Invalid portable B3 association")
        for key, digest_key in (("image_path", "image_sha256"), ("label_path", "label_sha256")):
            if r[key] in files:
                raise ValueError("Duplicate B3 output path")
            files.add(r[key])
            path = inside(root, r[key])
            if sha(path) != r[digest_key]:
                raise ValueError("Candidate SHA mismatch")
            if base_source and r["country"] != "China_MotorBike" and os.path.samefile(path, inside(Path(base_source), r[key])):
                raise ValueError("Historical copies must be independent")
        with Image.open(inside(root, r["image_path"])) as im:
            if im.size != (int(r["width"]), int(r["height"])):
                raise ValueError("Candidate image dimensions changed")
        counts = label_counts(inside(root, r["label_path"]).read_text(encoding="utf-8"))
        if counts != {c:int(r[c]) for c in CLASSES} or (r["country"] == "China_MotorBike" and not sum(counts.values())):
            raise ValueError("Label counts differ or Chinese negative introduced")
        total_boxes += sum(counts.values())
        for mapping, key in ((groups,r["group_id"]),(hashes,r["image_sha256"])):
            if key in mapping and mapping[key] != r["split"]:
                raise ValueError("Group or exact image crosses B3 train/validation")
            mapping[key] = r["split"]
        if index % 3000 == 0:
            print(f"Candidate associations/SHA/YOLO: {index}/{len(records)}", flush=True)
    actual = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    if actual != files | DATA_META or json.loads((root/"data.yaml").read_text()) != CONFIG:
        raise ValueError("Unexpected/missing B3 file or YAML (test/Czech forbidden)")
    return {"images": len(records), "labels": len(records), "normalized_boxes": total_boxes,
            "test_assets": 0, "Czech_assets": 0, "cross_split_groups_or_SHA": 0}


def build(repo, archive, source, inventory, output, reports, notebook):
    repo, archive, source, inventory, output, reports = (Path(p).resolve() for p in (repo,archive,source,inventory,output,reports))
    if output.exists() or any((reports/name).exists() for name in REPORTS):
        raise ValueError("Refusing to overwrite existing candidate or reports")
    if not output.is_relative_to(repo/"data/processed") or not reports.is_relative_to(repo/"reports"):
        raise ValueError("Keep B3 outputs inside processed data and reports")
    if output.is_relative_to(source) or source.is_relative_to(output) or any(p.name.casefold()=="raw" for p in output.parents):
        raise ValueError("Candidate cannot overlap historical/raw data")
    protected = {p:sha(p) for p in (repo/"reports").rglob("*") if p.is_file() and "__pycache__" not in p.parts}
    protected[archive] = sha(archive)
    for name in ("manifest.csv", "data.yaml", "b2_train_args.json", "summary.json"):
        if (source/name).is_file():
            protected[source/name] = sha(source/name)
    b2_args = repo/"artifacts/roadguard_B2_fulltrain_artifacts/args.yaml"
    protected[b2_args] = sha(b2_args)
    checkpoint = b2_args.parent/"weights/best.pt"
    protected[checkpoint] = sha(checkpoint)
    if Path(notebook).is_file():
        protected[Path(notebook).resolve()] = sha(notebook)
    reference = read_b0_args(b2_args)  # same fixed hyperparameter contract, B2 transport paths allowed
    base = load_id_records(inventory, repo/"reports/b0_5k/summary.json")
    if read_csv(source/"manifest.csv") != base:
        raise ValueError("B2 source manifest differs from frozen train/validation")
    verify_files(source, base, progress=True)
    china = scan_china(archive)
    retained = [r for r in china if r["retained"]]
    filtered_stats = {"source_images": len(china), "repair_images": sum(not r["retained"] for r in china),
                      "repair_instances": sum(r["Repair"] for r in china), "retained_images": len(retained),
                      "retained_instances": {c:sum(r[c] for r in retained) for c in CLASSES}}
    if filtered_stats != EXPECTED_CHINA:
        raise ValueError("China Repair filter disagrees with the certified source")
    original_inventory = read_csv(inventory/"manifest.csv")
    certified = json.loads((inventory/"yolo_preparation_summary.json").read_text())
    if sha(inventory/"manifest.csv") != certified["input_sha256"]["manifest.csv"]:
        raise ValueError("Historical raw inventory changed")
    ids = [r for r in original_inventory if r["country"] in {"India","Japan"}]
    split_rows = [r for r in read_csv(inventory/"split_manifest.csv") if r["country"] in {"India","Japan"}]
    if any(read_csv(inventory/f"{s}.csv") != [r for r in split_rows if r["split"]==s] for s in ("train_id","val_id","test_id")):
        raise ValueError("Historical per-split manifests differ")
    membership, leakage, group_rows = anti_leak(ids, china, split_rows)
    sizes = {r["image_path"]:(r["width"],r["height"]) for r in ids}
    records = [{**r, "width":sizes[r["source_image"]][0], "height":sizes[r["source_image"]][1]} for r in base]
    for r in retained:
        stem = f"China_MotorBike__{PurePosixPath(r['image_path']).stem}__{r['sha256'][:12]}"
        records.append({"split":"train_id", "group_id":membership[r["image_path"]], "country":"China_MotorBike", "category":"target_only",
                        "source_image":r["image_path"], "source_xml":r["xml_path"], "image_path":f"images/train/{stem}.jpg",
                        "label_path":f"labels/train/{stem}.txt", "image_sha256":r["sha256"], "xml_sha256":r["xml_sha256"],
                        "label_sha256":hashlib.sha256(r["label_text"].encode()).hexdigest(), **{c:r[c] for c in CLASSES},
                        "empty_label":False, "original_empty_xml":False, "width":r["width"],"height":r["height"]})
    records.sort(key=lambda r:(r["split"],r["image_path"]))
    init = initialization_evidence(notebook)
    args = {k:v for k,v in reference.items() if k!="save_dir"}
    args.update(data="data.yaml",project="roadguard_runs",name="B3_china_no_repair_yolo11n_seed42")
    output.mkdir(parents=True)
    reports.mkdir(parents=True,exist_ok=True)
    for index,r in enumerate(base,1):
        for key in ("image_path","label_path"):
            dest=inside(output,r[key]);dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(inside(source,r[key]),dest)
        if index%3000==0:print(f"Independent historical copies: {index}/{len(base)}",flush=True)
    chinese_records = {r["source_image"]:r for r in records if r["country"]=="China_MotorBike"}
    with zipfile.ZipFile(archive) as package:
        for raw in retained:
            r=chinese_records[raw["image_path"]]
            image=inside(output,r["image_path"]);image.parent.mkdir(parents=True,exist_ok=True)
            with image.open("xb") as f:f.write(package.read(raw["image_path"]))
            label=inside(output,r["label_path"]);label.parent.mkdir(parents=True,exist_ok=True)
            with label.open("x",encoding="utf-8",newline="\n") as f:f.write(raw["label_text"])
    write_csv(output/"manifest.csv",tuple(records[0]),records)
    write_json(output/"data.yaml",CONFIG)
    write_json(output/"b3_train_args.json",args)
    write_json(output/"preparation_status.json",{"training_authorized":False,"initialization":init,"policy":"exclude every Chinese image containing Repair"})
    checks=check_dataset(output,records,source)
    verify_files(source,base,progress=True)
    if any(sha(path)!=digest for path,digest in protected.items()):
        raise ValueError("A historical input/archive/checkpoint changed during preparation")
    # Compare serialized ID sub-records exactly, including labels/split/group IDs.
    emitted=read_csv(output/"manifest.csv")
    frozen_id=[{k:str(r[k]) for k in base[0]} for r in emitted if r["country"] in {"India","Japan"}]
    if frozen_id != base:
        raise ValueError("Historical manifest fields changed")
    summary={"schema":"roadguard_B3_china_no_repair_v1", "repository_root":str(repo),
             "historical_B2_source_root":str(source), "candidate_root":str(output), "training_authorized":False,
             "source_archive":{"path":str(archive),"sha256":sha(archive)}, "filter":filtered_stats,
             "removed_target_instances":{c:sum(r[c] for r in china if not r["retained"]) for c in CLASSES},
             "removed_categories":dict(Counter(r["category"] for r in china if not r["retained"])),
             "splits":{s:describe([r for r in records if r["split"]==s]) for s in ("train_id","val_id")},
             "China_box_statistics_after_filter":box_statistics(china), "anti_leakage":leakage,
             "verification":{**checks,"historical_ID_bytes_and_manifest_unchanged":True,"source_archive_and_reports_preserved":True,
                             "Chinese_images_without_target":0,"Repair_images_in_candidate":0,"Ultralytics_runtime_tested":False},
             "initialization":init, "hyperparameters":args,
             "candidate_files_bytes":sum(p.stat().st_size for p in output.rglob("*") if p.is_file()),
             "candidate_files":2*len(records)+len(DATA_META),
             "metadata_sha256":{n:sha(output/n) for n in DATA_META},
             "source_input_sha256":{str(p.relative_to(repo)) if p.is_relative_to(repo) else str(p):h for p,h in protected.items()},
             "GPU_estimate":{"B2_archived_training_seconds":5420.64,"image_ratio":(12673+len(retained))/12673,
                             "linear_seconds_not_a_benchmark":5420.64*(12673+len(retained))/12673},
             "Kaggle_zip":{"created":False,"estimated_bytes_interval":[int(sum(p.stat().st_size for p in output.rglob('*') if p.is_file())*.90),
                                                                       sum(p.stat().st_size for p in output.rglob('*') if p.is_file())+5000000]},
             "decision":"DATASET_READY_TRAINING_NO_GO_UNTIL_EXACT_INITIALIZATION_AND_HUMAN_APPROVAL"}
    shutil.copyfile(output/"manifest.csv",reports/"manifest_B3.csv")
    exclusions=[{"source_image":r["image_path"],"xml":r["xml_path"],"image_sha256":r["sha256"],"xml_sha256":r["xml_sha256"],"category":r["category"],"Repair_instances":r["Repair"],
                 "reason":"whole_image_excluded_contains_Repair",**{c:r[c] for c in CLASSES}} for r in china if not r["retained"]]
    write_csv(reports/"excluded_Repair_B3.csv",tuple(exclusions[0]),exclusions)
    write_csv(reports/"groups_China_B3.csv",tuple(group_rows[0]),group_rows)
    stat_rows=[{"class":c,"metric":k,**v} for c,metrics in summary["China_box_statistics_after_filter"].items() for k,v in metrics.items()]
    write_csv(reports/"box_statistics_China_B3.csv",tuple(stat_rows[0]),stat_rows)
    write_json(reports/"dataset_summary_B3.json",summary)
    # Protocol is generated from verified facts, never from model metrics.
    (reports/"protocol_B3_China.md").write_text(protocol_text(summary),encoding="utf-8")
    return summary


def protocol_text(s):
    rows=["# B3 China sans Repair : protocole et préparation contrôlée", "",
          "**Dataset prêt ; entraînement NON autorisé.** B2 reste le modèle de démonstration. Aucun téléchargement, entraînement, inférence ou lancement Kaggle.", "",
          f"Candidat : `{s['candidate_root']}`. YAML relatif `data.yaml`, quatre classes D00=0, D10=1, D20=2, D40=3.",
          "Toutes les images chinoises contenant Repair sont exclues EN ENTIER avant conversion. Ni renommage de Repair, ni négatifs artificiels, ni suppression silencieuse de ses boîtes dans une image mixte.",
          f"Source : 1977 images ; exclues : {s['filter']['repair_images']} (180 mixed, 43 Repair-only), avec 277 Repair et {sum(s['removed_target_instances'].values())} objets cibles perdus ; retenues : {s['filter']['retained_images']}.", "",
          "| Classe | B2 train inchangé | China filtré | Train B3 |", "| --- | ---: | ---: | ---: |"]
    for c in CLASSES:
        rows.append(f"| {c} | {s['splits']['train_id']['instances'][c]-s['filter']['retained_instances'][c]} | {s['filter']['retained_instances'][c]} | {s['splits']['train_id']['instances'][c]} |")
    rows += ["",f"Train : **{s['splits']['train_id']['images']} images**, dont 12673 India/Japan inchangées ; validation : **1583** inchangées. Aucune donnée test/Czech. Aucune nouvelle image chinoise sans cible. Les négatifs ID historiques sont conservés.",
             "Les images et labels ID sont des copies indépendantes identiques SHA-256 ; aucun lien, réencodage, nouveau split ou nouvelle conversion ID. Les images chinoises sont copiées depuis les entrées train du ZIP ; seuls leurs XML retenus sont convertis avec les fonctions existantes, sans +1 ni clipping.", "",
             "## Anti-fuite et groupes", "", "```json",json.dumps(s['anti_leakage'],indent=2),"```",
             "Les composantes originales incluent les images Repair exclues servant de ponts. Le filtrage ne crée pas artificiellement une indépendance des groupes restants. Les similarités internes ne sont pas une preuve de duplication réelle et ne déclenchent aucune suppression supplémentaire. ID val/test protégés ; Czech exclu de l'index et de la sélection.","",
             "## Initialisation : blocage", "", "```json",json.dumps(s['initialization'],ensure_ascii=False,indent=2),"```",
             "Le notebook B2 sauvegardé mentionne un téléchargement de l'asset v8.4.0, pas un SHA de l'initialisation. Le hash imprimé/calculé pour best.pt concerne un modèle entraîné. Il ne doit jamais être utilisé comme preuve du poids préentraîné initial. Retrouver le fichier/cache d'origine et sa provenance, ou faire valider explicitement l'écart de traçabilité avant tout B3. Aucun téléchargement réalisé.","",
             "## Protocole futur figé, sans exécution", "",
             "YOLO11n préentraîné depuis l'initialisation B2 vérifiée, 50 époques, imgsz=640, seed=42. Tous les hyperparamètres scalaires de B2 sont conservés dans b3_train_args.json ; seuls data/project/name et le retrait de save_dir dérivé changent. AdamW, lr0=0.001, batch=16, patience=10, hsv_v=0.40, Ultralytics 8.4.211, resume=False.",
             "Sélection sur les 1583 images de validation India/Japan uniquement, même évaluateur/prétraitement/precision que la baseline B2. Test ID historique inchangé et non utilisé pour choisir B3. Czech exclu de la sélection. L'ajout de données ne garantit pas une meilleure OOD ; à 50 époques, il augmente aussi le nombre de mises à jour.","",
             "## Volumes et GPU", "",
             f"Fichiers candidat : {s['candidate_files_bytes']} octets. ZIP non créé : estimation {s['Kaggle_zip']['estimated_bytes_interval']} octets, intervalle indicatif fondé sur des images déjà compressées ; pas une taille ZIP mesurée. Le package futur réutilisera ce seul candidat, sans reconstruire ID.",
             f"Coût extrapolé depuis B2 : {s['GPU_estimate']['linear_seconds_not_a_benchmark']:.1f} s pour 50 époques à environnement comparable. Ce n'est pas un benchmark B3 ; I/O, densité d'objets, GPU, quota et délai réel restent à confirmer. Aucun besoin de changer d'architecture ou de résolution n'est établi.","",
             "## Preuves et reproduction", "",
             "dataset_summary_B3.json : statistiques, géométrie par classe, contrôles et SHA. manifest_B3.csv / manifest.csv : une ligne par image, chemins relatifs, groupes, dimensions, classes et SHA. excluded_Repair_B3.csv : les 223 exclusions et les objets cibles perdus. groups_China_B3.csv conserve les membres exclus ; box_statistics_China_B3.csv contient les quantiles et seuils descriptifs.",
             "La petite aire descriptive à 640 suit round(w*h*640²,6)<32², pas AP_small COCO. L'agrandissement 512→640 ne crée pas de détail photographique. Les limites d'annotation des quatre classes et de dHash persistent. Aucun runtime Ultralytics n'a été installé ou exécuté sous Windows.","",
             "```powershell", ".\\.venv\\Scripts\\python.exe -m unittest discover -s tests -v", ".\\.venv\\Scripts\\python.exe -m src.data.build_b3_china --validate-only", "```", "",
             "**GO pour disposer d'un candidat préparé ; NO-GO pour l'entraînement tant que l'identité de l'initialisation et l'approbation humaine ne sont pas levées.** Aucun changement de B2 ni déploiement autonome autorisé."]
    return "\n".join(rows)+"\n"


def validate_existing(output, reports):
    output,reports=Path(output).resolve(),Path(reports).resolve()
    s=json.loads((reports/"dataset_summary_B3.json").read_text(encoding="utf-8"))
    for name,digest in s["source_input_sha256"].items():
        path = Path(name)
        if not path.is_absolute():
            path = Path(s["repository_root"])/path
        if sha(path) != digest:
            raise ValueError("Historical source provenance changed")
    for name,digest in s["metadata_sha256"].items():
        if sha(output/name)!=digest:
            raise ValueError("Candidate metadata changed")
    if sha(output/"manifest.csv")!=sha(reports/"manifest_B3.csv"):
        raise ValueError("Candidate/report manifests differ")
    records = read_csv(output/"manifest.csv")
    source = Path(s["historical_B2_source_root"])
    verify_files(source, [r for r in records if r["country"] in {"India", "Japan"}])
    return {"ok":True,**check_dataset(output,records,source),"training_authorized":False}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",type=Path,default=Path(r"C:\RoadGuard-Datasets\RDD2022_released_through_CRDDC2022\RDD2022\China_MotorBike.zip"))
    parser.add_argument("--source",type=Path,default=Path("data/processed/roadguard_b2_fulltrain"))
    parser.add_argument("--inventory",type=Path,default=Path("reports/data_preparation"))
    parser.add_argument("--output",type=Path,default=Path("data/processed/roadguard_b3_china_no_repair_v1"))
    parser.add_argument("--reports",type=Path,default=Path("reports/experiments/B3_multisource"))
    parser.add_argument("--b2-notebook",type=Path,default=Path.home()/"Downloads/roadguard-ood-b2.ipynb")
    parser.add_argument("--validate-only",action="store_true")
    args=parser.parse_args()
    result=validate_existing(args.output,args.reports) if args.validate_only else build(Path.cwd(),args.archive,args.source,args.inventory,args.output,args.reports,args.b2_notebook)
    if args.validate_only:print(json.dumps(result,indent=2))
    else:print(json.dumps({k:result[k] for k in ("filter","splits","anti_leakage","initialization","candidate_files_bytes","decision")},indent=2))


if __name__=="__main__":
    main()
