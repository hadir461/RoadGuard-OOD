"""Frozen B4 Kaggle runtime; importing this module never imports Torch or trains."""

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import shutil
import tempfile
import time
import uuid
import zipfile

if __package__:
    from src.data.kaggle_b3_inputs import label_counts
    from src.analysis.e4_validate import FIXED as EVAL_FIXED, extract_metrics, validate_effective
else:
    from kaggle_b3_inputs import label_counts
    from e4_validate import FIXED as EVAL_FIXED, extract_metrics, validate_effective

NAME = "B4_yolo11s_ID_control_seed42"
VERSION = "8.4.211"
BACKUP = "hadirfelli/roadguard-b4-yolo11s-backups-seed42"
CLASSES = ("D00", "D10", "D20", "D40")
B2_SHA = "ba69e6f703a7a3bf4b08019ea6870bb6c2a9ddf500f0859f8723dc5f66819731"
S_SHA = "85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5"
COUNTRIES = {"train_id": {"India": 5718, "Japan": 6955}, "val_id": {"India": 713, "Japan": 870}}
OPERATIONAL = {"model", "data", "project", "name", "save_dir", "save_period", "resume", "exist_ok"}


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_json(path, data, replace=False):
    path = Path(path)
    content = json.dumps(data, sort_keys=True, indent=2, default=str) + "\n"
    if replace:
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(content, encoding="utf-8")
        temporary.replace(path)  # Only status files inside this new run.
    else:
        with path.open("x", encoding="utf-8") as stream:
            stream.write(content)


def safe_path(root, name):
    p = PurePosixPath(name)
    if not name or p.is_absolute() or p.as_posix() != name or any(x in {".", ".."} for x in p.parts) or ":" in name or "\\" in name:
        raise ValueError(f"Unsafe path: {name}")
    root = Path(root).resolve()
    candidate = root / name
    if not candidate.resolve().is_relative_to(root) or any(p.is_symlink() for p in [candidate, *candidate.parents] if p.is_relative_to(root)):
        raise ValueError("Link or path escape")
    return candidate


def select_reference(reference, candidate):
    """Exact historical identity, including hashes, categories and group IDs."""
    wanted = {r["image_path"]: r for r in reference}
    selected = [r for r in candidate if r["country"] in {"India", "Japan"}]
    if len(wanted) != len(reference) or len({r["image_path"] for r in selected}) != len(selected):
        raise ValueError("Duplicate manifest image")
    found = {r["image_path"]: r for r in selected}
    if wanted.keys() != found.keys():
        raise ValueError("India/Japan set differs from B2")
    for name, row in wanted.items():
        if any(found[name].get(k) != v for k, v in row.items()):
            raise ValueError(f"Historical B2 row changed: {name}")
    return [found[r["image_path"]] for r in reference]


def verify_rows(root, rows, protected=(), expected=COUNTRIES, progress=False):
    root = Path(root).resolve()
    counts = {s: dict(Counter(r["country"] for r in rows if r["split"] == s)) for s in expected}
    if counts != expected or any(r["split"] not in expected for r in rows):
        raise ValueError("Frozen split/country counts differ")
    paths, groups, hashes = set(), {}, {}
    protected_groups = {r["group_id"] for r in protected}
    protected_hashes = {r["image_sha256"] for r in protected}
    stats = {s: {"images": 0, "empty_labels": 0, "instances": dict.fromkeys(CLASSES, 0)} for s in expected}
    for i, row in enumerate(rows, 1):
        split = row["split"]
        folder = {"train_id": "train", "val_id": "val"}[split]
        image = PurePosixPath(row["image_path"])
        if len(image.parts) != 3 or image.parts[:2] != ("images", folder):
            raise ValueError("Wrong image partition")
        label = image.with_suffix(".txt").as_posix().replace("images/", "labels/", 1)
        if row["label_path"] != label:
            raise ValueError("Image/label association differs")
        for key in ("image", "label"):
            name = row[key + "_path"]
            if name.casefold() in paths or digest(safe_path(root, name)) != row[key + "_sha256"]:
                raise ValueError(f"Duplicate path or changed SHA: {name}")
            paths.add(name.casefold())
        numbers = label_counts(safe_path(root, label).read_text(encoding="utf-8"))
        if numbers != {c: int(row[c]) for c in CLASSES}:
            raise ValueError("Label class counts differ")
        for mapping, key in ((groups, row["group_id"]), (hashes, row["image_sha256"])):
            if key in mapping and mapping[key] != split:
                raise ValueError("Train/validation group or image overlap")
            mapping[key] = split
        if row["group_id"] in protected_groups or row["image_sha256"] in protected_hashes:
            raise ValueError("Overlap with frozen test ID metadata")
        stats[split]["images"] += 1
        stats[split]["empty_labels"] += not sum(numbers.values())
        for c in CLASSES:
            stats[split]["instances"][c] += numbers[c]
        if progress and i % 4000 == 0:
            print(f"B4 read-only SHA/labels {i}/{len(rows)}", flush=True)
    return {"countries": counts, "splits": stats, "assets_sha_verified": len(paths), "overlap_detected": False}


def training_args(b2, model, data, output):
    args = {k: v for k, v in b2.items() if k != "save_dir"}
    args.update(model=str(model), data=str(data), project=str(Path(output).parent), name=Path(output).name,
                save_period=1, resume=False, exist_ok=False)
    if any(args.get(k) != v for k, v in b2.items() if k not in OPERATIONAL):
        raise ValueError("Scientific argument changed")
    return args


def toolkit_protocol(toolkit):
    toolkit = Path(toolkit)
    p = json.loads((toolkit / "protocol.json").read_text())
    for name, sha in p["toolkit_sha256"].items():
        if digest(safe_path(toolkit, name)) != sha:
            raise ValueError(f"Toolkit SHA differs: {name}")
    return p


def prepare_inputs(toolkit, root, pretrained, output):
    toolkit, root, pretrained, output = map(Path, (toolkit, root, pretrained, output))
    p = toolkit_protocol(toolkit)
    if digest(root / "manifest.csv") not in p["allowed_dataset_manifests"]:
        raise ValueError("Attach the verified B2 or B3 package")
    if json.loads((root / "data.yaml").read_text()) != {"train": "images/train", "val": "images/val", "names": list(CLASSES)}:
        raise ValueError("Class mapping/YAML changed")
    rows = select_reference(read_csv(toolkit / "b2_manifest.csv"), read_csv(root / "manifest.csv"))
    stats = verify_rows(root, rows, json.loads((toolkit / "protected_id.json").read_text()), progress=True)
    if pretrained.name != "yolo11s.pt" or digest(pretrained) != S_SHA:
        raise ValueError("Official YOLO11s pretrained SHA/name differs")
    output.mkdir(parents=True, exist_ok=False)
    for split, file in (("train_id", "train_id.txt"), ("val_id", "val_id.txt")):
        (output / file).write_text("".join(str(safe_path(root, r["image_path"]).resolve()) + "\n" for r in rows if r["split"] == split), encoding="utf-8")
    # Absolute lists point directly at read-only inputs; labels derive from each image path.
    data = {"path": str(output.resolve()), "train": "train_id.txt", "val": "val_id.txt", "names": list(CLASSES)}
    write_json(output / "data.yaml", data)
    b2 = json.loads((toolkit / "b2_args.json").read_text())
    args = training_args(b2, pretrained.resolve(), (output / "data.yaml").resolve(), output / "runs" / NAME)
    write_json(output / "b4_args.json", args)
    write_json(output / "preflight.json", {"dataset": str(root.resolve()), "stats": stats, "protocol_sha256": digest(toolkit / "protocol.json"),
               "pretrained_sha256": digest(pretrained), "training_started": False})
    return args


def snapshot(run, protocol_sha, state):
    """Only this run's artifacts; a checkpoint snapshot keeps its optimizer state."""
    run = Path(run)
    name = f"b4_snapshot_{uuid.uuid4().hex}.zip"
    archive = run.parent / name
    files = [p for p in run.rglob("*") if p.is_file() and p.suffix.lower() in {".pt", ".csv", ".yaml", ".json", ".txt", ".py", ".png", ".jpg"}]
    # Periodic checkpoints remain local; last.pt before stripping is archived each epoch.
    files = [p for p in files if not p.name.startswith("epoch") and p.name != "snapshot_receipt.json"]
    hashes = {p.relative_to(run).as_posix(): digest(p) for p in files}
    receipt = {"experiment": NAME, "protocol_sha256": protocol_sha, "state": state, "files_sha256": hashes}
    with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for p in files:
            z.write(p, p.relative_to(run).as_posix())
        z.writestr("snapshot_receipt.json", json.dumps(receipt, sort_keys=True))
    with zipfile.ZipFile(archive) as z:
        if z.testzip() is not None:
            raise ValueError("Snapshot CRC error")
    return archive, {**receipt, "archive": archive.name, "archive_sha256": digest(archive)}


def restore_snapshot(archive, receipt, destination):
    destination = Path(destination)
    if digest(archive) != receipt["archive_sha256"] or receipt["experiment"] != NAME:
        raise ValueError("Snapshot provenance differs")
    if receipt["state"] not in {"running", "interrupted"}:
        raise ValueError("Only an interrupted/in-progress checkpoint can resume")
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        if len(names) != len(set(n.casefold() for n in names)) or z.testzip() is not None:
            raise ValueError("Snapshot duplicate/CRC error")
        if set(names) != set(receipt["files_sha256"]) | {"snapshot_receipt.json"}:
            raise ValueError("Snapshot member set differs")
        for name in names:
            safe_path(destination, name)
            if z.getinfo(name).external_attr >> 16 & 0o170000 == 0o120000:
                raise ValueError("Snapshot symbolic link forbidden")
        internal = json.loads(z.read("snapshot_receipt.json"))
        if any(internal[k] != receipt[k] for k in ("experiment", "protocol_sha256", "state", "files_sha256")):
            raise ValueError("Internal receipt differs")
        for name, expected in receipt["files_sha256"].items():
            if hashlib.sha256(z.read(name)).hexdigest() != expected:
                raise ValueError("Snapshot member SHA differs")
        if "weights/last.pt" not in receipt["files_sha256"]:
            raise ValueError("No resumable last.pt")
        destination.mkdir(parents=True, exist_ok=False)
        for name in names:
            p = safe_path(destination, name)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(z.read(name))
    return destination / "weights/last.pt"


class KaggleBackup:
    """Remote upload + byte-for-byte readback; never creates a public dataset."""

    def __init__(self, api, work, protocol_sha):
        self.api, self.work, self.protocol_sha = api, Path(work), protocol_sha
        self.work.mkdir(parents=True, exist_ok=True)

    def require_private(self):
        matches = [d for d in self.api.dataset_list(mine=True, search=BACKUP.split("/")[1]) or [] if getattr(d, "ref", None) == BACKUP]
        if len(matches) != 1:
            raise RuntimeError("Create/attach the distinct private B4 backup dataset first")
        d = matches[0]
        flag = next((getattr(d, k) for k in ("is_private", "isPrivate", "private") if hasattr(d, k)), None)
        if flag is not True:
            raise RuntimeError("Cannot positively verify that B4 backup dataset is private; stop")

    def remote_receipts(self):
        result, token = [], None
        while True:
            page = self.api.dataset_list_files(BACKUP, page_token=token, page_size=100)
            result.extend(f.name for f in page.files if f.name.startswith("receipt_") and f.name.endswith(".json"))
            token = page.next_page_token
            if not token:
                return result

    def require_fresh(self):
        self.require_private()
        for name in self.remote_receipts():
            folder = self.work / uuid.uuid4().hex
            folder.mkdir()
            self.api.dataset_download_file(BACKUP, name, path=str(folder), quiet=True)
            receipt = json.loads((folder / name).read_text())
            if receipt["state"] != "preflight" or any(n.endswith(".pt") for n in receipt.get("files_sha256", {})):
                raise RuntimeError("Existing B4 training snapshot: resume or stop, never start from zero")

    def publish(self, run, state):
        self.require_private()
        archive, receipt = snapshot(run, self.protocol_sha, state)
        with tempfile.TemporaryDirectory(prefix="upload_", dir=self.work) as temporary:
            stage = Path(temporary)
            shutil.copy2(archive, stage / archive.name)
            receipt_name = "receipt_" + archive.stem + ".json"
            write_json(stage / receipt_name, receipt)
            write_json(stage / "dataset-metadata.json", {"id": BACKUP, "title": "RoadGuard B4 YOLO11s backups seed42"})
            response = self.api.dataset_create_version(str(stage), version_notes=f"{NAME}: {state}", quiet=True,
                                                      convert_to_csv=False, delete_old_versions=False)
            if getattr(response, "error", None):
                raise RuntimeError("Kaggle rejected backup version")
        last_error = None
        for _ in range(36):
            with tempfile.TemporaryDirectory(prefix="readback_", dir=self.work) as temporary:
                downloaded = Path(temporary)
                try:
                    self.api.dataset_download_file(BACKUP, receipt_name, path=str(downloaded), quiet=True)
                    remote = json.loads((downloaded / receipt_name).read_text())
                    if remote != receipt:
                        raise ValueError("Remote receipt differs")
                    self.api.dataset_download_file(BACKUP, archive.name, path=str(downloaded), quiet=True)
                    got = downloaded / archive.name
                    if digest(got) != receipt["archive_sha256"]:
                        raise ValueError("Remote snapshot SHA differs")
                    with zipfile.ZipFile(got) as z:
                        if z.testzip() is not None:
                            raise ValueError("Remote snapshot CRC differs")
                    return receipt
                except ValueError:
                    raise
                except Exception as error:
                    last_error = error
            time.sleep(5)
        raise RuntimeError("Remote backup readback not verified; GPU launch/continuation blocked") from last_error


def fixed_batch_guard(trainer):
    if trainer.args.batch != 16 or trainer.train_loader.batch_size != 16:
        raise RuntimeError("B4 batch must remain 16; a new protocol approval is required")
    # 8.4.211 sets this counter to zero before entering the epoch loop.
    # Setting it at each epoch start makes its OOM handler raise immediately.
    trainer._oom_retries = 3


def assert_resume_checkpoint(ckpt, b2):
    if not 0 <= ckpt.get("epoch", -1) < b2["epochs"] - 1 or ckpt.get("optimizer") is None or ckpt.get("version") != VERSION:
        raise ValueError("Stripped/completed/incompatible checkpoint cannot resume")
    saved = ckpt["train_args"]
    if saved.get("name") != NAME or getattr(ckpt.get("ema"), "yaml", {}).get("scale") != "s":
        raise ValueError("Not the B4 architecture/run")
    if any(saved.get(k) != v for k, v in b2.items() if k not in OPERATIONAL):
        raise ValueError("Resumed scientific arguments differ from B2")


def train(toolkit, root, pretrained, work, resume_archive=None, resume_receipt=None):
    if not Path("/kaggle/input").is_dir() or not Path(work).resolve().is_relative_to(Path("/kaggle/working")):
        raise RuntimeError("Training is restricted to an explicit Kaggle working directory")
    from importlib.metadata import version
    if version("ultralytics") != VERSION or version("kaggle") != "2.2.5":
        raise RuntimeError("Pinned Kaggle/Ultralytics versions differ")
    p = toolkit_protocol(toolkit)
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()  # Environment/Kaggle Secrets; never print credentials.
    backup = KaggleBackup(api, Path(work).parent / ("b4_backup_" + uuid.uuid4().hex), digest(Path(toolkit) / "protocol.json"))
    if not resume_archive:
        backup.require_fresh()
    else:
        backup.require_private()
    args = prepare_inputs(toolkit, root, pretrained, work)
    out = Path(work) / "runs" / NAME
    if resume_archive:
        receipt = json.loads(Path(resume_receipt).read_text())
        if receipt["protocol_sha256"] != backup.protocol_sha:
            raise ValueError("Resume protocol differs")
        checkpoint = restore_snapshot(resume_archive, receipt, out)
    else:
        out.mkdir(parents=True, exist_ok=False)
        checkpoint = None
    shutil.copy2(Path(toolkit) / "protocol.json", out / "scientific_protocol.json")
    shutil.copy2(Path(toolkit) / "pretrained.json", out / "pretrained_provenance.json")
    provenance_dir = out / ("input_provenance_resume_" + uuid.uuid4().hex if checkpoint else "input_provenance")
    provenance_dir.mkdir(exist_ok=False)
    for name in ("b2_manifest.csv", "protected_id.json", "b2_args.json", "b4_runtime.py", "e4_validate.py", "kaggle_test_runtime.py", "kaggle_b3_inputs.py"):
        shutil.copy2(Path(toolkit) / name, provenance_dir / name)
    for name in ("train_id.txt", "val_id.txt", "data.yaml", "b4_args.json", "preflight.json"):
        shutil.copy2(Path(work) / name, provenance_dir / name)
    write_json(out / "status.json", {"experiment": NAME, "state": "resume_preflight" if checkpoint else "preflight",
               "training_started": checkpoint is not None}, replace=True)
    # Actual upload and download must succeed BEFORE loading/initializing CUDA.
    backup.publish(out, "running" if checkpoint else "preflight")
    import torch
    from ultralytics import YOLO
    if not torch.cuda.is_available() or "T4" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Select Tesla T4 GPU 0; do not silently change device/batch")
    if checkpoint:
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
        assert_resume_checkpoint(ckpt, json.loads((Path(toolkit) / "b2_args.json").read_text()))
    model = YOLO(str(checkpoint or pretrained))
    environment = out / "environment.json"
    if environment.exists():
        environment = out / ("environment_resume_" + uuid.uuid4().hex + ".json")
    write_json(environment, {"torch": torch.__version__, "ultralytics": VERSION,
               "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0), "kaggle": version("kaggle")})
    model.add_callback("on_train_epoch_start", fixed_batch_guard)
    b2 = json.loads((Path(toolkit) / "b2_args.json").read_text())

    def check_effective(trainer):
        if any(getattr(trainer.args, k, object()) != v for k, v in b2.items() if k not in OPERATIONAL):
            raise RuntimeError("Effective training arguments differ from historical B2")

    model.add_callback("on_pretrain_routine_end", check_effective)

    def save_epoch(trainer):
        if int(trainer.args.batch) != 16:
            raise RuntimeError("Batch drift")
        write_json(out / "status.json", {"experiment": NAME, "state": "running", "training_started": True,
                   "epoch": trainer.epoch + 1, "batch": trainer.args.batch}, replace=True)
        backup.publish(out, "running")  # Raises and stops training on failed persistence.

    model.add_callback("on_model_save", save_epoch)
    write_json(out / "status.json", {"experiment": NAME, "state": "starting", "training_started": True,
               "resumed": checkpoint is not None}, replace=True)
    backup.publish(out, "running")
    started = time.monotonic()
    try:
        if checkpoint:
            model.train(resume=True, data=args["data"], save_dir=str(out), device="0", save_period=1)
        else:
            model.train(**args)
    except Exception:
        write_json(out / "status.json", {"experiment": NAME, "state": "interrupted", "training_started": True}, replace=True)
        # Keep all local files. Do not hide the original failure behind a second upload.
        raise
    write_json(out / "status.json", {"experiment": NAME, "state": "completed", "training_started": True,
               "wall_seconds_including_backups": time.monotonic() - started,
               "checkpoint_bytes": (out / "weights/best.pt").stat().st_size,
               "best_checkpoint_sha256": digest(out / "weights/best.pt")}, replace=True)
    backup.publish(out, "completed")
    return out


def evaluate_pair(toolkit, work, b2, b4, output):
    """Future matched validation only; never called by preparation or training."""
    if not Path("/kaggle/input").is_dir() or digest(b2) != B2_SHA:
        raise RuntimeError("Kaggle and verified B2 required")
    toolkit, work = Path(toolkit), Path(work)
    toolkit_protocol(toolkit)
    preflight = json.loads((work / "preflight.json").read_text())
    if preflight["protocol_sha256"] != digest(toolkit / "protocol.json"):
        raise ValueError("Prepared validation protocol differs")
    root = Path(preflight["dataset"])
    rows = read_csv(toolkit / "b2_manifest.csv")
    verify_rows(root, [r for r in rows if r["split"] == "val_id"], expected={"val_id": COUNTRIES["val_id"]})
    for split, name in (("train_id", "train_id.txt"), ("val_id", "val_id.txt")):
        expected = [str(safe_path(root, r["image_path"]).resolve()) for r in rows if r["split"] == split]
        if (work / name).read_text().splitlines() != expected:
            raise ValueError("Training/validation image list changed")
    data = work / "data.yaml"
    if json.loads(data.read_text()) != {"path": str(work.resolve()), "train": "train_id.txt", "val": "val_id.txt", "names": list(CLASSES)}:
        raise ValueError("Evaluation YAML changed")
    status = json.loads((Path(b4).parent.parent / "status.json").read_text())
    if status["experiment"] != NAME or status["state"] != "completed" or Path(b4).name != "best.pt":
        raise ValueError("Only the frozen completed B4 best.pt can be evaluated")
    if digest(b4) != status["best_checkpoint_sha256"]:
        raise ValueError("B4 best.pt changed after training completion")
    from importlib.metadata import version
    if version("ultralytics") != VERSION:
        raise RuntimeError("Ultralytics version differs")
    from ultralytics import YOLO
    output = Path(output)
    run = Path(b4).parent.parent
    if not output.resolve().is_relative_to(run.resolve()):
        raise ValueError("Keep comparison in a new subdirectory of the B4 run for final archival")
    output.mkdir(parents=True, exist_ok=False)
    records = {}
    for name, checkpoint in (("B2", b2), ("B4", b4)):
        model = YOLO(str(checkpoint))
        result = model.val(data=str(data), imgsz=640, batch=16, **EVAL_FIXED,
                           project=str(output), name=name, exist_ok=False)
        validate_effective(vars(model.validator.args), 16, 640)
        records[name] = {"checkpoint_sha256": digest(checkpoint), **extract_metrics(result), "speed_ms_per_image": result.speed}
    records["comparison"] = {"matched_map50_95_gain": records["B4"]["map50_95"] - records["B2"]["map50_95"],
             "gain_vs_historical_maximum": records["B4"]["map50_95"] - .21214,
             "promotion": "human_decision_pending_per_class_and_target_CPU_latency", "ood_used": False}
    write_json(output / "matched_validation.json", records)
    with (output / "class_comparison.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["model", "class", "map50", "map50_95"])
        writer.writeheader()
        for name in ("B2", "B4"):
            for c in CLASSES:
                writer.writerow({"model": name, "class": c, "map50": records[name]["per_class_map50"][c],
                                 "map50_95": records[name]["per_class_map50_95"][c]})
    archive, receipt = snapshot(run, digest(toolkit / "protocol.json"), "evaluated")
    records["final_archive"] = {"path": str(archive), "sha256": receipt["archive_sha256"]}
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--toolkit", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--pretrained", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--execute-training", action="store_true")
    parser.add_argument("--resume-archive", type=Path)
    parser.add_argument("--resume-receipt", type=Path)
    args = parser.parse_args()
    if bool(args.resume_archive) != bool(args.resume_receipt):
        parser.error("Resume archive and receipt must be provided together")
    if args.execute_training:
        print(train(args.toolkit, args.dataset, args.pretrained, args.work, args.resume_archive, args.resume_receipt))
    else:
        print(json.dumps(prepare_inputs(args.toolkit, args.dataset, args.pretrained, args.work), indent=2))


if __name__ == "__main__":
    main()
