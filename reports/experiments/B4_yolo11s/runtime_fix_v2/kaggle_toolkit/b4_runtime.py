"""Frozen B4 Kaggle runtime; importing this module never imports Torch or trains."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import tempfile
import time
import uuid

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
                save_dir=str(Path(output).resolve()), save_period=1, resume=False, exist_ok=False)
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


# Shared transport is copied into the standalone Kaggle toolkit as well.
if __package__:
    from src.analysis.b4_backup import (KaggleBackup, snapshot, restore_snapshot,
                                       transport_probe, verify_transport_proof)
else:
    from b4_backup import (KaggleBackup, snapshot, restore_snapshot,
                           transport_probe, verify_transport_proof)


def fixed_batch_guard(trainer):
    if trainer.args.batch != 16 or trainer.train_loader.batch_size != 16:
        raise RuntimeError("B4 batch must remain 16; a new protocol approval is required")
    # 8.4.211 sets this counter to zero before entering the epoch loop.
    # Setting it at each epoch start makes its OOM handler raise immediately.
    trainer._oom_retries = 3


def assert_resume_checkpoint(ckpt, b2, *, require_remaining=True):
    limit = b2["epochs"] - (1 if require_remaining else 0)
    if not 0 <= ckpt.get("epoch", -1) < limit or ckpt.get("optimizer") is None or ckpt.get("version") != VERSION:
        raise ValueError("Stripped/completed/incompatible checkpoint cannot resume")
    saved = ckpt["train_args"]
    if saved.get("name") != NAME or getattr(ckpt.get("ema"), "yaml", {}).get("scale") != "s":
        raise ValueError("Not the B4 architecture/run")
    if any(saved.get(k) != v for k, v in b2.items() if k not in OPERATIONAL):
        raise ValueError("Resumed scientific arguments differ from B2")
    ema = ckpt["ema"]
    names = getattr(ema, "names", {})
    if names != dict(enumerate(CLASSES)) or getattr(ema, "yaml", {}).get("nc") != 4:
        raise ValueError("Checkpoint class mapping differs")


def trainer_path_guard(trainer, expected, token):
    """Explicit save_dir plus an exclusive reservation; never trust project/name."""
    expected = Path(expected).resolve()
    if Path(trainer.save_dir).resolve() != expected or Path(trainer.args.save_dir).resolve() != expected:
        raise RuntimeError("Trainer save_dir differs from the reserved B4 path")
    if (expected / "run_reservation.txt").read_text() != token:
        raise RuntimeError("B4 run reservation differs")
    for actual, wanted in ((trainer.wdir, expected / "weights"), (trainer.last, expected / "weights/last.pt"),
                           (trainer.best, expected / "weights/best.pt")):
        if Path(actual).resolve() != wanted:
            raise RuntimeError("Trainer checkpoint path differs")
    return Path(trainer.save_dir).resolve()


def validate_checkpoint_files(run, state, b2, load):
    """load is injected for CPU-only tests; production uses trusted torch.load."""
    run = Path(run)
    status = json.loads((run / "status.json").read_text())
    source = status.get("last_full_checkpoint") if state in {"completed", "evaluated"} else "weights/last.pt"
    if not source:
        raise ValueError("Full checkpoint source missing")
    last = safe_path(run, source)
    checkpoint = load(last)
    assert_resume_checkpoint(checkpoint, b2, require_remaining=False)
    expected_epoch = status.get("epoch")
    if expected_epoch is not None and checkpoint["epoch"] + 1 != expected_epoch:
        raise ValueError("Checkpoint/status epoch differs")
    return checkpoint


def train(toolkit, root, pretrained, work, resume_archive=None, resume_receipt=None, *, transport_proof=None):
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
    if transport_proof is None:
        raise RuntimeError("The real two-version Kaggle transport probe must pass before training")
    verify_transport_proof(backup, transport_proof)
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
        with tempfile.TemporaryDirectory(dir=backup.work, prefix="resume_verify_") as temporary:
            remote = backup.fetch(receipt, temporary)
            if digest(remote) != digest(resume_archive):
                raise ValueError("Local resume archive differs from its pinned remote version")
        checkpoint = restore_snapshot(resume_archive, receipt, out)
    else:
        out.mkdir(parents=True, exist_ok=False)
        checkpoint = None
    token = uuid.uuid4().hex
    # A restored reservation is evidence, never silently overwritten.
    if (out / "run_reservation.txt").exists():
        (out / "run_reservation.txt").rename(out / ("previous_reservation_" + token + ".txt"))
    (out / "run_reservation.txt").write_text(token)
    for source, target in (("protocol.json", "scientific_protocol.json"), ("pretrained.json", "pretrained_provenance.json")):
        destination = out / target
        if destination.exists():
            if digest(destination) != digest(Path(toolkit) / source):
                raise ValueError("Restored protocol/pretrained provenance differs")
        else:
            shutil.copy2(Path(toolkit) / source, destination)
    provenance_dir = out / ("input_provenance_resume_" + uuid.uuid4().hex if checkpoint else "input_provenance")
    provenance_dir.mkdir(exist_ok=False)
    for name in ("b2_manifest.csv", "protected_id.json", "b2_args.json", "b4_runtime.py", "b4_backup.py", "e4_validate.py", "kaggle_test_runtime.py", "kaggle_b3_inputs.py"):
        shutil.copy2(Path(toolkit) / name, provenance_dir / name)
    for name in ("train_id.txt", "val_id.txt", "data.yaml", "b4_args.json", "preflight.json"):
        shutil.copy2(Path(work) / name, provenance_dir / name)
    write_json(out / "status.json", {"experiment": NAME, "state": "resume_preflight" if checkpoint else "preflight",
               "training_started": checkpoint is not None}, replace=True)
    # Actual upload and download must succeed BEFORE loading/initializing CUDA.
    backup.publish(out, "resume_preflight" if checkpoint else "preflight")
    import torch
    from ultralytics import YOLO
    from ultralytics.cfg import get_save_dir
    from types import SimpleNamespace
    if get_save_dir(SimpleNamespace(**args)) != out.resolve():
        raise RuntimeError("Ultralytics resolved an incremented/unexpected save_dir")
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
    backup.checkpoint_validator = lambda run, state: validate_checkpoint_files(
        run, state, b2, lambda file: torch.load(file, map_location="cpu", weights_only=False))

    def check_effective(trainer):
        trainer_path_guard(trainer, out, token)
        if any(getattr(trainer.args, k, object()) != v for k, v in b2.items() if k not in OPERATIONAL):
            raise RuntimeError("Effective training arguments differ from historical B2")

    # 8.4.211 invokes this before dataset loading/model setup, unlike *_end.
    model.add_callback("on_pretrain_routine_start", check_effective)

    def save_epoch(trainer):
        actual = trainer_path_guard(trainer, out, token)
        if int(trainer.args.batch) != 16:
            raise RuntimeError("Batch drift")
        periodic = actual / f"weights/epoch{trainer.epoch}.pt"
        if not periodic.is_file() or digest(periodic) != digest(trainer.last):
            raise ValueError("Raw periodic checkpoint differs from last.pt")
        write_json(actual / "status.json", {"experiment": NAME, "state": "running", "training_started": True,
                   "epoch": trainer.epoch + 1, "batch": trainer.args.batch,
                   "last_full_checkpoint": periodic.relative_to(actual).as_posix()}, replace=True)
        backup.publish(actual, "running")  # Raises and stops training on failed persistence.

    model.add_callback("on_model_save", save_epoch)
    write_json(out / "status.json", {"experiment": NAME, "state": "starting", "training_started": True,
               "resumed": checkpoint is not None}, replace=True)
    backup.publish(out, "starting")  # Sticky history; deliberately no resumable checkpoint yet.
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
    previous = json.loads((out / "status.json").read_text())
    write_json(out / "status.json", {**previous, "experiment": NAME, "state": "completed", "training_started": True,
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
    parser.add_argument("--transport-proof", type=Path)
    args = parser.parse_args()
    if bool(args.resume_archive) != bool(args.resume_receipt):
        parser.error("Resume archive and receipt must be provided together")
    if args.execute_training:
        print(train(args.toolkit, args.dataset, args.pretrained, args.work, args.resume_archive, args.resume_receipt,
                    transport_proof=args.transport_proof))
    else:
        print(json.dumps(prepare_inputs(args.toolkit, args.dataset, args.pretrained, args.work), indent=2))


if __name__ == "__main__":
    main()
