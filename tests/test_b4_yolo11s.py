"""SYNTHETIC data/checkpoints/API only: never imports Torch or contacts Kaggle."""

import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
import zipfile

from src.analysis import b4_runtime as b4


class FakeKaggle:
    def __init__(self, private=True, corrupt=False):
        self.private, self.corrupt = private, corrupt
        self.remote, self.versions = {}, []
        self.history = {1: {"README.txt": b"SYNTHETIC initial private dataset"}}

    def dataset_status(self, dataset: str) -> str:
        return "ready"

    def cli_status(self):
        return {"status": "ready", "current_version_number": max(self.history)}

    def selected(self, ref):
        assert ref.startswith(b4.BACKUP + "/")
        return self.history[int(ref.rsplit("/", 1)[1])]

    def dataset_list(self, mine=False, search=None):
        return [SimpleNamespace(ref=b4.BACKUP, is_private=self.private)]

    def dataset_list_files(self, dataset, page_token=None, page_size=20):
        return SimpleNamespace(files=[SimpleNamespace(name=n) for n in self.selected(dataset)], next_page_token=None)

    def dataset_create_version(self, folder, version_notes, quiet=False, convert_to_csv=True, delete_old_versions=False, dir_mode="skip"):
        self.versions.append({"version_notes": version_notes, "quiet": quiet, "convert_to_csv": convert_to_csv, "delete_old_versions": delete_old_versions})
        self.remote = {p.name: p.read_bytes() for p in Path(folder).iterdir() if p.name != "dataset-metadata.json"}
        self.history[max(self.history) + 1] = self.remote.copy()
        return SimpleNamespace(error=None)

    def dataset_download_file(self, dataset, file_name, path=None, force=False, quiet=True, licenses=[]):
        content = self.selected(dataset)[file_name]
        if self.corrupt and file_name.endswith(".rgckpt"):
            content += b"SYNTHETIC_CORRUPTION"
        (Path(path) / file_name).write_bytes(content)


class B4Tests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="SYNTHETIC_B4_")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def row(self, split="train_id", country="India", number=0):
        folder = {"train_id": "train", "val_id": "val"}[split]
        image = self.root / f"images/{folder}/{country}_SYNTHETIC_{number}.jpg"
        label = self.root / f"labels/{folder}/{country}_SYNTHETIC_{number}.txt"
        for p in (image, label):
            p.parent.mkdir(parents=True, exist_ok=True)
        image.write_bytes(f"SYNTHETIC_NOT_AN_IMAGE_{country}_{number}".encode())
        label.write_text("0 0.5 0.5 0.4 0.2\n")
        return {"split": split, "country": country, "group_id": f"SYNTHETIC_{country}_{number}",
                "category": "target_only", "image_path": image.relative_to(self.root).as_posix(),
                "label_path": label.relative_to(self.root).as_posix(), "image_sha256": b4.digest(image),
                "label_sha256": b4.digest(label), "D00": "1", "D10": "0", "D20": "0", "D40": "0"}

    def run_folder(self):
        run = self.root / "runs" / b4.NAME
        (run / "weights").mkdir(parents=True)
        (run / "weights/last.pt").write_bytes(b"SYNTHETIC_NOT_A_CHECKPOINT")
        (run / "weights/best.pt").write_bytes(b"SYNTHETIC_NOT_A_CHECKPOINT_BEST")
        (run / "weights/epoch0.pt").write_bytes(b"SYNTHETIC_PERIODIC")
        (run / "status.json").write_text('{"state":"running","last_full_checkpoint":"weights/epoch0.pt"}')
        (run / "results.csv").write_text("epoch,metric\n1,0.1\n")
        for name in ("args.yaml", "scientific_protocol.json", "pretrained_provenance.json"):
            (run / name).write_text("{}")
        return run

    def baseline(self):
        return {"model": "yolo11n.pt", "epochs": 50, "batch": 16, "imgsz": 640,
                "optimizer": "AdamW", "seed": 42, "deterministic": True, "save_period": 5,
                "hsv_v": .4, "warmup_epochs": 3.0, "lr0": .001, "lrf": .01,
                "cos_lr": False, "patience": 10, "close_mosaic": 10, "resume": False}

    def test_select_exact_B2_rows_excludes_China_without_new_sampling(self):
        row = self.row()
        china = {**row, "country": "China_MotorBike", "image_path": "images/train/China_SYNTHETIC.jpg"}
        self.assertEqual(b4.select_reference([row], [china, {**row, "width": "640"}]), [{**row, "width": "640"}])
        changed = {**row, "group_id": "different"}
        with self.assertRaises(ValueError):
            b4.select_reference([row], [changed])
        with self.assertRaises(ValueError):
            b4.select_reference([row], [row, row])

    def test_assets_classes_groups_and_source_bytes_unchanged(self):
        rows = [self.row(), self.row("val_id", "Japan", 1)]
        before = {r[k]: b4.digest(self.root / r[k]) for r in rows for k in ("image_path", "label_path")}
        stats = b4.verify_rows(self.root, rows, expected={"train_id": {"India": 1}, "val_id": {"Japan": 1}})
        self.assertEqual(stats["assets_sha_verified"], 4)
        self.assertEqual(stats["splits"]["train_id"]["instances"]["D00"], 1)
        self.assertEqual(before, {p: b4.digest(self.root / p) for p in before})
        rows[1]["group_id"] = rows[0]["group_id"]
        with self.assertRaisesRegex(ValueError, "overlap"):
            b4.verify_rows(self.root, rows, expected={"train_id": {"India": 1}, "val_id": {"Japan": 1}})

    def test_test_ID_overlap_is_blocked_using_metadata_only(self):
        row = self.row()
        with self.assertRaisesRegex(ValueError, "test ID"):
            b4.verify_rows(self.root, [row], [row], expected={"train_id": {"India": 1}})

    def test_tampered_label_unknown_class_or_box_is_rejected(self):
        row = self.row()
        path = self.root / row["label_path"]
        for text in ("4 .5 .5 .2 .2", "0 .1 .1 .8 .8", "0 nan .5 .2 .2"):
            path.write_text(text)
            row["label_sha256"] = b4.digest(path)
            with self.assertRaises(ValueError):
                b4.verify_rows(self.root, [row], expected={"train_id": {"India": 1}})

    def test_fixed_scientific_args_and_operational_checkpoint_cadence(self):
        reference = self.baseline()
        untouched = copy.deepcopy(reference)
        args = b4.training_args(reference, "yolo11s.pt", "verified.yaml", self.root / b4.NAME)
        self.assertEqual(reference, untouched)
        self.assertEqual(args["model"], "yolo11s.pt")
        self.assertEqual(args["save_period"], 1)
        self.assertEqual({k: v for k, v in reference.items() if k not in b4.OPERATIONAL},
                         {k: v for k, v in args.items() if k not in b4.OPERATIONAL})

    def test_batch_guard_disables_silent_OOM_reduction(self):
        trainer = SimpleNamespace(args=SimpleNamespace(batch=16), train_loader=SimpleNamespace(batch_size=16))
        b4.fixed_batch_guard(trainer)
        self.assertEqual(trainer._oom_retries, 3)
        trainer.train_loader.batch_size = 8
        with self.assertRaises(RuntimeError):
            b4.fixed_batch_guard(trainer)

    def test_snapshot_roundtrip_SHA_and_periodic_storage_policy(self):
        run = self.run_folder()
        archive, receipt = b4.snapshot(run, "SYNTHETIC_PROTOCOL_SHA", "running")
        self.assertNotIn("weights/epoch0.pt", receipt["files_sha256"])
        restored = b4.restore_snapshot(archive, receipt, self.root / "restore")
        self.assertEqual(restored.read_bytes(), (run / "weights/last.pt").read_bytes())
        # A second snapshot of a restored run must not duplicate its internal receipt.
        again, _ = b4.snapshot(restored.parent.parent, "SYNTHETIC_PROTOCOL_SHA", "running")
        with zipfile.ZipFile(again) as z:
            self.assertEqual(z.namelist().count("snapshot_receipt.json"), 1)
        with self.assertRaises(FileExistsError):
            b4.restore_snapshot(archive, receipt, self.root / "restore")

    def test_completed_or_tampered_snapshot_never_restarts(self):
        archive, receipt = b4.snapshot(self.run_folder(), "SYNTHETIC_PROTOCOL_SHA", "completed")
        with self.assertRaises(ValueError):
            b4.restore_snapshot(archive, receipt, self.root / "restore")
        receipt["state"] = "running"
        receipt["archive_sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            b4.restore_snapshot(archive, receipt, self.root / "restore")

    def test_backup_roundtrip_is_required_and_never_deletes_versions(self):
        api = FakeKaggle()
        backup = b4.KaggleBackup(api, self.root / "remote", "SYNTHETIC_PROTOCOL_SHA", checkpoint_validator=lambda *_: None, status_reader=api.cli_status)
        backup.require_fresh()
        receipt = backup.publish(self.run_folder(), "running")
        self.assertEqual(receipt["state"], "running")
        self.assertFalse(api.versions[0]["delete_old_versions"])
        self.assertFalse(api.versions[0]["convert_to_csv"])
        with self.assertRaisesRegex(RuntimeError, "resume"):
            backup.require_fresh()

    def test_public_or_unverifiable_backup_and_corrupt_readback_are_blocked(self):
        for private in (False, None):
            with self.assertRaises(RuntimeError):
                b4.KaggleBackup(FakeKaggle(private), self.root / str(private), "sha").require_private()
        with self.assertRaisesRegex(ValueError, "snapshot SHA"):
            api = FakeKaggle(corrupt=True)
            b4.KaggleBackup(api, self.root / "remote", "sha", checkpoint_validator=lambda *_: None, status_reader=api.cli_status).publish(self.run_folder(), "running")

    def test_resume_requires_optimizer_architecture_seed_and_unstripped_epoch(self):
        args = {**self.baseline(), "model": "/old/weights/last.pt", "name": b4.NAME}
        checkpoint = {"epoch": 5, "optimizer": {}, "ema": SimpleNamespace(yaml={"scale": "s", "nc": 4}, names=dict(enumerate(b4.CLASSES))),
                      "version": b4.VERSION, "train_args": args}
        b4.assert_resume_checkpoint(checkpoint, self.baseline())
        for key, value in (("epoch", -1), ("optimizer", None), ("version", "wrong")):
            with self.assertRaises(ValueError):
                b4.assert_resume_checkpoint({**checkpoint, key: value}, self.baseline())
        checkpoint["train_args"]["seed"] = 43
        with self.assertRaises(ValueError):
            b4.assert_resume_checkpoint(checkpoint, self.baseline())

    def test_local_training_is_blocked_before_importing_GPU_dependencies(self):
        with self.assertRaisesRegex(RuntimeError, "Kaggle"):
            b4.train(self.root, self.root, self.root / "not.pt", self.root / "work")


if __name__ == "__main__":
    unittest.main()
