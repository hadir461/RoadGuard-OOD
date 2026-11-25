"""SYNTHETIC transport/checkpoints/trainers; no Kaggle credentials, GPU or Torch."""

import ast
import copy
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace, ModuleType
import unittest
from unittest.mock import patch
import zipfile

from src.analysis import b4_runtime as b4
from src.analysis import b4_backup as transport
from test_b4_yolo11s import FakeKaggle


class B4RuntimeFixTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="SYNTHETIC_B4_FIX_")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.api = FakeKaggle()
        self.backup = b4.KaggleBackup(self.api, self.root / "backup", "SYNTHETIC_SHA", attempts=1, delay=0, status_reader=self.api.cli_status)

    def probe(self):
        run = self.root / "probe"
        run.mkdir()
        (run / "probe.txt").write_text("SYNTHETIC probe")
        (run / "status.json").write_text('{"state":"transport_probe","training_started":false}')
        return run

    def checkpoint(self):
        return {"epoch": 0, "optimizer": {"SYNTHETIC": True}, "version": b4.VERSION,
                "ema": SimpleNamespace(yaml={"scale": "s", "nc": 4}, names=dict(enumerate(b4.CLASSES))),
                "train_args": {"name": b4.NAME, "epochs": 50, "seed": 42}}

    def test_opaque_transport_and_old_version_restoration_after_new_version(self):
        proof_path = b4.transport_probe(self.backup, self.root / "real_probe_mocked")
        proof = b4.verify_transport_proof(self.backup, proof_path)
        first, second = proof["receipts"]
        self.assertEqual((first["dataset_version"], second["dataset_version"]), (2, 3))
        self.assertNotIn(first["archive"], self.api.history[3])
        self.assertIn(first["archive"], self.api.history[2])
        self.assertTrue(first["archive"].endswith(".rgckpt"))
        for options in self.api.versions:
            self.assertIs(options["delete_old_versions"], False)
        self.backup.require_fresh()  # A probe is not a fake training checkpoint.
        self.assertEqual(len(list(self.backup.work.glob("*.rgckpt"))), 1)

    def test_archive_decompressed_or_missing_blocks_publish(self):
        original = self.api.dataset_create_version

        def unzip_on_server(folder, **kwargs):
            response = original(folder, **kwargs)
            latest = self.api.history[max(self.api.history)]
            for name in list(latest):
                if name.endswith(".rgckpt"):
                    with zipfile.ZipFile(io.BytesIO(latest.pop(name))) as z:
                        latest.update({"auto_extracted/" + n: z.read(n) for n in z.namelist()})
            return response

        self.api.dataset_create_version = unzip_on_server
        with self.assertRaisesRegex(RuntimeError, "auto-extracted"):
            self.backup.publish(self.probe(), "transport_probe")
        self.assertEqual(len(list(self.backup.work.glob("pending_*.rgckpt"))), 1)

    def test_inconsistent_receipt_blocks_publish(self):
        original = self.api.dataset_download_file

        def corrupt_receipt(ref, name, path, **kwargs):
            original(ref, name, path, **kwargs)
            if name.startswith("receipt_"):
                p = Path(path) / name
                r = json.loads(p.read_text())
                r["protocol_sha256"] = "WRONG"
                p.write_text(json.dumps(r))

        self.api.dataset_download_file = corrupt_receipt
        with self.assertRaisesRegex(ValueError, "receipt"):
            self.backup.publish(self.probe(), "transport_probe")

    def test_upload_failure_keeps_local_files_and_pending_archive(self):
        run = self.probe()
        before = b4.digest(run / "probe.txt")
        self.api.dataset_create_version = lambda *a, **k: SimpleNamespace(error="SYNTHETIC_REJECTION")
        with self.assertRaisesRegex(RuntimeError, "rejected"):
            self.backup.publish(run, "transport_probe")
        self.assertEqual(b4.digest(run / "probe.txt"), before)
        self.assertTrue(list(self.backup.work.glob("pending_*.rgckpt")))
        with self.assertRaisesRegex(RuntimeError, "Pending"):
            self.backup.publish(run, "transport_probe")

    def test_sha_signature_crc_members_and_internal_receipt(self):
        archive, receipt = b4.snapshot(self.probe(), "SYNTHETIC_SHA", "transport_probe")
        transport.validate_snapshot(archive, receipt)
        bad = {**receipt, "archive_sha256": "0" * 64}
        with self.assertRaisesRegex(ValueError, "SHA"):
            transport.validate_snapshot(archive, bad)
        broken = self.root / "broken.rgckpt"
        broken.write_bytes(b"SYNTHETIC NOT ZIP")
        with self.assertRaisesRegex(ValueError, "signature"):
            transport.validate_snapshot(broken, {**receipt, "archive_sha256": b4.digest(broken)})
        with zipfile.ZipFile(archive) as z:
            members = {n: z.read(n) for n in z.namelist()}
        for mode in ("extra", "internal", "member", "crc", "duplicate", "unsafe"):
            target = self.root / f"{mode}.rgckpt"
            values = members.copy()
            if mode == "extra":
                values["extra.txt"] = b"SYNTHETIC"
            if mode == "internal":
                values["snapshot_receipt.json"] = b"{}"
            if mode == "member":
                values["probe.txt"] = b"CHANGED"
            if mode == "unsafe":
                values["../escape"] = b"bad"
            with zipfile.ZipFile(target, "x", zipfile.ZIP_STORED) as z:
                for name, value in values.items():
                    z.writestr(name, value)
                if mode == "duplicate":
                    z.writestr("PROBE.TXT", b"duplicate")
            if mode == "crc":
                content = target.read_bytes().replace(b"SYNTHETIC probe", b"SYNTHETIC broke", 1)
                target.write_bytes(content)
            with self.subTest(mode=mode), self.assertRaises((ValueError, zipfile.BadZipFile)):
                transport.validate_snapshot(target, {**receipt, "archive_sha256": b4.digest(target)})

    def test_fresh_scans_old_versions_and_blocks_even_if_latest_is_probe(self):
        old = {"experiment": b4.NAME, "state": "running", "files_sha256": {"weights/last.pt": "SYNTHETIC_SHA"}}
        self.api.history[1] = {"receipt_legacy.json": json.dumps(old).encode()}
        self.backup.publish(self.probe(), "transport_probe")
        with self.assertRaisesRegex(RuntimeError, "resume"):
            self.backup.require_fresh()

    def test_legacy_auto_extracted_checkpoint_blocks_fresh(self):
        self.api.history[1] = {"auto_extracted/weights/last.pt": b"SYNTHETIC"}
        with self.assertRaisesRegex(RuntimeError, "checkpoint"):
            self.backup.require_fresh()

    def test_unavailable_history_or_concurrent_version_blocks(self):
        self.api.history[2] = self.api.history.pop(1)
        with self.assertRaises(KeyError):
            self.backup.require_fresh()
        with self.assertRaisesRegex(ValueError, "Concurrent"):
            self.backup.ready_version(expected=1)

    def test_missing_checkpoint_artifacts_or_validator_blocks(self):
        run = self.probe()
        with self.assertRaisesRegex(ValueError, "artifact"):
            b4.snapshot(run, "sha", "running")
        with self.assertRaisesRegex(RuntimeError, "validator"):
            self.backup.publish(run, "running")

    def test_resume_rejects_wrong_arch_class_mapping_and_terminal_budget(self):
        ckpt = self.checkpoint()
        baseline = {"epochs": 50, "seed": 42}
        b4.assert_resume_checkpoint(ckpt, baseline)
        for field, value in (("scale", "n"), ("nc", 80)):
            broken = copy.deepcopy(ckpt)
            broken["ema"].yaml[field] = value
            with self.assertRaises(ValueError):
                b4.assert_resume_checkpoint(broken, baseline)
        ckpt["epoch"] = 49
        b4.assert_resume_checkpoint(ckpt, baseline, require_remaining=False)
        with self.assertRaises(ValueError):
            b4.assert_resume_checkpoint(ckpt, baseline)

    def test_terminal_snapshot_preserves_native_and_raw_last_without_modification(self):
        run = self.probe()
        (run / "weights").mkdir()
        (run / "weights/last.pt").write_bytes(b"SYNTHETIC_STRIPPED")
        (run / "weights/epoch49.pt").write_bytes(b"SYNTHETIC_RAW_OPTIMIZER")
        for name in ("args.yaml", "results.csv", "scientific_protocol.json", "pretrained_provenance.json"):
            (run / name).write_text("SYNTHETIC")
        (run / "status.json").write_text('{"last_full_checkpoint":"weights/epoch49.pt"}')
        archive, receipt = b4.snapshot(run, "sha", "completed")
        with zipfile.ZipFile(archive) as z:
            self.assertEqual(z.read("weights/last.pt"), b"SYNTHETIC_RAW_OPTIMIZER")
            self.assertEqual(z.read("weights/last_inference.pt"), b"SYNTHETIC_STRIPPED")
        self.assertEqual((run / "weights/last.pt").read_bytes(), b"SYNTHETIC_STRIPPED")
        with self.assertRaises(ValueError):
            b4.restore_snapshot(archive, receipt, self.root / "forbidden_restart")

    def test_trainer_effective_paths_and_exclusive_reservation(self):
        run = self.root / b4.NAME
        run.mkdir()
        (run / "run_reservation.txt").write_text("SYNTHETIC_TOKEN")
        trainer = SimpleNamespace(save_dir=run, args=SimpleNamespace(save_dir=str(run)),
                                  wdir=run / "weights", last=run / "weights/last.pt", best=run / "weights/best.pt")
        self.assertEqual(b4.trainer_path_guard(trainer, run, "SYNTHETIC_TOKEN"), run.resolve())
        for field in ("save_dir", "last", "best", "wdir"):
            old = getattr(trainer, field)
            setattr(trainer, field, self.root / "incremented2")
            with self.assertRaises(RuntimeError):
                b4.trainer_path_guard(trainer, run, "SYNTHETIC_TOKEN")
            setattr(trainer, field, old)
        with self.assertRaises(RuntimeError):
            b4.trainer_path_guard(trainer, run, "OTHER_TOKEN")
        with self.assertRaises(FileExistsError):
            run.mkdir(exist_ok=False)

    def test_real_upstream_get_save_dir_explicit_path_prevents_increment(self):
        # Execute only the downloaded official function AST, not Ultralytics/Torch.
        evidence = Path(__file__).resolve().parents[1] / "reports/experiments/B4_yolo11s/runtime_fix_v2"
        provenance = json.loads((evidence / "ultralytics_source_provenance.json").read_text())
        cfg = evidence / "upstream_cfg.py"
        self.assertEqual(b4.digest(cfg), provenance[cfg.name]["sha256"])
        self.assertIn("v8.4.211", json.dumps(provenance))
        nodes = ast.parse(cfg.read_text(encoding="utf-8")).body
        function = next(n for n in nodes if isinstance(n, ast.FunctionDef) and n.name == "get_save_dir")
        namespace = {"Path": Path, "SimpleNamespace": SimpleNamespace, "RANK": -1}
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(cfg), "exec"), namespace)
        files = ModuleType("ultralytics.utils.files")
        files.increment_path = lambda path, **kw: path.with_name(path.name + "2")
        run = self.root / b4.NAME
        run.mkdir()
        args = b4.training_args({"batch": 16}, "yolo11s.pt", "data.yaml", run)
        with patch.dict("sys.modules", {"ultralytics.utils.files": files}):
            self.assertEqual(namespace["get_save_dir"](SimpleNamespace(**args)), run.resolve())
            args.pop("save_dir")
            self.assertNotEqual(namespace["get_save_dir"](SimpleNamespace(**args)), run.resolve())

    def test_checkpoint_cpu_validation_epoch_and_optimizer(self):
        run = self.probe()
        (run / "weights").mkdir()
        (run / "weights/last.pt").write_bytes(b"SYNTHETIC")
        (run / "status.json").write_text('{"epoch":1}')
        ckpt = self.checkpoint()
        b4.validate_checkpoint_files(run, "running", {"epochs": 50, "seed": 42}, lambda p: ckpt)
        ckpt["optimizer"] = None
        with self.assertRaises(ValueError):
            b4.validate_checkpoint_files(run, "running", {"epochs": 50, "seed": 42}, lambda p: ckpt)

    def test_low_disk_space_blocks_without_deleting_sources(self):
        run = self.probe()
        with patch.object(transport.shutil, "disk_usage", return_value=SimpleNamespace(free=1)):
            with self.assertRaisesRegex(RuntimeError, "space"):
                self.backup.publish(run, "transport_probe")
        self.assertTrue((run / "probe.txt").is_file())
        self.assertEqual(len(self.api.versions), 0)

    def test_unverified_or_stale_transport_proof_blocks(self):
        proof_path = b4.transport_probe(self.backup, self.root / "mocked_proof")
        proof = json.loads(proof_path.read_text())
        proof["transport_module_sha256"] = "STALE"
        proof_path.write_text(json.dumps(proof))
        with self.assertRaisesRegex(ValueError, "stale"):
            b4.verify_transport_proof(self.backup, proof_path)


if __name__ == "__main__":
    unittest.main()
