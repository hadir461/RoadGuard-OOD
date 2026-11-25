"""SYNTHETIC Kaggle 2.2.5 contract/CLI tests. No network, uploads, Torch or GPU.

Also runnable from the extracted standalone toolkit:
python -m unittest discover -s . -p test_b4_kaggle_v3.py -v
"""

import inspect
import io
import json
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

try:
    from src.analysis import b4_backup as transport
except ModuleNotFoundError as error:
    if error.name != "src":
        raise
    import b4_backup as transport


class StrictKaggle225:
    """Exact confirmed signatures, with immutable historical versions."""

    def __init__(self):
        self.history = {1: {"README.txt": b"SYNTHETIC"}}
        self.downloads = []
        self.pages = []
        self.page_limit = 100
        self.wrap = False

    def dataset_status(self, dataset: str) -> str:
        raise AssertionError("Python dataset_status must NOT be used for version discovery")

    def dataset_list(self, mine=False, search=None):
        return [SimpleNamespace(ref=transport.BACKUP, private=True)]

    def dataset_list_files(self, dataset, page_token=None, page_size=20):
        self.pages.append((dataset, page_token, page_size))
        version = int(dataset.rsplit("/", 1)[1])
        names = list(self.history[version])
        start, count = int(page_token or 0), min(page_size, self.page_limit)
        end = start + count
        return SimpleNamespace(files=[SimpleNamespace(name=n) for n in names[start:end]],
                               next_page_token=str(end) if end < len(names) else None)

    def dataset_download_file(self, dataset, file_name, path=None, force=False, quiet=True, licenses=[]):
        self.downloads.append((dataset, file_name))
        content = self.history[int(dataset.rsplit("/", 1)[1])][file_name]
        target = Path(path) / file_name
        if self.wrap:
            with zipfile.ZipFile(target.with_name(target.name + ".zip"), "x") as z:
                z.writestr(file_name, content)
        else:
            target.write_bytes(content)

    def dataset_create_version(self, folder, version_notes, quiet=False, convert_to_csv=True, delete_old_versions=False, dir_mode="skip"):
        assert delete_old_versions is False and convert_to_csv is False
        self.history[max(self.history) + 1] = {p.name: p.read_bytes() for p in Path(folder).iterdir() if p.name != "dataset-metadata.json"}
        return SimpleNamespace(error=None)


class KaggleV3Tests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="SYNTHETIC_B4_V3_")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.executable = self.root / "kaggle-SYNTHETIC.exe"
        self.executable.write_text("SYNTHETIC: never executed")
        self.cli = transport.KaggleStatusCLI(self.executable, timeout=17)
        self.api = StrictKaggle225()
        self.backup = transport.KaggleBackup(self.api, self.root / "backup", "SYNTHETIC_PROTOCOL", attempts=2,
                                            delay=0, status_reader=self.cli.status)
        self.run_mock = patch.object(transport.subprocess, "run", side_effect=self.cli_reply).start()
        self.addCleanup(patch.stopall)

    def cli_reply(self, *args, **kwargs):
        return SimpleNamespace(stdout=json.dumps({"status": "ready", "current_version_number": max(self.api.history)}))

    def probe(self):
        run = self.root / "probe"
        run.mkdir()
        (run / "probe.txt").write_text("SYNTHETIC")
        return run

    def test_ready_cli_explicit_executable_arguments_timeout_and_check(self):
        self.assertEqual(self.backup.ready_version(expected=1), 1)
        args, kwargs = self.run_mock.call_args
        self.assertEqual(args[0], [str(self.executable.resolve()), "datasets", "status", transport.BACKUP, "--format", "json"])
        self.assertIs(kwargs["shell"], False)
        self.assertIs(kwargs["check"], True)
        self.assertEqual(kwargs["timeout"], 17)
        self.assertIs(kwargs["capture_output"], True)

    def test_non_ready_and_older_than_expected_never_authorize(self):
        for status, expected in (("processing", None), ("ready", 2), ("error", None)):
            self.run_mock.side_effect = None
            self.run_mock.return_value = SimpleNamespace(stdout=json.dumps({"status": status, "current_version_number": 1}))
            with self.subTest(status=status, expected=expected), self.assertRaisesRegex(RuntimeError, "not confirmed ready"):
                self.backup.ready_version(expected)

    def test_strict_json_missing_or_non_integer_version(self):
        invalid = ["ready", "not JSON", "{}", "[]", '{"status":"ready"}',
                   '{"status":"ready","current_version_number":1,"current_version_number":2}',
                   '{"status":"ready","current_version_number":NaN}']
        invalid += [json.dumps({"status": "ready", "current_version_number": n}) for n in (None, True, "2", 0, -1, 2.5)]
        for value in invalid:
            self.run_mock.side_effect = None
            self.run_mock.return_value = SimpleNamespace(stdout=value)
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.backup.ready_version()

    def test_unexpected_newer_version_is_not_silently_accepted(self):
        with self.assertRaises(ValueError):
            self.backup.ready_version(expected=True)
        self.api.history[2] = {}
        with self.assertRaisesRegex(ValueError, "Concurrent"):
            self.backup.ready_version(expected=1)

    def test_cli_error_timeout_and_missing_executable_fail_closed(self):
        for error in (subprocess.CalledProcessError(1, ["kaggle"], stderr="SYNTHETIC_PRIVATE_DETAIL"),
                      subprocess.TimeoutExpired(["kaggle"], 17), OSError("SYNTHETIC")):
            self.run_mock.side_effect = error
            with self.subTest(error=type(error).__name__), self.assertRaises(RuntimeError) as caught:
                self.backup.ready_version()
            self.assertNotIn("SYNTHETIC_PRIVATE_DETAIL", str(caught.exception))
        with self.assertRaises(RuntimeError):
            transport.KaggleStatusCLI(self.root / "missing")

    def test_exact_python_signatures_no_format_no_unzip_no_missing_methods(self):
        report = transport.api_contract(self.api)
        self.assertNotIn("unzip", report["dataset_download_file"])
        with self.assertRaises(TypeError):
            self.api.dataset_status(transport.BACKUP, format="json")
        with self.assertRaises(TypeError):
            self.api.dataset_download_file(transport.BACKUP, "probe", unzip=True)
        self.assertFalse(hasattr(self.api, "dataset_view"))
        self.assertFalse(hasattr(self.api, "dataset_list_versions"))
        self.api.dataset_download_file = lambda dataset, file_name: None
        with self.assertRaisesRegex(RuntimeError, "signature"):
            transport.api_contract(self.api)

    def test_pagination_preserves_explicit_historical_version(self):
        self.api.history[1] = {f"probe{i}.txt": b"SYNTHETIC" for i in range(5)}
        self.api.history[2] = {"LATEST_ONLY.txt": b"SYNTHETIC"}
        self.api.page_limit = 2
        self.assertEqual(self.backup.files(1), list(self.api.history[1]))
        self.assertEqual([x[1] for x in self.api.pages], [None, "2", "4"])
        self.assertTrue(all(x[0] == transport.BACKUP + "/1" for x in self.api.pages))

    def test_repeated_page_token_and_invalid_version_fail(self):
        self.api.dataset_list_files = lambda *a, **k: SimpleNamespace(files=[], next_page_token="repeat")
        with self.assertRaisesRegex(RuntimeError, "pagination"):
            self.backup.files(1)
        for value in (None, "1", True, 0):
            with self.assertRaises(ValueError):
                self.backup.files(value)

    def test_historical_download_missing_file_has_no_latest_fallback(self):
        self.api.history[2] = {"new.txt": b"SYNTHETIC_NEW"}
        dest = self.root / "download"
        dest.mkdir()
        self.assertEqual(self.backup.download(1, "README.txt", dest).read_bytes(), b"SYNTHETIC")
        with self.assertRaises(KeyError):
            self.backup.download(1, "new.txt", dest)
        self.assertTrue(all(ref.endswith("/1") for ref, _ in self.api.downloads))

    def test_two_real_code_publications_restore_older_with_strict_sdk_and_cli(self):
        proof = transport.transport_probe(self.backup, self.root / "probe_pair")
        transport.verify_transport_proof(self.backup, proof)
        receipts = json.loads(proof.read_text())["receipts"]
        self.assertEqual([r["dataset_version"] for r in receipts], [2, 3])
        self.assertNotIn(receipts[0]["archive"], self.api.history[3])
        self.assertIn((transport.BACKUP + "/2", receipts[0]["archive"]), self.api.downloads)

    def test_server_wrapper_unwrapped_once_without_sdk_unzip_argument(self):
        self.api.wrap = True
        proof = transport.transport_probe(self.backup, self.root / "wrapped_pair")
        transport.verify_transport_proof(self.backup, proof)

    def test_bad_server_wrapper_never_extracts_other_members(self):
        dest = self.root / "wrapper"
        dest.mkdir()
        self.api.dataset_download_file = lambda *a, **k: None
        with zipfile.ZipFile(dest / "README.txt.zip", "x") as z:
            z.writestr("../bad.txt", b"SYNTHETIC")
        with self.assertRaisesRegex(ValueError, "wrapper"):
            self.backup.download(1, "README.txt", dest)
        self.assertFalse((self.root / "bad.txt").exists())

    def test_missing_or_corrupt_archive_and_sha_mismatch_block_fetch(self):
        receipt = self.backup.publish(self.probe(), "transport_probe")
        remote = self.api.history[receipt["dataset_version"]]
        original = remote[receipt["archive"]]
        remote[receipt["archive"]] = b"CORRUPT"
        with self.assertRaisesRegex(ValueError, "SHA"):
            self.backup.fetch(receipt, self.root / "bad_sha")
        # Corruption with an updated outer hash still fails ZIP validation.
        with zipfile.ZipFile(io.BytesIO(original)) as z:
            values = {n: z.read(n) for n in z.namelist()}
        invalid = self.root / "invalid.rgckpt"
        invalid.write_bytes(b"NOT_ZIP")
        forged = {**receipt, "archive_sha256": transport.digest(invalid)}
        remote[receipt["archive"]] = invalid.read_bytes()
        remote["receipt_" + Path(receipt["archive"]).stem + ".json"] = json.dumps(forged).encode()
        with self.assertRaisesRegex(ValueError, "signature"):
            self.backup.fetch(forged, self.root / "bad_zip")
        del remote[receipt["archive"]]
        with self.assertRaisesRegex(RuntimeError, "absent"):
            self.backup.fetch(receipt, self.root / "missing")

    def test_decompressed_legacy_preflight_allowed_but_old_checkpoint_blocks_fresh(self):
        self.api.history[1] = {"b4_snapshot_old/probe.txt": b"SYNTHETIC",
                               "receipt_old.json": json.dumps({"experiment": transport.NAME, "state": "preflight", "files_sha256": {"probe.txt": "SYNTHETIC"}}).encode()}
        self.api.history[2] = {"README.txt": b"SYNTHETIC newer harmless version"}
        self.backup.require_fresh()
        self.api.history[1]["b4_snapshot_old/weights/last.pt"] = b"SYNTHETIC_CHECKPOINT"
        with self.assertRaisesRegex(RuntimeError, "checkpoint"):
            self.backup.require_fresh()


if __name__ == "__main__":
    unittest.main()
