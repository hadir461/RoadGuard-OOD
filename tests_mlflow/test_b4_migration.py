"""Synthetic SQLite migration only; no real store or executable checkpoint."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tests_mlflow import test_b4_tracking as fixtures
from src.mlops import b4_history as b4, tracking
from src.mlops import migrate_b4 as migration
from src.mlops.history import fingerprint


class B4MigrationTests(unittest.TestCase):
    setUp = fixtures.B4TrackingTests.setUp
    close_stores = fixtures.B4TrackingTests.close_stores
    make_onnx = fixtures.B4TrackingTests.make_onnx
    prepare = fixtures.B4TrackingTests.prepare

    def original(self):
        entry = self.prepare()
        self.separate = self.client.create_experiment(b4.SEPARATE_B4_EXPERIMENT,
                                          artifact_location=(self.root / "separate").as_uri())
        catalog = {"experiments": {"B4": entry}, "limitations": ["SYNTHETIC"], "comparison": {}}
        rid = tracking.import_history(self.uri, self.root, catalog=catalog,
                                      experiment_name=b4.SEPARATE_B4_EXPERIMENT)["runs"]["B4"]
        # Include an artifact outside the catalogue: migration must preserve everything.
        extra = self.root / "synthetic_extra_provenance.txt"
        extra.write_text("SYNTHETIC extra provenance, never a model result", encoding="utf-8")
        self.client.log_artifact(rid, str(extra), "extra")
        for name in ["one", "two"]:
            repeated = self.root / name / "same_name.txt"
            repeated.parent.mkdir()
            repeated.write_text(f"SYNTHETIC distinct {name}", encoding="utf-8")
            self.client.log_artifact(rid, str(repeated), f"extra/{name}")
        self.original_id = rid
        return rid

    def test_exact_migration_and_second_execution_and_import_idempotence(self):
        rid = self.original()
        before = b4.protected_state(self.client)
        first = migration.migrate_b4(self.uri, self.root)
        second = migration.migrate_b4(self.uri, self.root)
        self.assertEqual(first["run_id"], second["run_id"])
        self.assertEqual(first["source_snapshot_sha256"], second["source_snapshot_sha256"])
        self.assertEqual(first["source_snapshot"]["info"]["start_time"], self.client.get_run(first["run_id"]).info.start_time)
        self.assertEqual(first["source_snapshot"]["info"]["end_time"], self.client.get_run(first["run_id"]).info.end_time)
        self.assertEqual(set(first["runs"]), {"B0", "B1", "B2", "B3", "B4"})
        self.assertEqual(self.client.get_run(rid).info.lifecycle_stage, "deleted")
        self.assertEqual(self.client.get_experiment(self.separate).lifecycle_stage, "deleted")
        self.assertEqual(before, b4.protected_state(self.client))
        self.assertEqual(b4.import_b4(self.uri, self.root)["run_id"], first["run_id"])
        self.assertTrue(tracking.verify(self.uri, self.root)["verified"])
        self.assertIn("extra/synthetic_extra_provenance.txt", first["source_snapshot"]["artifact_sha256"])

    def test_failed_verification_never_deletes_source(self):
        rid = self.original()
        with patch.object(migration, "verify_copy", side_effect=ValueError("SYNTHETIC verification failure")):
            with self.assertRaisesRegex(ValueError, "verification failure"):
                migration.migrate_b4(self.uri, self.root)
        self.assertEqual(self.client.get_run(rid).info.lifecycle_stage, "active")
        self.assertEqual(self.client.get_experiment(self.separate).lifecycle_stage, "active")
        # Resume the existing target rather than create another one.
        result = migration.migrate_b4(self.uri, self.root)
        self.assertEqual(len(self.client.search_runs([self.experiment_id])), 5)
        self.assertTrue(result["copy_verified_before_source_deletion"])

    def test_partial_metric_copy_resumes_with_original_timestamps(self):
        self.original()
        real_log_batch = self.client.__class__.log_batch
        interrupted = False

        def interrupt_once(client, run_id, *args, **kwargs):
            nonlocal interrupted
            result = real_log_batch(client, run_id, *args, **kwargs)
            if kwargs.get("metrics") and not interrupted:
                interrupted = True
                raise RuntimeError("SYNTHETIC response lost after metrics persisted")
            return result

        with patch.object(self.client.__class__, "log_batch", new=interrupt_once):
            with self.assertRaisesRegex(RuntimeError, "response lost"):
                migration.migrate_b4(self.uri, self.root)
        self.assertEqual(self.client.get_run(self.original_id).info.lifecycle_stage, "active")
        result = migration.migrate_b4(self.uri, self.root)
        self.assertTrue(result["all_metric_timestamps_preserved"])
        self.assertEqual(len(self.client.search_runs([self.experiment_id])), 5)

    def test_corrupt_destination_preserves_source(self):
        rid = self.original()
        with patch.object(migration, "verify_copy", side_effect=ValueError("SYNTHETIC hold")):
            with self.assertRaises(ValueError):
                migration.migrate_b4(self.uri, self.root)
        target = [r for r in self.client.search_runs([self.experiment_id])
                  if r.data.tags.get("roadguard.experiment") == "B4"][0]
        self.client.log_metric(target.info.run_id, "test_id.map50_95", 0.99, step=0)
        with self.assertRaisesRegex(ValueError, "Conflicting or duplicate"):
            migration.migrate_b4(self.uri, self.root)
        self.assertEqual(self.client.get_run(rid).info.lifecycle_stage, "active")

    def test_other_run_keeps_separate_experiment(self):
        self.original()
        other = self.client.create_run(self.separate, tags={"mlflow.runName": "SYNTHETIC useful evidence"})
        result = migration.migrate_b4(self.uri, self.root)
        self.assertFalse(result["source_experiment_soft_deleted"])
        self.assertEqual(self.client.get_run(other.info.run_id).info.lifecycle_stage, "active")
        self.assertEqual(self.client.get_experiment(self.separate).lifecycle_stage, "active")

    def test_orphan_artifact_keeps_separate_experiment(self):
        self.original()
        extra = self.root / "separate/SYNTHETIC_other_evidence.txt"
        extra.write_text("SYNTHETIC evidence outside the run", encoding="utf-8")
        result = migration.migrate_b4(self.uri, self.root)
        self.assertFalse(result["source_experiment_soft_deleted"])
        self.assertEqual(extra.read_text(encoding="utf-8"), "SYNTHETIC evidence outside the run")


class CopyComparisonTests(unittest.TestCase):
    def test_any_lost_history_timestamp_or_artifact_is_refused(self):
        source = {"tags": {"historical_import": "true"}, "history": {"metric": [{"timestamp": 10}]},
                  "artifact_sha256": {"SYNTHETIC.txt": "a"*64}}
        for changed in [{**source, "history": {"metric": [{"timestamp": 11}]}},
                        {**source, "artifact_sha256": {}}, {**source, "tags": {}}]:
            with self.subTest(changed=fingerprint(changed)), self.assertRaises(ValueError):
                migration.verify_copy(source, changed)


if __name__ == "__main__":
    unittest.main()
