"""Real isolated SQLite MLflow with synthetic evidence; production store is never used."""

import copy
import unittest
from unittest.mock import patch

from tests_mlflow import test_tracking as fixtures
from src.mlops import b4_history as b4, tracking
from src.mlops.history import fingerprint, sha256


class B4TrackingTests(unittest.TestCase):
    setUp = fixtures.SyntheticTrackingTests.setUp
    close_stores = fixtures.SyntheticTrackingTests.close_stores
    make_onnx = fixtures.SyntheticTrackingTests.make_onnx

    def prepare(self):
        _, digest = self.make_onnx()
        patch.object(b4, "ONNX_SHA", digest).start()
        ids = tracking.import_history(self.uri, self.root)["runs"]
        tracking.register_b2(self.uri, ids["B2"], self.root)
        entry = copy.deepcopy(self.catalog["experiments"]["B2"])
        path = self.root / "synthetic_B4.txt"
        path.write_text("SYNTHETIC B4 archive, not scientific results", encoding="utf-8")
        entry.update(code="B4", run_name="B4_synthetic_yolo11s", source_sha256={path.name: sha256(path)},
                     tags={"model_role": "challenger", "deployment_status": "not_deployed"},
                     epoch_provenance={"csv_epoch_column": 2, "archive_manifest_best_epoch": 3,
                                       "disagreement": True})
        entry["metrics"].update({"test_id.map50_95": 0.19, "ood_diagnostic.Czech.map50_95": 0.04})
        entry.pop("fingerprint")
        entry["fingerprint"] = fingerprint(entry)
        catalog = {**self.catalog, "experiments": {"B4": entry}}
        patch.object(b4, "build_b4_catalog", return_value=catalog).start()
        return entry

    def test_import_twice_preserves_all_old_runs_artifacts_and_registry(self):
        self.prepare()
        first = b4.import_b4(self.uri, self.root)
        second = b4.import_b4(self.uri, self.root)
        self.assertEqual(first["run_id"], second["run_id"])
        self.assertEqual(first["protected_state_sha256"], second["protected_state_sha256"])
        self.assertTrue(second["protected_state_unchanged"])
        run = self.client.get_run(first["run_id"])
        self.assertEqual(run.data.tags["model_role"], "challenger")
        self.assertEqual(run.data.tags["historical_import"], "true")
        self.assertEqual(len(self.client.search_runs([run.info.experiment_id])), 5)
        self.assertEqual(len(self.client.get_metric_history(run.info.run_id, "test_id.map50_95")), 1)
        self.assertEqual(len(self.client.get_metric_history(run.info.run_id, "history.val_id.map50_95")), 2)
        self.assertEqual(second["registry"]["champion"], "B2")
        # The original B0-B3 verifier still works without a changed catalog.
        self.assertTrue(tracking.verify(self.uri, self.root)["verified"])

    def test_partial_import_resumes_same_run_without_repeating_points(self):
        entry = self.prepare()
        exp = self.experiment_id
        run = self.client.create_run(exp, tags={"roadguard.experiment": "B4", "historical_import": "true",
                    "source_fingerprint": entry["fingerprint"], "mlflow.runName": entry["run_name"], **entry["tags"]})
        self.client.log_metric(run.info.run_id, "history.val_id.map50_95", 0.1, step=1)
        result = b4.import_b4(self.uri, self.root)
        self.assertEqual(result["run_id"], run.info.run_id)
        self.assertEqual(len(self.client.get_metric_history(run.info.run_id, "history.val_id.map50_95")), 2)

    def test_b4_in_other_experiment_blocks_creation(self):
        self.prepare()
        separate = self.client.create_experiment(b4.SEPARATE_B4_EXPERIMENT,
                                                artifact_location=(self.root / "separate").as_uri())
        self.client.create_run(separate, tags={"mlflow.runName": "B4_preexisting"})
        with self.assertRaisesRegex(ValueError, "outside"):
            b4.import_b4(self.uri, self.root)
        self.assertEqual(len(self.client.search_runs([self.experiment_id])), 4)

    def test_deleted_run_is_not_silently_recreated(self):
        self.prepare()
        result = b4.import_b4(self.uri, self.root)
        self.client.delete_run(result["run_id"])
        with self.assertRaisesRegex(ValueError, "Deleted run"):
            b4.import_b4(self.uri, self.root)

    def test_changed_sources_or_role_are_refused(self):
        entry = self.prepare()
        result = b4.import_b4(self.uri, self.root)
        self.client.set_tag(result["run_id"], "model_role", "champion")
        with self.assertRaisesRegex(ValueError, "Tag mismatch"):
            b4.import_b4(self.uri, self.root)
        self.client.set_tag(result["run_id"], "model_role", "challenger")
        entry["fingerprint"] = "synthetic_changed_source"
        with self.assertRaisesRegex(ValueError, "sources changed"):
            b4.import_b4(self.uri, self.root)


if __name__ == "__main__":
    unittest.main()
