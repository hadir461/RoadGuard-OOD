"""Real MLflow/SQLite + native ONNX flavor, using only synthetic tiny evidence.

Run in .venv-mlflow, separately from application tests. No ONNX execution.
"""

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from src.mlops.history import CLASSES, EXPERIMENT, fingerprint, sha256
from src.mlops import tracking


class SyntheticTrackingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="roadguard synthetic mlflow ")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.uri = "sqlite:///" + (self.root / "tracking.db").as_posix()
        self.client = tracking.client_for(self.uri)
        # SQLite connections are pooled by MLflow; release Windows file handles
        # before TemporaryDirectory cleanup. These internals are pinned by this test env.
        self.addCleanup(self.close_stores)
        self.experiment_id = self.client.create_experiment(EXPERIMENT, artifact_location=(self.root / "store").as_uri())
        self.catalog = {"experiments": {}, "comparison": {"champion": "B2", "Czech_used_for_selection": False},
                        "limitations": ["synthetic fixtures, not scientific results"]}
        for code in ("B0", "B1", "B2", "B3"):
            path = self.root / f"synthetic_{code}.txt"
            path.write_text(f"Synthetic source only: {code}", encoding="utf-8")
            entry = {"code": code, "run_name": f"synthetic_{code}", "params": {"seed": "42"},
                     "metrics": {"val_id.best_logged_map50_95": 0.2},
                     "history": [{"epoch": 1, "history.val_id.map50_95": 0.1},
                                 {"epoch": 2, "history.val_id.map50_95": 0.2}],
                     "source_sha256": {path.name: sha256(path)}}
            entry["fingerprint"] = fingerprint(entry)
            self.catalog["experiments"][code] = entry
        self.addCleanup(patch.stopall)
        patch.object(tracking, "build_catalog", return_value=self.catalog).start()

    def close_stores(self):
        from mlflow.store.tracking.sqlalchemy_store import SqlAlchemyStore as TrackingStore
        from mlflow.store.model_registry.sqlalchemy_store import SqlAlchemyStore as RegistryStore
        for store in (TrackingStore, RegistryStore):
            engine = store._engine_map.get(self.uri)
            if engine is not None:
                engine.dispose()

    def make_onnx(self):
        # A synthetic constant output of the expected tensor shape, never inferred.
        input_info = helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 640, 640])
        output_info = helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 8, 8400])
        node = helper.make_node("Constant", [], ["output0"],
                                value=numpy_helper.from_array(np.zeros((1, 8, 8400), dtype=np.float32)))
        model = helper.make_model(helper.make_graph([node], "synthetic_not_detector", [input_info], [output_info]),
                                  opset_imports=[helper.make_opsetid("", 17)])
        folder = self.root / "artifacts/roadguard_B2_onnx"
        folder.mkdir(parents=True)
        path = folder / "B2_best.onnx"
        onnx.save(model, path)
        digest = sha256(path)
        fake_checkpoint_sha = "a" * 64
        provenance = {"classes": list(CLASSES), "onnx_sha256": digest, "source_checkpoint_sha256": fake_checkpoint_sha}
        (folder / "B2_ONNX_provenance.json").write_text(json.dumps(provenance), encoding="utf-8")
        patch.object(tracking, "ONNX_SHA", digest).start()
        patch.object(tracking, "B2_SHA", fake_checkpoint_sha).start()
        return path, digest

    def test_idempotent_import_native_onnx_champion_roundtrip(self):
        model, digest = self.make_onnx()
        first = tracking.import_history(self.uri, self.root)["runs"]
        second = tracking.import_history(self.uri, self.root)["runs"]
        self.assertEqual(first, second)
        one = tracking.register_b2(self.uri, first["B2"], self.root)
        two = tracking.register_b2(self.uri, first["B2"], self.root)
        self.assertEqual(one, two)
        verified = tracking.verify(self.uri, self.root)
        self.assertTrue(verified["verified"])
        self.assertEqual(verified["registry"]["versions"], 1)
        self.assertEqual(verified["registry"]["onnx_sha256"], digest)
        self.assertEqual(sha256(model), digest)

    def test_partial_import_resume_and_changed_source_refusal(self):
        entry = self.catalog["experiments"]["B0"]
        run = self.client.create_run(self.experiment_id, tags={"mlflow.runName": entry["run_name"],
             "roadguard.experiment": "B0", "historical_import": "true", "source_fingerprint": entry["fingerprint"]})
        self.client.log_param(run.info.run_id, "seed", "42")
        self.client.log_metric(run.info.run_id, "history.val_id.map50_95", 0.1, step=1)
        result = tracking.import_history(self.uri, self.root)
        self.assertEqual(result["runs"]["B0"], run.info.run_id)
        history = self.client.get_metric_history(run.info.run_id, "history.val_id.map50_95")
        self.assertEqual(sorted(m.step for m in history), [1, 2])
        entry["fingerprint"] = "changed-source"
        with self.assertRaisesRegex(ValueError, "sources changed"):
            tracking.import_history(self.uri, self.root)
        self.assertEqual(len(self.client.search_runs([self.experiment_id])), 4)

    def test_verification_rejects_modified_source_artifact(self):
        result = tracking.import_history(self.uri, self.root)
        run_id = result["runs"]["B0"]
        entry = self.catalog["experiments"]["B0"]
        path = self.root / "synthetic_B0.txt"
        path.write_text("Synthetic tampering, not a production file", encoding="utf-8")
        self.client.log_artifact(run_id, str(path), "sources")
        with self.assertRaisesRegex(ValueError, "Artifact SHA mismatch"):
            tracking._verify_entry(self.client, self.client.get_run(run_id), entry)


if __name__ == "__main__":
    unittest.main()
