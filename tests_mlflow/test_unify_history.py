"""Synthetic seven-run SQLite stores only. No real weights, datasets or server writes."""

import json
from contextlib import closing
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from mlflow.entities import Dataset, DatasetInput, Metric, Param

from src.mlops import unify_history as unify
from src.mlops.b4_history import find_b4
from src.mlops.history import MODEL_NAME, fingerprint, sha256
from src.mlops.tracking import client_for


class SyntheticUnifiedHistoryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="roadguard_SYNTHETIC_unification_")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.store = self.root / ".local/mlflow/artifacts"
        self.store.mkdir(parents=True)
        self.database = self.root / ".local/mlflow/tracking.db"
        self.uri = "sqlite:///" + self.database.as_posix()
        self.client = client_for(self.uri)
        self.addCleanup(self.close_stores)
        self.addCleanup(patch.stopall)
        self.originals = {}
        for index, (name, mapping) in enumerate(unify.SOURCES.items()):
            eid = self.client.create_experiment(name, artifact_location=(self.store / f"source{index}").as_uri())
            for raw, code in mapping.items():
                b5 = code.startswith("B5-")
                tags = {"mlflow.runName": f"SYNTHETIC_{code}_not_training", "roadguard.experiment": raw,
                        "historical_import": "true", "import_complete": "true",
                        "source_fingerprint": fingerprint(["SYNTHETIC", code]),
                        "selection_domain": "Norway_DEV" if b5 else "validation_ID_India_Japan_only"}
                run = self.client.create_run(eid, start_time=1000, tags=tags)
                rid = run.info.run_id
                self.originals[code] = rid
                params = {"architecture": "YOLO11n" if code in {"B0", "B1", "B2", "B3"} else "YOLO11s"}
                if b5:
                    params.update({"train.domain": "India,Japan,USA", "evaluation.selection_domain": "Norway_DEV",
                                   "evaluation.selected_model": "B5_Control", "evaluation.imgsz_final": "960"})
                else:
                    params["data.train_id_countries" if code == "B4" else "data.train_countries"] = "India,Japan"
                self.client.log_batch(rid, params=[Param(k, v) for k, v in params.items()],
                    metrics=[Metric("history.val_id.map50_95", .1 + epoch/1000, 1000 + epoch, epoch) for epoch in range(1, 51)])
                scalar = "ood_dev.Norway_960.mAP50_95" if b5 else "val_id.best_logged_map50_95"
                self.client.log_metric(rid, scalar, .15, timestamp=1100, step=0)
                if b5:
                    self.client.log_metric(rid, "ood_final.Czech_960.mAP50_95", .04, timestamp=1101, step=0)
                for suffix in ["a", "b"]:
                    local = self.root / code / suffix / "same_name.json"
                    local.parent.mkdir(parents=True)
                    local.write_text(json.dumps({"synthetic_only": True, "code": code, "variant": suffix}), encoding="utf-8")
                    self.client.log_artifact(rid, str(local), f"evidence/{suffix}")
                self.client.set_terminated(rid, "FINISHED", end_time=1200)
        fake = self.root / "model.onnx"
        fake.write_bytes(b"SYNTHETIC not an executable ONNX model")
        patch.object(unify, "ONNX_SHA", sha256(fake)).start()
        self.client.log_artifact(self.originals["B2"], str(fake), "onnx_model")
        self.client.create_registered_model(MODEL_NAME)
        version = self.client.create_model_version(MODEL_NAME,
                    self.client.get_run(self.originals["B2"]).info.artifact_uri + "/onnx_model",
                    run_id=self.originals["B2"], tags={"onnx_sha256": sha256(fake), "experiment": "B2"})
        self.client.set_registered_model_alias(MODEL_NAME, "champion", version.version)

    def close_stores(self):
        from mlflow.store.tracking.sqlalchemy_store import SqlAlchemyStore as TrackingStore
        from mlflow.store.model_registry.sqlalchemy_store import SqlAlchemyStore as RegistryStore
        for store in [TrackingStore, RegistryStore]:
            engine = store._engine_map.get(self.uri)
            if engine is not None:
                engine.dispose()

    def test_plan_is_read_only_and_uses_verified_architecture_domains_and_selection(self):
        with patch.object(self.client, "create_run", side_effect=AssertionError("Plan attempted a write")), \
             patch.object(self.client, "create_experiment", side_effect=AssertionError("Plan attempted a write")):
            plan = unify.create_plan(self.client)
        self.assertFalse(plan["real_migration_executed"])
        self.assertIsNone(self.client.get_experiment_by_name(unify.TARGET))
        self.assertFalse((self.root / ".local/mlflow/unification_backups").exists())
        tags = plan["core"]["sources"]["B5-Control"]["professional_tags"]
        self.assertEqual(tags["roadguard.dataset_domain"], "India,Japan,USA")
        self.assertEqual(tags["roadguard.selection_domain"], "Norway_DEV")
        self.assertEqual(tags["roadguard.selection_resolution"], "960")
        self.assertEqual(plan["core"]["sources"]["B2"]["professional_tags"]["roadguard.model_role"], "application_champion_reference")

    def test_apply_requires_exact_reviewed_plan_and_rejects_tampering(self):
        plan = unify.create_plan(self.client)
        for wrong in [None, "wrong"]:
            with self.assertRaisesRegex(ValueError, "reviewed plan SHA"):
                unify.apply_plan(self.client, plan, wrong, self.root)
        plan["core"]["target_experiment"] = "SYNTHETIC tampered target"
        with self.assertRaisesRegex(ValueError, "changed since review"):
            unify.apply_plan(self.client, plan, plan["plan_sha256"], self.root)
        self.assertIsNone(self.client.get_experiment_by_name(unify.TARGET))

    def test_complete_copy_backup_idempotence_originals_registry_and_legacy_b4(self):
        plan = unify.create_plan(self.client)
        first = unify.apply_plan(self.client, plan, plan["plan_sha256"], self.root)
        self.assertEqual(len(first["mapping"]), 7)
        self.assertEqual(self.client.get_model_version_by_alias(MODEL_NAME, "champion").run_id, self.originals["B2"])
        self.assertEqual(find_b4(self.client)[0].info.run_id, self.originals["B4"])
        for code, item in first["mapping"].items():
            self.assertNotEqual(item["target_run_id"], item["source_run_id"])
            self.assertEqual(self.client.get_run(item["source_run_id"]).info.lifecycle_stage, "active")
            clone = self.client.get_run(item["target_run_id"])
            source = self.client.get_run(item["source_run_id"])
            self.assertEqual(clone.data.params, source.data.params)
            self.assertEqual(clone.data.metrics, source.data.metrics)
            self.assertEqual(clone.data.tags["roadguard.migration"], "verified_copy")
            self.assertEqual(clone.data.tags["roadguard.source_run_id"], item["source_run_id"])
            for key, value in source.data.tags.items():
                self.assertEqual(clone.data.tags[key], value)
        backup = Path(first["backup"]["directory"])
        manifest = json.loads((backup / "backup_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(unify.tree_manifest(backup / "artifacts"), manifest["artifact_sha256"])
        with closing(sqlite3.connect((backup / "tracking.db").as_uri() + "?mode=ro", uri=True)) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM runs").fetchone()[0], 7)
        # A completed relaunch must not write a single metric, tag, artifact or run.
        with patch.object(self.client, "create_run", side_effect=AssertionError("duplicate run")), \
             patch.object(self.client, "log_batch", side_effect=AssertionError("duplicate points")), \
             patch.object(self.client, "set_tag", side_effect=AssertionError("completed copy mutated")):
            second = unify.apply_plan(self.client, plan, plan["plan_sha256"], self.root)
        self.assertEqual(first["mapping"], second["mapping"])
        self.assertIsNone(second["backup"])

    def test_interrupted_copy_resumes_without_duplicate_points_and_never_deletes_sources(self):
        plan = unify.create_plan(self.client)
        real = self.client.log_batch
        interrupted = False

        def lose_response(run_id, *args, **kwargs):
            nonlocal interrupted
            result = real(run_id, *args, **kwargs)
            if kwargs.get("metrics") and not interrupted:
                interrupted = True
                raise RuntimeError("SYNTHETIC lost acknowledgement")
            return result

        with patch.object(self.client, "log_batch", side_effect=lose_response):
            with self.assertRaisesRegex(RuntimeError, "lost acknowledgement"):
                unify.apply_plan(self.client, plan, plan["plan_sha256"], self.root)
        result = unify.apply_plan(self.client, plan, plan["plan_sha256"], self.root)
        for code, mapping in result["mapping"].items():
            self.assertEqual(self.client.get_run(self.originals[code]).info.lifecycle_stage, "active")
            points = self.client.get_metric_history(mapping["target_run_id"], "history.val_id.map50_95")
            self.assertEqual([(p.step, p.timestamp) for p in sorted(points, key=lambda p: p.step)],
                             [(step, 1000 + step) for step in range(1, 51)])

    def test_changed_source_or_registry_after_review_blocks_target_creation(self):
        plan = unify.create_plan(self.client)
        changed = self.root / "same_name.json"
        changed.write_text("SYNTHETIC changed source", encoding="utf-8")
        self.client.log_artifact(self.originals["B1"], str(changed), "evidence/a")
        with self.assertRaisesRegex(ValueError, "changed after review"):
            unify.apply_plan(self.client, plan, plan["plan_sha256"], self.root)
        self.assertIsNone(self.client.get_experiment_by_name(unify.TARGET))

    def test_modified_copy_is_refused_without_deleting_anything(self):
        plan = unify.create_plan(self.client)
        result = unify.apply_plan(self.client, plan, plan["plan_sha256"], self.root)
        rid = result["mapping"]["B3"]["target_run_id"]
        self.client.log_metric(rid, "SYNTHETIC_unexpected", 0.9)
        with self.assertRaisesRegex(ValueError, "copy differs"):
            unify.apply_plan(self.client, plan, plan["plan_sha256"], self.root)
        self.assertTrue(all(self.client.get_run(rid).info.lifecycle_stage == "active" for rid in self.originals.values()))

    def test_registry_change_after_review_is_refused(self):
        plan = unify.create_plan(self.client)
        self.client.set_registered_model_tag(MODEL_NAME, "SYNTHETIC_concurrent_change", "true")
        with self.assertRaisesRegex(ValueError, "changed after review"):
            unify.apply_plan(self.client, plan, plan["plan_sha256"], self.root)
        self.assertIsNone(self.client.get_experiment_by_name(unify.TARGET))

    def test_concurrent_commit_invalidates_backup_before_any_target_write(self):
        plan = unify.create_plan(self.client)
        copytree = unify.shutil.copytree

        def concurrent_commit(*args, **kwargs):
            result = copytree(*args, **kwargs)
            self.client.set_tag(self.originals["B0"], "SYNTHETIC_commit_during_backup", "true")
            return result

        with patch.object(unify.shutil, "copytree", side_effect=concurrent_commit):
            with self.assertRaisesRegex(ValueError, "Concurrent database write"):
                unify.apply_plan(self.client, plan, plan["plan_sha256"], self.root)
        self.assertIsNone(self.client.get_experiment_by_name(unify.TARGET))

    def test_apply_cli_without_approval_never_connects(self):
        with patch("sys.argv", ["unify_history", "apply", "--output", str(self.root / "new.json")]), \
             patch.object(unify, "client_for", side_effect=AssertionError("Unapproved connection")):
            with self.assertRaises(SystemExit) as error:
                unify.main()
        self.assertEqual(error.exception.code, 2)

    def test_missing_training_domains_or_associated_metrics_are_not_invented(self):
        run = self.client.get_run(self.originals["B1"])
        run.data.params.pop("data.train_countries")
        with self.assertRaisesRegex(ValueError, "Missing/ambiguous"):
            unify.professional_tags("B1", run)
        self.client.log_inputs(self.originals["B0"], datasets=[DatasetInput(
            Dataset(name="SYNTHETIC metadata only", digest="synthetic", source_type="code", source="{}"))])
        with self.assertRaisesRegex(ValueError, "Associated inputs"):
            unify.create_plan(self.client)
        self.assertIsNone(self.client.get_experiment_by_name(unify.TARGET))


if __name__ == "__main__":
    unittest.main()
