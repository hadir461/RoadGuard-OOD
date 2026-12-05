"""SYNTHETIC models/images; NO real YOLO export, train or evaluation.

Reuse the independent temporary M2.4.C fixture builder, not its tests. PT/YOLO
are simulated. ONNX checker and CPU ONNX Runtime run genuinely on tiny constant
graphs; those graphs are never described as YOLO model exports or accuracy tests.
"""

from contextlib import contextmanager, nullcontext
import io
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import onnx
from PIL import Image

import test_pipeline_evaluate as fixtures
from src.pipeline import data, evaluate, export, train


class PipelineExportTests(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.PipelineEvaluateTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.root, self.output = self.fixture.root, self.fixture.output
        self.params = self.fixture.params
        self.params["export"] = {"format": "onnx", "imgsz": 320, "batch": 1, "device": "cpu",
                                 "opset": 17, "dynamic": False, "half": False, "simplify": False}
        self.fixture.write_params()
        # Genuine, small RGB-encoded image bytes, still explicitly synthetic.
        for image in self.fixture.source.glob("images/*/*.jpg"):
            with Image.new("RGB", (12, 8), (40, 90, 120)) as rgb:
                rgb.save(image, format="PNG")
        self.environment = {**self.fixture.environment, "versions": {
            **self.fixture.environment["versions"], "torch": "2.15.0+cpu", "onnx": onnx.__version__,
            "onnxruntime": "1.32.0"}, "export_route": "SYNTHETIC engine, not a YOLO export"}
        self.prepared = False
        self.coordinate_error = 0.0
        self.score_error = 0.0
        self.calls = []

    def config(self):
        return export.load_config(root=self.root)

    def upstream(self):
        if not self.prepared:
            config = self.fixture.make_inputs()
            self.fixture.run_fake(config)
            self.prepared = True
        return self.config()

    def snapshot(self):
        return self.fixture.snapshot()

    def graph(self, config=None, *, opset=17, input_shape=None, output_shape=None,
              input_type=onnx.TensorProto.FLOAT, output_type=onnx.TensorProto.FLOAT):
        config = config or self.config()
        shape = output_shape or config.output_shape
        dtype = np.float32 if output_type == onnx.TensorProto.FLOAT else np.float64
        tensor = onnx.numpy_helper.from_array(np.zeros(shape, dtype=dtype), name="SYNTHETIC_CONSTANT")
        incoming = onnx.helper.make_tensor_value_info("images", input_type, input_shape or config.input_shape)
        outgoing = onnx.helper.make_tensor_value_info("output0", output_type, shape)
        graph = onnx.helper.make_graph([onnx.helper.make_node("Constant", [], ["output0"], value=tensor)],
                                       "SYNTHETIC_NOT_YOLO", [incoming], [outgoing])
        model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", opset)],
                                       producer_name="RoadGuard synthetic unit fixture")
        model.ir_version = 10
        props = {"names": str(dict(enumerate(data.CLASSES))), "task": "detect", "version": train.ULTRALYTICS_VERSION,
                 "imgsz": str([config.export["imgsz"]] * 2), "batch": "1", "end2end": "False",
                 "args": str({"opset": 17, "nms": False, "dynamic": False, "quantize": None})}
        onnx.helper.set_model_props(model, props)
        return model

    def write_graph(self, path, config=None, **kwargs):
        onnx.save(self.graph(config, **kwargs), str(path))
        return path

    @contextmanager
    def runtime(self, config, workspace, environment, inputs):
        """Simulate only PT/YOLO; use actual ORT in the validation engine."""
        owner = self
        self.calls.append(workspace)

        class FakeTensor:
            def __init__(self, array):
                self.array = array

            def detach(self):
                return self

            def cpu(self):
                return self

            def numpy(self):
                return self.array

        class FakeCore:
            yaml = {"scale": "n", "nc": 4}
            stride = SimpleNamespace(tolist=lambda: [8, 16, 32])
            end2end = False

            def __init__(self):
                self.model = [SimpleNamespace(export=False, format=None, dynamic=False)]

            def float(self):
                return self

            def eval(self):
                return self

            def fuse(self, **kwargs):
                return self

            def __call__(self, tensor):
                raw = np.zeros(config.output_shape, dtype=np.float32)
                raw[:, :4] += owner.coordinate_error
                raw[:, 4:] += owner.score_error
                return FakeTensor(raw)

        class FakeYOLO:
            names = dict(enumerate(data.CLASSES))

            def __init__(self):
                self.model = FakeCore()
                self.callbacks = {}

            def add_callback(self, event, callback):
                self.callbacks[event] = callback

            def export(self, **kwargs):
                owner.transmitted = kwargs
                args = {k: v for k, v in kwargs.items() if k != "half"}
                args["quantize"] = None
                self.callbacks["on_export_end"](SimpleNamespace(args=SimpleNamespace(**args)))
                return owner.write_graph(workspace / "run/weights/best.onnx", config)

        torch = SimpleNamespace(from_numpy=lambda array: array, inference_mode=nullcontext)
        yield FakeYOLO(), torch

    def run_stage(self, config, command, *, check_only=False):
        with patch.object(export, "prerequisites", return_value=self.environment), \
                patch.object(export, "_runtime", side_effect=self.runtime):
            return export.run(config, command, check_only=check_only)

    def make_export(self):
        config = self.upstream()
        self.run_stage(config, "export")
        return config

    def no_output(self, folder):
        self.assertFalse((self.root / folder).exists())
        self.assertEqual(list(self.output.glob(".onnx-*")), [])

    def test_load_export_configuration_and_320_contract(self):
        config = self.config()
        self.assertEqual(config.export, self.params["export"])
        self.assertEqual(config.input_shape, [1, 3, 320, 320])
        self.assertEqual(config.output_shape, [1, 8, 2100])

    def test_invalid_export_configuration(self):
        original = dict(self.params["export"])
        cases = [("format", "torchscript"), ("device", "0"), ("batch", 2), ("batch", True),
                 ("imgsz", 321), ("imgsz", 640), ("imgsz", 0), ("opset", 16),
                 ("half", True), ("half", "false"), ("dynamic", True), ("simplify", True), ("nms", True)]
        for key, value in cases:
            with self.subTest(key=key, value=value):
                self.params["export"] = {**original, key: value}
                self.fixture.write_params()
                with self.assertRaises(export.ExportError):
                    self.config()
        self.params["export"] = original
        del self.params["export"]["opset"]
        self.fixture.write_params()
        with self.assertRaises(export.ExportError):
            self.config()

    def test_other_profiles_and_scientific_flags_refused(self):
        for key, value in (("profile", "scientific"), ("scientific_comparison", True), ("promote_model", True)):
            previous = self.params["pipeline"][key]
            self.params["pipeline"][key] = value
            self.fixture.write_params()
            with self.subTest(key=key), self.assertRaises(data.DataError):
                self.config()
            self.params["pipeline"][key] = previous

    def test_both_check_only_commands_refuse_missing_inputs(self):
        config = self.config()
        for command in ("export", "validate"):
            with self.subTest(command=command), self.assertRaisesRegex(ValueError, "Missing smoke evaluation inputs"):
                self.run_stage(config, command, check_only=True)
        self.assertFalse(self.output.exists())
        self.assertEqual(self.calls, [])

    def test_checkpoint_absent_empty_or_sha_mismatch(self):
        config = self.upstream()
        checkpoint = self.root / evaluate.CHECKPOINT
        original = checkpoint.read_bytes()
        for payload in (b"", original + b"SYNTHETIC corruption", None):
            with self.subTest(payload=type(payload).__name__):
                if payload is None:
                    checkpoint.unlink()
                else:
                    checkpoint.write_bytes(payload)
                with self.assertRaises(ValueError):
                    self.run_stage(config, "export")
                self.no_output(export.EXPORT_DIR)
                if not checkpoint.exists():
                    checkpoint.write_bytes(original)

    def test_invalid_evaluation_report_or_metrics(self):
        config = self.upstream()
        report_path = self.output / "evaluation/evaluation_report.json"
        original = report_path.read_bytes()
        report = json.loads(original)
        report["status"] = "failed"
        report_path.write_text(json.dumps(report), encoding="utf-8")
        with self.assertRaises(export.ExportError):
            self.run_stage(config, "export")
        report_path.write_bytes(original)
        metrics = self.output / "evaluation/metrics.json"
        metrics.write_text('{"map50_95": 0.2}', encoding="utf-8")
        with self.assertRaises(export.ExportError):
            self.run_stage(config, "export")
        self.no_output(export.EXPORT_DIR)

    def test_export_only_change_preserves_upstream_and_derives_shape(self):
        self.upstream()
        before = self.snapshot()
        self.params["export"]["imgsz"] = 160
        self.fixture.write_params()
        config = self.config()
        inputs = export.verify_inputs(config)
        self.assertFalse(inputs["provenance"]["full_params_hash_matches_training"])
        self.run_stage(config, "export")
        report = json.loads((self.root / export.EXPORT_REPORT).read_bytes())
        self.assertEqual(report["structure"]["output"]["shape"], [1, 8, 525])
        self.assertEqual(report["parameters_used"]["imgsz"], 160)
        for p, previous in before.items():
            if p != "params.yaml":
                self.assertEqual(self.snapshot()[p], previous)

    def test_changed_evaluate_parameters_require_new_evaluation(self):
        self.upstream()
        self.params["evaluate"]["conf"] = 0.02
        self.fixture.write_params()
        with self.assertRaisesRegex(export.ExportError, "Evaluation report"):
            self.run_stage(self.config(), "export")

    def test_parameters_are_transmitted_and_nms_is_explicitly_false(self):
        config = self.upstream()
        self.run_stage(config, "export")
        self.assertEqual(self.transmitted, {**self.params["export"], "nms": False})

    def test_export_artifacts_and_sha_are_real_synthetic_onnx(self):
        config = self.make_export()
        folder = self.root / export.EXPORT_DIR
        self.assertEqual({p.name for p in folder.iterdir()}, {"model.onnx", "export_report.json"})
        report = json.loads((folder / "export_report.json").read_bytes())
        self.assertEqual(report["onnx"], {"path": export.MODEL, **export.file_info(folder / "model.onnx")})
        self.assertTrue(report["structure"]["checker_passed"])
        self.assertNotIn(str(self.root), json.dumps(report))
        onnx.checker.check_model(onnx.load(str(folder / "model.onnx")))

    def test_missing_or_invalid_onnx_prevents_publication(self):
        config = self.upstream()
        for exists in (False, True):
            def bad(c, workspace, env, inputs):
                path = workspace / "bad.onnx"
                if exists:
                    path.write_bytes(b"SYNTHETIC invalid protobuf")
                return path, {"name": "YOLO11n"}
            with self.subTest(exists=exists), patch.object(export, "_export_engine", side_effect=bad):
                with self.assertRaises(ValueError):
                    self.run_stage(config, "export")
            self.no_output(export.EXPORT_DIR)

    def test_wrong_opset_refused(self):
        path = self.root / "SYNTHETIC-opset.onnx"
        self.write_graph(path, opset=16)
        with self.assertRaisesRegex(export.ExportError, "opset"):
            export.inspect_structure(path, self.config())

    def test_wrong_static_input_or_output_shape_refused(self):
        for kwargs in ({"input_shape": [1, 3, 640, 640]}, {"output_shape": [1, 8, 8400]},
                       {"input_shape": ["batch", 3, 320, 320]}):
            path = self.root / "SYNTHETIC-shape.onnx"
            self.write_graph(path, **kwargs)
            with self.subTest(kwargs=kwargs), self.assertRaises(export.ExportError):
                export.inspect_structure(path, self.config())

    def test_wrong_numeric_types_refused(self):
        path = self.root / "SYNTHETIC-type.onnx"
        for kwargs in ({"input_type": onnx.TensorProto.FLOAT16}, {"output_type": onnx.TensorProto.DOUBLE}):
            self.write_graph(path, **kwargs)
            with self.subTest(kwargs=kwargs), self.assertRaises(export.ExportError):
                export.inspect_structure(path, self.config())

    def test_embedded_nms_is_refused(self):
        path = self.root / "SYNTHETIC-nms.onnx"
        model = self.graph()
        model.graph.node.append(onnx.helper.make_node("NonMaxSuppression", ["boxes", "scores"], ["unused"]))
        onnx.save(model, str(path))
        with self.assertRaisesRegex(export.ExportError, "NMS"):
            export.inspect_structure(path, self.config())

    def test_external_tensor_data_is_refused_without_reading_it(self):
        path = self.root / "SYNTHETIC-external.onnx"
        model = self.graph()
        tensor = model.graph.node[0].attribute[0].t
        tensor.ClearField("raw_data")
        tensor.data_location = onnx.TensorProto.EXTERNAL
        item = tensor.external_data.add()
        item.key, item.value = "location", "../SYNTHETIC-secret.bin"
        path.write_bytes(model.SerializeToString())
        with patch("onnx.external_data_helper.load_external_data_for_model", side_effect=AssertionError("Must not load external data")):
            with self.assertRaisesRegex(export.ExportError, "External"):
                export.inspect_structure(path, self.config())

    def test_custom_domains_and_bad_class_metadata_refused(self):
        path = self.root / "SYNTHETIC-metadata.onnx"
        model = self.graph()
        model.opset_import.append(onnx.helper.make_opsetid("untrusted.domain", 1))
        onnx.save(model, str(path))
        with self.assertRaises(export.ExportError):
            export.inspect_structure(path, self.config())
        model = self.graph()
        props = {p.key: p.value for p in model.metadata_props}
        props["names"] = str({0: "D10", 1: "D00", 2: "D20", 3: "D40"})
        onnx.helper.set_model_props(model, props)
        onnx.save(model, str(path))
        with self.assertRaises(ValueError):
            export.inspect_structure(path, self.config())

    def test_real_checker_and_cpu_runtime_on_constant_fixture(self):
        config = self.config()
        path = self.write_graph(self.root / "SYNTHETIC-runtime.onnx")
        self.assertTrue(export.inspect_structure(path, config)["checker_passed"])
        session = export.create_session(path, config)
        self.assertEqual(session.get_providers(), ["CPUExecutionProvider"])
        value = session.run(["output0"], {"images": np.zeros(config.input_shape, np.float32)})[0]
        self.assertEqual(export.raw_array(value, config).shape, (1, 8, 2100))

    def test_wrong_runtime_provider_or_contract_refused(self):
        config = self.config()
        import onnxruntime as ort
        fake = SimpleNamespace(get_providers=lambda: ["CUDAExecutionProvider"])
        with patch.object(ort, "InferenceSession", return_value=fake):
            with self.assertRaisesRegex(export.ExportError, "CPUExecutionProvider"):
                export.create_session(self.root / "unused.onnx", config)
        fake = SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"], get_inputs=lambda: [], get_outputs=lambda: [])
        with patch.object(ort, "InferenceSession", return_value=fake):
            with self.assertRaises(export.ExportError):
                export.create_session(self.root / "unused.onnx", config)

    def test_nonfinite_wrong_shape_or_dtype_raw_output_refused(self):
        config = self.config()
        for array in (np.full(config.output_shape, np.nan, np.float32), np.full(config.output_shape, np.inf, np.float32),
                      np.zeros(config.output_shape, np.float64), np.zeros([1, 8, 8400], np.float32)):
            with self.subTest(shape=array.shape, dtype=str(array.dtype)), self.assertRaises(export.ExportError):
                export.raw_array(array, config)

    def test_raw_parity_and_independent_coordinate_score_errors(self):
        config = self.config()
        first = np.zeros(config.output_shape, np.float32)
        self.assertTrue(export.compare_raw(first, first.copy(), config)["passed"])
        for channel, delta in ((0, 0.101), (4, 0.0011)):
            second = first.copy()
            second[:, channel] = delta
            with self.subTest(channel=channel):
                self.assertFalse(export.compare_raw(first, second, config)["passed"])

    def test_selection_is_local_deterministic_and_requires_three_images(self):
        config = self.upstream()
        rows = export.verify_inputs(config)["records"]["val"]
        state = random.getstate()
        first = export.select_images(rows, config.dc.seed)
        second = export.select_images(list(reversed(rows)), config.dc.seed)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 3)
        self.assertTrue(all(r["image"].startswith("images/val/") for r in first))
        self.assertEqual(random.getstate(), state)
        with self.assertRaises(export.ExportError):
            export.select_images(rows[:2], config.dc.seed)

    def test_preprocessing_is_shared_fp32_rgb_letterbox(self):
        path = next(self.fixture.source.glob("images/val/*.jpg"))
        tensor = export.preprocess(path, 320)
        self.assertEqual(tensor.shape, (1, 3, 320, 320))
        self.assertEqual(tensor.dtype, np.float32)
        self.assertTrue(tensor.flags.c_contiguous)
        self.assertTrue(np.isfinite(tensor).all())
        self.assertAlmostEqual(float(tensor[0, 0, 0, 0]), 114 / 255, places=6)

    def test_validation_report_uses_actual_ort_but_simulated_pt(self):
        config = self.make_export()
        before = self.snapshot()
        self.run_stage(config, "validate")
        folder = self.root / export.VALIDATION_DIR
        self.assertEqual({p.name for p in folder.iterdir()}, {"validation_report.json"})
        report = json.loads((folder / "validation_report.json").read_bytes())
        self.assertTrue(report["passed"])
        self.assertEqual(len(report["comparisons"]), 3)
        self.assertEqual(report["provider"], "CPUExecutionProvider")
        self.assertEqual(report["runtime_output_shape"], [1, 8, 2100])
        self.assertTrue(report["deterministic_tensor"]["all_finite"])
        self.assertEqual(report["coordinate_max_abs_error_pixels"], 0.0)
        self.assertEqual(report["score_max_abs_error"], 0.0)
        self.assertFalse(report["full_dataset_accuracy_verified"])
        self.assertFalse(report["post_nms_parity_verified"])
        self.assertNotIn(str(self.root), json.dumps(report))
        for name, previous in before.items():
            self.assertEqual(self.snapshot()[name], previous)

    def test_coordinate_divergence_not_masked_or_published(self):
        config = self.make_export()
        self.coordinate_error = 0.101
        before = self.snapshot()
        with self.assertRaisesRegex(export.ExportError, "Raw parity failed"):
            self.run_stage(config, "validate")
        self.assertEqual(before, self.snapshot())
        self.no_output(export.VALIDATION_DIR)

    def test_score_divergence_not_masked_or_published(self):
        config = self.make_export()
        self.score_error = 0.0011
        with self.assertRaisesRegex(export.ExportError, "Raw parity failed"):
            self.run_stage(config, "validate")
        self.no_output(export.VALIDATION_DIR)

    def test_false_success_flag_cannot_mask_a_measured_divergence(self):
        config = self.make_export()
        original = export._validate_engine

        def altered(c, w, env, inputs):
            results = original(c, w, env, inputs)
            results["comparisons"][0]["coordinate_max_abs_error_pixels"] = 0.2
            return results  # Deliberately leave passed=True: must be refused.

        with patch.object(export, "_validate_engine", side_effect=altered):
            with self.assertRaisesRegex(export.ExportError, "contradicts"):
                self.run_stage(config, "validate")
        self.no_output(export.VALIDATION_DIR)

    def test_incomplete_three_image_proof_cannot_be_published(self):
        config = self.make_export()
        original = export._validate_engine

        def altered(c, w, env, inputs):
            results = original(c, w, env, inputs)
            results["comparisons"].pop()
            return results

        with patch.object(export, "_validate_engine", side_effect=altered):
            with self.assertRaisesRegex(export.ExportError, "three-image"):
                self.run_stage(config, "validate")
        self.no_output(export.VALIDATION_DIR)

    def test_changed_export_hash_or_report_refused(self):
        config = self.make_export()
        path = self.root / export.EXPORT_REPORT
        report = json.loads(path.read_bytes())
        report["onnx"]["sha256"] = "0" * 64
        path.write_text(json.dumps(report), encoding="utf-8")
        with self.assertRaisesRegex(export.ExportError, "SHA-256"):
            self.run_stage(config, "validate")
        self.no_output(export.VALIDATION_DIR)

    def test_export_parameter_change_requires_a_new_export_for_validation(self):
        self.make_export()
        self.params["export"]["imgsz"] = 160
        self.fixture.write_params()
        with self.assertRaises(export.ExportError):
            self.run_stage(self.config(), "validate")
        self.no_output(export.VALIDATION_DIR)

    def test_existing_stage_outputs_are_preserved(self):
        config = self.make_export()
        before = self.snapshot()
        with self.assertRaisesRegex(export.ExportError, "overwrite"):
            self.run_stage(config, "export")
        self.assertEqual(before, self.snapshot())
        destination = self.root / export.VALIDATION_DIR
        destination.mkdir()
        (destination / "manual.txt").write_bytes(b"KEEP")
        before = self.snapshot()
        with self.assertRaisesRegex(export.ExportError, "overwrite"):
            self.run_stage(config, "validate")
        self.assertEqual(before, self.snapshot())

    def test_dangerous_output_and_links_refused(self):
        self.params["pipeline"]["output_dir"] = "../outside"
        self.fixture.write_params()
        with self.assertRaises(data.DataError):
            self.config()
        self.params["pipeline"]["output_dir"] = data.OUTPUT
        self.fixture.write_params()
        destination = self.root / export.EXPORT_DIR
        with patch.object(data, "_linked", side_effect=lambda p: p == destination):
            with self.assertRaises(data.DataError):
                self.config()

    def test_engine_failure_cleans_temporary_files(self):
        config = self.upstream()
        before = self.snapshot()
        with patch.object(export, "_export_engine", side_effect=RuntimeError("SYNTHETIC export failure")):
            with self.assertRaisesRegex(export.ExportError, "RuntimeError"):
                self.run_stage(config, "export")
        self.assertEqual(before, self.snapshot())
        self.no_output(export.EXPORT_DIR)

    def test_source_modification_during_export_is_detected(self):
        config = self.upstream()
        original = export._export_engine

        def changed(c, w, env, inputs):
            result = original(c, w, env, inputs)
            (self.output / "evaluation/metrics.json").write_bytes(b"SYNTHETIC concurrent change")
            return result

        with patch.object(export, "_export_engine", side_effect=changed):
            with self.assertRaises(ValueError):
                self.run_stage(config, "export")
        self.no_output(export.EXPORT_DIR)

    def test_both_check_only_modes_never_export_or_infer(self):
        config = self.upstream()
        before = self.snapshot()
        with patch.object(export, "_export_engine", side_effect=AssertionError("No export")):
            self.run_stage(config, "export", check_only=True)
        self.assertEqual(before, self.snapshot())
        self.make_export()
        before = self.snapshot()
        with patch.object(export, "_validate_engine", side_effect=AssertionError("No inference")):
            self.run_stage(config, "validate", check_only=True)
        self.assertEqual(before, self.snapshot())
        self.no_output(export.VALIDATION_DIR)

    def test_missing_dependency_is_reported_without_installation(self):
        with patch.object(train, "prerequisites", return_value={"versions": {"torch": "2.15.0+cpu"}, "problems": []}), \
                patch.object(export.metadata, "version", side_effect=export.metadata.PackageNotFoundError):
            result = export.prerequisites()
        self.assertTrue(any("Missing mandatory dependency: onnx" in p for p in result["problems"]))

    def test_import_is_deferred_and_cli_errors_are_nonzero(self):
        code = ("import sys; from src.pipeline import export; "
                "assert 'torch' not in sys.modules; assert 'ultralytics' not in sys.modules")
        result = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr.decode(errors="replace"))
        with patch.object(data, "REPO_ROOT", self.root), patch.object(export, "prerequisites", return_value=self.environment), \
                patch("sys.stderr", new_callable=io.StringIO) as stderr:
            for command in ("export", "validate"):
                self.assertEqual(export.main([command, "--params", "params.yaml", "--check-only"]), 1)
        self.assertIn("Missing smoke evaluation inputs", stderr.getvalue())
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
