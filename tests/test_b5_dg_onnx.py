
"""B5 DG compatibility and security tests.

Real artifact tests skip explicitly when local model files are absent.
Synthetic tests run without model weights.
"""

import json
import os
import tempfile
import unittest

from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

from src.api.config import (
    ROOT,
    Settings,
    B5_DG_MODEL,
    B5_DG_ONNX_SHA,
    B5_DG_CHECKPOINT_SHA
)

from src.api.main import create_app

from src.api.onnx_engine import (
    INPUT_SHAPE,
    OUTPUT_SHAPE,
    ModelLoadError,
    expected_export_version,
    verify_session,
    verify_provenance
)

from src.api.schemas import CLASSES


def synthetic_session(version):

    metadata = {
        "names": str(dict(enumerate(CLASSES))),
        "task": "detect",
        "version": version,
        "imgsz": "[640, 640]",
        "batch": "1",
        "end2end": "False",
        "args": str({
            "opset": 17,
            "nms": False,
            "dynamic": False,
            "quantize": None
        })
    }

    return SimpleNamespace(
        get_inputs=lambda: [
            SimpleNamespace(
                name="images",
                shape=INPUT_SHAPE,
                type="tensor(float)"
            )
        ],
        get_outputs=lambda: [
            SimpleNamespace(
                name="output0",
                shape=OUTPUT_SHAPE,
                type="tensor(float)"
            )
        ],
        get_providers=lambda: ["CPUExecutionProvider"],
        get_modelmeta=lambda: SimpleNamespace(
            custom_metadata_map=metadata
        )
    )


class B5DGCompatibilityTests(unittest.TestCase):

    def test_default_settings_preserve_b2(self):
        self.assertEqual(Settings().model_version, "B2")

    def test_expected_versions(self):
        self.assertEqual(expected_export_version("B2"), "8.4.211")
        self.assertEqual(expected_export_version("B5_DG"), "8.4.218")

    def test_b5_dg_environment_configuration(self):
        with patch.dict(
            os.environ,
            {"MODEL_VERSION": "B5_DG"},
            clear=True
        ):
            settings = Settings.from_env()

        self.assertEqual(settings.model_version, "B5_DG")
        self.assertEqual(settings.model_path, B5_DG_MODEL.resolve())
        self.assertEqual(
            settings.expected_model_sha256,
            B5_DG_ONNX_SHA
        )
        self.assertEqual(
            settings.expected_source_checkpoint_sha256,
            B5_DG_CHECKPOINT_SHA
        )

    def test_both_export_versions_are_supported(self):
        verify_session(synthetic_session("8.4.211"))
        verify_session(
            synthetic_session("8.4.218"),
            expected_version="8.4.218"
        )

    def test_wrong_export_version_is_rejected(self):
        for actual, expected in [
            ("8.4.218", "8.4.211"),
            ("8.4.211", "8.4.218"),
            ("0.0.0", "8.4.218")
        ]:
            with self.subTest(actual=actual, expected=expected):
                with self.assertRaises(ModelLoadError):
                    verify_session(
                        synthetic_session(actual),
                        expected_version=expected
                    )

    def test_b5_provenance_and_hash_validation(self):
        with tempfile.TemporaryDirectory() as tmp:

            folder = Path(tmp)
            path = folder / "SYNTHETIC.onnx"

            path.write_bytes(b"synthetic model fixture")

            model_sha = sha256(path.read_bytes()).hexdigest()

            settings = Settings(
                model_path=path,
                model_version="B5_DG",
                expected_model_sha256=model_sha,
                expected_source_checkpoint_sha256="1" * 64
            )

            provenance = {
                "selected_model": "B5_DG",
                "source_checkpoint_sha256": "1" * 64,
                "onnx_sha256": model_sha,
                "ultralytics_version": "8.4.218",
                "opset": 17,
                "precision": "FP32",
                "imgsz": 640,
                "batch": 1,
                "dynamic": False,
                "nms_embedded": False,
                "classes": list(CLASSES),
                "input_name": "images",
                "input_shape": INPUT_SHAPE,
                "output_name": "output0",
                "output_shape": OUTPUT_SHAPE
            }

            settings.provenance_path.write_text(
                json.dumps(provenance),
                encoding="utf-8"
            )

            verify_provenance(settings, model_sha)

            with self.assertRaises(ModelLoadError) as error:
                verify_provenance(settings, "0" * 64)

            self.assertEqual(
                error.exception.code,
                "model_sha256_mismatch"
            )

            for key, invalid in [
                ("ultralytics_version", "8.4.211"),
                ("selected_model", "B2"),
                ("precision", "FP16"),
                ("opset", 16),
                ("nms_embedded", True),
                ("dynamic", True),
                ("classes", ["D40", "D10", "D20", "D00"])
            ]:

                with self.subTest(key=key):

                    altered = dict(provenance)
                    altered[key] = invalid

                    settings.provenance_path.write_text(
                        json.dumps(altered),
                        encoding="utf-8"
                    )

                    with self.assertRaises(ModelLoadError) as error:
                        verify_provenance(settings, model_sha)

                    self.assertEqual(
                        error.exception.code,
                        "model_provenance_mismatch"
                    )


class RealB5DGTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        if not B5_DG_MODEL.is_file():
            raise unittest.SkipTest(
                "Real B5 DG ONNX unavailable locally"
            )

        cls.settings = Settings(
            model_path=B5_DG_MODEL,
            model_version="B5_DG"
        )

        cls.app = create_app(cls.settings)
        cls.client = TestClient(cls.app)

    @classmethod
    def tearDownClass(cls):
        cls.client.close()

    def test_real_b5_dg_health_and_metadata(self):

        health = self.client.get("/health")

        self.assertEqual(health.status_code, 200)
        self.assertTrue(health.json()["model_ready"])
        self.assertEqual(health.json()["model_version"], "B5_DG")

        metadata = self.client.get("/model/metadata").json()

        self.assertTrue(metadata["ready"])
        self.assertEqual(metadata["backend"], "onnxruntime")
        self.assertEqual(
            metadata["artifact_sha256"],
            B5_DG_ONNX_SHA
        )

    def test_real_b5_dg_prediction_and_visualization(self):

        path = (
            ROOT / "data/processed/roadguard_v1/images/val"
            / "India__India_007789__8c35d4f88528.jpg"
        )

        if not path.is_file():
            self.skipTest("Local validation image unavailable")

        original = path.read_bytes()

        files = {
            "file": (
                path.name,
                original,
                "image/jpeg"
            )
        }

        with patch(
            "onnxruntime.InferenceSession",
            side_effect=AssertionError("Unexpected session reload")
        ):

            prediction = self.client.post(
                "/predict", files=files
            )

            visualization = self.client.post(
                "/predict/visualize", files=files
            )

        self.assertEqual(prediction.status_code, 200)
        self.assertEqual(visualization.status_code, 200)

        result = prediction.json()

        self.assertEqual(result["model_version"], "B5_DG")
        self.assertEqual(result["backend"], "onnxruntime")

        self.assertEqual(
            visualization.headers["x-model-version"],
            "B5_DG"
        )

        self.assertEqual(
            visualization.headers["content-type"],
            "image/png"
        )

        self.assertEqual(
            int(visualization.headers["x-detection-count"]),
            len(result["detections"])
        )

        self.assertEqual(path.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
