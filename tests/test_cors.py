"""Local-development CORS checks, without executing a model."""

from dataclasses import replace
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from src.api.config import Settings
from src.api.main import create_app


class CorsTests(unittest.TestCase):
    def setUp(self):
        self.settings=Settings(model_path=Path("SYNTHETIC_absent.onnx"),model_version="SYNTHETIC-CORS")

    def test_explicit_local_preflight_and_actual_response(self):
        with TestClient(create_app(self.settings)) as client:
            for origin in self.settings.cors_allow_origins:
                response=client.options("/predict",headers={"Origin":origin,"Access-Control-Request-Method":"POST", "Access-Control-Request-Headers":"content-type"})
                self.assertEqual(response.status_code,200)
                self.assertEqual(response.headers["access-control-allow-origin"],origin)
                self.assertNotIn("access-control-allow-credentials",response.headers)
                self.assertEqual(client.get("/health",headers={"Origin":origin}).headers["access-control-allow-origin"],origin)
                self.assertIn("X-Inference-Backend",client.get("/health",headers={"Origin":origin}).headers["access-control-expose-headers"])

    def test_external_origin_not_authorized(self):
        with TestClient(create_app(self.settings)) as client:
            headers={"Origin":"https://example.org","Access-Control-Request-Method":"POST"}
            response=client.options("/predict",headers=headers)
            self.assertEqual(response.status_code,400)
            self.assertNotIn("access-control-allow-origin",response.headers)
            self.assertNotIn("access-control-allow-origin",client.get("/health",headers=headers).headers)

    def test_configured_port_and_empty_allowlist(self):
        with patch.dict(os.environ,{"CORS_ALLOW_ORIGINS":"http://127.0.0.1:5174"}):settings=Settings.from_env()
        self.assertEqual(settings.cors_allow_origins,("http://127.0.0.1:5174",))
        with TestClient(create_app(replace(self.settings,cors_allow_origins=settings.cors_allow_origins))) as client:
            response=client.options("/predict",headers={"Origin":"http://127.0.0.1:5174","Access-Control-Request-Method":"POST"})
            self.assertEqual(response.status_code,200)
        with patch.dict(os.environ,{"CORS_ALLOW_ORIGINS":""}):self.assertEqual(Settings.from_env().cors_allow_origins,())

    def test_wildcard_external_and_non_origin_values_rejected(self):
        for origin in ("*","https://example.org","http://localhost:5173/path","http://localhost:5173/", "http://user:pass@localhost:5173","http://localhost:0","http://localhost:99999"):
            with self.subTest(origin=origin),self.assertRaises(ValueError):replace(self.settings,cors_allow_origins=(origin,))


if __name__ == "__main__":unittest.main()
