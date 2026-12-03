"""Small, explicit environment configuration; no model download or loading."""

from dataclasses import dataclass
import math
import os
from pathlib import Path
import re
from urllib.parse import urlsplit


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = ROOT/"artifacts/roadguard_B2_onnx/B2_best.onnx"
B2_ONNX_SHA = "741b6d5de32119a7b34110948e933671e186bfb89d1d3b3bb211dff0104cefc3"
B2_CHECKPOINT_SHA = "ba69e6f703a7a3bf4b08019ea6870bb6c2a9ddf500f0859f8723dc5f66819731"


B5_DG_ONNX_SHA = "3b07ebae47fd1df0fb8d9cf5825b267d2daabb3868019548f49a40a684510d4a"
B5_DG_CHECKPOINT_SHA = "d12171a48c9509c8d2e3e7f78f81322f4f8b070565b7f63a68ec6db0d0314977"

B5_DG_MODEL = ROOT / "artifacts/roadguard_B5_DG_onnx/B5_DG_best.onnx"


@dataclass(frozen=True)
class Settings:
    model_path: Path = DEFAULT_MODEL
    model_version: str = "B2"
    max_upload_bytes: int = 10 * 1024 * 1024
    max_image_pixels: int = 20_000_000
    confidence_threshold: float = 0.25
    nms_iou_threshold: float = 0.7
    max_detections: int = 300
    onnx_intra_op_threads: int = 1
    provenance_path: Path | None = None
    expected_model_sha256: str | None = None
    expected_source_checkpoint_sha256: str | None = None
    cors_allow_origins: tuple[str, ...] = ("http://localhost:5173", "http://127.0.0.1:5173")

    def __post_init__(self):
        path = Path(self.model_path)
        object.__setattr__(self, "model_path", (path if path.is_absolute() else ROOT/path).resolve())
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", self.model_version):
            raise ValueError("MODEL_VERSION must contain 1-64 letters/digits/._- and start with a letter/digit")
        if self.max_upload_bytes <= 0 or self.max_image_pixels <= 0:
            raise ValueError("Image limits must be positive")
        if not math.isfinite(self.confidence_threshold) or not 0 <= self.confidence_threshold <= 1:
            raise ValueError("Confidence threshold must be finite and within [0,1]")
        if not math.isfinite(self.nms_iou_threshold) or not 0 <= self.nms_iou_threshold <= 1:
            raise ValueError("NMS IoU threshold must be finite and within [0,1]")
        if not isinstance(self.max_detections, int) or not 1 <= self.max_detections <= 8400:
            raise ValueError("max_detections must be an integer in [1,8400]")
        if not isinstance(self.onnx_intra_op_threads, int) or self.onnx_intra_op_threads < 1:
            raise ValueError("onnx_intra_op_threads must be a positive integer")
        provenance = self.provenance_path or self.model_path.with_name(f"{self.model_version}_ONNX_provenance.json")
        provenance = Path(provenance)
        object.__setattr__(self, "provenance_path", (provenance if provenance.is_absolute() else ROOT/provenance).resolve())
        for field, default in (("expected_model_sha256", B2_ONNX_SHA),
                               ("expected_source_checkpoint_sha256", B2_CHECKPOINT_SHA)):
            value = getattr(self, field)
            if value is None and self.model_version == "B2":
                value = default
            elif value is None and self.model_version == "B5_DG":
                value = (
                    B5_DG_ONNX_SHA
                    if field == "expected_model_sha256"
                    else B5_DG_CHECKPOINT_SHA
                )
            if value is not None:
                if not re.fullmatch(r"[0-9a-fA-F]{64}", value):
                    raise ValueError(f"{field} must be a 64-character SHA256")
                value = value.lower()
            object.__setattr__(self, field, value)
        for origin in self.cors_allow_origins:
            value = urlsplit(origin)
            if (value.scheme not in {"http", "https"} or value.hostname not in {"localhost", "127.0.0.1", "::1"}
                    or value.username or value.password or value.path or value.query or value.fragment
                    or value.port == 0):
                raise ValueError("CORS_ALLOW_ORIGINS must contain explicit loopback HTTP(S) origins, without paths or wildcard")
        object.__setattr__(self, "cors_allow_origins", tuple(dict.fromkeys(self.cors_allow_origins)))

    @classmethod
    def from_env(cls):
        version = os.environ.get("MODEL_VERSION", "B2")
        default_path = B5_DG_MODEL if version == "B5_DG" else DEFAULT_MODEL
        path = os.environ.get("MODEL_PATH", str(default_path))
        if not path.strip():
            raise ValueError("MODEL_PATH cannot be empty")
        return cls(model_path=Path(path), model_version=os.environ.get("MODEL_VERSION", "B2"),
                   confidence_threshold=float(os.environ.get("CONFIDENCE_THRESHOLD", "0.25")),
                   nms_iou_threshold=float(os.environ.get("NMS_IOU_THRESHOLD", "0.7")),
                   max_detections=int(os.environ.get("MAX_DETECTIONS", "300")),
                   onnx_intra_op_threads=int(os.environ.get("ONNX_INTRA_OP_THREADS", "1")),
                   provenance_path=Path(os.environ["MODEL_PROVENANCE_PATH"]) if os.environ.get("MODEL_PROVENANCE_PATH") else None,
                   expected_model_sha256=os.environ.get("MODEL_SHA256"),
                   expected_source_checkpoint_sha256=os.environ.get("MODEL_SOURCE_CHECKPOINT_SHA256"),
                   cors_allow_origins=tuple(x.strip() for x in os.environ.get("CORS_ALLOW_ORIGINS",
                       "http://localhost:5173,http://127.0.0.1:5173").split(",") if x.strip()))
