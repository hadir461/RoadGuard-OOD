"""Engine-independent image decoding, validation, prediction and rendering.

The verified ONNX adapter returns boxes in the oriented image's continuous
pixel space. No production mock or download fallback is enabled.
"""

from hashlib import file_digest
from io import BytesIO
import logging
from time import perf_counter
from typing import Protocol
import warnings

from PIL import Image, ImageDraw, ImageOps, UnidentifiedImageError

from .config import Settings
from .schemas import CLASSES, ClassInfo, Detection, ImageInfo, ModelMetadata, PredictionResponse


logger = logging.getLogger(__name__)
CONTENT_TYPES = {"image/jpeg": "JPEG", "image/png": "PNG"}


class ServiceError(Exception):
    def __init__(self, status_code: int, code: str, message: str):
        super().__init__(message)
        self.status_code, self.code, self.message = status_code, code, message


class Detector(Protocol):
    backend: str
    ready: bool
    unavailable_reason: str | None

    def predict(self, image: Image.Image) -> list[Detection]: ...


class UnavailableDetector:
    backend = "unavailable"
    ready = False

    def __init__(self, settings: Settings, reason: str | None = None):
        if reason:
            self.unavailable_reason = reason
        elif settings.model_path.suffix.lower() != ".onnx":
            self.unavailable_reason = "model_format_not_onnx"
        elif not settings.model_path.is_file():
            self.unavailable_reason = "model_artifact_missing"
        else:
            self.unavailable_reason = "model_load_failed"

    def predict(self, image: Image.Image) -> list[Detection]:
        raise ServiceError(503, "model_unavailable", "ONNX inference is not available.")


def load_detector(settings: Settings):
    try:
        from .onnx_engine import ModelLoadError, OnnxDetector
    except ImportError:
        return UnavailableDetector(settings, "onnx_dependencies_missing")
    try:
        return OnnxDetector(settings)
    except ModelLoadError as exc:
        logger.warning("Model not ready: %s (%s)", exc.code, exc)
        return UnavailableDetector(settings, exc.code)


def decode_image(data: bytes, content_type: str | None, settings: Settings):
    if len(data) > settings.max_upload_bytes:
        raise ServiceError(413, "image_too_large", "Image exceeds the byte limit.")
    if content_type not in CONTENT_TYPES:
        raise ServiceError(415, "unsupported_image_type", "Use image/jpeg or image/png.")
    if not data:
        raise ServiceError(400, "invalid_image", "Image is empty or cannot be decoded.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(data)) as source:
                if source.format != CONTENT_TYPES[content_type]:
                    raise ServiceError(415, "image_type_mismatch", "Decoded image format differs from its content type.")
                if source.width * source.height > settings.max_image_pixels:
                    raise ServiceError(413, "image_too_large", "Image exceeds the pixel limit.")
                if getattr(source, "n_frames", 1) != 1:
                    raise ServiceError(415, "animated_image_not_supported", "Send one static image.")
                source.load()
                original = source.size
                orientation = source.getexif().get(274, 1)
                if orientation not in range(1, 9):
                    raise ServiceError(400, "invalid_image", "Invalid EXIF orientation.")
                with ImageOps.exif_transpose(source) as oriented:
                    rgb = oriented.convert("RGB")
                rgb.info.clear()
                info = ImageInfo(width=rgb.width, height=rgb.height, original_width=original[0],
                                 original_height=original[1], exif_transposed=orientation != 1)
                return rgb, info
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise ServiceError(413, "image_too_large", "Image exceeds safe decoding limits.") from exc
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise ServiceError(400, "invalid_image", "Image is empty or cannot be decoded.") from exc


class InferenceService:
    def __init__(self, settings: Settings, detector: Detector | None = None):
        self.settings = settings
        self.detector = detector if detector is not None else load_detector(settings)
        self.artifact_sha256 = getattr(self.detector, "artifact_sha256", None)
        if self.artifact_sha256 is None and settings.model_path.is_file():
            try:
                with settings.model_path.open("rb") as stream:
                    self.artifact_sha256 = file_digest(stream, "sha256").hexdigest()
            except OSError:
                logger.warning("Cannot hash configured model artifact")

    def metadata(self) -> ModelMetadata:
        return ModelMetadata(model_version=self.settings.model_version, backend=self.detector.backend,
            ready=self.detector.ready, unavailable_reason=self.detector.unavailable_reason,
            artifact_name=self.settings.model_path.name, artifact_present=self.settings.model_path.is_file(),
            artifact_sha256=self.artifact_sha256, classes=[ClassInfo(id=i, name=c) for i,c in enumerate(CLASSES)],
            confidence_threshold=self.settings.confidence_threshold, supported_content_types=list(CONTENT_TYPES),
            max_upload_bytes=self.settings.max_upload_bytes, max_image_pixels=self.settings.max_image_pixels)

    def _detect(self, image: Image.Image, info: ImageInfo) -> PredictionResponse:
        if not self.detector.ready:
            raise ServiceError(503, "model_unavailable", "ONNX inference is unavailable; inspect /model/metadata.")
        try:
            start = perf_counter()
            detections = [Detection.model_validate(d) for d in self.detector.predict(image)]
            elapsed_ms = (perf_counter() - start) * 1000
            # Validate every output box before applying the confidence threshold.
            result = PredictionResponse(model_version=self.settings.model_version, backend=self.detector.backend,
                confidence_threshold=self.settings.confidence_threshold, image=info,
                detections=detections, inference_ms=elapsed_ms)
            return result.model_copy(update={"detections": [d for d in result.detections if d.confidence >= self.settings.confidence_threshold]})
        except Exception as exc:
            logger.exception("Inference engine failed or violated the prediction contract")
            raise ServiceError(500, "inference_failed", "Inference failed; no prediction is available.") from exc

    def predict(self, data: bytes, content_type: str | None) -> PredictionResponse:
        image, info = decode_image(data, content_type, self.settings)
        try:
            return self._detect(image, info)
        finally:
            image.close()

    def visualize(self, data: bytes, content_type: str | None):
        image, info = decode_image(data, content_type, self.settings)
        try:
            prediction = self._detect(image, info)
            draw = ImageDraw.Draw(image)
            colors = ("#00aa00", "#0066ff", "#ee6600", "#dd00dd")
            for detection in prediction.detections:
                box, color = detection.bbox, colors[detection.class_id]
                draw.rectangle((box.x_min, box.y_min, box.x_max, box.y_max), outline=color, width=2)
                draw.text((box.x_min, max(0, box.y_min - 12)),
                          f"{detection.class_name} {detection.confidence:.2f}", fill=color)
            output = BytesIO()
            image.save(output, format="PNG")
            return output.getvalue(), prediction
        finally:
            image.close()
