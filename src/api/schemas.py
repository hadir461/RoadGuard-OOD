"""Versioned prediction contract shared by engines and HTTP routes."""

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, PositiveInt, model_validator


CLASSES = ("D00", "D10", "D20", "D40")
COORDINATE_SYSTEM = "xyxy_pixels_oriented_image"


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, revalidate_instances="always")


class BoundingBox(Contract):
    x_min: FiniteFloat = Field(ge=0)
    y_min: FiniteFloat = Field(ge=0)
    x_max: FiniteFloat = Field(gt=0)
    y_max: FiniteFloat = Field(gt=0)

    @model_validator(mode="after")
    def ordered(self) -> Self:
        if self.x_max <= self.x_min or self.y_max <= self.y_min:
            raise ValueError("Bounding boxes require positive continuous extents; no +1")
        return self


class Detection(Contract):
    class_id: Literal[0, 1, 2, 3]
    class_name: Literal["D00", "D10", "D20", "D40"]
    confidence: FiniteFloat = Field(ge=0, le=1)
    bbox: BoundingBox

    @model_validator(mode="after")
    def mapped_class(self) -> Self:
        if CLASSES[self.class_id] != self.class_name:
            raise ValueError("Class ID/name mismatch")
        return self


class ImageInfo(Contract):
    width: PositiveInt
    height: PositiveInt
    original_width: PositiveInt
    original_height: PositiveInt
    exif_transposed: bool


class PredictionResponse(Contract):
    schema_version: Literal["1.0"] = "1.0"
    model_version: str
    backend: Literal["onnxruntime", "mock"]
    coordinate_system: Literal["xyxy_pixels_oriented_image"] = COORDINATE_SYSTEM
    confidence_threshold: FiniteFloat = Field(ge=0, le=1)
    image: ImageInfo
    detections: list[Detection]
    inference_ms: FiniteFloat = Field(ge=0)

    @model_validator(mode="after")
    def within_image(self) -> Self:
        if any(d.bbox.x_max > self.image.width or d.bbox.y_max > self.image.height for d in self.detections):
            raise ValueError("Detection outside oriented image bounds")
        return self


class ClassInfo(Contract):
    id: int
    name: str


class ModelMetadata(Contract):
    schema_version: Literal["1.0"] = "1.0"
    model_version: str
    backend: Literal["unavailable", "onnxruntime", "mock"]
    ready: bool
    unavailable_reason: str | None
    artifact_name: str
    artifact_present: bool
    artifact_sha256: str | None
    classes: list[ClassInfo]
    coordinate_system: Literal["xyxy_pixels_oriented_image"] = COORDINATE_SYSTEM
    confidence_threshold: FiniteFloat
    supported_content_types: list[str]
    max_upload_bytes: PositiveInt
    max_image_pixels: PositiveInt


class HealthResponse(Contract):
    status: Literal["ok"] = "ok"
    model_ready: bool
    model_version: str
    backend: Literal["unavailable", "onnxruntime", "mock"]


class ErrorDetail(Contract):
    code: str
    message: str


class ErrorResponse(Contract):
    error: ErrorDetail
