// SYNTHETIC HTTP payloads for tests only. This file is never imported by the application.
export const syntheticMetadata = () => ({
  schema_version: "1.0",
  model_version: "B2",
  backend: "onnxruntime",
  ready: true,
  unavailable_reason: null,
  artifact_name: "SYNTHETIC_B2.onnx",
  artifact_present: true,
  artifact_sha256: "f".repeat(64),
  classes: ["D00", "D10", "D20", "D40"].map((name, id) => ({ id, name })),
  coordinate_system: "xyxy_pixels_oriented_image",
  confidence_threshold: 0.25,
  supported_content_types: ["image/jpeg", "image/png"],
  max_upload_bytes: 10 * 1024 * 1024,
  max_image_pixels: 20_000_000,
});
export const syntheticPrediction = () => ({
  schema_version: "1.0",
  model_version: "B2",
  backend: "onnxruntime",
  coordinate_system: "xyxy_pixels_oriented_image",
  confidence_threshold: 0.25,
  image: {
    width: 640,
    height: 480,
    original_width: 640,
    original_height: 480,
    exif_transposed: false,
  },
  detections: [
    {
      class_id: 3,
      class_name: "D40",
      confidence: 0.8,
      bbox: { x_min: 100, y_min: 120, x_max: 220, y_max: 200 },
    },
  ],
  inference_ms: 123.4,
});
export const syntheticConnection = () => ({
  metadata: syntheticMetadata(),
  health: {
    status: "ok",
    model_ready: true,
    model_version: "B2",
    backend: "onnxruntime",
  },
});
