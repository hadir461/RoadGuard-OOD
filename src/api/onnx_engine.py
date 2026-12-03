"""Static four-class YOLO11 ONNX adapter; NumPy + CPU ONNX Runtime only.

No Torch/OpenCV, no downloads, no checkpoint mutation. Bilinear resize uses
half-pixel coordinates without antialiasing; exact OpenCV parity is unmeasured.
"""

import ast
from dataclasses import dataclass
import hashlib
import json

import numpy as np
from PIL import Image

from .config import Settings
from .schemas import BoundingBox, CLASSES, Detection


INPUT_SHAPE = [1, 3, 640, 640]
OUTPUT_SHAPE = [1, 8, 8400]


class ModelLoadError(Exception):
    def __init__(self, code, detail):
        super().__init__(detail)
        self.code = code


@dataclass(frozen=True)
class Letterbox:
    original_width: int
    original_height: int
    resized_width: int
    resized_height: int
    left: int
    top: int

    @property
    def gain_x(self):
        return self.resized_width / self.original_width

    @property
    def gain_y(self):
        return self.resized_height / self.original_height


def resize_bilinear(pixels, width, height):
    """Replicated boundaries, half-pixel samples, uint8 round-half-up.

Unlike Pillow's downsampling filter, the kernel does not widen when reducing
the image. OpenCV INTER_LINEAR uses related sampling with fixed-point details.
"""
    source_h, source_w = pixels.shape[:2]
    if (source_w, source_h) == (width, height):
        return pixels.copy()
    xs = np.clip((np.arange(width, dtype=np.float64) + .5) * source_w / width - .5, 0, source_w-1)
    ys = np.clip((np.arange(height, dtype=np.float64) + .5) * source_h / height - .5, 0, source_h-1)
    x0, y0 = np.floor(xs).astype(np.intp), np.floor(ys).astype(np.intp)
    x1, y1 = np.minimum(x0+1, source_w-1), np.minimum(y0+1, source_h-1)
    wx, wy = (xs-x0)[None,:,None], (ys-y0)[:,None,None]
    top = pixels[y0[:,None],x0[None,:]] * (1-wx) + pixels[y0[:,None],x1[None,:]] * wx
    bottom = pixels[y1[:,None],x0[None,:]] * (1-wx) + pixels[y1[:,None],x1[None,:]] * wx
    return np.clip(np.floor(top*(1-wy) + bottom*wy + .5), 0, 255).astype(np.uint8)


def preprocess(image: Image.Image):
    if image.mode != "RGB" or min(image.size) <= 0:
        raise ValueError("Preprocessing requires an oriented RGB image")
    width, height = image.size
    gain = min(640/width, 640/height)
    new_w, new_h = max(1, round(width*gain)), max(1, round(height*gain))
    left, top = round((640-new_w)/2-.1), round((640-new_h)/2-.1)
    transform = Letterbox(width, height, new_w, new_h, left, top)
    canvas = np.full((640,640,3), 114, dtype=np.uint8)
    canvas[top:top+new_h,left:left+new_w] = resize_bilinear(np.asarray(image), new_w, new_h)
    tensor = np.ascontiguousarray(canvas.transpose(2,0,1)[None], dtype=np.float32)
    tensor /= np.float32(255)
    return tensor, transform


def restore_boxes(boxes, transform: Letterbox):
    result = boxes.astype(np.float64, copy=True)
    result[:,[0,2]] = (result[:,[0,2]] - transform.left) / transform.gain_x
    result[:,[1,3]] = (result[:,[1,3]] - transform.top) / transform.gain_y
    result[:,[0,2]] = np.clip(result[:,[0,2]], 0, transform.original_width)
    result[:,[1,3]] = np.clip(result[:,[1,3]], 0, transform.original_height)
    return result


def nms_indices(boxes, scores, classes, iou_threshold, max_detections):
    """Class-aware greedy NMS; score ties retain the original candidate order."""
    order = np.lexsort((np.arange(len(scores)), -scores))
    keep = []
    while order.size and len(keep) < max_detections:
        current, rest = order[0], order[1:]
        keep.append(int(current))
        if not rest.size:
            break
        intersection_wh = np.maximum(0, np.minimum(boxes[current,2:],boxes[rest,2:]) -
                                      np.maximum(boxes[current,:2],boxes[rest,:2]))
        intersection = intersection_wh[:,0] * intersection_wh[:,1]
        area = (boxes[rest,2]-boxes[rest,0]) * (boxes[rest,3]-boxes[rest,1])
        current_area = (boxes[current,2]-boxes[current,0]) * (boxes[current,3]-boxes[current,1])
        union = current_area + area - intersection
        iou = np.divide(intersection, union, out=np.zeros_like(intersection), where=union>0)
        order = rest[~((classes[rest] == classes[current]) & (iou > iou_threshold))]
    return np.asarray(keep, dtype=np.intp)


def postprocess(output, transform: Letterbox, settings: Settings):
    if output.shape != tuple(OUTPUT_SHAPE) or output.dtype != np.float32 or not np.isfinite(output).all():
        raise ValueError("Expected finite float32 output [1,8,8400]")
    candidates = output[0].T
    class_scores = candidates[:,4:]
    if np.any(class_scores < 0) or np.any(class_scores > 1):
        raise ValueError("Class probabilities outside [0,1]")
    classes = class_scores.argmax(axis=1)  # best class only; no extra objectness multiplication
    scores = class_scores[np.arange(len(candidates)),classes]
    valid = (scores >= settings.confidence_threshold) & (candidates[:,2] > 0) & (candidates[:,3] > 0)
    xywh, scores, classes = candidates[valid,:4], scores[valid], classes[valid]
    boxes = np.concatenate((xywh[:,:2]-xywh[:,2:]/2, xywh[:,:2]+xywh[:,2:]/2), axis=1)
    keep = nms_indices(boxes, scores, classes, settings.nms_iou_threshold, settings.max_detections)
    restored = restore_boxes(boxes[keep], transform)
    result = []
    for index, box in zip(keep, restored):
        if box[2] <= box[0] or box[3] <= box[1]:
            continue  # entirely outside image/padding; API forbids zero-area boxes
        cls = int(classes[index])
        result.append(Detection(class_id=cls, class_name=CLASSES[cls], confidence=float(scores[index]),
            bbox=BoundingBox(x_min=float(box[0]),y_min=float(box[1]),x_max=float(box[2]),y_max=float(box[3]))))
    return result


def expected_export_version(model_version):
    """The B5 DG export uses its own verified Ultralytics version.

    Other existing configurations retain the original 8.4.211 contract.
    """
    return "8.4.218" if model_version == "B5_DG" else "8.4.211"


def verify_provenance(settings, actual_sha):
    if not settings.expected_model_sha256 or not settings.expected_source_checkpoint_sha256:
        raise ModelLoadError("model_identity_not_configured", "Explicit trusted model/checkpoint SHA required for this version")
    if actual_sha != settings.expected_model_sha256:
        raise ModelLoadError("model_sha256_mismatch", "Model bytes differ from configured trusted SHA")
    if not settings.provenance_path.is_file():
        raise ModelLoadError("model_provenance_missing", "Model provenance sidecar is absent")
    try:
        content = settings.provenance_path.read_bytes()
        provenance = json.loads(content.decode("utf-8-sig"))
    except (OSError, ValueError, UnicodeError) as exc:
        raise ModelLoadError("model_provenance_invalid", "Unreadable/invalid provenance JSON") from exc
    expected = {"selected_model":settings.model_version, "source_checkpoint_sha256":settings.expected_source_checkpoint_sha256,
                "onnx_sha256":actual_sha, "ultralytics_version":expected_export_version(settings.model_version), "opset":17, "precision":"FP32",
                "imgsz":640, "batch":1, "dynamic":False, "nms_embedded":False, "classes":list(CLASSES),
                "input_name":"images", "input_shape":INPUT_SHAPE, "output_name":"output0", "output_shape":OUTPUT_SHAPE}
    if not isinstance(provenance, dict) or any(provenance.get(k) != v for k,v in expected.items()):
        raise ModelLoadError("model_provenance_mismatch", "Provenance does not match supported detector/model identity")
    return provenance, hashlib.sha256(content).hexdigest()


def verify_session(session, expected_version="8.4.211"):
    inputs, outputs = session.get_inputs(), session.get_outputs()
    if session.get_providers() != ["CPUExecutionProvider"] or len(inputs) != 1 or len(outputs) != 1:
        raise ModelLoadError("model_incompatible", "One CPU input/output required")
    for value, name, shape in ((inputs[0],"images",INPUT_SHAPE),(outputs[0],"output0",OUTPUT_SHAPE)):
        if value.name != name or value.type != "tensor(float)" or value.shape != shape:
            raise ModelLoadError("model_incompatible", "Unexpected input/output name, type or static dimensions")
    metadata = session.get_modelmeta().custom_metadata_map
    try:
        names, args = ast.literal_eval(metadata["names"]), ast.literal_eval(metadata["args"])
        valid = (names == dict(enumerate(CLASSES)) and metadata["task"] == "detect" and
                 metadata["version"] == expected_version and ast.literal_eval(metadata["imgsz"]) == [640,640] and
                 metadata["batch"] == "1" and ast.literal_eval(metadata["end2end"]) is False and
                 args["opset"] == 17 and args["nms"] is False and args["dynamic"] is False and
                 args.get("quantize") in (None,32))
    except (KeyError, ValueError, SyntaxError, TypeError) as exc:
        raise ModelLoadError("model_incompatible", "Invalid embedded YOLO metadata") from exc
    if not valid:
        raise ModelLoadError("model_incompatible", "Embedded metadata disagrees with the supported YOLO contract")


class OnnxDetector:
    backend = "onnxruntime"
    ready = True
    unavailable_reason = None

    def __init__(self, settings: Settings):
        self.settings = settings
        if settings.model_path.suffix.lower() != ".onnx":
            raise ModelLoadError("model_format_not_onnx", "An ONNX model is required")
        if not settings.model_path.is_file():
            raise ModelLoadError("model_artifact_missing", "Model file is absent")
        try:
            content = settings.model_path.read_bytes()
        except OSError as exc:
            raise ModelLoadError("model_artifact_unreadable", "Cannot read model file") from exc
        self.artifact_sha256 = hashlib.sha256(content).hexdigest()
        self.provenance, self.provenance_sha256 = verify_provenance(settings, self.artifact_sha256)
        try:
            import onnxruntime as ort
            options = ort.SessionOptions()
            options.intra_op_num_threads = settings.onnx_intra_op_threads
            options.inter_op_num_threads = 1
            # Parse precisely the bytes that passed the SHA check, not a re-opened path.
            self.session = ort.InferenceSession(content, sess_options=options, providers=["CPUExecutionProvider"])
        except ImportError as exc:
            raise ModelLoadError("onnx_dependencies_missing", "ONNX Runtime CPU dependency missing") from exc
        except Exception as exc:
            raise ModelLoadError("model_load_failed", "ONNX Runtime could not initialize this model") from exc
        verify_session(
            self.session,
            expected_version=expected_export_version(settings.model_version)
        )

    def predict(self, image: Image.Image) -> list[Detection]:
        tensor, transform = preprocess(image)
        output = self.session.run(["output0"], {"images":tensor})[0]
        return postprocess(output, transform, self.settings)
