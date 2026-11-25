"""Standalone Kaggle-only B2 inference, after human approval; no training.

All imports of Torch/Ultralytics are inside infer(). --verify-only uses only
the standard library and Pillow. Keep this file beside analyze_visual_errors.py.
"""

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import platform

from PIL import Image, __version__ as PILLOW_VERSION


CLASSES = ("D00", "D10", "D20", "D40")
VERSION = "8.4.211"
B2_SHA = "ba69e6f703a7a3bf4b08019ea6870bb6c2a9ddf500f0859f8723dc5f66819731"
MANIFEST_SHA = "078a54173909b1bbc7f7ca1803087b537db92843348cf6fd3a3525191cf61a89"
COUNTS = {"India": 8, "Japan": 8, "Czech": 16}
OPTIONS = dict(imgsz=640, conf=0.001, iou=0.7, max_det=300,
               agnostic_nms=False, augment=False, classes=None, batch=16,
               rect=False, quantize=32, device=0, seed=42, deterministic=True,
               save=False, save_txt=False, save_crop=False, show=False,
               verbose=False, compile=False, tile=False)
PRED_FIELDS = ("sample_id", "country", "split", "image_path", "image_sha256",
               "label_sha256", "width", "height", "prediction_index", "class_id",
               "class_name", "score", "xmin", "ymin", "xmax", "ymax", "record_type")


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def safe_path(root, relative):
    name = PurePosixPath(relative)
    if not relative or name.is_absolute() or ".." in name.parts or ":" in relative or "\\" in relative:
        raise ValueError(f"Non-portable path: {relative}")
    root = Path(root).resolve()
    path = (root / name).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Path escapes package")
    return path


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, fields, rows):
    with Path(path).open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, default=str) + "\n")


def protocol():
    return {"schema": "roadguard_2_7B2_v1", "classes": list(CLASSES),
            "sample_manifest_sha256": MANIFEST_SHA, "country_counts": COUNTS,
            "checkpoint": {"name": "B2_best.pt", "sha256": B2_SHA},
            "ultralytics_version": VERSION, "predict": OPTIONS,
            "diagnostic_confidence": 0.25, "matching_iou": 0.5,
            "matching": "score descending, prediction index; same class, max IoU, GT index; one-to-one",
            "coordinate_system": "original encoded image pixels; continuous xyxy, no +1",
            "scientific_scope": "32 quota-selected images only; Czech post hoc; no mAP or OOD tuning"}


def ground_truth(text, width, height):
    """Strict YOLO parsing; an empty file is valid, a missing file is not."""
    boxes = []
    for line in text.splitlines():
        fields = line.split()
        if len(fields) != 5 or fields[0] not in {"0", "1", "2", "3"}:
            raise ValueError("Invalid YOLO class/line")
        x, y, w, h = map(float, fields[1:])
        if not all(math.isfinite(v) for v in (x, y, w, h)) or not (
            0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1
        ) or min(x-w/2, y-h/2) < -1e-9 or max(x+w/2, y+h/2) > 1+1e-9:
            raise ValueError("Invalid normalized YOLO box")
        boxes.append({"index": len(boxes), "class_id": int(fields[0]),
                      "xyxy": [(x-w/2)*width, (y-h/2)*height,
                               (x+w/2)*width, (y+h/2)*height]})
    return boxes


def verify_package(root, checkpoint=None):
    """Hash/decode only the frozen 32 pairs; never access raw/full datasets."""
    root = Path(root).resolve()
    frozen = json.loads((root / "protocol.json").read_text(encoding="utf-8"))
    if frozen != protocol():
        raise ValueError("Frozen protocol changed")
    manifest = root / "sample_manifest.csv"
    if sha(manifest) != MANIFEST_SHA:
        raise ValueError("Frozen sample manifest SHA mismatch")
    rows = read_csv(manifest)
    if len(rows) != 32 or Counter(r["country"] for r in rows) != COUNTS:
        raise ValueError("Expected exactly the frozen 8/8/16 sample")
    if len({r["sample_id"] for r in rows}) != 32 or len({r["image_path"] for r in rows}) != 32:
        raise ValueError("Repeated sample identity")
    files = {"sample_manifest.csv", "protocol.json"}
    for row in rows:
        country = row["country"]
        split = "test_ood" if country == "Czech" else "val_id"
        folder = "test_ood" if country == "Czech" else "val"
        image = PurePosixPath(row["image_path"])
        if row["split"] != split or image.parts[:2] != ("images", folder) or len(image.parts) != 3:
            raise ValueError("Sample partition/path changed")
        if row["label_path"] != image.with_suffix(".txt").as_posix().replace("images/", "labels/", 1):
            raise ValueError("Image/label association changed")
        for key in ("image", "label"):
            name = row[key + "_path"]
            files.add(name)
            if sha(safe_path(root, name)) != row[key + "_sha256"]:
                raise ValueError(f"Source SHA mismatch: {name}")
        width, height = int(row["width"]), int(row["height"])
        with Image.open(safe_path(root, row["image_path"])) as im:
            im.load()
            if im.size != (width, height) or im.getexif().get(274, 1) != 1:
                raise ValueError("Unexpected dimensions/EXIF orientation")
        boxes = ground_truth(safe_path(root, row["label_path"]).read_text(encoding="utf-8"), width, height)
        if Counter(b["class_id"] for b in boxes) != Counter({i: int(row[c]) for i, c in enumerate(CLASSES)}):
            raise ValueError("GT counts disagree with frozen manifest")
        if len(boxes) != int(row["target_objects"]):
            raise ValueError("GT object count changed")
    sums = json.loads((root / "SHA256SUMS.json").read_text(encoding="utf-8"))
    if set(sums) != files or any(sha(safe_path(root, name)) != value for name, value in sums.items()):
        raise ValueError("Package checksum inventory mismatch")
    actual = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    if actual != files | {"SHA256SUMS.json"}:
        raise ValueError("Unexpected/missing package files")
    if checkpoint is not None:
        checkpoint = Path(checkpoint).resolve()
        if checkpoint.name != "B2_best.pt" or sha(checkpoint) != B2_SHA:
            raise ValueError("Only the frozen B2_best.pt checkpoint is permitted")
    return rows


def separate_output(output, *inputs):
    output = Path(output).resolve()
    if output.exists():
        raise ValueError("Output already exists; refuse to overwrite")
    for source in inputs:
        source = Path(source).resolve()
        if output.is_relative_to(source) or source.is_relative_to(output):
            raise ValueError("Output must be separate from inputs")
    return output


def export_result(row, detections):
    """One CSV row per post-NMS box; explicit sentinel if no prediction."""
    base = {key: row[key] for key in PRED_FIELDS[:8]}
    result = []
    width, height = int(row["width"]), int(row["height"])
    for i, values in enumerate(detections):
        x0, y0, x1, y1, score, cls = map(float, values)
        if not all(math.isfinite(x) for x in (x0, y0, x1, y1, score, cls)) or cls not in range(4):
            raise ValueError("Invalid prediction class/values")
        if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height and 0.001 <= score <= 1):
            raise ValueError("Prediction coordinates/score outside bounds")
        result.append({**base, "prediction_index": i, "class_id": int(cls), "class_name": CLASSES[int(cls)],
                       "score": score, "xmin": x0, "ymin": y0, "xmax": x1, "ymax": y1, "record_type": "prediction"})
    if len(result) > 300:
        raise ValueError("Post-NMS detection cap exceeded")
    return result or [{**dict.fromkeys(PRED_FIELDS, ""), **base, "record_type": "no_predictions"}]


def infer(root, checkpoint, output, approved=False):
    if not approved:
        raise ValueError("Human approval required: pass --approved only after validation")
    if os.name == "nt" or not Path("/kaggle/input").is_dir() or not Path("/kaggle/working").is_dir():
        raise ValueError("Inference is restricted to Kaggle, never local Windows")
    root, checkpoint = Path(root).resolve(), Path(checkpoint).resolve()
    output = separate_output(output, root, checkpoint)
    if not output.is_relative_to(Path("/kaggle/working")):
        raise ValueError("Kaggle output must be inside /kaggle/working")
    rows = verify_package(root, checkpoint)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import ultralytics
    if ultralytics.__version__ != VERSION:
        raise ValueError(f"Ultralytics {VERSION} required, found {ultralytics.__version__}")
    import numpy as np
    import torch
    from ultralytics import YOLO
    from ultralytics.utils.torch_utils import init_seeds
    if not torch.cuda.is_available():
        raise ValueError("Expected Kaggle CUDA GPU device 0")
    init_seeds(42, deterministic=True)
    model = YOLO(str(checkpoint), task="detect")
    if model.task != "detect" or model.names != dict(enumerate(CLASSES)):
        raise ValueError("Checkpoint task/class mapping mismatch")
    exported, counts = [], {}
    for start in range(0, len(rows), OPTIONS["batch"]):
        batch = rows[start:start+OPTIONS["batch"]]
        images = []
        try:
            for row in batch:
                with Image.open(safe_path(root, row["image_path"])) as im:
                    images.append(im.convert("RGB"))
            results = model.predict(source=images, stream=False, **OPTIONS)
            if any(getattr(model.predictor.args, key) != value for key, value in OPTIONS.items()):
                raise ValueError("Effective prediction options differ from frozen protocol")
            if len(results) != len(batch):
                raise ValueError("Missing inference result")
            for row, image, result in zip(batch, images, results):
                if not np.array_equal(result.orig_img, np.asarray(image)[:, :, ::-1]):
                    raise ValueError("Prediction/image order or pixel reference mismatch")
                detections = result.boxes.data.detach().cpu().tolist()
                exported.extend(export_result(row, detections))
                counts[row["sample_id"]] = len(detections)
        finally:
            for image in images:
                image.close()
    verify_package(root, checkpoint)  # verify inputs/weights stayed unchanged
    output.mkdir(parents=True)
    predictions = output / "predictions_B2_32.csv"
    write_csv(predictions, PRED_FIELDS, exported)
    write_json(output / "inference_run.json", {
        "schema": "roadguard_2_7B2_run_v1", "complete": True, "protocol": protocol(),
        "protocol_sha256": sha(root / "protocol.json"), "checkpoint_sha256": sha(checkpoint),
        "manifest_sha256": sha(root / "sample_manifest.csv"), "predictions_sha256": sha(predictions),
        "inference_script_sha256": sha(__file__), "per_image_detections": counts,
        "max_det_reached": [key for key, n in counts.items() if n == 300],
        "versions": {"python": platform.python_version(), "ultralytics": ultralytics.__version__,
                     "torch": torch.__version__, "cuda": torch.version.cuda, "numpy": np.__version__,
                     "pillow": PILLOW_VERSION, "cudnn": torch.backends.cudnn.version()},
        "device": torch.cuda.get_device_name(0),
        "predictor_args": vars(model.predictor.args),
        "note": "Only 32 frozen images, post-NMS export, not population mAP"})
    return {"images": len(rows), "post_nms_predictions": sum(counts.values()), "output": str(output)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--approved", action="store_true")
    args = parser.parse_args()
    if args.verify_only:
        print(json.dumps({"verified_images": len(verify_package(args.root, args.checkpoint)), "inference_executed": False}))
    else:
        if args.output is None:
            parser.error("--output is required for inference")
        print(json.dumps(infer(args.root, args.checkpoint, args.output, args.approved), indent=2))


if __name__ == "__main__":
    main()
