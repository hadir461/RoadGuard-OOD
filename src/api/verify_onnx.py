"""Create local, read-only-input evidence of real B2 ONNX/API inference.

One frozen validation image, no accuracy estimate, no PyTorch parity claim.
Only a new directory under reports/ may be written. No source is overwritten.
"""

import argparse
from datetime import datetime, timezone
import hashlib
from io import BytesIO
import json
from pathlib import Path
from time import perf_counter

from fastapi.testclient import TestClient
import numpy as np
import onnxruntime as ort
from PIL import Image

from .config import ROOT
from .inference import decode_image
from .onnx_engine import INPUT_SHAPE, OUTPUT_SHAPE, preprocess
from .schemas import PredictionResponse


DEFAULT_IMAGE = ROOT/"data/processed/roadguard_v1/images/val/India__India_007789__8c35d4f88528.jpg"


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def verify(image_path, output):
    image_path, output = Path(image_path).resolve(), Path(output).resolve()
    if output.exists() or not output.is_relative_to(ROOT/"reports"):
        raise ValueError("Use a NEW output directory inside reports/; no overwrites")
    content = image_path.read_bytes()
    source_sha = hashlib.sha256(content).hexdigest()
    mime = {".jpg":"image/jpeg",".jpeg":"image/jpeg",".png":"image/png"}.get(image_path.suffix.lower())
    if mime is None:
        raise ValueError("Select a JPEG or PNG image")
    # Import only after validating paths. The application owns one loaded session.
    from .main import app
    service = app.state.inference_service
    engine = service.detector
    if not engine.ready or engine.backend != "onnxruntime":
        raise ValueError(f"Real ONNX engine unavailable: {engine.unavailable_reason}")
    image, info = decode_image(content,mime,service.settings)
    try:
        tensor, transform = preprocess(image)
    finally:
        image.close()
    start = perf_counter()
    raw = engine.session.run(["output0"],{"images":tensor})[0]
    raw_ms = (perf_counter()-start)*1000
    if list(raw.shape) != OUTPUT_SHAPE or raw.dtype != np.float32 or not np.isfinite(raw).all():
        raise ValueError("Unexpected actual ONNX output")
    with TestClient(app) as client:
        health, metadata = client.get("/health"), client.get("/model/metadata")
        prediction = client.post("/predict",files={"file":(image_path.name,content,mime)})
        visualization = client.post("/predict/visualize",files={"file":(image_path.name,content,mime)})
    responses = {"GET /health":health,"GET /model/metadata":metadata,
                 "POST /predict":prediction,"POST /predict/visualize":visualization}
    if any(r.status_code != 200 for r in responses.values()):
        raise ValueError({name:r.status_code for name,r in responses.items()})
    result = PredictionResponse.model_validate(prediction.json())
    if result.backend != "onnxruntime" or not health.json()["model_ready"]:
        raise ValueError("A mock or unavailable engine cannot produce this proof")
    if visualization.headers.get("x-inference-backend") != "onnxruntime" or int(visualization.headers["x-detection-count"]) != len(result.detections):
        raise ValueError("Visualization provenance/count differs")
    with Image.open(BytesIO(visualization.content)) as png:
        png.load()
        if png.format != "PNG" or png.size != (info.width,info.height):
            raise ValueError("Invalid visualization PNG")
    if digest(image_path) != source_sha or digest(service.settings.model_path) != engine.artifact_sha256 or digest(service.settings.provenance_path) != engine.provenance_sha256:
        raise ValueError("Source image/model/provenance changed during verification")
    proof = {"timestamp_UTC":datetime.now(timezone.utc).isoformat(),"model_version":result.model_version,
             "model_path":str(service.settings.model_path.relative_to(ROOT)) if service.settings.model_path.is_relative_to(ROOT) else str(service.settings.model_path),
             "model_sha256":engine.artifact_sha256,"provenance_sha256":engine.provenance_sha256,
             "image_path":str(image_path.relative_to(ROOT)) if image_path.is_relative_to(ROOT) else str(image_path),
             "image_sha256":source_sha,"image_and_model_unchanged":True,"providers":engine.session.get_providers(),
             "versions":{"onnxruntime":ort.__version__,"numpy":np.__version__},
             "intra_op_threads":service.settings.onnx_intra_op_threads,"actual_input_shape":list(tensor.shape),
             "actual_output_shape":list(raw.shape),"actual_output_dtype":str(raw.dtype),
             "letterbox":{"resized_width":transform.resized_width,"resized_height":transform.resized_height,
                          "left":transform.left,"top":transform.top,"gain_x":transform.gain_x,"gain_y":transform.gain_y},
             "thresholds":{"confidence":service.settings.confidence_threshold,"NMS_IoU":service.settings.nms_iou_threshold,
                           "max_detections":service.settings.max_detections},
             "status_codes":{name:r.status_code for name,r in responses.items()},
             "first_raw_session_run_ms":raw_ms,"prediction":result.model_dump(),
             "visualization_sha256":hashlib.sha256(visualization.content).hexdigest(),
             "parity_test":"not_performed","accuracy_estimate":None,
             "notes":"One ID validation image. Three real forward passes (raw tensor, JSON, PNG); timings are observations, not a CPU benchmark."}
    output.mkdir(parents=True)
    with (output/"verification.json").open("x",encoding="utf-8") as stream:
        stream.write(json.dumps(proof,indent=2)+"\n")
    with (output/"prediction.png").open("xb") as stream:
        stream.write(visualization.content)
    return proof


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image",type=Path,default=DEFAULT_IMAGE)
    parser.add_argument("--output",type=Path,default=ROOT/"reports/application/onnx_step2")
    args=parser.parse_args()
    result=verify(args.image,args.output)
    print(json.dumps(result,indent=2))


if __name__ == "__main__":main()
