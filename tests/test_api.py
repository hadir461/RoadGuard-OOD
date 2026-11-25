"""SYNTHETIC images and injected mock detector; no real model or inference."""

from dataclasses import replace
from io import BytesIO
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image
from pydantic import ValidationError

from src.api.config import ROOT, Settings
from src.api.inference import InferenceService, ServiceError, decode_image
from src.api.main import create_app
from src.api.schemas import BoundingBox, CLASSES, Detection, PredictionResponse


def synthetic_image(fmt="PNG", size=(64,48), orientation=None):
    with Image.new("RGB", size, "white") as image:
        stream = BytesIO()
        kwargs = {}
        if orientation is not None:
            exif = Image.Exif();exif[274] = orientation;kwargs["exif"] = exif
        image.save(stream, format=fmt, **kwargs)
        return stream.getvalue()


class SyntheticDetector:
    backend = "mock"
    ready = True
    unavailable_reason = None

    def __init__(self):
        self.calls = 0
        self.seen = None
        self.outputs = [Detection(class_id=0, class_name="D00", confidence=.9,
                         bbox=BoundingBox(x_min=8,y_min=14,x_max=40,y_max=35))]

    def predict(self, image):
        self.calls += 1
        self.seen = (image.mode, image.size)
        return self.outputs


class ApiTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="SYNTHETIC_API_")
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.settings = Settings(model_path=self.directory/"SYNTHETIC_missing.onnx", model_version="B2-synthetic-test")
        self.detector = SyntheticDetector()
        self.app = create_app(self.settings, self.detector)
        self.client = TestClient(self.app)
        self.addCleanup(self.client.close)

    def upload(self, path="/predict", data=None, mime="image/png", client=None):
        return (client or self.client).post(path, files={"file":("SYNTHETIC.png", synthetic_image() if data is None else data, mime)})

    def test_health_is_liveness_and_default_model_is_unavailable_not_mock(self):
        with TestClient(create_app(self.settings)) as client:
            response = client.get("/health")
            self.assertEqual(response.status_code,200)
            self.assertEqual(response.json(),dict(status="ok",model_ready=False,model_version="B2-synthetic-test",backend="unavailable"))
            for path in ("/predict","/predict/visualize"):
                response=self.upload(path,client=client)
                self.assertEqual(response.status_code,503)
                self.assertEqual(response.json()["error"]["code"],"model_unavailable")

    def test_metadata_reports_real_missing_artifact_and_stable_mapping(self):
        with TestClient(create_app(self.settings)) as client:
            data=client.get("/model/metadata").json()
        self.assertFalse(data["ready"]);self.assertFalse(data["artifact_present"])
        self.assertIsNone(data["artifact_sha256"])
        self.assertEqual(data["unavailable_reason"],"model_artifact_missing")
        self.assertEqual(data["classes"],[{"id":i,"name":c} for i,c in enumerate(CLASSES)])

    def test_predict_mock_contract_and_RGB_input_and_source_preservation(self):
        source=synthetic_image();response=self.upload(data=source)
        self.assertEqual(response.status_code,200)
        result=PredictionResponse.model_validate(response.json())
        self.assertEqual(result.backend,"mock");self.assertEqual(result.model_version,"B2-synthetic-test")
        self.assertEqual(result.coordinate_system,"xyxy_pixels_oriented_image")
        self.assertEqual(result.image.width,64);self.assertEqual(self.detector.seen,("RGB",(64,48)))
        self.assertEqual(result.detections[0].bbox.x_max,40)
        self.assertGreaterEqual(result.inference_ms,0)
        self.assertEqual(source,synthetic_image())
        self.assertFalse(list(self.directory.iterdir()))

    def test_visualization_png_headers_and_drawn_pixels(self):
        response=self.upload("/predict/visualize")
        self.assertEqual(response.status_code,200)
        self.assertEqual(response.headers["content-type"],"image/png")
        self.assertEqual(response.headers["x-inference-backend"],"mock")
        self.assertEqual(response.headers["x-model-version"],"B2-synthetic-test")
        self.assertEqual(response.headers["x-detection-count"],"1")
        with Image.open(BytesIO(response.content)) as image:
            self.assertEqual(image.size,(64,48));self.assertEqual(image.getpixel((8,25)),(0,170,0))

    def test_missing_file_JSON_and_wrong_field_are_rejected(self):
        responses=[self.client.post("/predict"),self.client.post("/predict",json={"file":"SYNTHETIC"}),
                   self.client.post("/predict",files={"image":("x.png",synthetic_image(),"image/png")})]
        for response in responses:
            self.assertEqual(response.status_code,422)
            self.assertEqual(response.json()["error"]["code"],"invalid_request")
        self.assertEqual(self.detector.calls,0)

    def test_duplicate_files_and_extra_form_fields_are_rejected(self):
        entry=("x.png",synthetic_image(),"image/png")
        for kwargs in ({"files":[("file",entry),("file",entry)]},
                       {"files":{"file":entry},"data":{"threshold":".01"}}):
            response=self.client.post("/predict",**kwargs)
            self.assertEqual(response.status_code,422)
        self.assertEqual(self.detector.calls,0)

    def test_empty_corrupt_truncated_and_false_MIME_images_are_rejected(self):
        for data,mime,code in ((b"","image/png",400),(b"SYNTHETIC invalid","image/png",400),
                               (synthetic_image()[:40],"image/png",400),
                               (synthetic_image(),"image/jpeg",415),(synthetic_image(),"text/plain",415)):
            with self.subTest(code=code,mime=mime):
                response=self.upload(data=data,mime=mime);self.assertEqual(response.status_code,code)
        self.assertEqual(self.detector.calls,0)

    def test_byte_and_pixel_limits_stop_before_engine(self):
        for settings in (replace(self.settings,max_upload_bytes=32),replace(self.settings,max_image_pixels=10)):
            with TestClient(create_app(settings,self.detector)) as client:
                response=self.upload(client=client);self.assertEqual(response.status_code,413)
        self.assertEqual(self.detector.calls,0)

    def test_animation_is_rejected(self):
        buffer=BytesIO()
        with Image.new("RGB",(8,8),"white") as a,Image.new("RGB",(8,8),"black") as b:
            a.save(buffer,format="PNG",save_all=True,append_images=[b],duration=100,loop=0)
        response=self.upload(data=buffer.getvalue());self.assertEqual(response.status_code,415)

    def test_jpeg_and_EXIF_rotation_have_explicit_oriented_dimensions(self):
        self.detector.outputs=[]
        response=self.upload(data=synthetic_image("JPEG",(64,48),6),mime="image/jpeg")
        self.assertEqual(response.status_code,200)
        self.assertEqual(response.json()["image"],dict(width=48,height=64,original_width=64,original_height=48,exif_transposed=True))
        self.assertEqual(self.detector.seen,("RGB",(48,64)))

    def test_RGBA_is_converted_to_RGB(self):
        buffer=BytesIO()
        with Image.new("RGBA",(64,48),(255,255,255,128)) as image:image.save(buffer,format="PNG")
        self.assertEqual(self.upload(data=buffer.getvalue()).status_code,200)
        self.assertEqual(self.detector.seen[0],"RGB")

    def test_no_detections_is_valid_only_for_an_available_injected_engine(self):
        self.detector.outputs=[]
        response=self.upload();self.assertEqual(response.status_code,200)
        self.assertEqual(response.json()["detections"],[])
        self.assertEqual(response.json()["backend"],"mock")

    def test_fixed_confidence_boundary_is_inclusive(self):
        base=self.detector.outputs[0]
        self.detector.outputs=[base.model_copy(update={"confidence":s}) for s in (.249999,.25,.9)]
        response=self.upload()
        self.assertEqual([d["confidence"] for d in response.json()["detections"]],[.25,.9])

    def test_all_four_classes_and_full_image_continuous_box_are_valid(self):
        self.detector.outputs=[Detection(class_id=i,class_name=c,confidence=.9,
            bbox=BoundingBox(x_min=0,y_min=0,x_max=64,y_max=48)) for i,c in enumerate(CLASSES)]
        response=self.upload()
        self.assertEqual(response.status_code,200)
        self.assertEqual([(d["class_id"],d["class_name"]) for d in response.json()["detections"]],list(enumerate(CLASSES)))

    def test_invalid_engine_outputs_are_500_and_do_not_leak_internal_errors(self):
        base=self.detector.outputs[0].model_dump()
        bad=[{**base,"class_id":7},{**base,"class_name":"D40"},{**base,"confidence":float("nan")},
             {**base,"bbox":dict(x_min=0,y_min=0,x_max=65,y_max=48),"confidence":.001}]
        for result in bad:
            with self.subTest(result=str(result)),self.assertLogs("src.api.inference",level="ERROR"):
                self.detector.outputs=[result]
                response=self.upload()
                self.assertEqual(response.status_code,500)
                self.assertEqual(response.json()["error"]["code"],"inference_failed")
                self.assertNotIn("ValidationError",response.text)

    def test_engine_exception_is_500_for_both_prediction_routes(self):
        for path in ("/predict","/predict/visualize"):
            with patch.object(self.detector,"predict",side_effect=RuntimeError("SYNTHETIC sensitive path")),self.assertLogs("src.api.inference",level="ERROR"):
                response=self.upload(path)
            self.assertEqual(response.status_code,500);self.assertNotIn("sensitive",response.text)

    def test_untrusted_ONNX_is_not_claimed_ready(self):
        path=self.directory/"SYNTHETIC_model.onnx";path.write_bytes(b"SYNTHETIC non-model")
        with TestClient(create_app(replace(self.settings,model_path=path))) as client:
            data=client.get("/model/metadata").json()
            self.assertTrue(data["artifact_present"]);self.assertFalse(data["ready"])
            self.assertEqual(data["unavailable_reason"],"model_identity_not_configured")
            self.assertIsNotNone(data["artifact_sha256"])
            self.assertEqual(self.upload(client=client).status_code,503)

    def test_checkpoint_pt_is_not_loaded_or_used_for_inference(self):
        path=self.directory/"SYNTHETIC_best.pt";path.write_bytes(b"SYNTHETIC checkpoint")
        service=InferenceService(replace(self.settings,model_path=path))
        self.assertEqual(service.metadata().unavailable_reason,"model_format_not_onnx")
        with self.assertRaises(ServiceError) as error:service.predict(synthetic_image(),"image/png")
        self.assertEqual(error.exception.status_code,503)

    def test_changing_version_or_detector_does_not_change_contract(self):
        with TestClient(create_app(replace(self.settings,model_version="B3-synthetic-challenger"),SyntheticDetector())) as client:
            response=self.upload(client=client)
            self.assertEqual(response.json()["model_version"],"B3-synthetic-challenger")
            self.assertEqual(response.json()["schema_version"],"1.0")

    def test_configuration_uses_environment_and_resolves_relative_paths(self):
        with patch.dict(os.environ,{"MODEL_PATH":"artifacts/SYNTHETIC.onnx","MODEL_VERSION":"B2-test"}):
            settings=Settings.from_env()
        self.assertEqual(settings.model_path,ROOT/"artifacts/SYNTHETIC.onnx")
        self.assertEqual(settings.model_version,"B2-test")
        for values in ({"model_version":""},{"model_version":"bad\nheader"},{"confidence_threshold":float("nan")},
                       {"confidence_threshold":1.1},{"max_upload_bytes":0},{"max_image_pixels":0}):
            with self.subTest(values=values),self.assertRaises(ValueError):replace(self.settings,**values)
        with patch.dict(os.environ,{"MODEL_PATH":""}),self.assertRaises(ValueError):Settings.from_env()

    def test_box_schema_rejects_zero_inverted_nonfinite_and_extra_fields(self):
        for data in (dict(x_min=2,y_min=0,x_max=2,y_max=1),dict(x_min=-1,y_min=0,x_max=1,y_max=1),
                     dict(x_min=0,y_min=0,x_max=float("inf"),y_max=1),
                     dict(x_min=0,y_min=0,x_max=1,y_max=1,unexpected=True)):
            with self.subTest(data=data),self.assertRaises(ValidationError):BoundingBox(**data)

    def test_OpenAPI_lists_all_four_routes_and_stable_response_schema(self):
        schema=self.client.get("/openapi.json").json()
        self.assertEqual(set(schema["paths"]),{"/health","/model/metadata","/predict","/predict/visualize"})
        responses=schema["paths"]["/predict"]["post"]["responses"]
        self.assertIn("503",responses);self.assertIn("422",responses)
        self.assertIn("PredictionResponse",schema["components"]["schemas"])
        self.assertIn("image/png",schema["paths"]["/predict/visualize"]["post"]["responses"]["200"]["content"])


if __name__ == "__main__":
    unittest.main()
