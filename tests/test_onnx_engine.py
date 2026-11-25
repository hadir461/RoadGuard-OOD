"""Synthetic geometry/security fixtures plus explicitly identified real B2 tests."""

from dataclasses import replace
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image

from src.api.config import B2_ONNX_SHA, ROOT, Settings
from src.api.inference import InferenceService, decode_image
from src.api.main import create_app
from src.api.onnx_engine import (INPUT_SHAPE, OUTPUT_SHAPE, Letterbox, ModelLoadError, OnnxDetector,
                                nms_indices, postprocess, preprocess, resize_bilinear, restore_boxes, verify_session)
from src.api.schemas import CLASSES, PredictionResponse


def embedded_metadata():
    return {"names":str(dict(enumerate(CLASSES))),"task":"detect","version":"8.4.211","imgsz":"[640, 640]",
            "batch":"1","end2end":"False","args":str(dict(opset=17,nms=False,dynamic=False,quantize=None))}


def raw_output(rows=()):
    result=np.zeros(OUTPUT_SHAPE,dtype=np.float32)
    for index,(xywh,scores) in enumerate(rows):result[0,:,index]=[*xywh,*scores]
    return result


class SyntheticSession:
    def __init__(self):
        self.input=SimpleNamespace(name="images",shape=list(INPUT_SHAPE),type="tensor(float)")
        self.output=SimpleNamespace(name="output0",shape=list(OUTPUT_SHAPE),type="tensor(float)")
        self.providers=["CPUExecutionProvider"]
        self.metadata=embedded_metadata()
        self.calls=0

    def get_inputs(self):return [self.input]
    def get_outputs(self):return [self.output]
    def get_providers(self):return self.providers
    def get_modelmeta(self):return SimpleNamespace(custom_metadata_map=self.metadata)
    def run(self,names,inputs):
        assert names==["output0"] and inputs["images"].shape==tuple(INPUT_SHAPE)
        self.calls+=1
        return [raw_output([([320,320,100,100],[.9,0,0,0])])]


class OnnxGeometryTests(unittest.TestCase):
    def setUp(self):
        self.settings=Settings()
        self.identity=Letterbox(640,640,640,640,0,0)

    def test_RGB_float32_NCHW_normalization_and_contiguous(self):
        with Image.new("RGB",(640,640),(255,128,0)) as image:tensor,info=preprocess(image)
        self.assertEqual(tensor.shape,(1,3,640,640));self.assertEqual(tensor.dtype,np.float32)
        self.assertTrue(tensor.flags.c_contiguous)
        np.testing.assert_allclose(tensor[0,:,0,0],[1,128/255,0],atol=1e-7)
        self.assertEqual((info.left,info.top),(0,0))

    def test_landscape_and_portrait_padding_114_not_stretched(self):
        for size,pad in (((640,320),(0,160)),((320,640),(160,0))):
            with self.subTest(size=size),Image.new("RGB",size,(255,0,0)) as image:
                tensor,t=preprocess(image)
                self.assertEqual((t.left,t.top),pad)
                np.testing.assert_allclose(tensor[0,:,0,0],np.full(3,114/255),atol=1e-7)
                np.testing.assert_allclose(tensor[0,:,320,320],[1,0,0])
                restored=restore_boxes(np.array([[t.left,t.top,t.left+t.resized_width,t.top+t.resized_height]],dtype=np.float32),t)
                np.testing.assert_allclose(restored,[[0,0,*size]],atol=1e-6)

    def test_odd_padding_actual_axis_gains_round_trip_and_thin_image(self):
        with Image.new("RGB",(1000,333)) as image:_,t=preprocess(image)
        self.assertEqual((t.resized_width,t.resized_height,t.left,t.top),(640,213,0,213))
        self.assertEqual(640-t.top-t.resized_height,214)
        original=np.array([[5,10,900,300]],dtype=np.float64)
        forward=original*np.array([t.gain_x,t.gain_y,t.gain_x,t.gain_y])+[t.left,t.top,t.left,t.top]
        np.testing.assert_allclose(restore_boxes(forward,t),original,atol=1e-10)
        with Image.new("RGB",(3000,1)) as image:tensor,t=preprocess(image)
        self.assertEqual(t.resized_height,1);self.assertEqual(tensor.shape,(1,3,640,640))
        np.testing.assert_allclose(restore_boxes(np.array([[0,t.top,640,t.top+1]]),t),[[0,0,3000,1]])

    def test_half_pixel_bilinear_known_values(self):
        source=np.array([[[0,0,0],[100,200,0]]],dtype=np.uint8)
        expected=[[[0,0,0],[25,50,0],[75,150,0],[100,200,0]]]
        np.testing.assert_array_equal(resize_bilinear(source,4,1),expected)

    def test_clipping_and_restoration_do_not_mutate_input(self):
        source=np.array([[-30,-40,700,800]],dtype=np.float32);before=source.copy()
        np.testing.assert_array_equal(restore_boxes(source,self.identity),[[0,0,640,640]])
        np.testing.assert_array_equal(source,before)

    def test_NMS_same_class_suppressed_other_class_kept_and_stable_ties(self):
        boxes=np.array([[0,0,100,100]]*3,dtype=np.float32)
        scores=np.array([.9,.9,.9],dtype=np.float32);classes=np.array([0,0,1])
        self.assertEqual(nms_indices(boxes,scores,classes,.7,300).tolist(),[0,2])
        self.assertEqual(nms_indices(boxes,scores,classes,1.,300).tolist(),[0,1,2])
        self.assertEqual(nms_indices(boxes,scores,classes,.7,1).tolist(),[0])

    def test_raw_xywh_best_class_without_objectness(self):
        output=raw_output([([100,200,40,20],[.4,.8,.1,0])])
        detection=postprocess(output,self.identity,self.settings)[0]
        self.assertEqual((detection.class_id,detection.class_name),(1,"D10"))
        self.assertAlmostEqual(detection.confidence,.8,places=6)
        self.assertEqual(detection.bbox.model_dump(),dict(x_min=80.,y_min=190.,x_max=120.,y_max=210.))

    def test_confidence_inclusive_class_tie_and_max_det(self):
        output=raw_output([([20,20,10,10],[.25,.25,0,0]),([100,100,10,10],[.249,0,0,0]),
                           ([200,200,10,10],[0,0,.9,0])])
        result=postprocess(output,self.identity,self.settings)
        self.assertEqual([d.class_id for d in result],[2,0])
        self.assertEqual(len(postprocess(output,self.identity,replace(self.settings,max_detections=1))),1)

    def test_empty_outputs_padding_boxes_and_zero_extents(self):
        self.assertEqual(postprocess(raw_output(),self.identity,self.settings),[])
        output=raw_output([([-20,-20,10,10],[.9,0,0,0]),([30,30,-2,10],[0,.9,0,0])])
        self.assertEqual(postprocess(output,self.identity,self.settings),[])

    def test_runtime_output_shape_dtype_nan_and_scores_are_checked(self):
        bad=raw_output();bad[0,4,0]=float("nan")
        probability=raw_output();probability[0,4,0]=1.1
        for value in (np.zeros((1,8400,8),dtype=np.float32),raw_output().astype(np.float64),bad,probability):
            with self.subTest(shape=value.shape,dtype=value.dtype),self.assertRaises(ValueError):
                postprocess(value,self.identity,self.settings)

    def test_settings_validate_new_thresholds_threads_hash_and_environment(self):
        for kwargs in ({"nms_iou_threshold":-1},{"nms_iou_threshold":float("nan")},{"max_detections":0},
                       {"onnx_intra_op_threads":0},{"expected_model_sha256":"bad"}):
            with self.subTest(kwargs=kwargs),self.assertRaises(ValueError):replace(self.settings,**kwargs)
        import os
        with patch.dict(os.environ,{"CONFIDENCE_THRESHOLD":"0.4","NMS_IOU_THRESHOLD":"0.6","MAX_DETECTIONS":"10"}):
            cfg=Settings.from_env()
        self.assertEqual((cfg.confidence_threshold,cfg.nms_iou_threshold,cfg.max_detections),(.4,.6,10))


class OnnxIdentityTests(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory(prefix="SYNTHETIC_ONNX_");self.addCleanup(temp.cleanup)
        self.path=Path(temp.name)/"SYNTHETIC.onnx";self.path.write_bytes(b"SYNTHETIC model bytes, not an ONNX graph")
        self.settings=Settings(model_path=self.path,model_version="SYNTHETIC",
            expected_model_sha256=sha256(self.path.read_bytes()).hexdigest(),expected_source_checkpoint_sha256="1"*64)
        self.provenance={"selected_model":"SYNTHETIC","source_checkpoint_sha256":"1"*64,
            "onnx_sha256":self.settings.expected_model_sha256,"ultralytics_version":"8.4.211","opset":17,
            "precision":"FP32","imgsz":640,"batch":1,"dynamic":False,"nms_embedded":False,
            "classes":list(CLASSES),"input_name":"images","input_shape":INPUT_SHAPE,"output_name":"output0","output_shape":OUTPUT_SHAPE}
        self.write_provenance()

    def write_provenance(self):self.settings.provenance_path.write_text(json.dumps(self.provenance))

    def test_SHA_mismatch_is_rejected_before_ORT(self):
        self.path.write_bytes(b"SYNTHETIC altered")
        with patch("onnxruntime.InferenceSession") as constructor,self.assertRaises(ModelLoadError) as error:
            OnnxDetector(self.settings)
        self.assertEqual(error.exception.code,"model_sha256_mismatch");constructor.assert_not_called()

    def test_missing_invalid_and_mismatched_provenance(self):
        missing=replace(self.settings,provenance_path=self.path.parent/"SYNTHETIC_missing.json")
        with self.assertRaises(ModelLoadError) as error:OnnxDetector(missing)
        self.assertEqual(error.exception.code,"model_provenance_missing")
        self.settings.provenance_path.write_text("SYNTHETIC invalid JSON")
        with self.assertRaises(ModelLoadError) as error:OnnxDetector(self.settings)
        self.assertEqual(error.exception.code,"model_provenance_invalid")
        for key,value in (("onnx_sha256","0"*64),("source_checkpoint_sha256","0"*64),("selected_model","B3"),
                          ("classes",["D40","D10","D20","D00"]),("opset",16),("nms_embedded",True),("precision","FP16")):
            with self.subTest(key=key):
                original=self.provenance[key];self.provenance[key]=value;self.write_provenance()
                with self.assertRaises(ModelLoadError) as error:OnnxDetector(self.settings)
                self.assertEqual(error.exception.code,"model_provenance_mismatch")
                self.provenance[key]=original

    def test_CPU_session_once_and_reused_for_predictions(self):
        session=SyntheticSession()
        with patch("onnxruntime.InferenceSession",return_value=session) as constructor:
            engine=OnnxDetector(self.settings)
            with Image.new("RGB",(64,48)) as image:
                engine.predict(image);engine.predict(image)
        self.assertEqual(constructor.call_count,1);self.assertEqual(session.calls,2)
        self.assertEqual(constructor.call_args.kwargs["providers"],["CPUExecutionProvider"])
        self.assertIsInstance(constructor.call_args.args[0],bytes)

    def test_incompatible_shapes_types_names_providers_and_embedded_metadata(self):
        for attr,value in (("shape",[1,3,"height",640]),("type","tensor(float16)"),("name","wrong")):
            session=SyntheticSession();setattr(session.input,attr,value)
            with self.subTest(attr=attr),self.assertRaises(ModelLoadError):verify_session(session)
        session=SyntheticSession();session.output.shape=[1,7,8400]
        with self.assertRaises(ModelLoadError):verify_session(session)
        session=SyntheticSession();session.providers=["CUDAExecutionProvider","CPUExecutionProvider"]
        with self.assertRaises(ModelLoadError):verify_session(session)
        for key,value in (("names","{0:'D40'}"),("args","{'nms': True}"),("task","classify")):
            session=SyntheticSession();session.metadata[key]=value
            with self.subTest(key=key),self.assertRaises(ModelLoadError):verify_session(session)

    def test_load_failure_stays_unavailable_in_API(self):
        with patch("onnxruntime.InferenceSession",side_effect=RuntimeError("SYNTHETIC internal failure")),self.assertLogs("src.api.inference",level="WARNING"):
            app=create_app(self.settings)
        with TestClient(app) as client:
            metadata=client.get("/model/metadata").json()
        self.assertFalse(metadata["ready"]);self.assertEqual(metadata["unavailable_reason"],"model_load_failed")


class RealB2OnnxTests(unittest.TestCase):
    """Real, local CPU inference; skipped explicitly if ignored B2 weights absent."""
    @classmethod
    def setUpClass(cls):
        cls.settings=Settings()
        if not cls.settings.model_path.is_file():raise unittest.SkipTest("Real B2 ONNX is not available locally")
        cls.app=create_app(cls.settings)
        cls.engine=cls.app.state.inference_service.detector
        if not cls.engine.ready:raise AssertionError(cls.engine.unavailable_reason)
        cls.client=TestClient(cls.app)

    @classmethod
    def tearDownClass(cls):cls.client.close()

    def test_real_model_hash_provider_and_float32_raw_tensor(self):
        self.assertEqual(self.engine.artifact_sha256,B2_ONNX_SHA)
        self.assertEqual(self.engine.session.get_providers(),["CPUExecutionProvider"])
        with Image.new("RGB",(640,320),"white") as image:tensor,t=preprocess(image)
        output=self.engine.session.run(["output0"],{"images":tensor})[0]
        self.assertEqual(output.shape,tuple(OUTPUT_SHAPE));self.assertEqual(output.dtype,np.float32)
        self.assertTrue(np.isfinite(output).all())
        result=postprocess(output,t,self.settings)
        self.assertTrue(all(d.class_name in CLASSES for d in result))  # no invented expected detection

    def test_real_default_API_health_metadata_prediction_visualization_and_reuse(self):
        self.assertTrue(self.client.get("/health").json()["model_ready"])
        metadata=self.client.get("/model/metadata").json()
        self.assertEqual(metadata["backend"],"onnxruntime");self.assertEqual(metadata["artifact_sha256"],B2_ONNX_SHA)
        stream=BytesIO()
        with Image.new("RGB",(80,40),"white") as image:image.save(stream,format="PNG")
        files={"file":("SYNTHETIC_real_ORT.png",stream.getvalue(),"image/png")}
        with patch("onnxruntime.InferenceSession",side_effect=AssertionError("Session must not reload per request")):
            response=self.client.post("/predict",files=files)
            png=self.client.post("/predict/visualize",files=files)
        self.assertEqual(response.status_code,200);self.assertEqual(png.status_code,200)
        result=PredictionResponse.model_validate(response.json())
        self.assertEqual(result.backend,"onnxruntime");self.assertGreater(result.inference_ms,0)
        self.assertEqual(png.headers["x-inference-backend"],"onnxruntime")
        with Image.open(BytesIO(png.content)) as image:self.assertEqual(image.size,(80,40))

    def test_existing_ID_validation_image_read_only_real_inference(self):
        path=ROOT/"data/processed/roadguard_v1/images/val/India__India_007789__8c35d4f88528.jpg"
        if not path.is_file():self.skipTest("Historical ID validation image absent; synthetic real ORT tests still run")
        content=path.read_bytes();before=sha256(content).hexdigest()
        self.assertEqual(before,"25f7931ade8e600ca6c6063552e147b674a4a8c8e5a4ac836c84a5df394e4add")
        response=self.client.post("/predict",files={"file":(path.name,content,"image/jpeg")})
        self.assertEqual(response.status_code,200)
        result=PredictionResponse.model_validate(response.json())
        self.assertEqual(result.backend,"onnxruntime");self.assertEqual((result.image.width,result.image.height),(720,720))
        self.assertEqual(sha256(path.read_bytes()).hexdigest(),before)


if __name__ == "__main__":unittest.main()
