"""Independent smoke ONNX export and raw numerical-validation stages.

Fresh CLI processes only. No historical weights or deployed API constants are
used. Export uses the inspected Ultralytics 8.4.218 legacy torch2onnx route
(dynamo=False). onnxslim is conditional on simplify=True; onnxscript/onnx_ir
are not required by that route in the inspected Torch 2.15.0 installation.

Upstream full-YAML hashes remain historical evidence. Consumed parameter scopes
and artifact hashes establish stage compatibility. Export-only edits preserve
data/train/evaluate inputs; active full-file guards reject concurrent edits.

Validation covers structure, CPU runtime and raw FP32 outputs on three selected
val images. It is NOT post-NMS parity, complete ONNX accuracy or OOD validation.
SHA-256/CRC attest integrity, NOT trust or safety of a serialized PT checkpoint.
"""

import argparse
import ast
from contextlib import contextmanager, ExitStack
from dataclasses import dataclass
import importlib.metadata as metadata
import json
import math
from numbers import Real
import os
from pathlib import Path
import random
import re
import shutil
import sys
import tempfile

from . import data, train, evaluate


EXPORT_DIR = data.OUTPUT + "/export"
MODEL = EXPORT_DIR + "/model.onnx"
EXPORT_REPORT = EXPORT_DIR + "/export_report.json"
VALIDATION_DIR = data.OUTPUT + "/export_validation"
COORDINATE_TOLERANCE = 0.1  # pixels in the letterboxed network input
SCORE_TOLERANCE = 0.001
KEYS = {"format", "imgsz", "batch", "device", "opset", "dynamic", "half", "simplify"}


class ExportError(ValueError):
    """Fail closed using messages without personal absolute paths."""


@dataclass(frozen=True)
class Config:
    upstream: evaluate.Config
    export: dict

    @property
    def dc(self):
        return self.upstream.training.data

    @property
    def input_shape(self):
        return [self.export["batch"], 3, self.export["imgsz"], self.export["imgsz"]]

    @property
    def output_shape(self):
        size = self.export["imgsz"]
        return [self.export["batch"], 4 + len(data.CLASSES), sum((size // stride)**2 for stride in (8, 16, 32))]


def load_config(params="params.yaml", *, root=None):
    upstream = evaluate.load_config(params, root=root)
    dc = upstream.training.data
    content = data._read(data.safe_path(dc.root, dc.params_path))
    if data._sha(content) != dc.params_sha256:
        raise ExportError("Parameters changed while loading")
    values = data._yaml(content, "params").get("export")
    if not isinstance(values, dict) or set(values) != KEYS:
        raise ExportError("Explicit export parameters required; unknown keys refused")
    if values["format"] != "onnx" or values["device"] != "cpu":
        raise ExportError("Only smoke ONNX CPU export is supported")
    for key in ("dynamic", "half", "simplify"):
        if values[key] is not False:
            raise ExportError(f"export.{key} must be false for the inspected smoke route")
    if (type(values["batch"]) is not int or values["batch"] != 1
            or type(values["opset"]) is not int or values["opset"] != 17
            or type(values["imgsz"]) is not int or not 32 <= values["imgsz"] <= 320 or values["imgsz"] % 32):
        raise ExportError("Require batch=1, opset=17 and imgsz in [32,320], multiple of 32")
    for folder in (EXPORT_DIR, VALIDATION_DIR):
        data.safe_path(dc.root, folder)
    return Config(upstream, dict(values))


def verify_inputs(config, *, exported=False):
    inputs = evaluate.verify_inputs(config.upstream)
    root = config.dc.root
    required = (evaluate.OUTPUT + "/metrics.json", evaluate.OUTPUT + "/evaluation_report.json")
    missing = [p for p in required if not data.safe_path(root, p).exists()]
    if missing:
        raise ExportError("Missing evaluation inputs: " + ", ".join(missing))
    metrics, metrics_hash = evaluate._json_read(data.safe_path(root, required[0]))
    report, report_hash = evaluate._json_read(data.safe_path(root, required[1]))
    try:
        if set(metrics) != {"map50_95", "map50", "map75", "precision", "recall"}:
            raise ExportError("Incomplete evaluation metrics")
        for number in metrics.values():
            evaluate._number(number)
        used = {**config.upstream.evaluate, **evaluate.SAFETY, "seed": config.dc.seed, "deterministic": True,
                "data": "dataset/data.yaml", "project": ".", "name": "validation"}
        if (report["status"] != "completed" or report["profile"] != "smoke" or report["evaluation_executed"] is not True
                or report["split"] != "val" or report["classes"] != list(data.CLASSES)
                or report["scientific_comparison"] is not False or report["promote_model"] is not False
                or not evaluate._same(report["parameters_used"], used) or not evaluate._same(report["metrics"], metrics)
                or not evaluate._same(report["checkpoint"], inputs["checkpoint"])
                or not evaluate._same(report["statistics"], inputs["statistics"]["val"])
                or type(report["images_seen"]) is not int or report["images_seen"] != config.dc.val_images
                or report["evaluator"]["version"] != train.ULTRALYTICS_VERSION):
            raise ExportError("Evaluation report does not match unchanged upstream inputs/parameters")
        previous = report["provenance"]
        for key in ("training_params", "training_parameters_sha256", "validation_report", "training_report", "prepared_dataset",
                    "data_parameters", "training_parameters", "evaluation_parameters"):
            if not evaluate._same(previous[key], inputs["provenance"][key]):
                raise ExportError("Evaluation provenance mismatch")
        if (previous["current_params"]["path"] != config.dc.params_path
                or not re.fullmatch(r"[0-9a-f]{64}", previous["current_params"]["sha256"])
                or previous["evaluation_module_sha256"] != data._sha(data._read(Path(evaluate.__file__)))):
            raise ExportError("Evaluation parameter/code provenance mismatch")
    except (KeyError, TypeError, ValueError) as exc:
        if isinstance(exc, (ExportError, evaluate.EvaluationError)):
            raise
        raise ExportError("Invalid evaluation report contract") from exc
    inputs = {**inputs, "provenance": {**inputs["provenance"],
              "evaluation_metrics": {"path": required[0], "sha256": metrics_hash},
              "evaluation_report": {"path": required[1], "sha256": report_hash},
              "evaluation_params_file": previous["current_params"],
              "export_parameters": data.parameter_provenance(config.dc, ("pipeline", "data", "train", "evaluate", "export"))}}
    if exported:
        if not data.safe_path(root, MODEL).exists() or not data.safe_path(root, EXPORT_REPORT).exists():
            raise ExportError("Missing smoke export/model.onnx or export_report.json")
        er, er_hash = evaluate._json_read(data.safe_path(root, EXPORT_REPORT))
        structure = inspect_structure(data.safe_path(root, MODEL), config)
        model = file_info(data.safe_path(root, MODEL))
        try:
            if (er["status"] != "completed" or er["profile"] != "smoke" or er["export_executed"] is not True
                    or not evaluate._same(er["parameters_used"], {**config.export, "nms": False})
                    or not evaluate._same(er["checkpoint"], inputs["checkpoint"])
                    or not evaluate._same(er["onnx"], {"path": MODEL, **model})
                    or not evaluate._same(er["structure"], structure)
                    or er["scientific_comparison"] is not False or er["promote_model"] is not False):
                raise ExportError("Export report/model SHA-256 or parameter mismatch")
            for key in ("training_params", "training_parameters_sha256", "validation_report", "training_report",
                        "prepared_dataset", "evaluation_metrics", "evaluation_report", "data_parameters",
                        "training_parameters", "evaluation_parameters", "export_parameters"):
                if not evaluate._same(er["provenance"][key], inputs["provenance"][key]):
                    raise ExportError("Export upstream provenance mismatch")
            if er["architecture"] != {"name": "YOLO11n", "scale": "n", "classes": list(data.CLASSES), "strides": [8, 16, 32]}:
                raise ExportError("Unexpected exported architecture")
        except (KeyError, TypeError, ValueError) as exc:
            if isinstance(exc, ExportError):
                raise
            raise ExportError("Invalid export report contract") from exc
        inputs.update(onnx={"path": MODEL, **model}, structure=structure,
                      export_report={"path": EXPORT_REPORT, "sha256": er_hash})
    return inputs


def file_info(path):
    content = data._read(path)
    if not content:
        raise ExportError("Empty required export artifact")
    return {"bytes": len(content), "sha256": data._sha(content)}


def prerequisites():
    environment = train.prerequisites()
    for name in ("onnx", "onnxruntime"):
        try:
            environment["versions"][name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            environment["problems"].append(f"Missing mandatory dependency: {name}")
    if environment["versions"].get("torch", "").split("+")[0] != "2.15.0":
        environment["problems"].append("Only the inspected Torch 2.15.0 exporter route is supported")
    onnx_version = environment["versions"].get("onnx", "")
    match = re.match(r"(\d+)\.(\d+)", onnx_version)
    if not match or not (1, 12) <= tuple(map(int, match.groups())) < (2, 0):
        environment["problems"].append("Exporter requires onnx>=1.12.0,<2.0.0")
    environment["export_route"] = "Ultralytics torch2onnx, torch.onnx.export(dynamo=False), simplify=False"
    return environment


def preflight(config, command):
    if command not in {"export", "validate"}:
        raise ExportError("Unknown export stage")
    environment = prerequisites()
    problems = list(environment["problems"])
    if any(n == "ultralytics" or n.startswith("ultralytics.") for n in sys.modules):
        problems.append("Use a fresh CLI process; Ultralytics was already imported")
    destination = data.safe_path(config.dc.root, EXPORT_DIR if command == "export" else VALIDATION_DIR)
    if destination.exists():
        problems.append("Refusing to overwrite an existing stage output")
    try:
        inputs = verify_inputs(config, exported=command == "validate")
        if command == "validate":
            select_images(inputs["records"]["val"], config.dc.seed)
    except (ValueError, OSError) as exc:
        problems.append(str(exc) if isinstance(exc, ValueError) else "Unreadable smoke inputs")
        inputs = None
    if problems:
        raise ExportError("; ".join(problems))
    return inputs, environment


def inspect_structure(path, config):
    """Load without external data BEFORE checker/runtime can follow references."""
    import onnx

    file_info(path)
    try:
        model = onnx.load(str(path), load_external_data=False)
        if model.functions or model.training_info:
            raise ExportError("Local functions/training graphs are outside the controlled ONNX contract")
        opsets = {item.domain: item.version for item in model.opset_import}
        if opsets != {"": config.export["opset"]}:
            raise ExportError("Unexpected ONNX opset/domain")

        def tensor(t):
            if t.data_location == onnx.TensorProto.EXTERNAL or t.external_data:
                raise ExportError("External ONNX tensor data is forbidden")
            if t.data_type not in {onnx.TensorProto.FLOAT, onnx.TensorProto.INT64, onnx.TensorProto.INT32, onnx.TensorProto.BOOL}:
                raise ExportError("Unexpected ONNX tensor numeric type")

        def graph(g):
            for t in g.initializer:
                tensor(t)
            for sparse in g.sparse_initializer:
                tensor(sparse.values)
                tensor(sparse.indices)
            for node in g.node:
                if node.domain or "nms" in node.op_type.lower() or node.op_type == "NonMaxSuppression":
                    raise ExportError("Embedded NMS/custom operators are forbidden")
                if node.op_type in {"QuantizeLinear", "DequantizeLinear"}:
                    raise ExportError("Quantized graphs are outside the FP32 smoke contract")
                for a in node.attribute:
                    if a.type == onnx.AttributeProto.TENSOR:
                        tensor(a.t)
                    elif a.type == onnx.AttributeProto.TENSORS:
                        for t in a.tensors:
                            tensor(t)
                    elif a.type == onnx.AttributeProto.GRAPH:
                        graph(a.g)
                    elif a.type == onnx.AttributeProto.GRAPHS:
                        for subgraph in a.graphs:
                            graph(subgraph)
                    elif a.type == onnx.AttributeProto.SPARSE_TENSOR:
                        tensor(a.sparse_tensor.values)
                        tensor(a.sparse_tensor.indices)
                    elif a.type == onnx.AttributeProto.SPARSE_TENSORS:
                        for sparse in a.sparse_tensors:
                            tensor(sparse.values)
                            tensor(sparse.indices)
                if node.op_type == "Cast" and any(a.name == "to" and a.i not in {1, 6, 7, 9} for a in node.attribute):
                    raise ExportError("Unexpected floating-point precision cast")
        graph(model.graph)

        def value(info, name, expected):
            t = info.type.tensor_type
            shape = [d.dim_value if d.HasField("dim_value") and not d.dim_param else None for d in t.shape.dim]
            if info.name != name or t.elem_type != onnx.TensorProto.FLOAT or shape != expected:
                raise ExportError("ONNX input/output must match the static raw FP32 contract")
            return {"name": name, "shape": shape, "dtype": "float32"}

        if len(model.graph.input) != 1 or len(model.graph.output) != 1:
            raise ExportError("Exactly one ONNX input and one raw output are required")
        incoming = value(model.graph.input[0], "images", config.input_shape)
        outgoing = value(model.graph.output[0], "output0", config.output_shape)
        props = {p.key: p.value for p in model.metadata_props}
        evaluate._names(ast.literal_eval(props["names"]))
        args = ast.literal_eval(props["args"])
        if (props["version"] != train.ULTRALYTICS_VERSION or props["task"] != "detect"
                or ast.literal_eval(props["imgsz"]) != [config.export["imgsz"]] * 2
                or props["batch"] != "1" or ast.literal_eval(props["end2end"]) is not False
                or args["nms"] is not False or args["dynamic"] is not False
                or args["opset"] != config.export["opset"] or args.get("quantize") not in (None, 32)):
            raise ExportError("Embedded ONNX metadata disagrees with the raw four-class export")
        onnx.checker.check_model(model, full_check=True)
    except (ExportError, data.DataError):
        raise
    except Exception as exc:
        raise ExportError(f"Invalid ONNX structure/metadata ({type(exc).__name__})") from exc
    return {"input": incoming, "output": outgoing, "opset": opsets[""], "ir_version": model.ir_version,
            "classes": list(data.CLASSES), "nms_embedded": False, "external_data": False, "checker_passed": True}


@contextmanager
def _runtime(config, workspace, environment, inputs):
    """Shared offline model loader for future export and raw comparison."""
    with train.offline_environment(workspace, config.dc.seed):
        import torch
        import ultralytics
        from ultralytics import YOLO, utils
        from ultralytics.utils import callbacks, checks, downloads
        from ultralytics.utils.torch_utils import init_seeds

        if ultralytics.__version__ != train.ULTRALYTICS_VERSION or utils.ONLINE or utils.AUTOINSTALL:
            raise ExportError("Required inspected offline runtime was not established")
        if utils.USER_CONFIG_DIR.resolve() != (workspace / "config/Ultralytics").resolve():
            raise ExportError("Runtime settings escaped the private workspace")
        utils.SETTINGS.update({**{k: False for k in ("sync", "clearml", "comet", "dvc", "mlflow", "raytune",
            "tensorboard", "wandb", "vscode_msg", "openvino_msg")}, "api_key": "", "openai_api_key": "",
            "weights_dir": str(workspace / "run/weights"), "datasets_dir": str(workspace / "dataset"),
            "runs_dir": str(workspace / "runtime")})
        checkpoint = workspace / "run/weights/best.pt"

        def blocked(*args, **kwargs):
            raise ExportError("Automatic download is forbidden")

        def local_weight(file, *args, **kwargs):
            if Path(file) != checkpoint:
                raise ExportError("Only the verified smoke checkpoint copy may be loaded")
            return train._local_weight(file, workspace)

        with ExitStack() as stack:
            for name in ("safe_download", "download"):
                stack.enter_context(train._attribute(downloads, name, blocked))
            stack.enter_context(train._attribute(downloads, "attempt_download_asset", local_weight))
            stack.enter_context(train._attribute(callbacks, "add_integration_callbacks", lambda instance: None))
            stack.enter_context(train._attribute(checks, "check_pip_update_available", lambda: None))
            if evaluate.checkpoint_info(checkpoint) != {k: inputs["checkpoint"][k] for k in ("bytes", "sha256")}:
                raise ExportError("Checkpoint SHA-256 mismatch before model loading")
            init_seeds(config.dc.seed, deterministic=True)
            model = YOLO(str(checkpoint), task="detect", verbose=False)
            model_info(model)
            yield model, torch


def model_info(model):
    core = model.model
    evaluate._names(model.names)
    strides = [int(v) for v in core.stride.tolist()]
    if (core.yaml.get("scale") != "n" or core.yaml.get("nc") != 4 or strides != [8, 16, 32]
            or getattr(core, "end2end", False)):
        raise ExportError("Expected standard four-class YOLO11n with strides 8,16,32")
    return {"name": "YOLO11n", "scale": "n", "classes": list(data.CLASSES), "strides": strides}


def _export_engine(config, workspace, environment, inputs):
    with _runtime(config, workspace, environment, inputs) as (model, torch):
        observed = {}

        def capture(exporter):
            for key, value in {**config.export, "nms": False}.items():
                actual = getattr(exporter.args, "quantize", None) if key == "half" else getattr(exporter.args, key, object())
                if actual != (None if key == "half" else value):
                    raise ExportError(f"Exporter changed required argument: {key}")
            observed["parameters_verified"] = True

        model.add_callback("on_export_end", capture)
        path = Path(model.export(**config.export, nms=False))
        if not observed or not path.is_relative_to(workspace):
            raise ExportError("Missing effective export proof or output outside private workspace")
        data.safe_path(workspace, path.relative_to(workspace).as_posix())
        return path, model_info(model)


def select_images(records, seed):
    if len(records) < 3:
        raise ExportError("Raw parity requires at least three prepared val images")
    return sorted(random.Random(seed).sample(sorted(records, key=lambda r: r["image"]), 3), key=lambda r: r["image"])


def preprocess(path, size):
    """Shared PT/ORT: EXIF RGB, Pillow bilinear, letterbox 114, NCHW FP32 /255.

    Keeps historical RGB/letterbox/normalization conventions. Pillow's bilinear
    kernel is explicitly not claimed identical to the API's custom half-pixel
    resize; both comparison engines receive the SAME tensor constructed here.
    """
    import numpy as np
    from PIL import Image, ImageOps

    try:
        with Image.open(path) as original:
            original.load()
            oriented = ImageOps.exif_transpose(original)
            with oriented.convert("RGB") as image:
                width, height = image.size
                if min(width, height) <= 0:
                    raise ExportError("Image dimensions must be positive")
                ratio = min(size / width, size / height)
                w, h = max(1, round(width * ratio)), max(1, round(height * ratio))
                left, top = round((size - w) / 2 - 0.1), round((size - h) / 2 - 0.1)
                with image.resize((w, h), Image.Resampling.BILINEAR) as resized:
                    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
                    canvas[top:top + h, left:left + w] = np.asarray(resized)
    except (OSError, ValueError) as exc:
        if isinstance(exc, ExportError):
            raise
        raise ExportError("Unable to decode a selected val image") from exc
    return np.ascontiguousarray(canvas.transpose(2, 0, 1)[None], dtype=np.float32) / np.float32(255)


def create_session(path, config):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
    if session.get_providers() != ["CPUExecutionProvider"]:
        raise ExportError("Only CPUExecutionProvider is allowed")
    for values, name, shape in ((session.get_inputs(), "images", config.input_shape),
                                (session.get_outputs(), "output0", config.output_shape)):
        if len(values) != 1 or values[0].name != name or values[0].shape != shape or values[0].type != "tensor(float)":
            raise ExportError("Runtime input/output disagrees with the static FP32 contract")
    session.disable_fallback()
    return session


def raw_array(array, config):
    import numpy as np

    if not isinstance(array, np.ndarray) or array.dtype != np.float32 or list(array.shape) != config.output_shape or not np.isfinite(array).all():
        raise ExportError("Raw output has an unexpected shape/type or contains NaN/Inf")
    return array


def compare_raw(pytorch, onnx_output, config):
    import numpy as np

    first, second = raw_array(pytorch, config), raw_array(onnx_output, config)
    delta = np.abs(first.astype(np.float64) - second.astype(np.float64))
    coordinates, scores = float(delta[:, :4].max()), float(delta[:, 4:].max())
    return {"coordinate_max_abs_error_pixels": coordinates, "score_max_abs_error": scores,
            "passed": coordinates <= COORDINATE_TOLERANCE and scores <= SCORE_TOLERANCE}


def _validate_engine(config, workspace, environment, inputs):
    import numpy as np

    path = workspace / "model.onnx"
    session = create_session(path, config)
    tensor = np.random.default_rng(config.dc.seed).random(config.input_shape, dtype=np.float32)
    raw = raw_array(session.run(["output0"], {"images": tensor})[0], config)
    synthetic = {"seed": config.dc.seed, "input_shape": list(tensor.shape), "output_shape": list(raw.shape),
                 "output_dtype": str(raw.dtype), "all_finite": True, "input_sha256": data._sha(tensor.tobytes())}
    comparisons = []
    with _runtime(config, workspace, environment, inputs) as (model, torch):
        core = model.model.float().eval()
        core.fuse(verbose=False)
        head = core.model[-1]
        head.export, head.format, head.dynamic = True, "onnx", False
        with torch.inference_mode():
            for row in select_images(inputs["records"]["val"], config.dc.seed):
                image = workspace / "dataset" / row["image"]
                tensor = preprocess(image, config.export["imgsz"])
                first = core(torch.from_numpy(tensor.copy()))  # Equal values; no shared mutable NumPy storage.
                if isinstance(first, (tuple, list)):
                    first = first[0]  # Standard detection forward's raw prediction, no reshaping.
                first = first.detach().cpu().numpy()
                second = session.run(["output0"], {"images": tensor})[0]
                comparisons.append({"image": train.DATASET + "/" + row["image"], "image_sha256": row["image_sha256"],
                                    "input_tensor_sha256": data._sha(tensor.tobytes()), **compare_raw(first, second, config)})
    return {"provider": "CPUExecutionProvider", "runtime_input_shape": session.get_inputs()[0].shape,
            "runtime_output_shape": session.get_outputs()[0].shape, "deterministic_tensor": synthetic,
            "comparisons": comparisons, "passed": all(r["passed"] for r in comparisons),
            "coordinate_max_abs_error_pixels": max(r["coordinate_max_abs_error_pixels"] for r in comparisons),
            "score_max_abs_error": max(r["score_max_abs_error"] for r in comparisons)}


def verify_validation_results(results, config, inputs):
    """Do not trust a success flag that contradicts the measured comparisons."""
    selected = {train.DATASET + "/" + r["image"]: r["image_sha256"]
                for r in select_images(inputs["records"]["val"], config.dc.seed)}
    try:
        rows = results["comparisons"]
        deterministic = results["deterministic_tensor"]
        if (results["provider"] != "CPUExecutionProvider" or results["runtime_input_shape"] != config.input_shape
                or results["runtime_output_shape"] != config.output_shape
                or len(rows) != 3 or {r["image"] for r in rows} != set(selected)
                or deterministic["all_finite"] is not True or deterministic["output_dtype"] != "float32"
                or deterministic["input_shape"] != config.input_shape or deterministic["output_shape"] != config.output_shape):
            raise ExportError("Incomplete/incompatible runtime or three-image validation proof")
        for row in rows:
            if row["image_sha256"] != selected[row["image"]]:
                raise ExportError("Parity image provenance mismatch")
            for key in ("coordinate_max_abs_error_pixels", "score_max_abs_error"):
                n = row[key]
                if isinstance(n, bool) or not isinstance(n, Real) or not math.isfinite(n) or n < 0:
                    raise ExportError("Invalid measured raw parity error")
            passed = row["coordinate_max_abs_error_pixels"] <= COORDINATE_TOLERANCE and row["score_max_abs_error"] <= SCORE_TOLERANCE
            if row["passed"] is not passed:
                raise ExportError("Raw parity success flag contradicts measured errors")
        if (results["passed"] is not all(r["passed"] for r in rows)
                or results["coordinate_max_abs_error_pixels"] != max(r["coordinate_max_abs_error_pixels"] for r in rows)
                or results["score_max_abs_error"] != max(r["score_max_abs_error"] for r in rows)):
            raise ExportError("Global raw parity verdict/maxima contradict individual measurements")
    except (KeyError, TypeError) as exc:
        raise ExportError("Invalid numerical validation proof") from exc


def _copy_checkpoint(config, workspace, inputs):
    copied = workspace / "run/weights/best.pt"
    copied.parent.mkdir(parents=True)
    source = data.safe_path(config.dc.root, evaluate.CHECKPOINT)
    shutil.copy2(source, copied)
    if os.path.samefile(source, copied) or evaluate.checkpoint_info(copied) != {k: inputs["checkpoint"][k] for k in ("bytes", "sha256")}:
        raise ExportError("Independent checkpoint copy integrity mismatch")
    return copied


def run(config, command, *, check_only=False):
    inputs, environment = preflight(config, command)
    if check_only:
        return {"status": "ready", "command": command, "check_only": True, "export_executed": False,
                "inference_executed": False, "versions": environment["versions"]}
    output = config.dc.output
    target = EXPORT_DIR if command == "export" else VALIDATION_DIR
    destination = data.safe_path(config.dc.root, target)
    workspace = Path(tempfile.mkdtemp(prefix=".onnx-", dir=output))
    try:
        copied = _copy_checkpoint(config, workspace, inputs)
        if command == "export":
            with train.offline_environment(workspace, config.dc.seed):
                model_path, architecture = _export_engine(config, workspace, environment, inputs)
            model_path = data.safe_path(workspace, Path(model_path).relative_to(workspace).as_posix())
            structure = inspect_structure(model_path, config)
            info = file_info(model_path)
            report = {"status": "completed", "profile": "smoke", "export_executed": True,
                      "parameters_used": {**config.export, "nms": False}, "versions": environment["versions"],
                      "export_route": environment["export_route"], "checkpoint": inputs["checkpoint"],
                      "onnx": {"path": MODEL, **info}, "structure": structure, "architecture": architecture,
                      "provenance": {**inputs["provenance"], "export_module_sha256": data._sha(data._read(Path(__file__)))},
                      "limitations": ["Smoke export only; numerical parity is a separate stage",
                                      "SHA-256/CRC prove integrity, not PT trust or safety",
                                      "Historical full-YAML hashes are distinct from consumed parameter scopes"],
                      "scientific_comparison": False, "promote_model": False}
        else:
            model_path = workspace / "model.onnx"
            shutil.copy2(data.safe_path(config.dc.root, MODEL), model_path)
            if file_info(model_path) != {k: inputs["onnx"][k] for k in ("bytes", "sha256")}:
                raise ExportError("ONNX copy SHA-256 mismatch")
            # Copy images/labels independently; PT and ORT consume exactly the same tensors.
            shutil.copytree(data.safe_path(config.dc.root, train.DATASET), workspace / "dataset", copy_function=shutil.copy2)
            actual, _ = data.inspect_dataset(workspace / "dataset")
            if not evaluate._same(actual, inputs["records"]):
                raise ExportError("Validation dataset copy SHA-256 mismatch")
            with train.offline_environment(workspace, config.dc.seed):
                results = _validate_engine(config, workspace, environment, inputs)
            verify_validation_results(results, config, inputs)
            if not results["passed"]:
                raise ExportError("Raw parity failed at fixed tolerances: " + json.dumps(results["comparisons"], allow_nan=False))
            if file_info(model_path) != {k: inputs["onnx"][k] for k in ("bytes", "sha256")}:
                raise ExportError("ONNX validation copy changed during inference")
            report = {"status": "completed", "profile": "smoke", "validation_executed": True,
                      "structure": inputs["structure"], "onnx": inputs["onnx"], "checkpoint": inputs["checkpoint"],
                      "versions": environment["versions"], **results,
                      "tolerances": {"coordinate_max_abs_error_pixels": COORDINATE_TOLERANCE,
                                     "score_max_abs_error": SCORE_TOLERANCE, "kind": "fixed technical smoke choices, never auto-relaxed"},
                      "preprocessing": "EXIF-oriented RGB; Pillow bilinear letterbox 114; NCHW FP32 /255; identical tensors",
                      "raw_convention": "xywh in letterboxed network-input pixels, then D00 D10 D20 D40 scores; before NMS",
                      "pytorch_mode": "eval, FP32, Conv/BN fused in memory, ONNX head mode, torch.inference_mode",
                      "selection_seed": config.dc.seed, "provenance": {**inputs["provenance"], "export_report": inputs["export_report"]},
                      "post_nms_parity_verified": False, "full_dataset_accuracy_verified": False, "ood_robustness_verified": False,
                      "limitations": ["Three val ID images only; no scientific performance threshold",
                                      "API resize kernel equivalence not demonstrated", "SHA-256 is not a trust proof for PT"],
                      "scientific_comparison": False, "promote_model": False}
        if (verify_inputs(config, exported=command == "validate") != inputs
                or evaluate.checkpoint_info(copied) != {k: inputs["checkpoint"][k] for k in ("bytes", "sha256")}):
            raise ExportError("Immutable inputs changed during the stage")
        publish = workspace / "publish"
        publish.mkdir()
        if command == "export":
            (publish / "model.onnx").write_bytes(data._read(model_path))
            if file_info(publish / "model.onnx") != info:
                raise ExportError("Published ONNX copy SHA-256 mismatch")
        name = "export_report.json" if command == "export" else "validation_report.json"
        (publish / name).write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        if destination.exists() or data._linked(destination):
            raise ExportError("Stage output appeared; refusing overwrite")
        os.rename(publish, destination)  # Windows refuses existing destinations.
        return {"status": "completed", "command": command, "output": target}
    except (ExportError, data.DataError, train.TrainError, evaluate.EvaluationError):
        raise
    except Exception as exc:
        raise ExportError(f"Smoke ONNX stage failed ({type(exc).__name__}); output was not published") from exc
    finally:
        if workspace.exists():
            if data._linked(workspace) or workspace.resolve().parent != output.resolve() or not workspace.name.startswith(".onnx-"):
                raise ExportError("Unsafe temporary cleanup refused")
            shutil.rmtree(workspace)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("export", "validate"))
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args(argv)
    try:
        print(json.dumps(run(load_config(args.params), args.command, check_only=args.check_only), indent=2, allow_nan=False))
        return 0
    except (ValueError, OSError) as exc:
        message = str(exc) if isinstance(exc, ValueError) else "Unable to access smoke ONNX inputs"
        print(f"Smoke ONNX error: {message}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
