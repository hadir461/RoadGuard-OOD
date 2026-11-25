"""HTTP transport only; no model loading or preprocessing in the routes."""

from typing import Annotated

from fastapi import APIRouter, Depends, File, Request, Response, UploadFile
from starlette.concurrency import run_in_threadpool

from .inference import InferenceService, ServiceError
from .schemas import ErrorResponse, HealthResponse, ModelMetadata, PredictionResponse


router = APIRouter()
ERRORS = {code: {"model": ErrorResponse} for code in (400, 413, 415, 422, 500, 503)}


def get_service(request: Request) -> InferenceService:
    return request.app.state.inference_service


Service = Annotated[InferenceService, Depends(get_service)]
ImageFile = Annotated[UploadFile, File(description="One static JPEG or PNG image")]


async def read_upload(file: UploadFile, service: InferenceService, request: Request):
    try:
        form = await request.form()
        if set(form) != {"file"} or len(form.getlist("file")) != 1:
            raise ServiceError(422, "invalid_request", "Exactly one multipart field named 'file' is required.")
        data = await file.read(service.settings.max_upload_bytes + 1)
    finally:
        await file.close()
    if len(data) > service.settings.max_upload_bytes:
        raise ServiceError(413, "image_too_large", "Image exceeds the byte limit.")
    return data


@router.get("/health", response_model=HealthResponse)
def health(service: Service):
    return HealthResponse(model_ready=service.detector.ready, model_version=service.settings.model_version,
                          backend=service.detector.backend)


@router.get("/model/metadata", response_model=ModelMetadata)
def metadata(service: Service):
    return service.metadata()


@router.post("/predict", response_model=PredictionResponse, responses=ERRORS)
async def predict(request: Request, file: ImageFile, service: Service):
    content_type = file.content_type
    data = await read_upload(file, service, request)
    return await run_in_threadpool(service.predict, data, content_type)


@router.post("/predict/visualize", response_class=Response,
             responses={**ERRORS, 200: {"content": {"image/png": {}}}})
async def visualize(request: Request, file: ImageFile, service: Service):
    content_type = file.content_type
    data = await read_upload(file, service, request)
    png, prediction = await run_in_threadpool(service.visualize, data, content_type)
    return Response(png, media_type="image/png", headers={
        "X-Model-Version": prediction.model_version, "X-Inference-Backend": prediction.backend,
        "X-Coordinate-System": prediction.coordinate_system, "X-Detection-Count": str(len(prediction.detections)),
        "Content-Disposition": 'inline; filename="prediction.png"'})
