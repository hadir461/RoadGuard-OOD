"""App factory: verified CPU ONNX session; explicitly injected detector in tests."""

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware

from .config import Settings
from .inference import Detector, InferenceService, ServiceError
from .routes import router
from .schemas import ErrorDetail, ErrorResponse


def create_app(settings: Settings | None = None, detector: Detector | None = None) -> FastAPI:
    app = FastAPI(title="RoadGuard-OOD API", version="0.1.0",
                  description="Experimental prototype. Inspect model readiness; no production mock fallback.")
    configuration = settings or Settings.from_env()
    app.state.inference_service = InferenceService(configuration, detector)
    app.add_middleware(CORSMiddleware, allow_origins=list(configuration.cors_allow_origins),
                       allow_credentials=False, allow_methods=["GET", "POST"], allow_headers=["Content-Type"],
                       expose_headers=["X-Model-Version", "X-Inference-Backend", "X-Coordinate-System", "X-Detection-Count"])

    @app.exception_handler(ServiceError)
    async def service_error(request: Request, exc: ServiceError):
        content = ErrorResponse(error=ErrorDetail(code=exc.code, message=exc.message))
        return JSONResponse(status_code=exc.status_code, content=content.model_dump())

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError):
        content = ErrorResponse(error=ErrorDetail(code="invalid_request",
            message="A multipart request with one image in the 'file' field is required."))
        return JSONResponse(status_code=422, content=content.model_dump())

    app.include_router(router)
    return app


app = create_app()
