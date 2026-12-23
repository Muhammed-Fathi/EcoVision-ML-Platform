"""FastAPI application entry point for the EcoVision ML Platform backend.

Run locally with:
    python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

from contextlib import asynccontextmanager
import logging
import mimetypes
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from backend.config import (
    API_DESCRIPTION,
    API_PREFIX,
    API_TITLE,
    API_VERSION,
    Settings,
)
from backend.routers import (
    classification,
    datasets,
    health,
    images,
    local_datasets,
    models,
    regression,
)
from backend.schemas.common import ApiError, ErrorDetail, ErrorResponse
from backend.services.artifacts import ArtifactRegistry
from backend.services.examples import ExamplesService
from backend.services.local_datasets import LocalDatasetService
from backend.services.predictions import PredictionService
from backend.services.results import ResultsService
from src.neural_knowledge.service.config import NeuralServiceConfig
from src.neural_knowledge.service.router import router as neural_knowledge_router
from src.neural_knowledge.service.service import NeuralKnowledgeService

logger = logging.getLogger("ecovision.backend")

_HTTP_CODE_MAP = {
    400: "BAD_REQUEST",
    401: "UNAUTHORIZED",
    403: "FORBIDDEN",
    404: "NOT_FOUND",
    405: "METHOD_NOT_ALLOWED",
    413: "PAYLOAD_TOO_LARGE",
    415: "UNSUPPORTED_MEDIA_TYPE",
    422: "VALIDATION_ERROR",
    503: "SERVICE_UNAVAILABLE",
}


_SPA_ROUTES: frozenset[str] = frozenset(
    {
        "air-quality",
        "forest-cover",
        "plant-disease",
        "performance",
        "datasets",
    }
)

_ALLOWED_STATIC_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".js",
        ".mjs",
        ".css",
        ".svg",
        ".png",
        ".jpg",
        ".jpeg",
        ".webp",
        ".ico",
        ".json",
        ".woff",
        ".woff2",
        ".txt",
    }
)

_EXACT_MEDIA_TYPES: dict[str, str] = {
    ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".svg": "image/svg+xml",
    ".ico": "image/x-icon",
    ".woff2": "font/woff2",
}


def _resolve_frontend_index(dist_root: Path) -> Path | None:
    """Return the resolved ``index.html`` path if safely contained within ``dist_root``."""
    try:
        root_resolved = dist_root.resolve(strict=True)
    except OSError:
        return None
    if not root_resolved.is_dir():
        return None
    candidate = root_resolved / "index.html"
    try:
        index_resolved = candidate.resolve(strict=True)
        index_resolved.relative_to(root_resolved)
    except (OSError, ValueError):
        return None
    return index_resolved if index_resolved.is_file() else None


def _resolve_safe_static_asset(dist_root: Path, rel_path: str) -> Path | None:
    """Resolve a compiled static asset strictly inside ``dist_root``.

    Rejects empty paths, NUL bytes, backslashes, leading slashes, dot/dot-dot
    segments, hidden dotfiles, source maps, non-allowlisted extensions, missing
    files, and symlinks pointing outside ``dist_root``.
    """
    if not rel_path or "\x00" in rel_path or "\\" in rel_path or rel_path.startswith("/"):
        return None
    parts = rel_path.split("/")
    for part in parts:
        if not part or part in {".", ".."} or part.startswith("."):
            return None
    try:
        root_resolved = dist_root.resolve(strict=True)
    except OSError:
        return None
    if not root_resolved.is_dir():
        return None
    candidate = root_resolved.joinpath(*parts)
    if candidate.suffix.lower() not in _ALLOWED_STATIC_EXTENSIONS:
        return None
    try:
        resolved = candidate.resolve(strict=True)
        resolved.relative_to(root_resolved)
    except (OSError, ValueError):
        return None
    if not resolved.is_file() or resolved.suffix.lower() not in _ALLOWED_STATIC_EXTENSIONS:
        return None
    return resolved


def _static_media_type(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in _EXACT_MEDIA_TYPES:
        return _EXACT_MEDIA_TYPES[ext]
    guessed, _ = mimetypes.guess_type(str(path))
    return guessed or "application/octet-stream"


def _html_response(index_path: Path) -> FileResponse:
    return FileResponse(
        path=index_path,
        media_type="text/html; charset=utf-8",
        headers={
            "Cache-Control": "no-cache",
            "Referrer-Policy": "strict-origin-when-cross-origin",
        },
    )


def _asset_response(asset_path: Path, *, is_hashed_asset: bool) -> FileResponse:
    cache_control = "public, max-age=31536000, immutable" if is_hashed_asset else "public, max-age=3600"
    return FileResponse(
        path=asset_path,
        media_type=_static_media_type(asset_path),
        headers={
            "Cache-Control": cache_control,
            "Referrer-Policy": "strict-origin-when-cross-origin",
        },
    )


def _error_json(
    *,
    status_code: int,
    code: str,
    message: str,
    details: Any | None = None,
) -> JSONResponse:
    payload = ErrorResponse(error=ErrorDetail(code=code, message=message, details=details))
    return JSONResponse(status_code=status_code, content=payload.model_dump(mode="json"))


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure a FastAPI application instance."""
    resolved_settings = settings or Settings.from_env()
    registry = ArtifactRegistry(
        repo_root=resolved_settings.repo_root,
        verify_hashes=resolved_settings.verify_hashes_on_startup,
    )
    results_service = ResultsService(registry, settings=resolved_settings)
    examples_service = ExamplesService(registry)
    prediction_service = PredictionService(registry, settings=resolved_settings)
    local_dataset_service = LocalDatasetService(resolved_settings, registry, prediction_service)
    # Components load lazily on first use and only when explicitly enabled.
    # Neural inference takes a slot from the same limit as classical inference.
    neural_knowledge_service = NeuralKnowledgeService(
        NeuralServiceConfig.from_settings(resolved_settings),
        inference_slot=prediction_service.inference_slot,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        logger.info("Initializing EcoVision artifact registry (root=%s)", resolved_settings.repo_root)
        registry.initialize()
        for pid, status in registry.get_all_statuses().items():
            logger.info(
                "Artifact[%s]: status=%s ready=%s sha256_match=%s duration_ms=%s",
                pid,
                status.status,
                status.ready,
                status.sha256_match,
                status.verification_duration_ms,
            )
        yield
        logger.info("Shutting down EcoVision backend gracefully.")

    app = FastAPI(
        title=API_TITLE,
        version=API_VERSION,
        description=API_DESCRIPTION,
        openapi_url="/openapi.json",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    app.state.settings = resolved_settings
    app.state.registry = registry
    app.state.results_service = results_service
    app.state.examples_service = examples_service
    app.state.prediction_service = prediction_service
    app.state.local_dataset_service = local_dataset_service
    app.state.neural_knowledge_service = neural_knowledge_service

    # Pure ASGI request-body bounding middleware (runs before JSON/multipart parsing).
    app.add_middleware(
        RequestBodyLimitMiddleware,
        settings=resolved_settings,
    )

    # Explicit CORS origins only (outermost so 400/413 responses also carry CORS headers).
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(resolved_settings.cors_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Accept"],
    )

    @app.exception_handler(ApiError)
    async def api_error_handler(_request: Request, exc: ApiError) -> JSONResponse:
        return _error_json(
            status_code=exc.status_code,
            code=exc.code,
            message=exc.message,
            details=exc.details,
        )

    @app.exception_handler(RequestValidationError)
    async def request_validation_handler(_request: Request, exc: RequestValidationError) -> JSONResponse:
        # Sanitize validation errors so raw non-JSON values (e.g., NaN/bytes) serialize cleanly.
        safe_errors = jsonable_encoder(
            [
                {
                    "loc": err.get("loc"),
                    "msg": err.get("msg"),
                    "type": err.get("type"),
                }
                for err in exc.errors()
            ]
        )
        return _error_json(
            status_code=422,
            code="VALIDATION_ERROR",
            message="Request payload failed schema validation.",
            details=safe_errors,
        )

    @app.exception_handler(StarletteHTTPException)
    async def http_exception_handler(request: Request, exc: StarletteHTTPException) -> Any:
        if exc.status_code == 404 and request.method in {"GET", "HEAD"}:
            raw_path = request.url.path
            rel_path = raw_path.lstrip("/")
            if rel_path and rel_path != "api" and not rel_path.startswith("api/"):
                index_path = _resolve_frontend_index(frontend_dist_dir)
                if index_path is not None:
                    normalized = rel_path.rstrip("/")
                    if normalized in _SPA_ROUTES:
                        return _html_response(index_path)
                    asset_path = _resolve_safe_static_asset(frontend_dist_dir, rel_path)
                    if asset_path is not None:
                        return _asset_response(asset_path, is_hashed_asset=rel_path.startswith("assets/"))
        code = _HTTP_CODE_MAP.get(exc.status_code, "HTTP_ERROR")
        message = str(exc.detail) if exc.detail else "Request failed."
        return _error_json(status_code=exc.status_code, code=code, message=message)

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled internal error: %s", type(exc).__name__)
        return _error_json(
            status_code=500,
            code="INTERNAL_ERROR",
            message="An internal server error occurred while processing the request.",
        )

    frontend_dist_dir = resolved_settings.resolved_frontend_dist_dir
    has_frontend_build = _resolve_frontend_index(frontend_dist_dir) is not None

    @app.get("/", tags=["Meta"], summary="Frontend entry or API summary")
    def root() -> Any:
        index_path = _resolve_frontend_index(frontend_dist_dir)
        if index_path is not None:
            return _html_response(index_path)
        return {
            "service": "ecovision-backend",
            "version": API_VERSION,
            "api_prefix": API_PREFIX,
            "docs_url": "/docs",
            "openapi_url": "/openapi.json",
            "health_live": f"{API_PREFIX}/health/live",
            "health_ready": f"{API_PREFIX}/health/ready",
            "frontend_build_available": False,
        }

    @app.head("/", include_in_schema=False)
    def root_head() -> Any:
        index_path = _resolve_frontend_index(frontend_dist_dir)
        if index_path is not None:
            return _html_response(index_path)
        return JSONResponse(status_code=200, content={})

    app.state.frontend_dist_dir = frontend_dist_dir
    app.state.frontend_build_available = has_frontend_build

    app.include_router(health.router, prefix=API_PREFIX)
    app.include_router(models.router, prefix=API_PREFIX)
    app.include_router(datasets.router, prefix=API_PREFIX)
    app.include_router(regression.router, prefix=API_PREFIX)
    app.include_router(classification.router, prefix=API_PREFIX)
    app.include_router(images.router, prefix=API_PREFIX)
    app.include_router(local_datasets.router, prefix=API_PREFIX)
    app.include_router(neural_knowledge_router, prefix=API_PREFIX)

    return app


def _parse_content_length(headers: list[tuple[bytes, bytes]]) -> tuple[int | None, str | None]:
    """Validate Content-Length header values strictly.

    Returns ``(length, error_message)``. Duplicate conflicting headers, non-digit
    values, and negative values return an error message for structured HTTP 400.
    """
    values = [v.decode("latin-1").strip() for k, v in headers if k.lower() == b"content-length"]
    if not values:
        return None, None
    parsed: list[int] = []
    for raw in values:
        if not raw or not raw.isascii() or not raw.isdigit():
            return None, "Content-Length header must be a non-negative integer."
        parsed.append(int(raw))
    if len(set(parsed)) > 1:
        return None, "Conflicting Content-Length headers are not permitted."
    return parsed[0], None


class RequestBodyLimitMiddleware:
    """Pure ASGI middleware bounding raw request bodies prior to parsing or spooling.

    Unlike Starlette's ``BaseHTTPMiddleware``, reading directly via ASGI ``receive``
    enforces hard byte budgets even when ``Content-Length`` is omitted (chunked
    transfer encoding) or under-reports the actual stream size.
    """

    def __init__(self, app: ASGIApp, *, settings: Settings) -> None:
        self.app = app
        self.settings = settings
        image_upload_limit = (
            settings.max_image_upload_bytes + settings.multipart_overhead_bytes,
            (
                f"Multipart request body exceeds the maximum allowed budget "
                f"({settings.max_image_upload_bytes + settings.multipart_overhead_bytes} bytes; "
                f"{settings.max_image_upload_bytes} bytes image limit + "
                f"{settings.multipart_overhead_bytes} bytes multipart overhead)."
            ),
            {
                "max_body_bytes": settings.max_image_upload_bytes + settings.multipart_overhead_bytes,
                "max_image_upload_bytes": settings.max_image_upload_bytes,
                "multipart_overhead_bytes": settings.multipart_overhead_bytes,
            },
        )
        self.route_limits: dict[str, tuple[int, str, dict[str, Any]]] = {
            f"{API_PREFIX}/predict/images": image_upload_limit,
            f"{API_PREFIX}/neural-knowledge/predict": image_upload_limit,
            f"{API_PREFIX}/predict/regression": (
                settings.max_json_body_bytes,
                (
                    f"JSON request body exceeds the maximum allowed limit "
                    f"({settings.max_json_body_bytes} bytes)."
                ),
                {"max_body_bytes": settings.max_json_body_bytes},
            ),
            f"{API_PREFIX}/predict/classification": (
                settings.max_json_body_bytes,
                (
                    f"JSON request body exceeds the maximum allowed limit "
                    f"({settings.max_json_body_bytes} bytes)."
                ),
                {"max_body_bytes": settings.max_json_body_bytes},
            ),
        }

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_with_nosniff(message: Message) -> None:
            if message["type"] == "http.response.start":
                raw_headers = list(message.get("headers") or [])
                if not any(k.lower() == b"x-content-type-options" for k, _ in raw_headers):
                    raw_headers.append((b"x-content-type-options", b"nosniff"))
                message = {**message, "headers": raw_headers}
            await send(message)

        method = scope.get("method", "").upper()
        path = scope.get("path", "")
        limit_spec = self.route_limits.get(path) if method == "POST" else None
        if limit_spec is None:
            await self.app(scope, receive, send_with_nosniff)
            return

        max_body_bytes, limit_message, limit_details = limit_spec
        content_length, header_error = _parse_content_length(scope.get("headers") or [])
        if header_error is not None:
            resp = _error_json(
                status_code=400,
                code="INVALID_CONTENT_LENGTH",
                message=header_error,
            )
            await resp(scope, receive, send_with_nosniff)
            return
        if content_length is not None and content_length > max_body_bytes:
            resp = _error_json(
                status_code=413,
                code="PAYLOAD_TOO_LARGE",
                message=limit_message,
                details={**limit_details, "content_length": content_length},
            )
            await resp(scope, receive, send_with_nosniff)
            return

        # Enforce hard streaming byte ceiling even when Content-Length is absent or spoofed.
        buffered = bytearray()
        total_received = 0
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            chunk = message.get("body", b"")
            if chunk:
                total_received += len(chunk)
                if total_received > max_body_bytes:
                    resp = _error_json(
                        status_code=413,
                        code="PAYLOAD_TOO_LARGE",
                        message=limit_message,
                        details={**limit_details, "received_bytes_exceeded": total_received},
                    )
                    await resp(scope, receive, send_with_nosniff)
                    return
                buffered.extend(chunk)
            if not message.get("more_body", False):
                break

        body_bytes = bytes(buffered)
        replayed = False

        async def replay_receive() -> Message:
            nonlocal replayed
            if not replayed:
                replayed = True
                return {"type": "http.request", "body": body_bytes, "more_body": False}
            return await receive()

        await self.app(scope, replay_receive, send_with_nosniff)


app = create_app()
