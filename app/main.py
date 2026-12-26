"""HTTP layer. Run with: uvicorn app.main:create_app --factory"""
import logging
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.security import APIKeyHeader
from starlette.exceptions import HTTPException

from .auth import KeyRing, Principal
from .config import Settings
from .errors import AppError
from .ollama import OllamaClient
from .schemas import (AskRequest, AskResponse, DocumentOut, ErrorResponse, HealthResponse, IngestRequest,
                      IngestResponse)
from .service import KnowledgeService, ModelRuntime
from .store import Store

log = logging.getLogger("rag")


def _error(status: int, code: str, message: str, details: list[dict] | None = None) -> JSONResponse:
    return JSONResponse({"error": {"code": code, "message": message, "details": details or []}}, status)


def create_app(settings: Settings | None = None, runtime: ModelRuntime | None = None,
               keyring: KeyRing | None = None) -> FastAPI:
    settings = settings or Settings()
    keyring = keyring or KeyRing.from_file(settings.principals_path)
    runtime = runtime or OllamaClient(settings)
    store = Store(settings.db_path, settings.embed_model)
    service = KnowledgeService(settings, store, runtime)

    app = FastAPI(title="Tenant-isolated knowledge assistant", version="1.0.0")
    header = APIKeyHeader(name="X-API-Key", auto_error=False)

    def principal(key: Annotated[str | None, Depends(header)]) -> Principal:
        return keyring.authenticate(key)

    Caller = Annotated[Principal, Depends(principal)]
    errors = {code: {"model": ErrorResponse} for code in (401, 403, 422, 503)}

    @app.exception_handler(AppError)
    def on_app_error(_: Request, exc: AppError) -> JSONResponse:
        return _error(exc.status, exc.code, exc.message)

    @app.exception_handler(RequestValidationError)
    def on_validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        # Report where and why, without echoing the submitted value back.
        details = [{"field": ".".join(map(str, e["loc"])), "problem": e["msg"]} for e in exc.errors()]
        return _error(422, "validation_error", "The request is invalid.", details)

    @app.exception_handler(HTTPException)
    def on_http_error(_: Request, exc: HTTPException) -> JSONResponse:
        return _error(exc.status_code, "http_error", str(exc.detail))

    @app.exception_handler(Exception)
    def on_unexpected(_: Request, exc: Exception) -> JSONResponse:
        log.error("unhandled error", exc_info=exc)
        return _error(500, "internal_error", "The request failed and no data was returned.")

    @app.get("/", include_in_schema=False)
    def ui() -> FileResponse:
        """Demo page. It holds no data or keys and uses the same API as any other client."""
        return FileResponse(Path(__file__).with_name("ui.html"), headers={
            "Content-Security-Policy": "default-src 'none'; connect-src 'self'; style-src 'unsafe-inline'; "
                                       "script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'; "
                                       "frame-ancestors 'none'",
            "Referrer-Policy": "no-referrer"})

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        missing, database = runtime.missing_models(), store.ping()
        return HealthResponse(status="ok" if database and missing == [] else "degraded", database=database,
                              model_runtime=missing is not None, missing_models=missing or [])

    @app.post("/ingest", response_model=IngestResponse, status_code=201,
              responses=errors | {409: {"model": ErrorResponse}})
    def ingest(body: IngestRequest, caller: Caller) -> IngestResponse:
        return IngestResponse(tenant_id=caller.tenant_id, results=service.ingest(caller, body))

    @app.post("/ask", response_model=AskResponse, responses=errors)
    def ask(body: AskRequest, caller: Caller) -> AskResponse:
        return service.ask(caller, body)

    @app.get("/documents/{doc_id}", response_model=DocumentOut, responses=errors | {404: {"model": ErrorResponse}})
    def document(doc_id: str, caller: Caller) -> DocumentOut:
        """Lets a client verify a citation: body[start:end] must equal the returned excerpt."""
        found = store.view(caller).get(doc_id)
        if found is None:
            # Same answer for "does not exist", "other tenant" and "restricted".
            raise AppError(404, "not_found", "No such document.")
        return DocumentOut.model_validate(found, from_attributes=True)

    return app
