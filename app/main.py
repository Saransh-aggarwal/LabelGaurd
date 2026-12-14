import time
import uuid

from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.ai.client import (
    ContentBlockedError,
    InvalidApiKeyError,
    ModelOutputError,
    UpstreamBusyError,
    UpstreamQuotaError,
)
from app.ai.context import list_rulebooks
from app.ai.pipeline import inspect_label
from app.ai.quota import (
    QuotaExceededError,
    consume_free_try,
    get_quota_info,
    resolve_api_key,
)
from app.ai.rule_store import compute_rulebook_sha256, get_active_rulebook
from app.config import (
    ALLOWED_MODEL_IDS,
    AVAILABLE_MODELS,
    GEMINI_API_KEY,
    PRIMARY_MODEL,
    STATIC_DIR,
)
from app.cv.guards import ImageValidationError
from app.logging_utils import get_logger, request_id_var
from app.schemas import ComplianceReport, QuotaInfo

logger = get_logger("main")

app = FastAPI(
    title="LabelGuard AI — Packaging Compliance Inspector",
    version="1.0.0",
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _error_response(
    status_code: int,
    code: str,
    detail: str,
    extra: dict | None = None,
) -> JSONResponse:
    body: dict = {
        "detail": detail,
        "code": code,
        "request_id": request_id_var.get(),
    }
    if extra:
        body.update(extra)
    return JSONResponse(status_code=status_code, content=body)


@app.middleware("http")
async def request_logging_middleware(request: Request, call_next) -> Response:
    req_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:8]
    token = request_id_var.set(req_id)
    t0 = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception as exc:
        duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        logger.exception(
            "unhandled_exception",
            extra={
                "method": request.method,
                "path": request.url.path,
                "status_code": 500,
                "error_code": "INTERNAL_ERROR",
                "duration_ms": duration_ms,
                "exc_type": type(exc).__name__,
                "exc_msg": str(exc)[:250],
            },
        )
        request_id_var.reset(token)
        res = _error_response(500, "INTERNAL_ERROR", "Internal server error.")
        res.headers["X-Request-Id"] = req_id
        return res

    duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    response.headers["X-Request-Id"] = req_id
    logger.info(
        "http_request",
        extra={
            "method": request.method,
            "path": request.url.path,
            "status_code": response.status_code,
            "duration_ms": duration_ms,
        },
    )
    request_id_var.reset(token)
    return response


@app.get("/")
async def serve_index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/categories")
async def categories() -> dict:
    return {
        "rulebooks": list_rulebooks(),
        "models": AVAILABLE_MODELS,
        "default_model": PRIMARY_MODEL,
    }


@app.get("/api/quota", response_model=QuotaInfo)
async def quota(request: Request) -> QuotaInfo:
    return get_quota_info(request)


@app.post("/api/inspect", response_model=ComplianceReport)
async def inspect_endpoint(
    request: Request,
    response: Response,
    file: UploadFile = File(...),
    standard: str = Form("fssai"),
    category: str = Form("food"),
    model: str = Form(""),
) -> ComplianceReport | JSONResponse:
    selected_model = model.strip() or PRIMARY_MODEL
    if selected_model not in ALLOWED_MODEL_IDS:
        return _error_response(400, "BAD_REQUEST", f"Unsupported model '{selected_model}'.")

    quota_info = get_quota_info(request)
    try:
        api_key, auth_mode = resolve_api_key(request)
    except QuotaExceededError as exc:
        logger.info("quota_exceeded", extra={"status_code": 402, "error_code": "QUOTA_EXCEEDED"})
        return _error_response(
            402,
            "QUOTA_EXCEEDED",
            str(exc),
            extra={"quota": exc.quota.model_dump()},
        )
    except ValueError as exc:
        logger.warning("api_key_missing", extra={"status_code": 400, "error_code": "BAD_REQUEST"})
        return _error_response(400, "BAD_REQUEST", str(exc))

    image_bytes = await file.read()
    try:
        report, consumed = inspect_label(
            image_bytes=image_bytes,
            standard_code=standard.strip().lower(),
            category_code=category.strip().lower(),
            api_key=api_key,
            auth_mode=auth_mode,
            quota_info=quota_info,
            model=selected_model,
        )
    except ImageValidationError as exc:
        logger.warning(
            "image_validation_failed",
            extra={"status_code": exc.status_code, "error_code": "IMAGE_VALIDATION_ERROR", "exc_msg": str(exc)[:200]},
        )
        return _error_response(exc.status_code, "IMAGE_VALIDATION_ERROR", str(exc))
    except UpstreamQuotaError as exc:
        if auth_mode == "free_tier":
            logger.warning(
                "server_quota_exhausted",
                extra={"status_code": 429, "error_code": "SERVER_QUOTA_EXHAUSTED", "auth_mode": auth_mode},
            )
            return _error_response(
                429,
                "SERVER_QUOTA_EXHAUSTED",
                "Server free-tier token limit reached. Enter your own free Gemini API key to continue.",
            )
        logger.warning(
            "byok_rate_limited",
            extra={"status_code": 429, "error_code": "BYOK_RATE_LIMITED", "auth_mode": auth_mode},
        )
        return _error_response(
            429,
            "BYOK_RATE_LIMITED",
            "Your Gemini API key hit its rate or token limit. Wait a minute or switch keys.",
        )
    except InvalidApiKeyError:
        logger.warning(
            "invalid_api_key",
            extra={"status_code": 401, "error_code": "INVALID_API_KEY", "auth_mode": auth_mode},
        )
        return _error_response(
            401,
            "INVALID_API_KEY",
            "Invalid or unauthorized Gemini API key. Check your key and try again.",
        )
    except ContentBlockedError as exc:
        logger.warning(
            "content_blocked",
            extra={"status_code": 422, "error_code": "CONTENT_BLOCKED", "exc_msg": str(exc)[:200]},
        )
        return _error_response(422, "CONTENT_BLOCKED", str(exc))
    except ModelOutputError as exc:
        logger.error(
            "model_output_error",
            extra={"status_code": 502, "error_code": "MODEL_OUTPUT_ERROR", "exc_msg": str(exc)[:200]},
        )
        return _error_response(
            502,
            "MODEL_OUTPUT_ERROR",
            "AI returned an incomplete response. Please click Inspect Label again.",
        )
    except UpstreamBusyError as exc:
        logger.warning(
            "upstream_busy",
            extra={"status_code": 503, "error_code": "UPSTREAM_BUSY", "exc_msg": str(exc)[:200]},
        )
        return _error_response(503, "UPSTREAM_BUSY", str(exc))
    except ValueError as exc:
        logger.warning(
            "bad_request",
            extra={"status_code": 400, "error_code": "BAD_REQUEST", "exc_msg": str(exc)[:200]},
        )
        return _error_response(400, "BAD_REQUEST", str(exc))
    except Exception as exc:
        logger.exception(
            "inspection_failed",
            extra={
                "status_code": 502,
                "error_code": "INSPECTION_FAILED",
                "exc_type": type(exc).__name__,
                "exc_msg": str(exc)[:250],
            },
        )
        return _error_response(
            502,
            "INSPECTION_FAILED",
            "Inspection failed unexpectedly. Please try again.",
        )

    if consumed:
        report.quota = consume_free_try(request, response)

    return report


@app.post("/api/rules/refresh")
async def refresh_rules(
    request: Request,
    standard: str = Form("fssai"),
    category: str = Form("food"),
) -> dict:
    api_key = request.headers.get("X-Gemini-Api-Key", "").strip() or GEMINI_API_KEY or None
    try:
        rulebook, source = get_active_rulebook(
            standard.strip().lower(),
            category.strip().lower(),
            api_key=api_key,
            force_refresh=True,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "standard": rulebook["standard"],
        "category": rulebook["category"],
        "source": source,
        "last_checked": rulebook.get("last_checked", ""),
        "content_sha256": compute_rulebook_sha256(rulebook),
        "essentials_count": len(rulebook.get("essentials", [])),
        "upcoming_count": len(rulebook.get("upcoming", [])),
    }
