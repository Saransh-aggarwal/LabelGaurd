import hmac
import re
import time
import urllib.parse
import uuid

from fastapi import FastAPI, File, Form, Request, Response, UploadFile
from fastapi.concurrency import run_in_threadpool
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
    acquire_free_tier_slot,
    consume_free_try,
    extract_byok_key,
    get_quota_info,
    release_free_tier_slot,
    resolve_api_key,
)
from app.ai.rule_store import (
    compute_rulebook_sha256,
    get_active_rulebook,
    get_allowed_rulebook_pairs,
)
from app.config import (
    ALLOWED_MODEL_IDS,
    AVAILABLE_MODELS,
    ENABLE_API_DOCS,
    GEMINI_API_KEY,
    IS_VERCEL,
    MAX_IMAGE_BYTES,
    PRIMARY_MODEL,
    RULES_REFRESH_TOKEN,
    STATIC_DIR,
)
from app.cv.guards import ImageValidationError
from app.logging_utils import get_logger, request_id_var
from app.schemas import ComplianceReport, QuotaInfo

logger = get_logger("main")

_REQ_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_CSP_HEADER = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self' 'unsafe-inline'; "
    "img-src 'self' blob: data:; "
    "connect-src 'self'; "
    "font-src 'self'; "
    "object-src 'none'; "
    "base-uri 'self'; "
    "frame-ancestors 'none'; "
    "form-action 'self'"
)

app = FastAPI(
    title="LabelGuard AI — Packaging Compliance Inspector",
    version="1.0.0",
    docs_url="/docs" if ENABLE_API_DOCS else None,
    redoc_url="/redoc" if ENABLE_API_DOCS else None,
    openapi_url="/openapi.json" if ENABLE_API_DOCS else None,
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _apply_security_headers(request: Request, response: Response) -> None:
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
    response.headers["Cross-Origin-Opener-Policy"] = "same-origin"
    response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
    response.headers["Content-Security-Policy"] = _CSP_HEADER
    if (
        IS_VERCEL
        or request.url.scheme == "https"
        or request.headers.get("x-forwarded-proto") == "https"
    ):
        response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
    if request.url.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"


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


async def _read_upload_bounded(file: UploadFile, max_bytes: int) -> bytes:
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await file.read(65_536)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise ImageValidationError(
                f"Image exceeds {max_bytes / 1_000_000:.1f} MB upload limit.",
                status_code=413,
            )
        chunks.append(chunk)
    return b"".join(chunks)


@app.middleware("http")
async def request_logging_middleware(request: Request, call_next) -> Response:
    raw_req_id = (request.headers.get("x-request-id") or "").strip()
    req_id = raw_req_id if _REQ_ID_RE.fullmatch(raw_req_id) else uuid.uuid4().hex[:12]
    token = request_id_var.set(req_id)
    t0 = time.perf_counter()

    if request.method in ("POST", "PUT", "PATCH", "DELETE"):
        origin = request.headers.get("origin", "").strip()
        if origin:
            origin_netloc = urllib.parse.urlparse(origin).netloc.lower()
            expected_host = (
                (request.headers.get("x-forwarded-host") or request.headers.get("host") or "")
                .split(",")[0]
                .strip()
                .lower()
            )
            if not origin_netloc or origin_netloc != expected_host:
                res = _error_response(403, "FORBIDDEN_ORIGIN", "Cross-origin request rejected.")
                res.headers["X-Request-Id"] = req_id
                _apply_security_headers(request, res)
                request_id_var.reset(token)
                return res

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
        res = _error_response(500, "INTERNAL_ERROR", "Internal server error.")
        res.headers["X-Request-Id"] = req_id
        _apply_security_headers(request, res)
        request_id_var.reset(token)
        return res

    duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    response.headers["X-Request-Id"] = req_id
    _apply_security_headers(request, response)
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

    std = standard.strip().lower()
    cat = category.strip().lower()
    if (std, cat) not in get_allowed_rulebook_pairs():
        return _error_response(400, "BAD_REQUEST", "Unsupported standard or category.")

    content_length = request.headers.get("content-length", "").strip()
    if content_length.isdigit() and int(content_length) > MAX_IMAGE_BYTES + 262_144:
        return _error_response(
            413,
            "IMAGE_VALIDATION_ERROR",
            f"Image exceeds {MAX_IMAGE_BYTES / 1_000_000:.1f} MB upload limit.",
        )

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

    slot_ip: str | None = None
    try:
        if auth_mode == "free_tier":
            try:
                slot_ip = acquire_free_tier_slot(request)
            except QuotaExceededError as exc:
                logger.info("quota_exceeded", extra={"status_code": 402, "error_code": "QUOTA_EXCEEDED"})
                return _error_response(
                    402,
                    "QUOTA_EXCEEDED",
                    str(exc),
                    extra={"quota": exc.quota.model_dump()},
                )

        try:
            image_bytes = await _read_upload_bounded(file, MAX_IMAGE_BYTES)
            report, consumed = await run_in_threadpool(
                inspect_label,
                image_bytes=image_bytes,
                standard_code=std,
                category_code=cat,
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
        except UpstreamQuotaError:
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
    finally:
        if slot_ip is not None:
            release_free_tier_slot(slot_ip)


@app.post("/api/rules/refresh", response_model=None)
async def refresh_rules(
    request: Request,
    standard: str = Form("fssai"),
    category: str = Form("food"),
) -> dict | JSONResponse:
    std = standard.strip().lower()
    cat = category.strip().lower()
    if (std, cat) not in get_allowed_rulebook_pairs():
        return _error_response(400, "BAD_REQUEST", "Unsupported standard or category.")

    provided_token = request.headers.get("x-refresh-token", "").strip()
    if not provided_token:
        auth_hdr = request.headers.get("authorization", "").strip()
        if auth_hdr.lower().startswith("bearer "):
            provided_token = auth_hdr[7:].strip()

    has_admin_token = bool(
        RULES_REFRESH_TOKEN
        and provided_token
        and hmac.compare_digest(provided_token, RULES_REFRESH_TOKEN)
    )
    try:
        byok_key = extract_byok_key(request)
    except ValueError as exc:
        return _error_response(400, "BAD_REQUEST", str(exc))

    if not has_admin_token and not byok_key:
        return _error_response(
            401,
            "UNAUTHORIZED",
            "Authentication required to refresh rulebooks.",
        )

    api_key = byok_key or (GEMINI_API_KEY if has_admin_token else None)
    try:
        rulebook, source = await run_in_threadpool(
            get_active_rulebook,
            std,
            cat,
            api_key=api_key,
            force_refresh=True,
        )
    except ValueError as exc:
        return _error_response(400, "BAD_REQUEST", str(exc))

    return {
        "standard": rulebook["standard"],
        "category": rulebook["category"],
        "source": source,
        "last_checked": rulebook.get("last_checked", ""),
        "content_sha256": compute_rulebook_sha256(rulebook),
        "essentials_count": len(rulebook.get("essentials", [])),
        "upcoming_count": len(rulebook.get("upcoming", [])),
    }
