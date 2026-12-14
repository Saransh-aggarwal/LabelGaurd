from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.ai.client import UpstreamBusyError
from app.ai.context import list_rulebooks
from app.ai.pipeline import inspect_label
from app.ai.quota import (
    QuotaExceededError,
    consume_free_try,
    get_quota_info,
    resolve_api_key,
)
from app.ai.rule_store import compute_rulebook_sha256, get_active_rulebook
from app.config import GEMINI_API_KEY, STATIC_DIR
from app.cv.guards import ImageValidationError
from app.schemas import ComplianceReport, QuotaInfo

app = FastAPI(
    title="LabelGuard AI — Packaging Compliance Inspector",
    version="1.0.0",
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
async def serve_index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/categories")
async def categories() -> dict[str, list[dict]]:
    return {"rulebooks": list_rulebooks()}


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
) -> ComplianceReport | JSONResponse:
    quota_info = get_quota_info(request)
    try:
        api_key, auth_mode = resolve_api_key(request)
    except QuotaExceededError as exc:
        return JSONResponse(
            status_code=402,
            content={
                "detail": str(exc),
                "code": "QUOTA_EXCEEDED",
                "quota": exc.quota.model_dump(),
            },
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    image_bytes = await file.read()
    try:
        report, consumed = inspect_label(
            image_bytes=image_bytes,
            standard_code=standard.strip().lower(),
            category_code=category.strip().lower(),
            api_key=api_key,
            auth_mode=auth_mode,
            quota_info=quota_info,
        )
    except ImageValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    except UpstreamBusyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Inspection failed: {exc}") from exc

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
