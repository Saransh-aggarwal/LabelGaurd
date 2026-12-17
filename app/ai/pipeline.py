import time

from app.ai.cache import get_cached_result, make_cache_key, set_cached_result
from app.ai.client import LLMComplianceOutput, call_gemini_inspector
from app.ai.context import build_system_instruction, build_user_prompt
from app.ai.rule_store import compute_rulebook_sha256, get_active_rulebook
from app.config import ESCALATION_MODEL, PRIMARY_MODEL, estimate_cost_usd
from app.cv.detectors import CVAnalysis, box_edge_density, run_cv_pipeline
from app.logging_utils import get_logger
from app.schemas import (
    BBox,
    ComplianceReport,
    DetectedElement,
    GuardrailStatus,
    MissingElement,
    QuotaInfo,
    Telemetry,
)

logger = get_logger("ai.pipeline")


def _clamp_bbox(x1: int, y1: int, x2: int, y2: int) -> BBox:
    cx1 = max(0, min(999, int(x1)))
    cy1 = max(0, min(999, int(y1)))
    cx2 = max(cx1 + 1, min(1000, int(x2)))
    cy2 = max(cy1 + 1, min(1000, int(y2)))
    return BBox(x1=cx1, y1=cy1, x2=cx2, y2=cy2)


def _needs_escalation(parsed: LLMComplianceOutput, cv: CVAnalysis, rulebook: dict) -> str | None:
    if not parsed.is_packaging_label:
        return None
    if PRIMARY_MODEL == ESCALATION_MODEL and PRIMARY_MODEL.startswith("gemma-"):
        return None
    essential_keys = {r["key"] for r in rulebook.get("essentials", [])}
    low_conf = [
        d for d in parsed.detected
        if d.rule_key in essential_keys and (d.status == "needs_review" or d.confidence < 0.65)
    ]
    if low_conf:
        return f"low-confidence critical items ({', '.join(d.rule_key for d in low_conf[:3])})"

    if cv.has_packaging_signals and len(parsed.detected) == 0:
        return "OpenCV proposed packaging regions but primary pass detected 0 items"
    return None


_ABSENT_EXACT = {"none", "n/a", "na", "null", "missing", "absent", "unknown", "-"}
_ABSENT_SUBSTRINGS = (
    "not found",
    "not visible",
    "not clearly visible",
    "not detected",
    "not present",
    "not shown",
    "is missing",
    "missing from",
    "no symbol",
    "absent",
)


def _is_absent_claim(value: str, note: str) -> bool:
    v_low = value.strip().lower()
    n_low = note.strip().lower()
    if v_low in _ABSENT_EXACT:
        return True
    return any(tok in v_low or tok in n_low for tok in _ABSENT_SUBSTRINGS)


def apply_grounding_and_reconcile(
    *,
    parsed: LLMComplianceOutput,
    cv: CVAnalysis,
    rulebook: dict,
    model_source: str,
) -> tuple[list[DetectedElement], list[MissingElement], int, int, int]:
    """Deterministic post-LLM grounding guard + Set-of-Mark OpenCV box snapping."""
    essentials = rulebook.get("essentials", [])
    upcoming = rulebook.get("upcoming", [])
    recommended = rulebook.get("recommended", [])
    rule_lookup = {r["key"]: r for r in essentials + upcoming + recommended}
    essential_keys = {r["key"] for r in essentials}
    region_map = {r.id: r for r in cv.regions}

    detected: list[DetectedElement] = []
    seen_keys: set[str] = set()
    grounding_downgrades = 0

    for idx, item in enumerate(parsed.detected):
        if item.rule_key not in rule_lookup:
            continue

        value = item.value.strip()
        note = item.note.strip()
        if _is_absent_claim(value, note):
            continue

        rid = (item.region_id or "").strip().upper()
        if rid in region_map:
            bbox = _clamp_bbox(*region_map[rid].bbox)
            source = "hybrid"
            som_note = f"Grounded to OpenCV {rid} ({region_map[rid].kind})"
        else:
            if item.x2 <= item.x1 or item.y2 <= item.y1:
                continue
            bbox = _clamp_bbox(item.x1, item.y1, item.x2, item.y2)
            bw = bbox.x2 - bbox.x1
            bh = bbox.y2 - bbox.y1
            if bw < 12 or bh < 12 or (bw * bh) < 200:
                continue
            if box_edge_density(cv, (bbox.x1, bbox.y1, bbox.x2, bbox.y2)) < 0.008:
                continue
            source = model_source
            som_note = ""

        status = item.status

        # Grounding guard: present items must have non-empty evidence & non-degenerate box
        box_area = (bbox.x2 - bbox.x1) * (bbox.y2 - bbox.y1)
        if status == "present" and (not value or box_area < 20):
            status = "needs_review"
            note = (note + " [Grounding guard: insufficient evidence/box]").strip()
            grounding_downgrades += 1

        if som_note:
            note = (note + f" | {som_note}").strip(" |")

        if status in ("present", "warning"):
            seen_keys.add(item.rule_key)
        detected.append(
            DetectedElement(
                id=f"det_{idx + 1}",
                rule_key=item.rule_key,
                label=rule_lookup[item.rule_key]["label"],
                status=status,
                value=value or "Detected",
                confidence=round(float(item.confidence), 2),
                source=source,  # type: ignore[arg-type]
                bbox=bbox,
                note=note,
            )
        )

    missing: list[MissingElement] = []
    for r in essentials:
        if r["key"] not in seen_keys:
            missing.append(
                MissingElement(
                    rule_key=r["key"],
                    label=r["label"],
                    severity="critical",
                    reason=r["reason"],
                    fix_guidance=r["fix_guidance"],
                )
            )
    for r in upcoming:
        if r["key"] not in seen_keys:
            missing.append(
                MissingElement(
                    rule_key=r["key"],
                    label=r["label"],
                    severity="upcoming",
                    reason=r["reason"],
                    fix_guidance=r["fix_guidance"],
                    effective_date=r.get("effective_date", ""),
                    source_url=r.get("source_url", ""),
                )
            )
    for r in recommended:
        if r["key"] not in seen_keys:
            missing.append(
                MissingElement(
                    rule_key=r["key"],
                    label=r["label"],
                    severity="recommended",
                    reason=r["reason"],
                    fix_guidance=r["fix_guidance"],
                )
            )

    essentials_found = len(
        {d.rule_key for d in detected if d.rule_key in essential_keys and d.status in ("present", "warning")}
    )
    essentials_total = len(essentials)
    return detected, missing, essentials_found, essentials_total, grounding_downgrades


def inspect_label(
    *,
    image_bytes: bytes,
    standard_code: str,
    category_code: str,
    api_key: str | None,
    auth_mode: str,
    quota_info: QuotaInfo,
    model: str | None = None,
) -> tuple[ComplianceReport, bool]:
    """
    Execute full Set-of-Mark OpenCV + Gemini compliance pipeline.
    Returns (ComplianceReport, consumed_free_try: bool).
    """
    t_total = time.perf_counter()
    selected_model = (model or PRIMARY_MODEL).strip()
    rulebook, rulebook_source = get_active_rulebook(
        standard_code,
        category_code,
        api_key=api_key,
        allow_network_refresh=False,
    )
    rulebook_sha = compute_rulebook_sha256(rulebook)
    cv = run_cv_pipeline(image_bytes)

    # Check SHA-256 response cache before spending LLM tokens
    cache_key = make_cache_key(
        cv.jpeg_bytes, standard_code, category_code, rulebook_sha, model=selected_model
    )
    cached = get_cached_result(cache_key)
    if cached is not None:
        cached["quota"] = quota_info.model_dump()
        cached["telemetry"]["cache_hit"] = True
        cached["telemetry"]["auth_mode"] = "cache"
        cached["telemetry"]["total_ms"] = round((time.perf_counter() - t_total) * 1000.0, 2)
        return ComplianceReport.model_validate(cached), False

    if not api_key:
        raise ValueError("API key is required when result is not cached.")

    system_instruction = build_system_instruction(rulebook)
    user_prompt = build_user_prompt(cv)

    t_llm = time.perf_counter()
    primary = call_gemini_inspector(
        api_key=api_key,
        model=selected_model,
        system_instruction=system_instruction,
        user_prompt=user_prompt,
        jpeg_bytes=cv.som_jpeg_bytes,
        resolution="medium",
    )

    total_in = primary.input_tokens
    total_cached = primary.cached_tokens
    total_out = primary.output_tokens
    model_used = primary.model_used or selected_model
    model_source = "gemini_lite"
    escalated = False
    final_parsed = primary.parsed

    esc_reason = None if model else _needs_escalation(primary.parsed, cv, rulebook)
    if esc_reason:
        escalated = True
        esc_prompt = build_user_prompt(cv, escalation_reason=esc_reason)
        esc_res = call_gemini_inspector(
            api_key=api_key,
            model=ESCALATION_MODEL,
            system_instruction=system_instruction,
            user_prompt=esc_prompt,
            jpeg_bytes=cv.som_jpeg_bytes,
            resolution="high",
        )
        total_in += esc_res.input_tokens
        total_cached += esc_res.cached_tokens
        total_out += esc_res.output_tokens
        model_used = esc_res.model_used or ESCALATION_MODEL
        model_source = "gemini_vision"
        final_parsed = esc_res.parsed

    llm_ms = round((time.perf_counter() - t_llm) * 1000.0, 2)

    is_label = final_parsed.is_packaging_label and cv.has_packaging_signals
    detected, missing, ess_found, ess_total, downgrades = apply_grounding_and_reconcile(
        parsed=final_parsed,
        cv=cv,
        rulebook=rulebook,
        model_source=model_source,
    )
    score_pct = min(100, int(round((ess_found / ess_total) * 100))) if ess_total > 0 else 0
    cost_usd = estimate_cost_usd(model_used, total_in, total_cached, total_out)

    total_ms = round((time.perf_counter() - t_total) * 1000.0, 2)
    logger.info(
        "inspection_complete",
        extra={
            "model": model_used,
            "cv_ms": cv.cv_ms,
            "llm_ms": llm_ms,
            "total_ms": total_ms,
            "tokens_in": total_in,
            "tokens_out": total_out,
            "cache_hit": False,
            "score_pct": score_pct,
            "auth_mode": auth_mode,
        },
    )
    report = ComplianceReport(
        standard=rulebook["standard"],
        category=rulebook["category"],
        score_pct=score_pct,
        essentials_found=ess_found,
        essentials_total=ess_total,
        summary=final_parsed.summary,
        detected=detected,
        missing=missing,
        guardrails=GuardrailStatus(
            mime_ok=True,
            blur_score=cv.blur_score,
            is_blurry=cv.is_blurry,
            is_packaging_label=is_label,
            injection_sanitized=True,
            grounding_downgrades=downgrades,
        ),
        telemetry=Telemetry(
            cv_ms=cv.cv_ms,
            llm_ms=llm_ms,
            total_ms=total_ms,
            model_used=model_used,
            escalated=escalated,
            cache_hit=False,
            input_tokens=total_in,
            cached_tokens=total_cached,
            output_tokens=total_out,
            estimated_cost_usd=cost_usd,
            auth_mode=auth_mode,  # type: ignore[arg-type]
            som_regions_count=len(cv.regions),
            rulebook_source=rulebook_source,
        ),
        quota=quota_info,
        image_width=cv.width,
        image_height=cv.height,
    )
    cache_payload = report.model_dump()
    cache_payload["quota"] = QuotaInfo(
        limit=0,
        used=0,
        remaining=0,
        requires_byok=False,
        server_key_configured=False,
    ).model_dump()
    set_cached_result(cache_key, cache_payload)
    consumed = auth_mode == "free_tier"
    return report, consumed
