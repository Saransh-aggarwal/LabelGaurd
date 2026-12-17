import base64
import hashlib
import json
import time
from dataclasses import dataclass
from typing import Any, Literal
from google import genai
from pydantic import BaseModel, Field, ValidationError

from app.config import LLM_TIMEOUT_MS, LLM_TOTAL_BUDGET_SEC
from app.logging_utils import get_logger

logger = get_logger("ai.client")

_CLIENT_CACHE: dict[tuple[str, int], genai.Client] = {}


class UpstreamBusyError(RuntimeError):
    """Raised when the upstream model API returns 503 / timeout after retry."""


class UpstreamQuotaError(RuntimeError):
    """Raised when the upstream API returns 429 / RESOURCE_EXHAUSTED."""


class InvalidApiKeyError(RuntimeError):
    """Raised when the upstream API rejects the API key (401 / 403 / API_KEY_INVALID)."""


class ContentBlockedError(RuntimeError):
    """Raised when the upstream model blocks the request due to recitation or safety."""


class ModelOutputError(RuntimeError):
    """Raised when the model returns empty, truncated, or unparseable JSON."""


class LLMDetectedItem(BaseModel):
    rule_key: str
    region_id: str = ""
    status: Literal["present", "warning", "needs_review"]
    value: str
    confidence: float = Field(ge=0.0, le=1.0)
    x1: int = 0
    y1: int = 0
    x2: int = 0
    y2: int = 0
    note: str = ""


class LLMComplianceOutput(BaseModel):
    is_packaging_label: bool
    summary: str
    detected: list[LLMDetectedItem]
    missing_keys: list[str] = Field(default_factory=list)


# Slim JSON schema compatible with Gemini Interactions TextResponseFormat
COMPLIANCE_JSON_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "is_packaging_label": {"type": "boolean"},
        "summary": {"type": "string"},
        "detected": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "rule_key": {"type": "string"},
                    "region_id": {"type": "string"},
                    "status": {"type": "string", "enum": ["present", "warning", "needs_review"]},
                    "value": {"type": "string"},
                    "confidence": {"type": "number"},
                    "x1": {"type": "integer"},
                    "y1": {"type": "integer"},
                    "x2": {"type": "integer"},
                    "y2": {"type": "integer"},
                    "note": {"type": "string"},
                },
                "required": ["rule_key", "region_id", "status", "value", "confidence"],
            },
        },
    },
    "required": ["is_packaging_label", "summary", "detected"],
}


@dataclass
class GeminiCallResult:
    parsed: LLMComplianceOutput
    input_tokens: int
    cached_tokens: int
    output_tokens: int
    model_used: str = ""


def _thinking_level_for_model(model: str) -> str | None:
    if (
        model.startswith("gemma-4-")
        or model in ("gemini-3.5-flash-lite", "gemini-3.1-flash-lite")
        or (model.startswith("gemini-3") and "flash" in model)
    ):
        return "minimal"
    if model.startswith("gemini-4-"):
        return "low"
    return None


def _get_client(api_key: str, timeout_ms: int = LLM_TIMEOUT_MS) -> genai.Client:
    key_hash = hashlib.sha256(api_key.encode("utf-8")).hexdigest()
    cache_key = (key_hash, timeout_ms)
    client = _CLIENT_CACHE.get(cache_key)
    if client is None:
        if len(_CLIENT_CACHE) >= 16:
            _CLIENT_CACHE.clear()
        client = genai.Client(
            api_key=api_key,
            http_options={
                "timeout": timeout_ms,
                "retry_options": {"attempts": 1},
            },
        )
        _CLIENT_CACHE[cache_key] = client
    return client


def _is_transient_overload(exc: Exception) -> bool:
    if isinstance(exc, TimeoutError):
        return True
    name = type(exc).__name__.lower()
    if any(
        tok in name
        for tok in ("timeout", "apiconnectionerror", "internalservererror", "connecterror", "readerror")
    ):
        return True
    status_code = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if status_code in (500, 502, 503, 504):
        return True
    msg = str(exc).lower()
    return any(
        tok in msg
        for tok in ("503", "504", "service unavailable", "unavailable", "overloaded", "timed out", "timeout", "deadline")
    )


def _classify_sdk_error(exc: Exception) -> Exception:
    name = type(exc).__name__.lower()
    status_code = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    msg = str(exc).lower()

    if "ratelimit" in name or status_code == 429 or "resource_exhausted" in msg or "429" in msg or "quota" in msg:
        return UpstreamQuotaError("Upstream Gemini API quota or rate limit exceeded.")
    if (
        "authentication" in name
        or "permissiondenied" in name
        or status_code in (401, 403)
        or "api_key_invalid" in msg
        or "api key not valid" in msg
        or "invalid api key" in msg
        or "permission denied" in msg
        or "unauthorized" in msg
    ):
        return InvalidApiKeyError("Invalid or unauthorized Gemini API key.")
    if "recitation" in msg:
        return ContentBlockedError(
            "Model blocked output due to verbatim text recitation. Try a clearer crop or different angle."
        )
    if "safety" in msg or "blocked" in msg:
        return ContentBlockedError("Model safety filter blocked this image.")
    if _is_transient_overload(exc):
        return UpstreamBusyError("AI model is temporarily overloaded. Please retry in a few seconds.")
    return exc


def extract_first_json_object(raw_text: str) -> dict[str, Any]:
    """Extract the first balanced JSON object even if model emits markdown fences or trailing text."""
    text = (raw_text or "").strip()
    if not text:
        raise ModelOutputError("Model returned an empty response.")
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()

    start = text.find("{")
    if start == -1:
        raise ModelOutputError("Model response did not contain a JSON object.")

    try:
        obj, _ = json.JSONDecoder().raw_decode(text, start)
    except json.JSONDecodeError as exc:
        raise ModelOutputError(f"Model returned malformed JSON: {exc.msg}") from exc

    if not isinstance(obj, dict):
        raise ModelOutputError("Model JSON root must be an object.")
    return obj


def _coerce_int(val: Any, default: int = 0) -> int:
    if val is None or isinstance(val, bool):
        return default
    try:
        return int(round(float(val)))
    except (TypeError, ValueError):
        return default


def _sanitize_llm_payload(raw: dict[str, Any]) -> dict[str, Any]:
    """Normalize minor model output drift (nulls, float coords, percent confidences) before Pydantic."""
    is_pkg = raw.get("is_packaging_label")
    if not isinstance(is_pkg, bool):
        is_pkg = True

    summary = raw.get("summary")
    summary_str = str(summary).strip() if summary is not None else ""

    missing_raw = raw.get("missing_keys")
    missing_keys = [str(k) for k in missing_raw if isinstance(k, str)] if isinstance(missing_raw, list) else []

    cleaned_detected: list[dict[str, Any]] = []
    detected_raw = raw.get("detected")
    if isinstance(detected_raw, list):
        for item in detected_raw:
            if not isinstance(item, dict):
                continue
            rule_key = str(item.get("rule_key") or "").strip()
            if not rule_key:
                continue

            status = str(item.get("status") or "needs_review").strip().lower()
            if status not in ("present", "warning", "needs_review"):
                status = "needs_review"

            raw_conf = item.get("confidence", 0.7)
            try:
                conf = float(raw_conf)
            except (TypeError, ValueError):
                conf = 0.7
            if 1.0 < conf <= 100.0:
                conf = conf / 100.0
            conf = max(0.0, min(1.0, conf))

            cleaned_detected.append(
                {
                    "rule_key": rule_key,
                    "region_id": str(item.get("region_id") or "").strip(),
                    "status": status,
                    "value": str(item.get("value") or "").strip(),
                    "confidence": conf,
                    "x1": _coerce_int(item.get("x1"), 0),
                    "y1": _coerce_int(item.get("y1"), 0),
                    "x2": _coerce_int(item.get("x2"), 0),
                    "y2": _coerce_int(item.get("y2"), 0),
                    "note": str(item.get("note") or "").strip(),
                }
            )

    return {
        "is_packaging_label": is_pkg,
        "summary": summary_str,
        "detected": cleaned_detected,
        "missing_keys": missing_keys,
    }


def call_gemini_inspector(
    *,
    api_key: str,
    model: str,
    system_instruction: str,
    user_prompt: str,
    jpeg_bytes: bytes,
    resolution: str = "medium",
) -> GeminiCallResult:
    """Invoke Gemini Interactions API with structured JSON output, timeout budget, and 503 retry."""
    client = _get_client(api_key, LLM_TIMEOUT_MS)
    b64_image = base64.b64encode(jpeg_bytes).decode("ascii")

    image_part: dict = {
        "type": "image",
        "data": b64_image,
        "mime_type": "image/jpeg",
    }
    if not model.startswith("gemma-"):
        image_part["resolution"] = resolution

    if model == "gemma-4-26b-a4b-it":
        attempts = ["gemma-4-26b-a4b-it", "gemma-4-31b-it"]
    elif model == "gemma-4-31b-it":
        attempts = ["gemma-4-31b-it", "gemma-4-26b-a4b-it"]
    else:
        attempts = [model, model]

    interaction = None
    last_exc: Exception | None = None
    used_model = model
    t_start = time.perf_counter()

    for idx, attempt_model in enumerate(attempts):
        elapsed = time.perf_counter() - t_start
        remaining = LLM_TOTAL_BUDGET_SEC - elapsed
        if idx > 0 and remaining < 10.0:
            break
        per_attempt_sec = round(min(LLM_TIMEOUT_MS / 1000.0, max(5.0, remaining)), 2)

        gen_config: dict[str, Any] = {
            "max_output_tokens": 1600,
            "temperature": 0.1,
        }
        thinking_level = _thinking_level_for_model(attempt_model)
        if thinking_level is not None:
            gen_config["thinking_level"] = thinking_level

        try:
            interaction = client.interactions.create(
                model=attempt_model,
                system_instruction=system_instruction,
                input=[
                    {"type": "text", "text": user_prompt},
                    image_part,
                ],
                response_format={
                    "type": "text",
                    "mime_type": "application/json",
                    "schema": COMPLIANCE_JSON_SCHEMA,
                },
                generation_config=gen_config,
                store=False,
                timeout=per_attempt_sec,
            )
            used_model = attempt_model
            break
        except Exception as exc:
            last_exc = exc
            elapsed = time.perf_counter() - t_start
            classified = _classify_sdk_error(exc)
            if idx == 0 and isinstance(classified, UpstreamBusyError) and (LLM_TOTAL_BUDGET_SEC - elapsed) >= 12.0:
                logger.warning(
                    "llm_retry",
                    extra={
                        "model": attempt_model,
                        "stage": "interactions.create",
                        "attempt": idx + 1,
                        "duration_ms": round(elapsed * 1000.0, 2),
                        "exc_type": type(exc).__name__,
                        "exc_msg": str(exc)[:200],
                    },
                )
                time.sleep(0.75)
                continue

            logger.error(
                "llm_call_failed",
                extra={
                    "model": attempt_model,
                    "stage": "interactions.create",
                    "attempt": idx + 1,
                    "duration_ms": round(elapsed * 1000.0, 2),
                    "exc_type": type(classified).__name__,
                    "exc_msg": str(exc)[:250],
                },
            )
            raise classified from exc

    if interaction is None:
        raise UpstreamBusyError("AI model is temporarily overloaded.") from last_exc

    raw_text = interaction.output_text or ""
    raw_obj = extract_first_json_object(raw_text)
    sanitized = _sanitize_llm_payload(raw_obj)
    try:
        parsed = LLMComplianceOutput.model_validate(sanitized)
    except ValidationError as exc:
        logger.error(
            "llm_schema_validation_failed",
            extra={
                "model": used_model,
                "stage": "model_validate",
                "exc_type": type(exc).__name__,
                "exc_msg": str(exc)[:250],
            },
        )
        raise ModelOutputError("Model output failed compliance schema validation.") from exc

    usage = getattr(interaction, "usage", None)
    input_tokens = int(getattr(usage, "total_input_tokens", 0) or 0)
    cached_tokens = int(getattr(usage, "total_cached_tokens", 0) or 0)
    output_tokens = int(getattr(usage, "total_output_tokens", 0) or 0)

    logger.info(
        "llm_call_ok",
        extra={
            "model": used_model,
            "stage": "interactions.create",
            "duration_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
            "tokens_in": input_tokens,
            "tokens_out": output_tokens,
        },
    )

    return GeminiCallResult(
        parsed=parsed,
        input_tokens=input_tokens,
        cached_tokens=cached_tokens,
        output_tokens=output_tokens,
        model_used=used_model,
    )
