import base64
import json
import time
from dataclasses import dataclass
from typing import Literal
from google import genai
from pydantic import BaseModel, Field

from app.config import LLM_TIMEOUT_MS


class UpstreamBusyError(RuntimeError):
    """Raised when the upstream model API returns 503 / timeout after retry."""


class LLMDetectedItem(BaseModel):
    rule_key: str
    region_id: str = ""
    status: Literal["present", "warning", "needs_review"]
    value: str
    confidence: float = Field(ge=0.0, le=1.0)
    x1: int
    y1: int
    x2: int
    y2: int
    note: str = ""


class LLMComplianceOutput(BaseModel):
    is_packaging_label: bool
    summary: str
    detected: list[LLMDetectedItem]
    missing_keys: list[str]


# Explicit flat JSON schema compatible with Gemini Interactions TextResponseFormat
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
                "required": ["rule_key", "region_id", "status", "value", "confidence", "x1", "y1", "x2", "y2"],
            },
        },
        "missing_keys": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["is_packaging_label", "summary", "detected", "missing_keys"],
}


@dataclass
class GeminiCallResult:
    parsed: LLMComplianceOutput
    input_tokens: int
    cached_tokens: int
    output_tokens: int


def _is_transient_overload(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(tok in msg for tok in ("503", "service unavailable", "overloaded", "timed out", "timeout"))


def call_gemini_inspector(
    *,
    api_key: str,
    model: str,
    system_instruction: str,
    user_prompt: str,
    jpeg_bytes: bytes,
    resolution: str = "medium",
) -> GeminiCallResult:
    """Invoke Gemini Interactions API with structured JSON output, timeout, and 503 retry."""
    client = genai.Client(api_key=api_key, http_options={"timeout": LLM_TIMEOUT_MS})
    b64_image = base64.b64encode(jpeg_bytes).decode("ascii")

    image_part: dict = {
        "type": "image",
        "data": b64_image,
        "mime_type": "image/jpeg",
    }
    if not model.startswith("gemma-"):
        image_part["resolution"] = resolution

    attempts = [model]
    if model == "gemma-4-26b-a4b-it":
        attempts.append("gemma-4-31b-it")
    else:
        attempts.append(model)

    interaction = None
    last_exc: Exception | None = None
    for idx, attempt_model in enumerate(attempts):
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
                generation_config={
                    "max_output_tokens": 3000,
                    "temperature": 0.1,
                },
                store=False,
            )
            break
        except Exception as exc:
            last_exc = exc
            if idx == 0 and _is_transient_overload(exc):
                time.sleep(1.5)
                continue
            if _is_transient_overload(exc):
                raise UpstreamBusyError(
                    "AI model is temporarily overloaded. Please retry in a few seconds."
                ) from exc
            raise

    if interaction is None:
        raise UpstreamBusyError("AI model is temporarily overloaded.") from last_exc

    raw_text = (interaction.output_text or "").strip()
    if not raw_text:
        raise RuntimeError("Model returned an empty response.")
    if raw_text.startswith("```"):
        raw_text = raw_text.strip("`").removeprefix("json").strip()

    parsed = LLMComplianceOutput.model_validate(json.loads(raw_text))
    usage = getattr(interaction, "usage", None)
    input_tokens = int(getattr(usage, "total_input_tokens", 0) or 0)
    cached_tokens = int(getattr(usage, "total_cached_tokens", 0) or 0)
    output_tokens = int(getattr(usage, "total_output_tokens", 0) or 0)

    return GeminiCallResult(
        parsed=parsed,
        input_tokens=input_tokens,
        cached_tokens=cached_tokens,
        output_tokens=output_tokens,
    )
