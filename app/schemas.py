from typing import Literal
from pydantic import BaseModel, Field


class BBox(BaseModel):
    x1: int = Field(ge=0, le=1000)
    y1: int = Field(ge=0, le=1000)
    x2: int = Field(ge=0, le=1000)
    y2: int = Field(ge=0, le=1000)


class DetectedElement(BaseModel):
    id: str
    rule_key: str
    label: str
    status: Literal["present", "warning", "needs_review"]
    value: str
    confidence: float = Field(ge=0.0, le=1.0)
    source: Literal["opencv", "gemini_lite", "gemini_vision", "hybrid"]
    bbox: BBox
    note: str = ""


class MissingElement(BaseModel):
    rule_key: str
    label: str
    severity: Literal["critical", "upcoming", "recommended"]
    reason: str
    fix_guidance: str
    effective_date: str = ""
    source_url: str = ""


class GuardrailStatus(BaseModel):
    mime_ok: bool
    blur_score: float
    is_blurry: bool
    is_packaging_label: bool
    injection_sanitized: bool
    grounding_downgrades: int


class Telemetry(BaseModel):
    cv_ms: float
    llm_ms: float
    total_ms: float
    model_used: str
    escalated: bool
    cache_hit: bool
    input_tokens: int
    cached_tokens: int
    output_tokens: int
    estimated_cost_usd: float
    auth_mode: Literal["free_tier", "byok", "cache"]
    som_regions_count: int = 0
    rulebook_source: str = "bundled"


class QuotaInfo(BaseModel):
    limit: int
    used: int
    remaining: int
    requires_byok: bool
    server_key_configured: bool


class ComplianceReport(BaseModel):
    standard: str
    category: str
    score_pct: int = Field(ge=0, le=100)
    essentials_found: int
    essentials_total: int
    summary: str
    detected: list[DetectedElement]
    missing: list[MissingElement]
    guardrails: GuardrailStatus
    telemetry: Telemetry
    quota: QuotaInfo
    image_width: int
    image_height: int
