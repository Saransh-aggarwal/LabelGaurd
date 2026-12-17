import hashlib
import hmac
import os
import secrets
import tempfile
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
RULES_DIR = BASE_DIR / "rules"
STATIC_DIR = BASE_DIR / "static"

_ENV_FILE = BASE_DIR.parent / ".env"
if _ENV_FILE.is_file():
    for _line in _ENV_FILE.read_text(encoding="utf-8").splitlines():
        _stripped = _line.strip()
        if not _stripped or _stripped.startswith("#") or "=" not in _stripped:
            continue
        _k, _v = _stripped.split("=", 1)
        os.environ.setdefault(_k.strip(), _v.strip().strip('"').strip("'"))

IS_VERCEL: bool = os.getenv("VERCEL", "").strip() == "1"
ENABLE_API_DOCS: bool = os.getenv("ENABLE_API_DOCS", "").strip().lower() in ("1", "true", "yes")
RULES_REFRESH_TOKEN: str = os.getenv("RULES_REFRESH_TOKEN", "").strip()

GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "").strip()
_raw_secret = os.getenv("QUOTA_SECRET", "").strip()
if _raw_secret:
    QUOTA_SECRET: str = _raw_secret
elif GEMINI_API_KEY:
    QUOTA_SECRET = hmac.new(
        GEMINI_API_KEY.encode("utf-8"),
        b"labelguard-quota-v1",
        hashlib.sha256,
    ).hexdigest()
else:
    QUOTA_SECRET = secrets.token_hex(32)

FREE_TRIES_LIMIT: int = int(os.getenv("FREE_TRIES_LIMIT", "3"))

PRIMARY_MODEL: str = os.getenv("PRIMARY_MODEL", "gemma-4-26b-a4b-it")
ESCALATION_MODEL: str = os.getenv("ESCALATION_MODEL", "gemma-4-26b-a4b-it")
LLM_TIMEOUT_MS: int = int(os.getenv("LLM_TIMEOUT_MS", "28000"))
LLM_TOTAL_BUDGET_SEC: float = float(os.getenv("LLM_TOTAL_BUDGET_SEC", "52.0"))

AVAILABLE_MODELS: list[dict[str, str]] = [
    {"id": "gemma-4-26b-a4b-it", "label": "Gemma 4 26B"},
    {"id": "gemma-4-31b-it", "label": "Gemma 4 31B"},
    {"id": "gemini-3.5-flash-lite", "label": "Gemini 3.5 Flash-Lite"},
    {"id": "gemini-3.1-flash-lite", "label": "Gemini 3.1 Flash-Lite"},
]
ALLOWED_MODEL_IDS: set[str] = {m["id"] for m in AVAILABLE_MODELS}

MAX_IMAGE_BYTES: int = 4_200_000
MAX_IMAGE_DIM: int = 768
BLUR_LAPLACIAN_THRESHOLD: float = 45.0
BLUR_HARD_REJECT_THRESHOLD: float = 15.0

CACHE_DB_PATH: str = str(Path(tempfile.gettempdir()) / "label_inspector_cache.sqlite")
CACHE_TTL_SECONDS: int = 86_400

RULEBOOK_SCHEMA_VERSION: str = "v2"
RULEBOOK_REFRESH_TTL_SECONDS: int = int(os.getenv("RULEBOOK_REFRESH_TTL_SECONDS", str(7 * 86_400)))
UPSTASH_REDIS_REST_URL: str = os.getenv("UPSTASH_REDIS_REST_URL", "").strip()
UPSTASH_REDIS_REST_TOKEN: str = os.getenv("UPSTASH_REDIS_REST_TOKEN", "").strip()

# Estimated USD per 1M tokens (input, cached_input, output)
MODEL_PRICING_PER_1M: dict[str, tuple[float, float, float]] = {
    "gemma-4-26b-a4b-it": (0.0, 0.0, 0.0),
    "gemma-4-31b-it": (0.0, 0.0, 0.0),
    "gemma-3-27b-it": (0.0, 0.0, 0.0),
    "gemini-3.5-flash-lite": (0.10, 0.025, 0.40),
    "gemini-3.1-flash-lite": (0.10, 0.025, 0.40),
}


def estimate_cost_usd(
    model: str,
    input_tokens: int,
    cached_tokens: int,
    output_tokens: int,
) -> float:
    in_rate, cached_rate, out_rate = MODEL_PRICING_PER_1M.get(model, (0.0, 0.0, 0.0))
    uncached_in = max(0, input_tokens - cached_tokens)
    cost = (
        (uncached_in / 1_000_000) * in_rate
        + (cached_tokens / 1_000_000) * cached_rate
        + (output_tokens / 1_000_000) * out_rate
    )
    return round(cost, 6)
