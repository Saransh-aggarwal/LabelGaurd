import base64
import hashlib
import hmac
import json
import re
import threading
import uuid
from fastapi import Request, Response

from app.config import FREE_TRIES_LIMIT, GEMINI_API_KEY, IS_VERCEL, QUOTA_SECRET
from app.logging_utils import get_logger
from app.schemas import QuotaInfo

logger = get_logger("ai.quota")

COOKIE_NAME = "label_quota"
_MAX_IP_ENTRIES = 2048
_BYOK_KEY_RE = re.compile(r"^[\x21-\x7e]{1,256}$")
_INFLIGHT_LOCK = threading.Lock()
_INFLIGHT_IP: dict[str, int] = {}
# Warm-instance fallback counter keyed by client IP (ephemeral on serverless, paired with signed cookie)
_IP_USAGE: dict[str, int] = {}


class QuotaExceededError(Exception):
    """Raised when free tries are exhausted and no BYOK key was provided."""

    def __init__(self, quota: QuotaInfo):
        super().__init__("Free trial limit reached. Provide your own Gemini API key to continue.")
        self.quota = quota


def _sign(payload_b64: str) -> str:
    return hmac.new(QUOTA_SECRET.encode(), payload_b64.encode(), hashlib.sha256).hexdigest()


def _encode_cookie(data: dict) -> str:
    raw = json.dumps(data, separators=(",", ":")).encode()
    payload_b64 = base64.urlsafe_b64encode(raw).decode()
    return f"{payload_b64}.{_sign(payload_b64)}"


def _decode_cookie(token: str | None) -> dict | None:
    if not token or "." not in token:
        return None
    payload_b64, sig = token.rsplit(".", 1)
    if not hmac.compare_digest(_sign(payload_b64), sig):
        return None
    try:
        raw = base64.urlsafe_b64decode(payload_b64.encode())
        data = json.loads(raw.decode())
        if isinstance(data, dict) and type(data.get("used")) is int and 0 <= data["used"] <= FREE_TRIES_LIMIT:
            return data
    except Exception as exc:
        logger.warning(
            "quota_cookie_decode_failed",
            extra={"stage": "quota", "exc_type": type(exc).__name__, "exc_msg": str(exc)[:200]},
        )
        return None
    return None


def _client_ip(request: Request) -> str:
    for header in ("x-vercel-forwarded-for", "x-real-ip", "x-forwarded-for"):
        val = request.headers.get(header, "").strip()
        if val:
            return val.split(",")[0].strip()[:64]
    return (request.client.host if request.client else "unknown")[:64]


def extract_byok_key(request: Request) -> str | None:
    key = request.headers.get("x-gemini-api-key", "").strip()
    if not key:
        return None
    if not _BYOK_KEY_RE.fullmatch(key):
        raise ValueError("Invalid Gemini API key header format.")
    return key


def get_quota_info(request: Request) -> QuotaInfo:
    cookie_data = _decode_cookie(request.cookies.get(COOKIE_NAME))
    cookie_used = cookie_data["used"] if cookie_data else 0
    ip_used = _IP_USAGE.get(_client_ip(request), 0)
    used = min(FREE_TRIES_LIMIT, max(0, max(cookie_used, ip_used)))
    remaining = max(0, FREE_TRIES_LIMIT - used)
    return QuotaInfo(
        limit=FREE_TRIES_LIMIT,
        used=used,
        remaining=remaining,
        requires_byok=remaining == 0,
        server_key_configured=bool(GEMINI_API_KEY),
    )


def resolve_api_key(request: Request) -> tuple[str, str]:
    """Return (api_key, auth_mode) or raise QuotaExceededError / ValueError."""
    byok = extract_byok_key(request)
    if byok:
        return byok, "byok"

    quota = get_quota_info(request)
    if quota.requires_byok:
        raise QuotaExceededError(quota)

    if not GEMINI_API_KEY:
        raise ValueError(
            "Server GEMINI_API_KEY is not configured. Enter your own Gemini API key in the UI."
        )
    return GEMINI_API_KEY, "free_tier"


def acquire_free_tier_slot(request: Request) -> str:
    ip = _client_ip(request)
    with _INFLIGHT_LOCK:
        quota = get_quota_info(request)
        inflight = _INFLIGHT_IP.get(ip, 0)
        effective_used = min(FREE_TRIES_LIMIT, quota.used + inflight)
        if effective_used >= FREE_TRIES_LIMIT:
            raise QuotaExceededError(
                QuotaInfo(
                    limit=FREE_TRIES_LIMIT,
                    used=effective_used,
                    remaining=max(0, FREE_TRIES_LIMIT - effective_used),
                    requires_byok=True,
                    server_key_configured=bool(GEMINI_API_KEY),
                )
            )
        _INFLIGHT_IP[ip] = inflight + 1
        return ip


def release_free_tier_slot(ip: str) -> None:
    with _INFLIGHT_LOCK:
        cur = _INFLIGHT_IP.get(ip, 0)
        if cur <= 1:
            _INFLIGHT_IP.pop(ip, None)
        else:
            _INFLIGHT_IP[ip] = cur - 1


def consume_free_try(request: Request, response: Response) -> QuotaInfo:
    """Increment signed quota cookie and IP counter after a successful free-tier call."""
    cookie_data = _decode_cookie(request.cookies.get(COOKIE_NAME)) or {
        "used": 0,
        "vid": uuid.uuid4().hex[:12],
    }
    ip = _client_ip(request)
    with _INFLIGHT_LOCK:
        if ip not in _IP_USAGE and len(_IP_USAGE) >= _MAX_IP_ENTRIES:
            _IP_USAGE.pop(next(iter(_IP_USAGE)))
        next_used = min(FREE_TRIES_LIMIT, max(cookie_data["used"], _IP_USAGE.get(ip, 0)) + 1)
        _IP_USAGE[ip] = next_used
    cookie_data["used"] = next_used

    is_https = (
        IS_VERCEL
        or request.url.scheme == "https"
        or request.headers.get("x-forwarded-proto") == "https"
    )
    response.set_cookie(
        key=COOKIE_NAME,
        value=_encode_cookie(cookie_data),
        max_age=60 * 60 * 24 * 30,
        httponly=True,
        samesite="lax",
        secure=is_https,
        path="/",
    )
    remaining = max(0, FREE_TRIES_LIMIT - next_used)
    return QuotaInfo(
        limit=FREE_TRIES_LIMIT,
        used=next_used,
        remaining=remaining,
        requires_byok=remaining == 0,
        server_key_configured=bool(GEMINI_API_KEY),
    )
