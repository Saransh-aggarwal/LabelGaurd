import json
import logging
import os
import re
import sys
from contextvars import ContextVar
from datetime import datetime, timezone

request_id_var: ContextVar[str] = ContextVar("request_id", default="-")

_REDACT_PATTERNS = (
    (re.compile(r"AIza[0-9A-Za-z_-]{20,}"), "[REDACTED_API_KEY]"),
    (re.compile(r"(?i)bearer\s+[A-Za-z0-9._~+/=-]{8,}"), "Bearer [REDACTED]"),
    (
        re.compile(r"(?i)(api[_-]?key|x-gemini-api-key|x-goog-api-key|token|secret)(\s*[=:]\s*)([^\s,&\"']+)"),
        r"\1\2[REDACTED]",
    ),
)


def _redact_secrets(text: str) -> str:
    cleaned = text
    for pattern, repl in _REDACT_PATTERNS:
        cleaned = pattern.sub(repl, cleaned)
    return cleaned


_EXTRA_FIELDS = (
    "method",
    "path",
    "status_code",
    "error_code",
    "model",
    "stage",
    "duration_ms",
    "exc_type",
    "exc_msg",
    "tokens_in",
    "tokens_out",
    "cache_hit",
    "cv_ms",
    "llm_ms",
    "total_ms",
    "score_pct",
    "auth_mode",
    "attempt",
)


class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "event": _redact_secrets(record.getMessage()),
            "request_id": request_id_var.get(),
        }
        for key in _EXTRA_FIELDS:
            val = getattr(record, key, None)
            if val is not None:
                payload[key] = _redact_secrets(val) if key == "exc_msg" and isinstance(val, str) else val
        if record.exc_info and record.exc_info[0] is not None:
            exc_type, exc_val, _ = record.exc_info
            payload.setdefault("exc_type", exc_type.__name__)
            payload.setdefault("exc_msg", _redact_secrets(str(exc_val))[:300])
            payload["traceback"] = _redact_secrets(self.formatException(record.exc_info))
        return json.dumps(payload, separators=(",", ":"), default=str)


_CONFIGURED = False


def get_logger(name: str) -> logging.Logger:
    global _CONFIGURED
    if not _CONFIGURED:
        level_name = os.getenv("LOG_LEVEL", "INFO").upper()
        level = getattr(logging, level_name, logging.INFO)
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(_JsonFormatter())
        root = logging.getLogger("labelguard")
        root.setLevel(level)
        root.handlers.clear()
        root.addHandler(handler)
        root.propagate = False
        _CONFIGURED = True

    if name.startswith("labelguard"):
        return logging.getLogger(name)
    return logging.getLogger(f"labelguard.{name}")
