import copy
import hashlib
import json
import os
import sqlite3
import time

from app.config import CACHE_DB_PATH, CACHE_TTL_SECONDS
from app.logging_utils import get_logger

logger = get_logger("ai.cache")

_MEM_CACHE: dict[str, tuple[float, dict]] = {}
_MEM_CACHE_MAX = 32
_SQLITE_MAX_ROWS = 100


def make_cache_key(
    image_bytes: bytes,
    standard_code: str,
    category_code: str,
    rulebook_sha256: str = "",
    model: str = "",
) -> str:
    h = hashlib.sha256()
    h.update(image_bytes)
    h.update(f"|{standard_code}|{category_code}|{rulebook_sha256}|{model}".encode())
    return h.hexdigest()


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(CACHE_DB_PATH, timeout=2.0)
    try:
        os.chmod(CACHE_DB_PATH, 0o600)
    except OSError:
        pass
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS inspection_cache (
            cache_key TEXT PRIMARY KEY,
            payload_json TEXT NOT NULL,
            created_at REAL NOT NULL
        )
        """
    )
    return conn


def get_cached_result(cache_key: str) -> dict | None:
    mem_entry = _MEM_CACHE.get(cache_key)
    if mem_entry is not None:
        created_at, payload = mem_entry
        if time.time() - created_at <= CACHE_TTL_SECONDS:
            return copy.deepcopy(payload)
        _MEM_CACHE.pop(cache_key, None)

    try:
        with _connect() as conn:
            row = conn.execute(
                "SELECT payload_json, created_at FROM inspection_cache WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()
            if not row:
                return None
            payload_json, created_at = row
            if time.time() - created_at > CACHE_TTL_SECONDS:
                conn.execute("DELETE FROM inspection_cache WHERE cache_key = ?", (cache_key,))
                return None
            parsed = json.loads(payload_json)
            if len(_MEM_CACHE) >= _MEM_CACHE_MAX:
                _MEM_CACHE.pop(next(iter(_MEM_CACHE)))
            _MEM_CACHE[cache_key] = (created_at, copy.deepcopy(parsed))
            return parsed
    except Exception as exc:
        logger.warning(
            "cache_get_failed",
            extra={"stage": "cache_get", "exc_type": type(exc).__name__, "exc_msg": str(exc)[:200]},
        )
        return None


def set_cached_result(cache_key: str, payload: dict) -> None:
    now = time.time()
    if len(_MEM_CACHE) >= _MEM_CACHE_MAX:
        _MEM_CACHE.pop(next(iter(_MEM_CACHE)))
    _MEM_CACHE[cache_key] = (now, copy.deepcopy(payload))

    try:
        with _connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO inspection_cache (cache_key, payload_json, created_at)
                VALUES (?, ?, ?)
                """,
                (cache_key, json.dumps(payload), now),
            )
            conn.execute(
                "DELETE FROM inspection_cache WHERE created_at < ?",
                (now - CACHE_TTL_SECONDS,),
            )
            conn.execute(
                """
                DELETE FROM inspection_cache
                WHERE cache_key NOT IN (
                    SELECT cache_key FROM inspection_cache
                    ORDER BY created_at DESC
                    LIMIT ?
                )
                """,
                (_SQLITE_MAX_ROWS,),
            )
    except Exception as exc:
        logger.warning(
            "cache_set_failed",
            extra={"stage": "cache_set", "exc_type": type(exc).__name__, "exc_msg": str(exc)[:200]},
        )
