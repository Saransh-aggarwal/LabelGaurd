import hashlib
import json
import sqlite3
import time

from app.config import CACHE_DB_PATH, CACHE_TTL_SECONDS


def make_cache_key(
    image_bytes: bytes,
    standard_code: str,
    category_code: str,
    rulebook_sha256: str = "",
) -> str:
    h = hashlib.sha256()
    h.update(image_bytes)
    h.update(f"|{standard_code}|{category_code}|{rulebook_sha256}".encode())
    return h.hexdigest()


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(CACHE_DB_PATH, timeout=2.0)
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
            return json.loads(payload_json)
    except Exception:
        return None


def set_cached_result(cache_key: str, payload: dict) -> None:
    try:
        with _connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO inspection_cache (cache_key, payload_json, created_at)
                VALUES (?, ?, ?)
                """,
                (cache_key, json.dumps(payload), time.time()),
            )
    except Exception:
        pass
