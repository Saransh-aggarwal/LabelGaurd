import hashlib
import json
import re
import sqlite3
import time
import urllib.parse
import urllib.request
from datetime import date
from typing import Literal

from google import genai
from pydantic import BaseModel, Field

from app.ai.client import extract_first_json_object
from app.config import (
    CACHE_DB_PATH,
    PRIMARY_MODEL,
    RULEBOOK_REFRESH_TTL_SECONDS,
    RULEBOOK_SCHEMA_VERSION,
    RULES_DIR,
    UPSTASH_REDIS_REST_TOKEN,
    UPSTASH_REDIS_REST_URL,
)
from app.logging_utils import get_logger

logger = get_logger("ai.rule_store")

_SLUG_RE = re.compile(r"^[a-z0-9_-]{1,32}$")

AUTHORITATIVE_DOMAINS = (
    "fssai.gov.in",
    "fda.gov",
    "ecfr.gov",
    "federalregister.gov",
    ".gov",
    ".europa.eu",
)
_AUTHORITATIVE_HOSTS = ("fssai.gov.in", "fda.gov", "ecfr.gov", "federalregister.gov")
_AUTHORITATIVE_SUFFIXES = (".gov", ".europa.eu")


def validate_rulebook_code(code: str, field: str) -> str:
    cleaned = (code or "").strip().lower()
    if not _SLUG_RE.fullmatch(cleaned):
        raise ValueError(f"Invalid {field}.")
    return cleaned


class RuleItem(BaseModel):
    key: str
    label: str
    reason: str
    fix_guidance: str


class UpcomingRuleItem(RuleItem):
    announced_date: str = ""
    effective_date: str = ""
    source_url: str = ""


class RulebookModel(BaseModel):
    id: str
    schema_version: str = RULEBOOK_SCHEMA_VERSION
    last_checked: str = ""
    last_document_id: str = ""
    standard: str
    standard_code: str
    category: str
    category_code: str
    essentials: list[RuleItem] = Field(default_factory=list)
    recommended: list[RuleItem] = Field(default_factory=list)
    upcoming: list[UpcomingRuleItem] = Field(default_factory=list)


def compute_rulebook_sha256(rulebook: dict) -> str:
    canonical = {
        "essentials": rulebook.get("essentials", []),
        "recommended": rulebook.get("recommended", []),
        "upcoming": rulebook.get("upcoming", []),
    }
    return hashlib.sha256(
        json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def promote_effective_upcoming_rules(rulebook: dict, today: date | None = None) -> dict:
    """Deterministically promote upcoming rules whose effective_date <= today (0 API calls)."""
    ref_day = (today or date.today()).isoformat()
    upcoming = rulebook.get("upcoming", [])
    if not upcoming:
        return rulebook

    essentials = list(rulebook.get("essentials", []))
    existing_keys = {r["key"] for r in essentials}
    remaining_upcoming: list[dict] = []

    for item in upcoming:
        eff = (item.get("effective_date") or "").strip()
        if eff and eff <= ref_day:
            if item["key"] not in existing_keys:
                essentials.append(
                    {
                        "key": item["key"],
                        "label": item["label"],
                        "reason": item["reason"],
                        "fix_guidance": item["fix_guidance"],
                    }
                )
                existing_keys.add(item["key"])
        else:
            remaining_upcoming.append(item)

    if len(remaining_upcoming) == len(upcoming):
        return rulebook

    updated = dict(rulebook)
    updated["essentials"] = essentials
    updated["upcoming"] = remaining_upcoming
    return updated


def _sqlite_connect() -> sqlite3.Connection:
    conn = sqlite3.connect(CACHE_DB_PATH, timeout=2.0)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS rulebook_cache (
            cache_key TEXT PRIMARY KEY,
            payload_json TEXT NOT NULL,
            expires_at REAL NOT NULL
        )
        """
    )
    return conn


def _upstash_request(path: str, body: bytes | None = None) -> dict | None:
    if not (UPSTASH_REDIS_REST_URL and UPSTASH_REDIS_REST_TOKEN):
        return None
    parsed_base = urllib.parse.urlparse(UPSTASH_REDIS_REST_URL)
    if parsed_base.scheme != "https" or not parsed_base.hostname:
        logger.warning("rulebook_upstash_invalid_url", extra={"stage": "rule_store"})
        return None
    url = f"{UPSTASH_REDIS_REST_URL.rstrip('/')}/{path.lstrip('/')}"
    req = urllib.request.Request(
        url,
        data=body,
        method="POST" if body is not None else "GET",
        headers={"Authorization": f"Bearer {UPSTASH_REDIS_REST_TOKEN}"},
    )
    with urllib.request.urlopen(req, timeout=2.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _cache_get(key: str) -> dict | None:
    if UPSTASH_REDIS_REST_URL and UPSTASH_REDIS_REST_TOKEN:
        try:
            res = _upstash_request(f"get/{urllib.parse.quote(key, safe='')}")
            raw = res.get("result") if res else None
            return json.loads(raw) if raw else None
        except Exception as exc:
            logger.warning(
                "rulebook_upstash_get_failed",
                extra={"stage": "rule_store", "exc_type": type(exc).__name__, "exc_msg": str(exc)[:200]},
            )
            return None

    try:
        with _sqlite_connect() as conn:
            row = conn.execute(
                "SELECT payload_json, expires_at FROM rulebook_cache WHERE cache_key = ?",
                (key,),
            ).fetchone()
            if not row:
                return None
            payload_json, expires_at = row
            if time.time() > expires_at:
                conn.execute("DELETE FROM rulebook_cache WHERE cache_key = ?", (key,))
                return None
            return json.loads(payload_json)
    except Exception as exc:
        logger.warning(
            "rulebook_sqlite_get_failed",
            extra={"stage": "rule_store", "exc_type": type(exc).__name__, "exc_msg": str(exc)[:200]},
        )
        return None


def _cache_set(key: str, payload: dict, ttl_seconds: int = RULEBOOK_REFRESH_TTL_SECONDS) -> None:
    raw = json.dumps(payload, separators=(",", ":"))
    if UPSTASH_REDIS_REST_URL and UPSTASH_REDIS_REST_TOKEN:
        try:
            body = json.dumps(["SETEX", key, ttl_seconds, raw]).encode("utf-8")
            _upstash_request("", body=body)
            return
        except Exception as exc:
            logger.warning(
                "rulebook_upstash_set_failed",
                extra={"stage": "rule_store", "exc_type": type(exc).__name__, "exc_msg": str(exc)[:200]},
            )

    try:
        with _sqlite_connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO rulebook_cache (cache_key, payload_json, expires_at)
                VALUES (?, ?, ?)
                """,
                (key, raw, time.time() + ttl_seconds),
            )
    except Exception as exc:
        logger.warning(
            "rulebook_sqlite_set_failed",
            extra={"stage": "rule_store", "exc_type": type(exc).__name__, "exc_msg": str(exc)[:200]},
        )


def check_fda_federal_register(since_date: str, last_document_id: str) -> dict | None:
    """Poll free Federal Register API for new FDA food labeling final rules (0 LLM tokens)."""
    params = urllib.parse.urlencode(
        {
            "conditions[agencies][]": "food-and-drug-administration",
            "conditions[type][]": "RULE",
            "conditions[term]": "food labeling",
            "conditions[publication_date][gte]": since_date or "2026-01-01",
            "per_page": "5",
        }
    )
    url = f"https://www.federalregister.gov/api/v1/documents.json?{params}"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "LabelGuardAI/1.0"})
        with urllib.request.urlopen(req, timeout=4.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        results = data.get("results") or []
        if not results:
            return None
        top = results[0]
        doc_num = str(top.get("document_number") or "")
        if not doc_num or doc_num == last_document_id:
            return None
        return {
            "document_number": doc_num,
            "title": str(top.get("title") or ""),
            "publication_date": str(top.get("publication_date") or ""),
            "html_url": str(top.get("html_url") or ""),
        }
    except Exception as exc:
        logger.warning(
            "federal_register_check_failed",
            extra={"stage": "rule_store", "exc_type": type(exc).__name__, "exc_msg": str(exc)[:200]},
        )
        return None


def _is_authoritative_url(url: str) -> bool:
    raw = (url or "").strip()
    if not raw:
        return False
    try:
        parsed = urllib.parse.urlparse(raw)
    except ValueError:
        return False
    if parsed.scheme != "https" or not parsed.hostname:
        return False
    if parsed.username is not None or parsed.password is not None:
        return False
    host = parsed.hostname.lower().rstrip(".")
    if any(host == dom or host.endswith("." + dom) for dom in _AUTHORITATIVE_HOSTS):
        return True
    return any(host.endswith(suffix) and len(host) > len(suffix) for suffix in _AUTHORITATIVE_SUFFIXES)


def _has_authoritative_source(upcoming: list[dict]) -> bool:
    has_valid = False
    for item in upcoming:
        url = (item.get("source_url") or "").strip()
        if not url:
            continue
        if not _is_authoritative_url(url):
            return False
        has_valid = True
    return has_valid


def validate_and_merge_rulebook(
    base_rulebook: dict | None,
    candidate_payload: dict,
    *,
    last_document_id: str = "",
) -> dict | None:
    """Anti-drift gate: verify schema + authoritative citation domains before accepting update."""
    try:
        upcoming_raw = candidate_payload.get("upcoming", [])
        if upcoming_raw and not _has_authoritative_source(upcoming_raw):
            return None

        merged = dict(base_rulebook or {})
        merged["schema_version"] = RULEBOOK_SCHEMA_VERSION
        merged["last_checked"] = date.today().isoformat()
        if last_document_id:
            merged["last_document_id"] = last_document_id

        if base_rulebook is None:
            merged.update(
                {
                    "id": f"{candidate_payload['category_code']}_{candidate_payload['standard_code']}",
                    "standard": candidate_payload["standard"],
                    "standard_code": candidate_payload["standard_code"],
                    "category": candidate_payload["category"],
                    "category_code": candidate_payload["category_code"],
                    "essentials": candidate_payload.get("essentials", []),
                    "recommended": candidate_payload.get("recommended", []),
                }
            )
        merged["upcoming"] = upcoming_raw
        validated = RulebookModel.model_validate(merged)
        return validated.model_dump()
    except Exception as exc:
        logger.warning(
            "rulebook_validation_failed",
            extra={"stage": "rule_store", "exc_type": type(exc).__name__, "exc_msg": str(exc)[:200]},
        )
        return None


def fetch_grounded_rulebook_update(
    *,
    standard_code: str,
    category_code: str,
    base_rulebook: dict | None,
    api_key: str,
    trigger_note: str,
    last_document_id: str = "",
) -> dict | None:
    """Use Gemini Interactions + google_search grounding to extract latest/upcoming rules."""
    if PRIMARY_MODEL.startswith("gemma-"):
        logger.info(
            "rulebook_grounded_search_skipped",
            extra={"model": PRIMARY_MODEL, "stage": "rule_store"},
        )
        return None

    client = genai.Client(
        api_key=api_key,
        http_options={"timeout": 10000, "retry_options": {"attempts": 1}},
    )
    prompt = (
        f"Search official government sources ({standard_code.upper()} for {category_code} packaging labels) "
        f"for any new or upcoming mandatory labeling amendments. Context: {trigger_note}. "
        "Return ONLY valid JSON with keys: standard, standard_code, category, category_code, "
        "essentials (array of {key,label,reason,fix_guidance}), recommended (array of {key,label,reason,fix_guidance}), "
        "and upcoming (array of {key,label,reason,fix_guidance,announced_date,effective_date,source_url}). "
        "Use only official .gov / fssai.gov.in / fda.gov / .europa.eu URLs in source_url."
    )
    try:
        interaction = client.interactions.create(
            model=PRIMARY_MODEL,
            input=prompt,
            tools=[{"type": "google_search"}],
            generation_config={"max_output_tokens": 1800, "temperature": 0.1},
            store=False,
        )
        candidate = extract_first_json_object(interaction.output_text or "")
        return validate_and_merge_rulebook(
            base_rulebook, candidate, last_document_id=last_document_id
        )
    except Exception as exc:
        logger.warning(
            "rulebook_grounded_search_failed",
            extra={"model": PRIMARY_MODEL, "stage": "rule_store", "exc_type": type(exc).__name__, "exc_msg": str(exc)[:200]},
        )
        return None


def _is_ttl_expired(last_checked: str) -> bool:
    if not last_checked:
        return True
    try:
        checked_day = date.fromisoformat(last_checked)
        age_days = (date.today() - checked_day).days
        return age_days * 86_400 >= RULEBOOK_REFRESH_TTL_SECONDS
    except ValueError:
        return True


def _load_bundled_rulebook(standard_code: str, category_code: str) -> dict | None:
    std = (standard_code or "").strip().lower()
    cat = (category_code or "").strip().lower()
    if not (_SLUG_RE.fullmatch(std) and _SLUG_RE.fullmatch(cat)):
        return None
    base = RULES_DIR.resolve()
    path = (base / f"{cat}_{std}.json").resolve()
    if not path.is_relative_to(base) or not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def get_active_rulebook(
    standard_code: str,
    category_code: str,
    *,
    api_key: str | None = None,
    force_refresh: bool = False,
    allow_network_refresh: bool = True,
) -> tuple[dict, Literal["bundled", "cached", "web_refreshed", "stale_fallback"]]:
    """
    3-tier deterministic rulebook loader:
      1) Bundled JSON in app/rules/
      2) Tier 2 shared cache (Upstash Redis or /tmp SQLite)
      3) Deterministic web check (Federal Register API for FDA; grounded search on miss/TTL/force)
    """
    standard_code = validate_rulebook_code(standard_code, "standard")
    category_code = validate_rulebook_code(category_code, "category")
    cache_key = f"rulebook:{RULEBOOK_SCHEMA_VERSION}:{standard_code}:{category_code}"
    bundled = _load_bundled_rulebook(standard_code, category_code)
    cached = _cache_get(cache_key)

    active = cached or bundled
    source: Literal["bundled", "cached", "web_refreshed", "stale_fallback"] = (
        "cached" if cached else "bundled"
    )

    # Trigger 1: Unknown standard/category cache miss -> grounded search if api_key available
    if active is None:
        if not api_key or (not force_refresh and not allow_network_refresh):
            raise ValueError("Unsupported standard or category.")
        fetched = fetch_grounded_rulebook_update(
            standard_code=standard_code,
            category_code=category_code,
            base_rulebook=None,
            api_key=api_key,
            trigger_note="New custom standard/category requested",
        )
        if fetched is None:
            raise ValueError("Unsupported standard or category.")
        _cache_set(cache_key, fetched)
        return promote_effective_upcoming_rules(fetched), "web_refreshed"

    # Trigger 2 & 3: Schema mismatch, TTL expiry, or explicit refresh
    needs_check = (
        force_refresh
        or active.get("schema_version") != RULEBOOK_SCHEMA_VERSION
        or _is_ttl_expired(active.get("last_checked", ""))
    )

    if needs_check and (force_refresh or allow_network_refresh):
        if standard_code == "fda":
            new_doc = check_fda_federal_register(
                active.get("last_checked", "2026-01-01"),
                active.get("last_document_id", ""),
            )
            if new_doc is None:
                # 0 LLM tokens spent: Federal Register confirmed no new rules
                refreshed = dict(active)
                refreshed["last_checked"] = date.today().isoformat()
                _cache_set(cache_key, refreshed)
                return promote_effective_upcoming_rules(refreshed), source
            if api_key:
                updated = fetch_grounded_rulebook_update(
                    standard_code=standard_code,
                    category_code=category_code,
                    base_rulebook=active,
                    api_key=api_key,
                    trigger_note=f"New Federal Register rule {new_doc['document_number']}: {new_doc['title']}",
                    last_document_id=new_doc["document_number"],
                )
                if updated is not None:
                    _cache_set(cache_key, updated)
                    return promote_effective_upcoming_rules(updated), "web_refreshed"
                return promote_effective_upcoming_rules(active), "stale_fallback"
        elif api_key:
            updated = fetch_grounded_rulebook_update(
                standard_code=standard_code,
                category_code=category_code,
                base_rulebook=active,
                api_key=api_key,
                trigger_note="Scheduled 7-day regulatory Gazette check",
            )
            if updated is not None:
                _cache_set(cache_key, updated)
                return promote_effective_upcoming_rules(updated), "web_refreshed"
            return promote_effective_upcoming_rules(active), "stale_fallback"

    return promote_effective_upcoming_rules(active), source


def list_bundled_rulebooks() -> list[dict]:
    items: list[dict] = []
    for path in sorted(RULES_DIR.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        items.append(
            {
                "id": data["id"],
                "standard": data["standard"],
                "standard_code": data["standard_code"],
                "category": data["category"],
                "category_code": data["category_code"],
                "essentials_count": len(data.get("essentials", [])),
                "recommended_count": len(data.get("recommended", [])),
                "upcoming_count": len(data.get("upcoming", [])),
            }
        )
    return items


def get_allowed_rulebook_pairs() -> set[tuple[str, str]]:
    return {
        (item["standard_code"], item["category_code"])
        for item in list_bundled_rulebooks()
    }
