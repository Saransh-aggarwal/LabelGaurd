# LabelGuard AI — Architecture, Code Graph & Engineering Guide

LabelGuard AI is a packaging label compliance inspector that pairs **deterministic OpenCV Set-of-Mark (SoM) region proposals** with **Gemini structured vision classification** and a **3-tier deterministic regulatory rulebook engine**. It runs locally as a single FastAPI/Uvicorn server and deploys to Vercel Python Fluid Compute.

---

## 1. Code Graph (Module & Dependency Map)

```mermaid
flowchart TD
    subgraph Frontend["Frontend (Static SPA)"]
        HTML["app/static/index.html"]
        CSS["app/static/styles.css"]
        JS["app/static/app.js"]
        HTML --> CSS
        HTML --> JS
    end

    subgraph Entry["Entrypoints & Contracts"]
        VJSON["vercel.json"]
        ROOTMAIN["main.py (re-exports app)"]
        MAIN["app/main.py (FastAPI routes)"]
        SCHEMAS["app/schemas.py (Pydantic models)"]
        CFG["app/config.py (Env, models, pricing, thresholds)"]
        VJSON --> MAIN
        ROOTMAIN --> MAIN
        MAIN --> SCHEMAS
        MAIN --> CFG
    end

    subgraph CV["OpenCV Preprocessing & Set-of-Mark"]
        GUARDS["app/cv/guards.py (magic bytes, 4.2MB, Laplacian blur)"]
        PREP["app/cv/preprocess.py (1024px resize, CLAHE, JPEG q=82)"]
        DETECT["app/cv/detectors.py (propose_regions, render_som_overlay)"]
        DETECT --> GUARDS
        DETECT --> PREP
        GUARDS --> CFG
        PREP --> CFG
    end

    subgraph AI["AI Harness & Rule Engine"]
        QUOTA["app/ai/quota.py (HMAC cookie, IP fallback, BYOK)"]
        RULES_JSON["app/rules/*.json (v2 FSSAI + FDA rulebooks)"]
        RSTORE["app/ai/rule_store.py (3-tier cache, FedReg API, google_search)"]
        CACHE["app/ai/cache.py (SHA-256 image+rulebook SQLite cache)"]
        CTX["app/ai/context.py (prefix prompt + XML injection guard)"]
        CLIENT["app/ai/client.py (Gemini Interactions API + schema)"]
        PIPE["app/ai/pipeline.py (orchestrator, escalation, SoM snap)"]

        QUOTA --> CFG
        QUOTA --> SCHEMAS
        RSTORE --> RULES_JSON
        RSTORE --> CFG
        CACHE --> CFG
        CTX --> RSTORE
        CTX --> DETECT
        PIPE --> DETECT
        PIPE --> RSTORE
        PIPE --> CACHE
        PIPE --> CTX
        PIPE --> CLIENT
        PIPE --> CFG
        PIPE --> SCHEMAS
    end

    subgraph QA["Tests & Evaluations"]
        TEST["tests/test_cv_and_guards.py"]
        GEN["evals/generate_samples.py"]
        EVAL["evals/run_eval.py"]
        TEST --> MAIN
        TEST --> PIPE
        TEST --> DETECT
        TEST --> RSTORE
        EVAL --> PIPE
    end

    JS -->|"GET /api/categories, /api/quota; POST /api/inspect"| MAIN
    MAIN --> QUOTA
    MAIN --> PIPE
    MAIN --> RSTORE
    MAIN --> CTX
```

---

## 2. End-to-End Request Lifecycle

```mermaid
sequenceDiagram
    actor User
    participant Browser as "Browser (app.js)"
    participant API as "FastAPI (app/main.py)"
    participant Quota as "Quota (quota.py)"
    participant CV as "OpenCV SoM (detectors.py)"
    participant Rules as "Rule Store (rule_store.py)"
    participant Cache as "SHA-256 Cache (cache.py)"
    participant Gemini as "Gemini Interactions (client.py)"
    participant Pipe as "Grounding (pipeline.py)"

    User->>Browser: Drop/select label image + Standard + Category
    Browser->>Browser: "<canvas> resize <=1600px JPEG q=0.88"
    Browser->>API: "POST /api/inspect (file, standard, category, X-Gemini-Api-Key?)"
    API->>Quota: "resolve_api_key(request)"
    alt Free tries exhausted & no BYOK
        Quota-->>API: QuotaExceededError
        API-->>Browser: "HTTP 402 -> Prompt BYOK modal"
    end

    API->>Pipe: "inspect_label(...)"
    Pipe->>Rules: "get_active_rulebook(standard, category)"
    Rules-->>Pipe: "rulebook + rulebook_sha256"
    Pipe->>CV: "run_cv_pipeline(image_bytes)"
    CV->>CV: "validate_and_decode_image (magic bytes, <=4.2MB, blur)"
    CV->>CV: "propose_regions -> R1..R24 (panel, text, symbol)"
    CV->>CV: "render_som_overlay -> som_jpeg_bytes"
    CV-->>Pipe: CVAnalysis

    Pipe->>Cache: "get_cached_result(sha256(jpeg + std + cat + rulebook_sha))"
    alt Cache Hit
        Cache-->>Pipe: Cached report
        Pipe-->>API: "Report (0 LLM tokens, consumed=False)"
    else Cache Miss
        Pipe->>Gemini: "call_gemini_inspector(gemma-4-26b-a4b-it, som_jpeg_bytes)"
        Gemini-->>Pipe: "Structured JSON (region_id, value, fallback bbox)"
        opt Low-confidence critical item or 0 detections
            Pipe->>Gemini: "Escalate to resolution=high pass (gemma-4-26b-a4b-it)"
        end
        Pipe->>Pipe: "apply_grounding_and_reconcile (snap region_id -> OpenCV bbox)"
        Pipe->>Cache: "set_cached_result(...)"
        Pipe-->>API: "ComplianceReport + consumed=True"
    end

    opt consumed == True
        API->>Quota: "consume_free_try (increment HMAC cookie + IP map)"
    end
    API-->>Browser: "JSON ComplianceReport"
    Browser-->>User: "SVG boxes + bidirectional hover + missing/upcoming items"
```

---

## 3. File-by-File Inventory

| File | Key Symbols / Contents | Responsibility |
| :--- | :--- | :--- |
| [main.py](file:///d:/Label/main.py) | `app` | Root entrypoint re-exporting `app.main:app` for ASGI servers. |
| [vercel.json](file:///d:/Label/vercel.json) | `fluid: true`, `maxDuration: 60` | Configures Vercel Python Fluid Compute and routes all traffic to `app/main.py`. |
| [requirements.txt](file:///d:/Label/requirements.txt) | `fastapi`, `google-genai`, `opencv-python-headless`, `pillow` | Lean dependency set (~110 MB) to stay well under Vercel's bundle limit. |
| [app/config.py](file:///d:/Label/app/config.py) | `GEMINI_API_KEY`, `QUOTA_SECRET`, `PRIMARY_MODEL`, `ESCALATION_MODEL`, `estimate_cost_usd` | Centralizes environment variables, model names, image thresholds, cache paths, and token pricing. |
| [app/schemas.py](file:///d:/Label/app/schemas.py) | `BBox`, `DetectedElement`, `MissingElement`, `GuardrailStatus`, `Telemetry`, `QuotaInfo`, `ComplianceReport` | Strict Pydantic API response contract shared by backend and frontend. |
| [app/main.py](file:///d:/Label/app/main.py) | `serve_index`, `health`, `categories`, `quota`, `inspect_endpoint`, `refresh_rules` | FastAPI HTTP routes, static UI serving, 402 quota handling, and error mapping. |
| [app/cv/guards.py](file:///d:/Label/app/cv/guards.py) | `ImageValidationError`, `validate_and_decode_image` | Rejects oversized (>4.2 MB), invalid/corrupt images (magic bytes), and severely blurred images (Laplacian variance <15.0 -> HTTP 422). |
| [app/cv/preprocess.py](file:///d:/Label/app/cv/preprocess.py) | `resize_for_pipeline`, `enhance_contrast_clahe`, `encode_jpeg_bytes` | Caps dimensions at 1024px, normalizes lighting via CLAHE, and encodes JPEG q=82. |
| [app/cv/detectors.py](file:///d:/Label/app/cv/detectors.py) | `CVRegion`, `CVAnalysis`, `propose_regions`, `render_som_overlay`, `run_cv_pipeline` | Generates up to 24 unlabeled Set-of-Mark candidate boxes (`panel`, `text`, `symbol`) and draws numbered `1..N` tags onto `som_jpeg_bytes`. |
| [app/ai/quota.py](file:///d:/Label/app/ai/quota.py) | `get_quota_info`, `resolve_api_key`, `consume_free_try` | Enforces 3 free tries via HMAC-SHA256 `HttpOnly` cookie (`label_quota`) + warm-instance IP fallback, and accepts user BYOK via `X-Gemini-Api-Key`. |
| [app/ai/rule_store.py](file:///d:/Label/app/ai/rule_store.py) | `get_active_rulebook`, `promote_effective_upcoming_rules`, `check_fda_federal_register`, `fetch_grounded_rulebook_update`, `validate_and_merge_rulebook` | 3-tier rulebook loader: bundled JSON -> Upstash Redis / `/tmp` SQLite -> Federal Register API + grounded Gemini search with anti-drift domain check. |
| [app/ai/cache.py](file:///d:/Label/app/ai/cache.py) | `make_cache_key`, `get_cached_result`, `set_cached_result` | SQLite response cache in `tempfile.gettempdir()` keyed by SHA-256 of `(jpeg_bytes, standard, category, rulebook_sha256)`. |
| [app/ai/context.py](file:///d:/Label/app/ai/context.py) | `build_system_instruction`, `build_user_prompt`, `load_rulebook`, `list_rulebooks` | Builds static cache-friendly `<rulebook>` system prefix, XML prompt-injection fence, and compact `<cv_regions>` user prompt. |
| [app/ai/client.py](file:///d:/Label/app/ai/client.py) | `LLMDetectedItem`, `LLMComplianceOutput`, `COMPLIANCE_JSON_SCHEMA`, `call_gemini_inspector` | Calls `google-genai` Interactions API (`client.interactions.create`) with flat JSON schema, strips optional markdown fences, and tracks input/cached/output tokens. |
| [app/ai/pipeline.py](file:///d:/Label/app/ai/pipeline.py) | `inspect_label`, `apply_grounding_and_reconcile`, `_needs_escalation` | Runs CV -> cache -> Gemma 4 primary pass -> selective `resolution="high"` escalation -> SoM box snapping + grounding guard. |
| [app/rules/*.json](file:///d:/Label/app/rules/food_fssai.json) | `food_fssai`, `beverage_fssai`, `cosmetics_fssai`, `food_fda` | `v2` regulatory checklists containing `essentials`, `recommended`, and `upcoming` amendments with effective dates. |
| [app/static/index.html](file:///d:/Label/app/static/index.html) | Workspace layout, SVG overlay container, BYOK modal | Single-page UI with Standard/Category dropdowns, sample buttons, upload dropzone, and collapsible telemetry drawer. |
| [app/static/app.js](file:///d:/Label/app/static/app.js) | `compressImageForUpload`, `renderReport`, `setActiveElement`, `inspectBlob` | Client-side `<canvas>` resize, API calls, bidirectional SVG <-> list hover highlighting, and `sessionStorage` BYOK management. |
| [app/static/styles.css](file:///d:/Label/app/static/styles.css) | Status badges, SVG styles, responsive grid | Dark-mode UI styling including `.missing-critical`, `.missing-upcoming`, `.missing-recommended`, and hover states. |
| [tests/test_cv_and_guards.py](file:///d:/Label/tests/test_cv_and_guards.py) | `TestCVAndGuards` (6 unit tests) | Verifies blur gate, SoM region coverage on `image.png`, grounding + SoM snapping, rule promotion + FDA no-op + anti-drift gate, 3-try/BYOK API flow, and Gemma 4 free-tier defaults. |
| [evals/generate_samples.py](file:///d:/Label/evals/generate_samples.py) | Sample & fixture generator | Generates synthetic FSSAI/FDA samples, `blurry_label.png`, and `injection_label.png`. |
| [evals/run_eval.py](file:///d:/Label/evals/run_eval.py) | CLI benchmark runner (`--mock` or live) | Runs all 5 eval cases and prints CV/LLM latency, score, detections, and estimated USD cost. |

---

## 4. Know-How & Know-Why (How to Explain This System)

### A. Set-of-Mark (SoM) OpenCV Proposals + Gemini Classification
- **Know-How**: OpenCV does **not** guess whether a green blob is broccoli or a Veg dot, or whether wavy noodles are a barcode. Instead, [detectors.py](file:///d:/Label/app/cv/detectors.py) runs 3 generic geometric passes (`_propose_panels`, `_propose_text_and_barcodes` in both horizontal and vertical directions, and `_propose_symbols`), deduplicates them with IoU NMS (cap `24`), and paints numbered tags `1..N` onto the image (`render_som_overlay`). Gemini receives that single annotated image plus `<cv_regions>` and returns `region_id` (e.g. `"R16"`) for each compliance item. [pipeline.py](file:///d:/Label/app/ai/pipeline.py) then snaps the final bounding box back to the exact OpenCV pixel coordinates (`source="hybrid"`).
- **Know-Why**:
  1. Pure OpenCV color/edge heuristics produce false positives on glossy food photography (e.g. broccoli boxed as Veg, noodles boxed as Barcode).
  2. Pure VLMs drift on small icon coordinates.
  3. Set-of-Mark combines OpenCV's pixel-accurate localization with Gemini's semantic understanding at **zero extra image tokens**.

### B. Quota & `QUOTA_SECRET` (Serverless 3-Try Gate + BYOK)
- **Know-How**: [quota.py](file:///d:/Label/app/ai/quota.py) tracks free tries in an `HttpOnly` cookie (`label_quota`) formatted as `<base64_json>.<hmac_sha256_hex>`, signed using `QUOTA_SECRET`, plus an in-memory `_IP_USAGE` fallback for warm instances. When `used >= 3` and no `X-Gemini-Api-Key` header is present, `/api/inspect` returns `HTTP 402` and the frontend opens the BYOK modal (storing the user's key only in `sessionStorage`, never on the server).
- **Know-Why**: Serverless deployments (Vercel) have no shared local database unless you provision one. Signing the cookie with `QUOTA_SECRET` via `hmac.compare_digest` guarantees a visitor cannot edit `{"used":0}` in browser DevTools to steal unlimited calls on your `GEMINI_API_KEY`.

### C. Deterministic 3-Tier Rulebook Engine & Future Packaging Amendments
- **Know-How**: [rule_store.py](file:///d:/Label/app/ai/rule_store.py) separates **Bundled JSON** (`app/rules/*.json`), **Tier 2 Runtime Cache** (Upstash Redis REST if configured, else `/tmp` SQLite), and **Deterministic Web Refresh**:
  1. **FDA**: polls the free `federalregister.gov/api/v1/documents.json` API (`check_fda_federal_register`). If no new `document_number` appeared, **0 LLM tokens** are spent.
  2. **FSSAI / Custom Standards**: runs Gemini `google_search` grounding only on cache miss, 7-day TTL expiry, or explicit `POST /api/rules/refresh`.
  3. **Anti-Drift Gate**: `validate_and_merge_rulebook` validates Pydantic schema and requires official domains (`.gov`, `fssai.gov.in`, `fda.gov`, `.europa.eu`).
  4. **Active vs. Upcoming**: Amendments are announced months before enforcement (e.g. FSSAI 2026 First Amendment notified `2026-03-24`, effective `2027-07-01`; FDA Uniform Compliance `2028-01-01`). `upcoming` rules appear in the UI so packaging teams future-proof print runs, and `promote_effective_upcoming_rules` auto-promotes them to `essentials` once `today >= effective_date` with 0 API calls.
- **Know-Why**: Vercel's deployed filesystem (`app/rules/`) is **read-only**, so mutating Markdown/JSON files at runtime crashes in production. Searching the web on every scan would also add 2-5s latency, break prompt prefix caching, and make evaluations non-deterministic.

### D. Token & Cost Optimization Harness
- **Client-side `<canvas>` resize** (`<=1600px` JPEG) avoids Vercel's 4.5 MB body limit before upload.
- **OpenCV preprocessing** (`<=1024px`, JPEG q=82) keeps Gemini image token cost flat.
- **Static `<rulebook>` system prefix** maximizes Gemini implicit prompt caching (`cached_tokens` tracked in telemetry).
- **SHA-256 result cache** keyed by `(jpeg_bytes, standard, category, rulebook_sha256)` serves repeat scans at `$0.00` while automatically invalidating if a rulebook changes.
- **Selective Escalation (Free-Tier Gemma 4)**: Every scan starts on `gemma-4-26b-a4b-it` (`$0.00` free-tier pricing, `resolution="medium"`) and only retries at `resolution="high"` (or configured `ESCALATION_MODEL`) when a critical item is low-confidence (`<0.65` / `needs_review`) or 0 items were detected despite packaging signals.

### E. Security & Grounding Guardrails
- **Pre-LLM**: [guards.py](file:///d:/Label/app/cv/guards.py) verifies JPEG/PNG/WebP magic bytes, enforces `4.2 MB` limit, and rejects blurry images (`blur_score < 15.0` -> `422`) before spending any tokens.
- **Prompt Injection Defense**: [context.py](file:///d:/Label/app/ai/context.py) wraps instructions and declares any text printed on the product label as untrusted data inside `<rulebook>` / `<cv_regions>` XML boundaries (tested by `evals/fixtures/injection_label.png`).
- **Post-LLM Grounding Guard**: [pipeline.py](file:///d:/Label/app/ai/pipeline.py) clamps coordinates to `0..1000` and downgrades any `present` item lacking non-empty text evidence or valid box area (`<20`) to `needs_review`.

---

## 5. Environment Variables Reference

| Variable | Required | Purpose |
| :--- | :--- | :--- |
| `GEMINI_API_KEY` | Yes (for free-tier tries) | Server-side Gemini API key used for the 3 free tries per visitor. |
| `QUOTA_SECRET` | Recommended in prod | Secret key used by `hmac.sha256` in [quota.py](file:///d:/Label/app/ai/quota.py) to sign `label_quota` cookies. Generate with: `python -c "import secrets; print(secrets.token_hex(32))"` |
| `FREE_TRIES_LIMIT` | No (default `3`) | Number of unauthenticated free scans before `HTTP 402` BYOK prompt. |
| `PRIMARY_MODEL` | No (default `gemma-4-26b-a4b-it`) | Fast free-tier vision classifier (`$0.00` in `MODEL_PRICING_PER_1M`). |
| `ESCALATION_MODEL` | No (default `gemma-4-26b-a4b-it`) | High-resolution retry model for low-confidence critical detections. |
| `UPSTASH_REDIS_REST_URL` / `UPSTASH_REDIS_REST_TOKEN` | Optional (for Vercel prod) | Enables persistent cross-instance Tier 2 rulebook caching on Vercel. Falls back to `/tmp` SQLite if unset. |
