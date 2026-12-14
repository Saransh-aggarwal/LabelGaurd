# LabelGuard AI — Packaging Label Compliance Inspector

AI-powered packaging label compliance inspector that combines **OpenCV Set-of-Mark (SoM) region proposals**, **Gemma 4 (`gemma-4-26b-a4b-it`)** structured vision classification, and a **3-tier deterministic regulatory rulebook engine** (FSSAI India + FDA US).

![LabelGuard AI Live Demo](docs/screenshot.png)

---

## Key Engineering Highlights

- **Set-of-Mark (SoM) OpenCV + Vision Grounding**: Instead of brittle per-class OpenCV heuristics or drifting LLM coordinates, OpenCV proposes up to 24 unlabeled candidate boxes (`panel`, `text` horizontal + vertical for rotated barcodes, `symbol`) and paints numbered tags `1..N`. The vision model classifies each `region_id`, and the backend snaps final bounding boxes back to exact OpenCV pixel coordinates (`source: "hybrid"`).
- **Bidirectional Hover UI & Upcoming Amendments**: Hovering any bounding box on the label highlights its extracted value and confidence in the inspector list (and vice versa). Tracks both **critical active essentials** and **upcoming regulatory amendments** (e.g., FSSAI 2026 Amendment effective `2027-07-01`, FDA Uniform Compliance `2028-01-01`).
- **3-Tier Deterministic Rulebook Engine**:
  1. Bundled `v2` JSON rulebooks (`app/rules/`).
  2. Shared runtime cache (Upstash Redis REST in production, `/tmp` SQLite locally).
  3. Zero-waste change detection (`federalregister.gov` API polling for FDA with `0` LLM tokens when unchanged; `google_search` grounding with official-domain anti-drift validation on miss/TTL/manual refresh).
- **Pre- & Post-LLM Guardrails**: Magic-byte validation, 4.2 MB upload cap (plus client-side `<canvas>` resize), Laplacian blur rejection (`<15` hard 422 reject, `<45` soft blur warning), XML prompt-injection boundaries, and post-LLM grounding downgrade for unverified detections.
- **Serverless 3-Try Quota + BYOK**: HMAC-SHA256 signed `HttpOnly` cookie (`QUOTA_SECRET`) + IP fallback gives each visitor 3 free inspections before prompting for their own Gemini API key (`X-Gemini-Api-Key`, stored only in browser `sessionStorage`).
- **Free-Tier Cost Optimization**: Defaults to `gemma-4-26b-a4b-it` (`$0.00` free tier), SHA-256 response caching keyed by `(image_bytes, standard, category, rulebook_sha256)`, and static `<rulebook>` system prefixes.

For the full Mermaid code graph, request lifecycle diagram, file-by-file map, and architectural Know-How/Know-Why, see [ARCHITECTURE.md](ARCHITECTURE.md).

---

## Local Quickstart

```bash
pip install -r requirements.txt
cp .env.example .env
# Add your GEMINI_API_KEY and a random QUOTA_SECRET to .env
uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000` (or `http://127.0.0.1:8000/?sample=fssai_complete` to auto-run the sample).

---

## Deploying to Vercel

Configured for **Vercel Python Fluid Compute** via [`vercel.json`](vercel.json) and [`requirements.txt`](requirements.txt) (~110 MB bundle).

```bash
vercel --prod
```

Set these Environment Variables in your Vercel Project Settings:
- `GEMINI_API_KEY` — Server-side Gemini Developer API key for the 3 free visitor tries.
- `QUOTA_SECRET` — Random 32-byte hex secret (`python -c "import secrets; print(secrets.token_hex(32))"`).
- `UPSTASH_REDIS_REST_URL` & `UPSTASH_REDIS_REST_TOKEN` *(optional)* — Persistent cross-instance Tier 2 rulebook caching.

---

## Tests & Evaluations

```bash
# Run unit tests (blur gate, SoM proposals, grounding guard, rulebook promotion, 3-try + BYOK)
python -m unittest discover -s tests -v

# Run benchmark & guardrail eval suite (offline mock or live GEMINI_API_KEY)
python -m evals.run_eval --mock
```
# LabelGaurd
