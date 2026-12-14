import io
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

from app.ai.client import GeminiCallResult, LLMComplianceOutput, LLMDetectedItem
from app.ai.context import load_rulebook
from app.ai.pipeline import apply_grounding_and_reconcile
from app.ai.rule_store import (
    get_active_rulebook,
    promote_effective_upcoming_rules,
    validate_and_merge_rulebook,
)
from app.cv.detectors import run_cv_pipeline
from app.cv.guards import ImageValidationError
from app.main import app

ROOT = Path(__file__).resolve().parent.parent
COMPLETE_SAMPLE = ROOT / "app" / "static" / "samples" / "fssai_complete.png"
BLURRY_FIXTURE = ROOT / "evals" / "fixtures" / "blurry_label.png"
MAGGI_EXPORT_FIXTURE = ROOT / "evals" / "fixtures" / "image.png"


def _iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


class TestCVAndGuards(unittest.TestCase):
    def test_blur_guard_rejects_blurry_and_accepts_sharp(self) -> None:
        sharp_bytes = COMPLETE_SAMPLE.read_bytes()
        cv_sharp = run_cv_pipeline(sharp_bytes)
        self.assertFalse(cv_sharp.is_blurry)
        self.assertGreater(cv_sharp.blur_score, 45.0)

        blurry_bytes = BLURRY_FIXTURE.read_bytes()
        with self.assertRaises(ImageValidationError) as ctx:
            run_cv_pipeline(blurry_bytes)
        self.assertEqual(ctx.exception.status_code, 422)

    def test_som_region_proposals_cover_key_label_elements(self) -> None:
        cv_sample = run_cv_pipeline(COMPLETE_SAMPLE.read_bytes())
        self.assertGreaterEqual(len(cv_sample.regions), 5)
        self.assertTrue(cv_sample.has_packaging_signals)
        self.assertGreater(len(cv_sample.som_jpeg_bytes), 1000)

        if MAGGI_EXPORT_FIXTURE.exists():
            im = Image.open(io.BytesIO(MAGGI_EXPORT_FIXTURE.read_bytes())).convert("RGB")
            im.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=88)
            cv_real = run_cv_pipeline(buf.getvalue())
            self.assertGreaterEqual(len(cv_real.regions), 10)
            boxes = [r.bbox for r in cv_real.regions]
            self.assertTrue(any(_iou(b, (5, 6, 207, 425)) > 0.7 for b in boxes), "Missing Nutrition Facts region")
            self.assertTrue(any(_iou(b, (8, 706, 56, 773)) > 0.6 for b in boxes), "Missing Veg symbol region")
            self.assertTrue(any(_iou(b, (809, 647, 920, 859)) > 0.7 for b in boxes), "Missing Barcode region")

    def test_grounding_guard_clamps_downgrades_and_snaps_som(self) -> None:
        cv = run_cv_pipeline(COMPLETE_SAMPLE.read_bytes())
        rulebook = load_rulebook("fssai", "food")
        first_region = cv.regions[0]
        parsed = LLMComplianceOutput(
            is_packaging_label=True,
            summary="Test summary",
            detected=[
                LLMDetectedItem(
                    rule_key="product_name",
                    region_id="",
                    status="present",
                    value="",  # empty evidence should downgrade to needs_review
                    confidence=0.9,
                    x1=-10,
                    y1=20,
                    x2=1200,
                    y2=100,
                ),
                LLMDetectedItem(
                    rule_key="nutrition_facts",
                    region_id=first_region.id,
                    status="present",
                    value="Calories 130",
                    confidence=0.93,
                    x1=0,
                    y1=0,
                    x2=10,
                    y2=10,
                ),
            ],
            missing_keys=["mrp"],
        )
        detected, _, _, _, downgrades = apply_grounding_and_reconcile(
            parsed=parsed, cv=cv, rulebook=rulebook, model_source="gemini_lite"
        )
        self.assertEqual(downgrades, 1)
        prod = next(d for d in detected if d.rule_key == "product_name")
        self.assertEqual(prod.status, "needs_review")
        self.assertEqual(prod.bbox.x1, 0)
        self.assertEqual(prod.bbox.x2, 1000)

        nutr = next(d for d in detected if d.rule_key == "nutrition_facts")
        self.assertEqual(nutr.source, "hybrid")
        self.assertEqual(
            (nutr.bbox.x1, nutr.bbox.y1, nutr.bbox.x2, nutr.bbox.y2),
            first_region.bbox,
        )

    def test_rulebook_deterministic_promotion_and_fda_noop(self) -> None:
        base = load_rulebook("fssai", "food")
        promoted = promote_effective_upcoming_rules(base, today=date(2027, 7, 1))
        ess_keys = {r["key"] for r in promoted["essentials"]}
        self.assertIn("fssai_amendment_2026_rda", ess_keys)
        self.assertEqual(len(promoted["upcoming"]), 0)

        # Anti-drift gate rejects unverified domains
        bad = validate_and_merge_rulebook(
            base,
            {
                "upcoming": [
                    {
                        "key": "fake_rule",
                        "label": "Fake",
                        "reason": "Test",
                        "fix_guidance": "Test",
                        "effective_date": "2028-01-01",
                        "source_url": "https://random-blog.example.com/post",
                    }
                ]
            },
        )
        self.assertIsNone(bad)

        # FDA Federal Register returning None spends 0 LLM tokens
        with patch("app.ai.rule_store.check_fda_federal_register", return_value=None), \
             patch("app.ai.rule_store.fetch_grounded_rulebook_update") as mock_llm_fetch, \
             patch("app.ai.rule_store._cache_set"):
            rb, src = get_active_rulebook("fda", "food", api_key="key", force_refresh=True)
            self.assertIn(src, ("bundled", "cached"))
            mock_llm_fetch.assert_not_called()

    def test_api_routes_and_3_try_quota_with_byok(self) -> None:
        client = TestClient(app)
        self.assertEqual(client.get("/").status_code, 200)
        self.assertEqual(client.get("/api/health").status_code, 200)
        cats = client.get("/api/categories")
        self.assertEqual(cats.status_code, 200)
        self.assertGreaterEqual(len(cats.json()["rulebooks"]), 4)

        mock_llm = GeminiCallResult(
            parsed=LLMComplianceOutput(
                is_packaging_label=True,
                summary="Mocked inspection.",
                detected=[
                    LLMDetectedItem(
                        rule_key="product_name",
                        region_id="R1",
                        status="present",
                        value="ROASTED MILLET PUFFS",
                        confidence=0.95,
                        x1=40,
                        y1=70,
                        x2=500,
                        y2=130,
                    )
                ],
                missing_keys=[],
            ),
            input_tokens=450,
            cached_tokens=200,
            output_tokens=180,
        )

        img_bytes = COMPLETE_SAMPLE.read_bytes()
        with patch("app.ai.pipeline.call_gemini_inspector", return_value=mock_llm), \
             patch("app.ai.pipeline.get_cached_result", return_value=None), \
             patch("app.ai.quota.GEMINI_API_KEY", "server-test-key"), \
             patch("app.ai.quota._IP_USAGE", {}):
            for idx in range(3):
                res = client.post(
                    "/api/inspect",
                    files={"file": ("label.png", img_bytes, "image/png")},
                    data={"standard": "fssai", "category": "food"},
                )
                self.assertEqual(res.status_code, 200, res.text)
                self.assertEqual(res.json()["quota"]["remaining"], 2 - idx)
                self.assertGreaterEqual(res.json()["telemetry"]["som_regions_count"], 5)

            # 4th try without BYOK -> HTTP 402
            res_402 = client.post(
                "/api/inspect",
                files={"file": ("label.png", img_bytes, "image/png")},
                data={"standard": "fssai", "category": "food"},
            )
            self.assertEqual(res_402.status_code, 402)

            # 4th try WITH BYOK header -> HTTP 200
            res_byok = client.post(
                "/api/inspect",
                files={"file": ("label.png", img_bytes, "image/png")},
                data={"standard": "fssai", "category": "food"},
                headers={"X-Gemini-Api-Key": "user-byok-key"},
            )
            self.assertEqual(res_byok.status_code, 200)
            self.assertEqual(res_byok.json()["telemetry"]["auth_mode"], "byok")

    def test_gemma_free_tier_defaults_and_zero_cost(self) -> None:
        from app.ai.pipeline import _needs_escalation
        from app.config import ESCALATION_MODEL, PRIMARY_MODEL, estimate_cost_usd

        self.assertEqual(PRIMARY_MODEL, "gemma-4-26b-a4b-it")
        self.assertEqual(ESCALATION_MODEL, "gemma-4-26b-a4b-it")
        self.assertEqual(estimate_cost_usd("gemma-4-26b-a4b-it", 1000, 0, 500), 0.0)

        cv = run_cv_pipeline(COMPLETE_SAMPLE.read_bytes())
        rulebook = load_rulebook("fssai", "food")
        parsed = LLMComplianceOutput(
            is_packaging_label=True,
            summary="Test",
            detected=[],
            missing_keys=[],
        )
        self.assertIsNone(_needs_escalation(parsed, cv, rulebook))


if __name__ == "__main__":
    unittest.main()
