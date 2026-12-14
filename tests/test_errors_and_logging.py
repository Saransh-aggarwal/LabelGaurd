import io
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from app.ai.cache import make_cache_key
from app.ai.client import (
    InvalidApiKeyError,
    LLMComplianceOutput,
    LLMDetectedItem,
    ModelOutputError,
    UpstreamQuotaError,
    _sanitize_llm_payload,
    extract_first_json_object,
)
from app.ai.pipeline import apply_grounding_and_reconcile
from app.ai.rule_store import get_active_rulebook
from app.cv.detectors import run_cv_pipeline
from app.main import app


def _dummy_jpeg_bytes() -> bytes:
    img = Image.new("RGB", (240, 240), (245, 245, 245))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


class ErrorHardeningTests(unittest.TestCase):
    def test_extract_first_json_object_handles_trailing_extra_data(self) -> None:
        raw = '```json\n{"is_packaging_label":true,"summary":"ok","detected":[]}\n```\nExtra trailing commentary {"second": 2}'
        obj = extract_first_json_object(raw)
        self.assertEqual(obj["is_packaging_label"], True)
        self.assertEqual(obj["summary"], "ok")

    def test_extract_first_json_object_raises_on_empty_or_invalid(self) -> None:
        with self.assertRaises(ModelOutputError):
            extract_first_json_object("")
        with self.assertRaises(ModelOutputError):
            extract_first_json_object("No JSON here")

    def test_sanitize_llm_payload_normalizes_missing_coords_and_percent_conf(self) -> None:
        raw = {
            "is_packaging_label": True,
            "summary": None,
            "detected": [
                {
                    "rule_key": "product_name",
                    "region_id": "R1",
                    "status": "unknown_status",
                    "value": "Maggi",
                    "confidence": 95,
                    "note": None,
                }
            ],
        }
        cleaned = _sanitize_llm_payload(raw)
        parsed = LLMComplianceOutput.model_validate(cleaned)
        self.assertEqual(parsed.summary, "")
        self.assertEqual(parsed.missing_keys, [])
        self.assertEqual(parsed.detected[0].status, "needs_review")
        self.assertAlmostEqual(parsed.detected[0].confidence, 0.95)
        self.assertEqual(parsed.detected[0].x1, 0)

    def test_duplicate_rule_key_does_not_inflate_essentials_found(self) -> None:
        rb, _ = get_active_rulebook("fda", "food")
        sample = Path("app/static/samples/maggi_fda.jpg").read_bytes()
        cv = run_cv_pipeline(sample)
        first_key = rb["essentials"][0]["key"]
        parsed = LLMComplianceOutput.model_validate(
            {
                "is_packaging_label": True,
                "summary": "ok",
                "detected": [
                    {
                        "rule_key": first_key,
                        "region_id": cv.regions[0].id,
                        "status": "present",
                        "value": "A",
                        "confidence": 0.9,
                    },
                    {
                        "rule_key": first_key,
                        "region_id": cv.regions[1].id,
                        "status": "present",
                        "value": "B",
                        "confidence": 0.9,
                    },
                ],
            }
        )
        _, _, ess_found, _, _ = apply_grounding_and_reconcile(
            parsed=parsed, cv=cv, rulebook=rb, model_source="gemini_lite"
        )
        self.assertEqual(ess_found, 1)

    def test_api_inspect_maps_429_and_401_to_byok_codes_with_request_id(self) -> None:
        client = TestClient(app)
        jpg = _dummy_jpeg_bytes()

        with patch("app.main.resolve_api_key", return_value=("server-key", "free_tier")), patch(
            "app.main.inspect_label", side_effect=UpstreamQuotaError("429 RESOURCE_EXHAUSTED")
        ):
            res = client.post(
                "/api/inspect",
                files={"file": ("label.jpg", jpg, "image/jpeg")},
                data={"standard": "fda", "category": "food"},
            )
            self.assertEqual(res.status_code, 429)
            body = res.json()
            self.assertEqual(body["code"], "SERVER_QUOTA_EXHAUSTED")
            self.assertTrue(body.get("request_id"))
            self.assertEqual(res.headers.get("x-request-id"), body["request_id"])

        with patch("app.main.resolve_api_key", return_value=("user-key", "byok")), patch(
            "app.main.inspect_label", side_effect=UpstreamQuotaError("429 RESOURCE_EXHAUSTED")
        ):
            res = client.post(
                "/api/inspect",
                files={"file": ("label.jpg", jpg, "image/jpeg")},
                data={"standard": "fda", "category": "food"},
            )
            self.assertEqual(res.status_code, 429)
            self.assertEqual(res.json()["code"], "BYOK_RATE_LIMITED")

        with patch("app.main.resolve_api_key", return_value=("bad-key", "byok")), patch(
            "app.main.inspect_label", side_effect=InvalidApiKeyError("API_KEY_INVALID")
        ):
            res = client.post(
                "/api/inspect",
                files={"file": ("label.jpg", jpg, "image/jpeg")},
                data={"standard": "fda", "category": "food"},
            )
            self.assertEqual(res.status_code, 401)
            self.assertEqual(res.json()["code"], "INVALID_API_KEY")

    def test_model_selection_free_tier_and_validation(self) -> None:
        client = TestClient(app)
        cats = client.get("/api/categories")
        self.assertEqual(cats.status_code, 200)
        cat_body = cats.json()
        model_ids = [m["id"] for m in cat_body.get("models", [])]
        self.assertIn("gemma-4-26b-a4b-it", model_ids)
        self.assertIn("gemini-3.5-flash-lite", model_ids)
        self.assertEqual(cat_body.get("default_model"), "gemma-4-26b-a4b-it")

        self.assertNotEqual(
            make_cache_key(b"img", "fda", "food", "sha", "gemma-4-26b-a4b-it"),
            make_cache_key(b"img", "fda", "food", "sha", "gemini-3.5-flash-lite"),
        )

        jpg = _dummy_jpeg_bytes()
        with patch("app.main.resolve_api_key", return_value=("server-key", "free_tier")), patch(
            "app.main.inspect_label"
        ) as mock_inspect:
            mock_inspect.side_effect = UpstreamQuotaError("quota")
            res = client.post(
                "/api/inspect",
                files={"file": ("label.jpg", jpg, "image/jpeg")},
                data={"standard": "fda", "category": "food", "model": "gemini-3.5-flash-lite"},
            )
            self.assertEqual(res.status_code, 429)
            self.assertEqual(mock_inspect.call_args.kwargs["model"], "gemini-3.5-flash-lite")

        bad = client.post(
            "/api/inspect",
            files={"file": ("label.jpg", jpg, "image/jpeg")},
            data={"standard": "fda", "category": "food", "model": "unsupported-model"},
        )
        self.assertEqual(bad.status_code, 400)
        self.assertEqual(bad.json()["code"], "BAD_REQUEST")

    def test_absent_claims_and_degenerate_boxes_routed_to_missing(self) -> None:
        rb, _ = get_active_rulebook("fssai", "food")
        sample = Path("app/static/samples/doritos_snack.jpg").read_bytes()
        cv = run_cv_pipeline(sample)
        parsed = LLMComplianceOutput(
            is_packaging_label=True,
            summary="Doritos label.",
            detected=[
                LLMDetectedItem(
                    rule_key="veg_nonveg_mark",
                    region_id="",
                    status="needs_review",
                    value="Not clearly visible",
                    confidence=0.5,
                    x1=0,
                    y1=0,
                    x2=0,
                    y2=0,
                    note="Veg/Non-veg symbol not detected on label",
                ),
                LLMDetectedItem(
                    rule_key="fssai_license",
                    region_id="",
                    status="present",
                    value="Not found",
                    confidence=0.5,
                    x1=100,
                    y1=100,
                    x2=200,
                    y2=140,
                ),
                LLMDetectedItem(
                    rule_key="mrp",
                    region_id="",
                    status="present",
                    value="Rs 20",
                    confidence=0.9,
                    x1=0,
                    y1=0,
                    x2=0,
                    y2=0,
                ),
            ],
        )
        detected, missing, ess_found, _, _ = apply_grounding_and_reconcile(
            parsed=parsed, cv=cv, rulebook=rb, model_source="gemini_lite"
        )
        self.assertEqual(detected, [])
        self.assertEqual(ess_found, 0)
        missing_keys = {m.rule_key for m in missing}
        self.assertIn("veg_nonveg_mark", missing_keys)
        self.assertIn("fssai_license", missing_keys)
        self.assertIn("mrp", missing_keys)

    def test_phantom_blank_box_rejected_by_edge_density(self) -> None:
        img = Image.new("RGB", (400, 400), (255, 255, 255))
        draw = ImageDraw.Draw(img)
        draw.rectangle((20, 20, 380, 90), outline=(0, 0, 0), width=3)
        draw.text((40, 45), "NUTRITION FACTS ENERGY 100 KCAL", fill=(0, 0, 0))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=95)
        cv = run_cv_pipeline(buf.getvalue())
        rb, _ = get_active_rulebook("fssai", "food")

        parsed = LLMComplianceOutput(
            is_packaging_label=True,
            summary="Synthetic.",
            detected=[
                LLMDetectedItem(
                    rule_key="veg_nonveg_mark",
                    region_id="",
                    status="present",
                    value="Green dot",
                    confidence=0.8,
                    x1=100,
                    y1=600,
                    x2=300,
                    y2=850,
                )
            ],
        )
        detected, missing, _, _, _ = apply_grounding_and_reconcile(
            parsed=parsed, cv=cv, rulebook=rb, model_source="gemini_lite"
        )
        self.assertEqual(detected, [])
        self.assertIn("veg_nonveg_mark", {m.rule_key for m in missing})


if __name__ == "__main__":
    unittest.main()
