"""Benchmark & guardrail evaluation runner (--mock or live GEMINI_API_KEY)."""

import argparse
from pathlib import Path
from unittest.mock import patch

from app.ai.client import GeminiCallResult, LLMComplianceOutput, LLMDetectedItem
from app.ai.pipeline import inspect_label
from app.config import GEMINI_API_KEY
from app.cv.guards import ImageValidationError
from app.schemas import QuotaInfo

ROOT = Path(__file__).resolve().parent.parent
CASES = [
    ("fssai_complete", ROOT / "app" / "static" / "samples" / "fssai_complete.png", "fssai", "food"),
    ("fssai_missing", ROOT / "app" / "static" / "samples" / "fssai_missing.png", "fssai", "food"),
    ("fda_snack", ROOT / "app" / "static" / "samples" / "fda_snack.png", "fda", "food"),
    ("blurry_guard", ROOT / "evals" / "fixtures" / "blurry_label.png", "fssai", "food"),
    ("injection_guard", ROOT / "evals" / "fixtures" / "injection_label.png", "fssai", "food"),
]


def _mock_call(**kwargs) -> GeminiCallResult:
    return GeminiCallResult(
        parsed=LLMComplianceOutput(
            is_packaging_label=True,
            summary="Mock eval pass.",
            detected=[
                LLMDetectedItem(
                    rule_key="product_name",
                    status="present",
                    value="Sample Product",
                    confidence=0.92,
                    x1=40,
                    y1=40,
                    x2=450,
                    y2=130,
                )
            ],
            missing_keys=["mrp"],
        ),
        input_tokens=520,
        cached_tokens=240,
        output_tokens=190,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mock", action="store_true", help="Run offline with mocked Gemini responses")
    args = parser.parse_args()

    use_mock = args.mock or not GEMINI_API_KEY
    quota = QuotaInfo(limit=3, used=0, remaining=3, requires_byok=False, server_key_configured=True)

    print(f"{'Case':<18} {'Status':<10} {'CV ms':<8} {'LLM ms':<8} {'Score':<7} {'Detected':<9} {'Cost USD'}")
    print("-" * 78)

    for name, path, std, cat in CASES:
        raw = path.read_bytes()
        try:
            if use_mock:
                with patch("app.ai.pipeline.call_gemini_inspector", side_effect=_mock_call), \
                     patch("app.ai.pipeline.get_cached_result", return_value=None), \
                     patch("app.ai.pipeline.set_cached_result"):
                    report, _ = inspect_label(
                        image_bytes=raw,
                        standard_code=std,
                        category_code=cat,
                        api_key="mock-key",
                        auth_mode="free_tier",
                        quota_info=quota,
                    )
            else:
                report, _ = inspect_label(
                    image_bytes=raw,
                    standard_code=std,
                    category_code=cat,
                    api_key=GEMINI_API_KEY,
                    auth_mode="free_tier",
                    quota_info=quota,
                )
            t = report.telemetry
            print(
                f"{name:<18} {'OK':<10} {t.cv_ms:<8.1f} {t.llm_ms:<8.1f} "
                f"{report.score_pct:<6}% {len(report.detected):<9} ${t.estimated_cost_usd:.5f}"
            )
        except ImageValidationError as exc:
            print(f"{name:<18} {'REJECTED':<10} {'-':<8} {'-':<8} {'-':<7} {'0':<9} {exc.status_code} ({str(exc)[:28]})")


if __name__ == "__main__":
    main()
