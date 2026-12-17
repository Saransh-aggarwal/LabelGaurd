import io
import json
import logging
import re
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
from PIL import Image

import app.ai.client as ai_client
from app.ai.client import UpstreamBusyError, _get_client, call_gemini_inspector
from app.ai.context import load_rulebook
from app.ai.rule_store import _load_bundled_rulebook, validate_and_merge_rulebook
from app.config import MAX_IMAGE_BYTES, QUOTA_SECRET
from app.cv.guards import ImageValidationError, validate_and_decode_image
from app.logging_utils import _JsonFormatter
from app.main import app

ROOT = Path(__file__).resolve().parent.parent


def _dummy_jpeg_bytes() -> bytes:
    img = Image.new("RGB", (240, 240), (245, 245, 245))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def _bomb_png_bytes(width: int = 6000, height: int = 6000) -> bytes:
    img = Image.new("1", (width, height), 1)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _mock_interaction(text: str = '{"is_packaging_label":true,"summary":"Ok","detected":[]}') -> SimpleNamespace:
    return SimpleNamespace(
        output_text=text,
        usage=SimpleNamespace(
            total_input_tokens=100,
            total_cached_tokens=0,
            total_output_tokens=20,
        ),
    )


class GemmaTimeoutFixTests(unittest.TestCase):
    def test_vercel_config_fluid_and_extended_duration(self) -> None:
        cfg = json.loads((ROOT / "vercel.json").read_text(encoding="utf-8"))
        self.assertTrue(cfg.get("fluid"))
        self.assertGreaterEqual(cfg["functions"]["main.py"]["maxDuration"], 120)
        self.assertGreaterEqual(cfg["functions"]["app/main.py"]["maxDuration"], 120)

    def test_get_client_disables_hidden_sdk_retries_and_uses_full_hash(self) -> None:
        fake_client = MagicMock()
        with patch.object(ai_client, "_CLIENT_CACHE", {}) as cache_dict, patch.object(
            ai_client.genai, "Client", return_value=fake_client
        ) as mock_cls:
            c = _get_client("AIzaTestSecretKey1234567890", timeout_ms=28000)
            self.assertIs(c, fake_client)
            _, kwargs = mock_cls.call_args
            self.assertEqual(
                kwargs["http_options"],
                {"timeout": 28000, "retry_options": {"attempts": 1}},
            )
            cached_key = next(iter(cache_dict.keys()))
            self.assertEqual(len(cached_key[0]), 64)

    def test_thinking_level_minimal_for_gemma_and_flash_lite_models(self) -> None:
        for model_id in (
            "gemma-4-26b-a4b-it",
            "gemma-4-31b-it",
            "gemini-3.5-flash-lite",
            "gemini-3.1-flash-lite",
        ):
            fake_client = MagicMock()
            fake_client.interactions.create.return_value = _mock_interaction()
            with patch.object(ai_client, "_get_client", return_value=fake_client):
                res = call_gemini_inspector(
                    api_key="test-key",
                    model=model_id,
                    system_instruction="sys",
                    user_prompt="usr",
                    jpeg_bytes=b"abc",
                )
            _, kwargs = fake_client.interactions.create.call_args
            self.assertEqual(kwargs["generation_config"]["thinking_level"], "minimal")
            self.assertIsInstance(kwargs["timeout"], float)
            self.assertGreater(kwargs["timeout"], 0)
            self.assertEqual(res.model_used, model_id)

    def test_timeout_triggers_gemma_fallback_and_respects_budget(self) -> None:
        fake_client = MagicMock()
        fake_client.interactions.create.side_effect = [
            TimeoutError("read timed out"),
            _mock_interaction(),
        ]
        with patch.object(ai_client, "_get_client", return_value=fake_client), patch(
            "app.ai.client.time.sleep"
        ):
            res = call_gemini_inspector(
                api_key="test-key",
                model="gemma-4-26b-a4b-it",
                system_instruction="sys",
                user_prompt="usr",
                jpeg_bytes=b"abc",
            )
        self.assertEqual(fake_client.interactions.create.call_count, 2)
        first_call = fake_client.interactions.create.call_args_list[0].kwargs
        second_call = fake_client.interactions.create.call_args_list[1].kwargs
        self.assertEqual(first_call["model"], "gemma-4-26b-a4b-it")
        self.assertEqual(second_call["model"], "gemma-4-31b-it")
        self.assertEqual(res.model_used, "gemma-4-31b-it")

        # Exhausted budget skips second attempt and raises UpstreamBusyError
        fake_client_2 = MagicMock()
        fake_client_2.interactions.create.side_effect = TimeoutError("read timed out")
        with patch.object(ai_client, "_get_client", return_value=fake_client_2), patch.object(
            ai_client, "LLM_TOTAL_BUDGET_SEC", 5.0
        ):
            with self.assertRaises(UpstreamBusyError):
                call_gemini_inspector(
                    api_key="test-key",
                    model="gemma-4-31b-it",
                    system_instruction="sys",
                    user_prompt="usr",
                    jpeg_bytes=b"abc",
                )
        self.assertEqual(fake_client_2.interactions.create.call_count, 1)


class SecurityHardeningTests(unittest.TestCase):
    def test_quota_secret_not_hardcoded_default(self) -> None:
        self.assertNotEqual(QUOTA_SECRET, "dev-local-quota-secret-change-in-prod")
        self.assertGreaterEqual(len(QUOTA_SECRET), 32)

    def test_path_traversal_blocked_on_endpoints_and_loader(self) -> None:
        self.assertIsNone(_load_bundled_rulebook("../../etc", "passwd"))
        self.assertIsNone(_load_bundled_rulebook("fssai", "../vercel"))

        client = TestClient(app)
        jpg = _dummy_jpeg_bytes()
        res_inspect = client.post(
            "/api/inspect",
            files={"file": ("label.jpg", jpg, "image/jpeg")},
            data={"standard": "../../etc", "category": "food"},
        )
        self.assertEqual(res_inspect.status_code, 400)
        self.assertEqual(res_inspect.json()["code"], "BAD_REQUEST")

        res_refresh = client.post(
            "/api/rules/refresh",
            data={"standard": "fssai", "category": "../vercel"},
        )
        self.assertEqual(res_refresh.status_code, 400)
        self.assertEqual(res_refresh.json()["code"], "BAD_REQUEST")

    def test_rules_refresh_requires_auth_and_accepts_token_or_byok(self) -> None:
        client = TestClient(app)
        unauth = client.post(
            "/api/rules/refresh",
            data={"standard": "fda", "category": "food"},
        )
        self.assertEqual(unauth.status_code, 401)
        self.assertEqual(unauth.json()["code"], "UNAUTHORIZED")

        with patch("app.main.get_active_rulebook", return_value=(load_rulebook("fda", "food"), "cached")), \
             patch("app.main.RULES_REFRESH_TOKEN", "admin-secret-token"):
            ok_token = client.post(
                "/api/rules/refresh",
                data={"standard": "fda", "category": "food"},
                headers={"X-Refresh-Token": "admin-secret-token"},
            )
            self.assertEqual(ok_token.status_code, 200)
            self.assertEqual(ok_token.json()["source"], "cached")

        with patch("app.main.get_active_rulebook", return_value=(load_rulebook("fda", "food"), "cached")):
            ok_byok = client.post(
                "/api/rules/refresh",
                data={"standard": "fda", "category": "food"},
                headers={"X-Gemini-Api-Key": "user-byok-key"},
            )
            self.assertEqual(ok_byok.status_code, 200)

    def test_authoritative_url_validation_rejects_spoofs_and_schemes(self) -> None:
        base = load_rulebook("fda", "food")
        bad_urls = [
            "javascript:alert(1)//fda.gov",
            "https://evil.com/fda.gov",
            "https://fda.gov.evil.com/x",
            "http://fda.gov/x",
            "https://user:pass@fda.gov/x",
        ]
        for bad_url in bad_urls:
            res = validate_and_merge_rulebook(
                base,
                {
                    "upcoming": [
                        {
                            "key": "r1",
                            "label": "Test",
                            "reason": "Test",
                            "fix_guidance": "Test",
                            "source_url": bad_url,
                        }
                    ]
                },
            )
            self.assertIsNone(res, f"Should reject {bad_url}")

        # Mixed valid + malicious list must be rejected
        mixed = validate_and_merge_rulebook(
            base,
            {
                "upcoming": [
                    {
                        "key": "good",
                        "label": "Good",
                        "reason": "Test",
                        "fix_guidance": "Test",
                        "source_url": "https://www.fda.gov/rule",
                    },
                    {
                        "key": "bad",
                        "label": "Bad",
                        "reason": "Test",
                        "fix_guidance": "Test",
                        "source_url": "https://evil.com/fda.gov",
                    },
                ]
            },
        )
        self.assertIsNone(mixed)

        good = validate_and_merge_rulebook(
            base,
            {
                "upcoming": [
                    {
                        "key": "good",
                        "label": "Good",
                        "reason": "Test",
                        "fix_guidance": "Test",
                        "source_url": "https://www.fda.gov/rule",
                    }
                ]
            },
        )
        self.assertIsNotNone(good)

    def test_security_headers_docs_disabled_origin_and_request_id(self) -> None:
        client = TestClient(app)
        page = client.get("/")
        self.assertEqual(page.status_code, 200)
        self.assertIn("default-src 'self'", page.headers.get("content-security-policy", ""))
        self.assertEqual(page.headers.get("x-content-type-options"), "nosniff")
        self.assertEqual(page.headers.get("x-frame-options"), "DENY")
        self.assertEqual(page.headers.get("referrer-policy"), "no-referrer")
        self.assertIn("camera=()", page.headers.get("permissions-policy", ""))
        self.assertEqual(page.headers.get("cross-origin-opener-policy"), "same-origin")
        self.assertEqual(page.headers.get("cross-origin-resource-policy"), "same-origin")

        api_res = client.get("/api/health", headers={"X-Forwarded-Proto": "https"})
        self.assertEqual(api_res.status_code, 200)
        self.assertEqual(api_res.headers.get("cache-control"), "no-store")
        self.assertIn("max-age=31536000", api_res.headers.get("strict-transport-security", ""))

        # Docs disabled by default
        self.assertEqual(client.get("/docs").status_code, 404)
        self.assertEqual(client.get("/openapi.json").status_code, 404)

        # Malformed X-Request-Id sanitized
        bad_req_id = client.get("/api/health", headers={"X-Request-Id": "bad/id with spaces!"})
        returned_id = bad_req_id.headers.get("x-request-id", "")
        self.assertRegex(returned_id, r"^[A-Za-z0-9_-]{1,64}$")
        self.assertNotIn("bad/id", returned_id)

        # Cross-origin POST rejected with 403
        jpg = _dummy_jpeg_bytes()
        cross = client.post(
            "/api/inspect",
            files={"file": ("label.jpg", jpg, "image/jpeg")},
            data={"standard": "fda", "category": "food"},
            headers={"Origin": "https://evil.example"},
        )
        self.assertEqual(cross.status_code, 403)
        self.assertEqual(cross.json()["code"], "FORBIDDEN_ORIGIN")

    def test_oversized_upload_and_decompression_bomb_and_malformed_byok(self) -> None:
        client = TestClient(app)
        oversized = b"\xff\xd8\xff" + (b"A" * (MAX_IMAGE_BYTES + 100))
        res_413 = client.post(
            "/api/inspect",
            files={"file": ("big.jpg", oversized, "image/jpeg")},
            data={"standard": "fda", "category": "food"},
            headers={"X-Gemini-Api-Key": "user-byok-key"},
        )
        self.assertEqual(res_413.status_code, 413)
        self.assertEqual(res_413.json()["code"], "IMAGE_VALIDATION_ERROR")

        # Decompression bomb rejected before cv2.imdecode
        bomb = _bomb_png_bytes(6000, 6000)
        with patch("app.cv.guards.cv2.imdecode") as mock_imdecode:
            with self.assertRaises(ImageValidationError):
                validate_and_decode_image(bomb)
            mock_imdecode.assert_not_called()

        # Malformed BYOK header rejected
        jpg = _dummy_jpeg_bytes()
        bad_byok = client.post(
            "/api/inspect",
            files={"file": ("label.jpg", jpg, "image/jpeg")},
            data={"standard": "fda", "category": "food"},
            headers={"X-Gemini-Api-Key": "bad key with spaces"},
        )
        self.assertEqual(bad_byok.status_code, 400)
        self.assertEqual(bad_byok.json()["code"], "BAD_REQUEST")

        too_long_byok = client.post(
            "/api/inspect",
            files={"file": ("label.jpg", jpg, "image/jpeg")},
            data={"standard": "fda", "category": "food"},
            headers={"X-Gemini-Api-Key": "A" * 300},
        )
        self.assertEqual(too_long_byok.status_code, 400)

    def test_log_formatter_redacts_secrets(self) -> None:
        fmt = _JsonFormatter()
        rec = logging.LogRecord(
            name="labelguard.test",
            level=logging.ERROR,
            pathname=__file__,
            lineno=1,
            msg="Failed calling with AIzaSyAbCdEfGhIjKlMnOpQrStUvWxYz12345 and Bearer secret_tok_987654",
            args=(),
            exc_info=None,
        )
        rec.exc_msg = "api_key=my_secret_value_123"
        out = fmt.format(rec)
        self.assertNotIn("AIzaSyAbCdEfGhIjKlMnOpQrStUvWxYz12345", out)
        self.assertNotIn("secret_tok_987654", out)
        self.assertNotIn("my_secret_value_123", out)
        self.assertIn("[REDACTED_API_KEY]", out)
        self.assertIn("Bearer [REDACTED]", out)
        self.assertIn("api_key=[REDACTED]", out)


if __name__ == "__main__":
    unittest.main()
