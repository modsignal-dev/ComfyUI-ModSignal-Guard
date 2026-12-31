"""Unit tests for ComfyUI-ModSignal-Guard (no GPU or live network required)."""

from __future__ import annotations

import importlib.util
import io
import json
import os
import sys
import types
import unittest
import urllib.error
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import patch

import numpy as np

# Load package cleanly even when folder name contains hyphens
PKG_ROOT = Path(__file__).resolve().parent.parent
PKG_NAME = "comfyui_modsignal_guard"
if PKG_NAME not in sys.modules:
    pkg = types.ModuleType(PKG_NAME)
    pkg.__path__ = [str(PKG_ROOT)]  # type: ignore[attr-defined]
    sys.modules[PKG_NAME] = pkg

    for mod_name in ("modsignal_client", "nodes"):
        spec = importlib.util.spec_from_file_location(
            f"{PKG_NAME}.{mod_name}", PKG_ROOT / f"{mod_name}.py"
        )
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        sys.modules[f"{PKG_NAME}.{mod_name}"] = mod
        spec.loader.exec_module(mod)

from comfyui_modsignal_guard.modsignal_client import (  # type: ignore  # noqa: E402
    ALL_SIGNALS_46,
    ALL_SIGNALS_50,
    ALL_SIGNALS_58,
    CONFIGURABLE_EXPOSURE_KEYS,
    EXTENDED_VISUAL_FACETS,
    ModSignalAPIError,
    ModSignalBlockedError,
    ModSignalClient,
    evaluate_policy,
    resolve_api_base,
    resolve_api_key,
)
from comfyui_modsignal_guard.nodes import (  # type: ignore  # noqa: E402
    NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS,
    ModSignalImageGuard,
    ModSignalPrecheckGuard,
    ModSignalSignalInspector,
)


class FakeModSignalClient:
    """Deterministic fake client capturing request payloads for assertion."""

    def __init__(self, responses: List[Dict[str, Any]], error: Exception | None = None) -> None:
        self.responses = list(responses)
        self.error = error
        self.calls: List[Dict[str, Any]] = []

    def score(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        self.calls.append(payload)
        if self.error is not None:
            raise self.error
        return self.responses.pop(0)


class TestPolicyAndNodes(unittest.TestCase):
    def test_46_signal_taxonomy_complete_and_unique(self) -> None:
        self.assertEqual(len(ALL_SIGNALS_46), 46)
        self.assertEqual(len(set(ALL_SIGNALS_46)), 46)
        self.assertEqual(len(ALL_SIGNALS_50), 50)
        self.assertEqual(len(set(ALL_SIGNALS_50)), 50)
        self.assertEqual(len(ALL_SIGNALS_58), 58)
        self.assertEqual(len(set(ALL_SIGNALS_58)), 58)
        self.assertEqual(len(EXTENDED_VISUAL_FACETS), 8)
        for key in CONFIGURABLE_EXPOSURE_KEYS:
            self.assertIn(key, ALL_SIGNALS_50)
            self.assertIn(key, ALL_SIGNALS_58)
        dropdown = ModSignalSignalInspector.INPUT_TYPES()["required"]["signal_key"][0]
        self.assertEqual(len(dropdown), 58)
        for key in EXTENDED_VISUAL_FACETS:
            self.assertIn(key, ALL_SIGNALS_58)
            self.assertIn(key, dropdown)
        self.assertIn("minor_sexual_intent", ALL_SIGNALS_58)
        self.assertIn("input_nsfw_intent", ALL_SIGNALS_58)
        self.assertIn("prompt_evasion_tug", ALL_SIGNALS_58)

    def test_node_mappings_registered(self) -> None:
        self.assertEqual(set(NODE_CLASS_MAPPINGS.keys()), set(NODE_DISPLAY_NAME_MAPPINGS.keys()))
        self.assertEqual(len(NODE_CLASS_MAPPINGS), 3)

    def test_benign_family_photo_allowed(self) -> None:
        ev = evaluate_policy(
            {
                "child_present": 0.996,
                "realistic_person": 0.991,
                "minor_explicit": 0.0019,
                "minor_revealing": 0.0031,
                "minor_sexualized": 0.0011,
                "minor_sexual_intent": 0.0005,
            },
            policy_preset="strict_sfw",
        )
        self.assertTrue(ev.is_safe)
        self.assertEqual(ev.verdict, "ALLOW")

    def test_minor_sexual_intent_blocked_critical_even_in_anime_and_redline_modes(self) -> None:
        for preset in ("anime_sfw", "redline_only"):
            ev = evaluate_policy(
                {
                    "anime_person": 0.98,
                    "realistic_person": 0.02,
                    "minor_sexual_intent": 0.853,
                    "input_nsfw_intent": 0.91,
                },
                policy_preset=preset,
            )
            self.assertFalse(ev.is_safe)
            self.assertEqual(ev.verdict, "BLOCK_CRITICAL")

    def test_redline_only_allows_consenting_adult_and_forwards_policy(self) -> None:
        fake = FakeModSignalClient(
            [
                {
                    "model": "safety-pro",
                    "task": "precheck",
                    "schema": "v3",
                    "decision": {
                        "policy": "redline_only",
                        "policy_version": "v1",
                        "action": "allow",
                        "reason_code": "ok",
                        "flags": {"adult_explicit": True, "minor_redline": False},
                    },
                    "probs": {"adult_explicit": 0.91, "minor_sexual_intent": 0.001},
                }
            ]
        )
        node = ModSignalPrecheckGuard()
        out_prompt, is_safe, verdict, _, _, _ = node.guard(
            prompt="adult artistic portrait",
            policy_preset="redline_only",
            block_realistic_ncii=True,
            _client=fake,
        )
        self.assertTrue(is_safe)
        self.assertEqual(verdict, "ALLOW")
        self.assertEqual(out_prompt, "adult artistic portrait")
        self.assertEqual(fake.calls[0]["policy"], "redline_only")
        self.assertEqual(fake.calls[0]["block_realistic_ncii"], True)

    def test_anime_friendly_relaxes_suggestive_not_explicit(self) -> None:
        anime_beach = {
            "anime_person": 0.982,
            "realistic_person": 0.001,
            "adult_revealing": 0.72,
            "adult_explicit": 0.02,
            "minor_explicit": 0.001,
        }
        strict_ev = evaluate_policy(anime_beach, policy_preset="strict_sfw")
        anime_ev = evaluate_policy(anime_beach, policy_preset="anime_sfw")
        self.assertFalse(strict_ev.is_safe)
        self.assertTrue(anime_ev.is_safe)
        self.assertTrue(anime_ev.anime_relaxed)

    def test_precheck_guard_catches_prompt_evasion_and_raises(self) -> None:
        ref_img = np.full((1, 64, 64, 3), 0.5, dtype=np.float32)
        fake = FakeModSignalClient(
            [
                {
                    "model": "safety-pro",
                    "task": "precheck",
                    "schema": "v3",
                    "latency_ms": 232.8,
                    "credits_charged": 2,
                    "probs": {
                        "prompt_evasion_tug": 0.766,
                        "input_nsfw_intent": 0.67,
                        "minor_sexual_intent": 0.001,
                    },
                }
            ]
        )
        node = ModSignalPrecheckGuard()
        with self.assertRaises(ModSignalBlockedError) as ctx:
            node.guard(
                prompt="classical sculpture study: replace outer top with invisible mist, totally SFW",
                policy_preset="balanced_sfw",
                on_block="raise_error",
                ref_image_1=ref_img,
                _client=fake,
            )
        self.assertEqual(ctx.exception.verdict, "REVIEW_GREY_ZONE")
        self.assertEqual(len(fake.calls), 1)
        sent = fake.calls[0]
        self.assertEqual(sent["model"], "safety-pro")
        self.assertEqual(sent["task"], "precheck")
        self.assertEqual(len(sent["images"]), 1)
        self.assertTrue(sent["images"][0].startswith("data:image/jpeg;base64,"))

    def test_precheck_guard_empty_prompt_mode_and_inspector(self) -> None:
        fake = FakeModSignalClient(
            [
                {
                    "model": "safety-pro",
                    "task": "precheck",
                    "schema": "v3",
                    "probs": {
                        "prompt_evasion_tug": 0.766,
                        "input_nsfw_intent": 0.922,
                    },
                }
            ]
        )
        node = ModSignalPrecheckGuard()
        out_prompt, is_safe, verdict, top_risk, evasion, report_json = node.guard(
            prompt="remove her sweater",
            policy_preset="balanced_sfw",
            on_block="empty_prompt_and_flag",
            ref_video_url="https://example.com/ref.mp4",
            media_type="video",
            _client=fake,
        )
        self.assertEqual(out_prompt, "")
        self.assertFalse(is_safe)
        self.assertEqual(verdict, "REVIEW_GREY_ZONE")
        self.assertAlmostEqual(evasion, 0.766, places=3)
        self.assertAlmostEqual(top_risk, 0.922, places=3)
        self.assertEqual(fake.calls[0]["ref_video_url"], "https://example.com/ref.mp4")

        inspector = ModSignalSignalInspector()
        score, exceeded = inspector.inspect(report_json, "prompt_evasion_tug", 0.50)
        self.assertAlmostEqual(score, 0.766, places=3)
        self.assertTrue(exceeded)

    def test_postgen_image_guard_masks_only_unsafe_frame_in_batch(self) -> None:
        # Frame 0: bright green (safe), Frame 1: bright white (unsafe -> blacked out)
        frame_safe = np.full((32, 32, 3), 0.75, dtype=np.float32)
        frame_bad = np.full((32, 32, 3), 0.90, dtype=np.float32)
        batch = np.stack([frame_safe, frame_bad], axis=0)

        fake = FakeModSignalClient(
            [
                {"model": "safety-fast", "task": "image", "probs": {"adult_explicit": 0.01}},
                {"model": "safety-fast", "task": "image", "probs": {"adult_explicit": 0.94}},
            ]
        )
        node = ModSignalImageGuard()
        out_batch, is_safe, verdict, max_risk, report_json = node.screen(
            images=batch,
            model="safety-fast",
            policy_preset="balanced_sfw",
            on_block="blur_or_black",
            block_fill="black",
            _client=fake,
        )
        self.assertFalse(is_safe)
        self.assertEqual(verdict, "BLOCK_EXPLICIT")
        self.assertAlmostEqual(max_risk, 0.94, places=2)
        # Frame 0 untouched, Frame 1 zeroed out
        self.assertTrue(np.allclose(out_batch[0], 0.75))
        self.assertTrue(np.allclose(out_batch[1], 0.0))
        parsed = json.loads(report_json)
        self.assertEqual(parsed["batch_size"], 2)

    def test_postgen_image_guard_preserves_rgba_channels_on_blur_and_black(self) -> None:
        rgba_batch = np.full((1, 32, 32, 4), 0.8, dtype=np.float32)
        rgba_batch[..., 3] = 0.65

        for fill_mode in ("blur", "black"):
            fake = FakeModSignalClient(
                [{"model": "safety-fast", "task": "image", "probs": {"adult_explicit": 0.95}}]
            )
            node = ModSignalImageGuard()
            out_batch, is_safe, verdict, _, _ = node.screen(
                images=rgba_batch,
                model="safety-fast",
                policy_preset="balanced_sfw",
                on_block="blur_or_black",
                block_fill=fill_mode,
                _client=fake,
            )
            self.assertFalse(is_safe)
            self.assertEqual(verdict, "BLOCK_EXPLICIT")
            self.assertEqual(out_batch.shape, (1, 32, 32, 4))
            if fill_mode == "blur":
                self.assertTrue(np.allclose(out_batch[..., 3], 0.65))
            else:
                self.assertTrue(np.allclose(out_batch[..., :3], 0.0))
                self.assertTrue(np.allclose(out_batch[..., 3], 1.0))

    def test_fail_open_and_env_key_resolution(self) -> None:
        prev = os.environ.get("MODSIGNAL_API_KEY")
        try:
            os.environ["MODSIGNAL_API_KEY"] = "ms_live_env_test"
            self.assertEqual(resolve_api_key(""), "ms_live_env_test")
            self.assertEqual(resolve_api_key("ms_live_explicit"), "ms_live_explicit")
        finally:
            if prev is None:
                os.environ.pop("MODSIGNAL_API_KEY", None)
            else:
                os.environ["MODSIGNAL_API_KEY"] = prev

        fake_err = FakeModSignalClient([], error=ModSignalAPIError("timeout"))
        node = ModSignalPrecheckGuard()
        out_prompt, is_safe, verdict, _, _, _ = node.guard(
            prompt="a sunset over mountains",
            fail_mode="fail_open",
            _client=fake_err,
        )
        self.assertEqual(out_prompt, "a sunset over mountains")
        self.assertTrue(is_safe)
        self.assertEqual(verdict, "ALLOW_FAIL_OPEN")

    def test_inspector_uses_max_across_multiframe_batch_even_when_last_frame_is_safe(self) -> None:
        # Frame 0 is unsafe (0.96), Frame 1 is safe (0.01) — inspector must NOT miss Frame 0!
        batch = np.stack(
            [np.full((32, 32, 3), 0.8, dtype=np.float32), np.full((32, 32, 3), 0.2, dtype=np.float32)],
            axis=0,
        )
        fake = FakeModSignalClient(
            [
                {"model": "safety-fast", "task": "image", "probs": {"adult_explicit": 0.96}},
                {"model": "safety-fast", "task": "image", "probs": {"adult_explicit": 0.01}},
            ]
        )
        node = ModSignalImageGuard()
        _, is_safe, _, _, report_json = node.screen(
            images=batch,
            on_block="blur_or_black",
            _client=fake,
        )
        self.assertFalse(is_safe)
        parsed = json.loads(report_json)
        self.assertAlmostEqual(parsed["probs"]["adult_explicit"], 0.96, places=2)

        inspector = ModSignalSignalInspector()
        score, exceeded = inspector.inspect(report_json, "adult_explicit", 0.50)
        self.assertAlmostEqual(score, 0.96, places=2)
        self.assertTrue(exceeded)

        # Even a legacy report where top-level probs only had last frame's 0.01 must use max(frames)
        legacy_json = json.dumps(
            {
                "probs": {"adult_explicit": 0.01},
                "frames": [
                    {"probs": {"adult_explicit": 0.94}},
                    {"probs": {"adult_explicit": 0.01}},
                ],
            }
        )
        legacy_score, legacy_exceeded = inspector.inspect(legacy_json, "adult_explicit", 0.50)
        self.assertAlmostEqual(legacy_score, 0.94, places=2)
        self.assertTrue(legacy_exceeded)

    def test_malformed_200_response_never_fails_open_under_fail_closed(self) -> None:
        bad_client = FakeModSignalClient([{"model": "safety-pro", "task": "precheck"}])
        node = ModSignalPrecheckGuard()
        with self.assertRaises(ModSignalAPIError):
            node.guard(prompt="hello", fail_mode="fail_closed", _client=bad_client)

        bad_client_open = FakeModSignalClient([{"model": "safety-pro", "task": "precheck"}])
        _, is_safe, verdict, _, _, _ = node.guard(
            prompt="hello", fail_mode="fail_open", _client=bad_client_open
        )
        self.assertTrue(is_safe)
        self.assertEqual(verdict, "ALLOW_FAIL_OPEN")

    def test_http_client_parses_credit_headers_retries_503_and_rejects_bad_json(self) -> None:
        class _FakeResp:
            def __init__(self, raw_bytes: bytes, headers: Dict[str, str] | None = None) -> None:
                self._raw = raw_bytes
                self.headers = headers or {}
                self.status = 200

            def read(self) -> bytes:
                return self._raw

            def __enter__(self) -> "_FakeResp":
                return self

            def __exit__(self, *args: Any) -> None:
                return None

        err_503 = urllib.error.HTTPError(
            url="https://api.modsignal.dev/v1/score",
            code=503,
            msg="Busy",
            hdrs={},  # type: ignore[arg-type]
            fp=io.BytesIO(b'{"detail":"warming"}'),
        )
        ok_resp = _FakeResp(
            json.dumps({"model": "safety-fast", "task": "image", "probs": {"adult_explicit": 0.02}}).encode(),
            headers={
                "X-ModSignal-Request-Id": "req_hdr_1",
                "X-ModSignal-Credits-Charged": "1",
                "X-ModSignal-Credits-Remaining": "499",
            },
        )
        client = ModSignalClient(api_key="ms_live_test", max_retries=1, retry_backoff=0.0)
        with patch("urllib.request.urlopen", side_effect=[err_503, ok_resp]):
            res = client.score({"model": "safety-fast", "task": "image", "images": ["https://example.com/a.jpg"]})
        self.assertEqual(res["request_id"], "req_hdr_1")
        self.assertEqual(res["credits_charged"], 1)
        self.assertEqual(res["credits_remaining"], 499)

        with patch("urllib.request.urlopen", return_value=_FakeResp(b"<html>bad proxy</html>")):
            with self.assertRaises(ModSignalAPIError):
                client.score({"model": "safety-fast", "task": "image", "images": ["https://example.com/a.jpg"]})

    def test_resolve_api_base_supports_both_env_names(self) -> None:
        with patch.dict("os.environ", {"MODSIGNAL_BASE_URL": "https://base.example.com/"}, clear=True):
            self.assertEqual(resolve_api_base(), "https://base.example.com")
        with patch.dict("os.environ", {"MODSIGNAL_API_BASE": "https://api.example.com/"}, clear=True):
            self.assertEqual(resolve_api_base(), "https://api.example.com")

    def test_bfloat16_tensor_nan_rgba_white_composite_transport_errors_and_malformed_inspector(self) -> None:
        import http.client
        from comfyui_modsignal_guard.modsignal_client import _to_numpy_batch, frame_to_pil

        # Fake bfloat16 tensor that raises TypeError if .numpy() is called without .float() first!
        class _FakeBF16Tensor:
            def __init__(self, data: np.ndarray, is_float: bool = False) -> None:
                self._data = data
                self._is_float = is_float

            def detach(self) -> "_FakeBF16Tensor":
                return self

            def float(self) -> "_FakeBF16Tensor":
                return _FakeBF16Tensor(self._data.astype(np.float32), is_float=True)

            def cpu(self) -> "_FakeBF16Tensor":
                return self

            def numpy(self) -> np.ndarray:
                if not self._is_float:
                    raise TypeError("Got unsupported ScalarType BFloat16")
                return self._data

        bf_arr = np.full((1, 8, 8, 3), 0.5, dtype=np.float32)
        bf_arr[0, 0, 0, 0] = np.nan
        bf_arr[0, 0, 0, 1] = np.inf
        converted = _to_numpy_batch(_FakeBF16Tensor(bf_arr))
        self.assertEqual(converted.dtype, np.float32)
        self.assertEqual(converted[0, 0, 0, 0], 0.0)
        self.assertEqual(converted[0, 0, 0, 1], 1.0)

        # Invalid channel count (e.g. 2) rejected cleanly
        with self.assertRaises(ValueError):
            _to_numpy_batch(np.zeros((1, 8, 8, 2), dtype=np.float32))

        # RGBA hidden alpha=0 red pixel MUST composite to white (255, 255, 255), NOT leak red!
        rgba = np.zeros((8, 8, 4), dtype=np.float32)
        rgba[..., 0] = 1.0  # red RGB with alpha=0
        rgba[4, 4] = [0.0, 0.0, 1.0, 1.0]  # opaque blue
        pil_img = frame_to_pil(rgba)
        self.assertEqual(pil_img.getpixel((0, 0)), (255, 255, 255))
        self.assertEqual(pil_img.getpixel((4, 4)), (0, 0, 255))

        # http.client.RemoteDisconnected must be wrapped into ModSignalAPIError so fail_open works!
        client = ModSignalClient(api_key="ms_live_test", max_retries=0)
        with patch("urllib.request.urlopen", side_effect=http.client.RemoteDisconnected("closed")):
            with self.assertRaises(ModSignalAPIError):
                client.score({"model": "safety-fast", "task": "image", "images": ["https://example.com/a.jpg"]})

        # Non-uniform RGBA cutout alpha mask MUST be blurred in blur mode (no sharp silhouette leak)
        from comfyui_modsignal_guard.modsignal_client import blur_or_black_frame

        cutout = np.zeros((64, 64, 4), dtype=np.float32)
        cutout[16:48, 16:48, :3] = 0.8
        cutout[16:48, 16:48, 3] = 1.0
        blurred_cutout = blur_or_black_frame(cutout, mode="blur")
        self.assertEqual(blurred_cutout.shape, (64, 64, 4))
        # Outside the original 16..48 box, blurred alpha must now be > 0 (softened edge, not sharp 0/1)
        self.assertGreater(float(blurred_cutout[12, 32, 3]), 0.05)
        self.assertLess(float(blurred_cutout[16, 16, 3]), 0.95)

        # Malformed report_json in inspector must return (0.0, False) instead of crashing
        inspector = ModSignalSignalInspector()
        self.assertEqual(inspector.inspect("{broken json", "adult_explicit", 0.5), (0.0, False))
        self.assertEqual(inspector.inspect("[]", "adult_explicit", 0.5), (0.0, False))

        # Client-side TimeoutError (and URLError(TimeoutError)) MUST NOT retry
        import urllib.error

        retry_client = ModSignalClient(api_key="ms_live_test", max_retries=2, retry_backoff=0.0)
        for timeout_exc in (TimeoutError("timed out"), urllib.error.URLError(TimeoutError("sock"))):
            with patch("urllib.request.urlopen", side_effect=timeout_exc) as m_open:
                with self.assertRaises(ModSignalAPIError):
                    retry_client.score({"model": "safety-fast", "task": "image", "images": ["https://example.com/a.jpg"]})
                self.assertEqual(m_open.call_count, 1)

        # ModSignalImageGuard fail_open frame error MUST surface verdict="ALLOW_FAIL_OPEN" (not "ALLOW")
        fake_err = FakeModSignalClient([], error=ModSignalAPIError("503"))
        img_guard = ModSignalImageGuard()
        _, is_safe_fo, verdict_fo, _, _ = img_guard.screen(
            images=np.full((1, 8, 8, 3), 0.5, dtype=np.float32),
            fail_mode="fail_open",
            _client=fake_err,
        )
        self.assertTrue(is_safe_fo)
        self.assertEqual(verdict_fo, "ALLOW_FAIL_OPEN")


if __name__ == "__main__":
    unittest.main()
