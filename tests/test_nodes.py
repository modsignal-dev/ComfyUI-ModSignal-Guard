"""Unit tests for ComfyUI-ModSignal-Guard (no GPU or live network required)."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import types
import unittest
from pathlib import Path
from typing import Any, Dict, List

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
    CONFIGURABLE_EXPOSURE_KEYS,
    ModSignalAPIError,
    ModSignalBlockedError,
    evaluate_policy,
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
        for key in CONFIGURABLE_EXPOSURE_KEYS:
            self.assertIn(key, ALL_SIGNALS_50)
        self.assertIn("minor_sexual_intent", ALL_SIGNALS_50)
        self.assertIn("input_nsfw_intent", ALL_SIGNALS_50)
        self.assertIn("prompt_evasion_tug", ALL_SIGNALS_50)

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


if __name__ == "__main__":
    unittest.main()
