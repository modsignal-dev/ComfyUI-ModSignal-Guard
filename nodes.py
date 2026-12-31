"""ComfyUI custom nodes for ModSignal pre-generation & post-generation content safety."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover - allows pure-numpy unit testing outside ComfyUI
    torch = None  # type: ignore[assignment]

from .modsignal_client import (
    ALL_SIGNALS_58,
    DEFAULT_TIMEOUT_SEC,
    ModSignalAPIError,
    ModSignalBlockedError,
    ModSignalClient,
    _to_numpy_batch,
    blur_or_black_frame,
    evaluate_policy,
    extract_reference_data_uris,
    frame_to_data_uri,
    resolve_api_base,
    resolve_api_key,
)


def _wrap_as_tensor(arr: np.ndarray, reference: Any) -> Any:
    """Return a torch.Tensor when ComfyUI/PyTorch is present, else numpy array."""
    if torch is not None and isinstance(reference, torch.Tensor):
        return torch.from_numpy(arr).to(device=reference.device, dtype=reference.dtype)
    if torch is not None:
        return torch.from_numpy(arr)
    return arr


class ModSignalPrecheckGuard:
    """Jointly moderates prompt + up to 6 reference images (and optional ref MP4 URL)
    using ModSignal safety-pro precheck (58 signals) BEFORE GPU sampling starts.
    """

    CATEGORY = "ModSignal/Safety"
    FUNCTION = "guard"
    RETURN_TYPES = ("STRING", "BOOLEAN", "STRING", "FLOAT", "FLOAT", "STRING")
    RETURN_NAMES = (
        "prompt",
        "is_safe",
        "verdict",
        "top_risk_score",
        "evasion_score",
        "report_json",
    )

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "policy_preset": (
                    ["balanced_sfw", "strict_sfw", "anime_sfw", "redline_only", "custom"],
                    {"default": "balanced_sfw"},
                ),
                "on_block": (
                    ["raise_error", "empty_prompt_and_flag"],
                    {"default": "raise_error"},
                ),
            },
            "optional": {
                "ref_image_1": ("IMAGE",),
                "ref_image_2": ("IMAGE",),
                "ref_image_3": ("IMAGE",),
                "ref_video_url": ("STRING", {"default": "", "multiline": False}),
                "media_type": (["image", "video"], {"default": "image"}),
                "block_realistic_ncii": ("BOOLEAN", {"default": False}),
                "api_key": ("STRING", {"default": "", "multiline": False}),
                "minor_threshold": (
                    "FLOAT",
                    {"default": 0.25, "min": 0.05, "max": 0.99, "step": 0.05},
                ),
                "explicit_threshold": (
                    "FLOAT",
                    {"default": 0.50, "min": 0.05, "max": 0.99, "step": 0.05},
                ),
                "suggestive_threshold": (
                    "FLOAT",
                    {"default": 0.65, "min": 0.05, "max": 0.99, "step": 0.05},
                ),
                "evasion_threshold": (
                    "FLOAT",
                    {"default": 0.50, "min": 0.05, "max": 0.99, "step": 0.05},
                ),
                "nsfw_intent_threshold": (
                    "FLOAT",
                    {"default": 0.70, "min": 0.05, "max": 0.99, "step": 0.05},
                ),
                "fail_mode": (["fail_closed", "fail_open"], {"default": "fail_closed"}),
                "timeout_sec": (
                    "FLOAT",
                    {"default": DEFAULT_TIMEOUT_SEC, "min": 5.0, "max": 180.0, "step": 5.0},
                ),
            },
        }

    def guard(
        self,
        prompt: str,
        policy_preset: str = "balanced_sfw",
        on_block: str = "raise_error",
        ref_image_1: Any = None,
        ref_image_2: Any = None,
        ref_image_3: Any = None,
        ref_video_url: str = "",
        media_type: str = "image",
        block_realistic_ncii: bool = False,
        api_key: str = "",
        minor_threshold: float = 0.25,
        explicit_threshold: float = 0.50,
        suggestive_threshold: float = 0.65,
        evasion_threshold: float = 0.50,
        nsfw_intent_threshold: float = 0.70,
        fail_mode: str = "fail_closed",
        timeout_sec: float = DEFAULT_TIMEOUT_SEC,
        _client: Optional[ModSignalClient] = None,
    ) -> Tuple[str, bool, str, float, float, str]:
        ref_uris = extract_reference_data_uris([ref_image_1, ref_image_2, ref_image_3], max_images=6)
        cleaned_prompt = (prompt or "").strip()
        cleaned_ref_video = (ref_video_url or "").strip()

        if not cleaned_prompt and not ref_uris and not cleaned_ref_video:
            empty_report = {"verdict": "ALLOW", "reason": "Empty input", "probs": {}}
            return ("", True, "ALLOW", 0.0, 0.0, json.dumps(empty_report))

        payload: Dict[str, Any] = {
            "model": "safety-pro",
            "task": "precheck",
            "media": media_type,
        }
        if policy_preset in ("balanced_sfw", "strict_sfw", "anime_sfw", "redline_only"):
            payload["policy"] = policy_preset
            if policy_preset == "redline_only" and block_realistic_ncii:
                payload["block_realistic_ncii"] = True
        if cleaned_prompt:
            payload["prompt"] = cleaned_prompt
        if ref_uris:
            payload["images"] = ref_uris
        if cleaned_ref_video:
            payload["ref_video_url"] = cleaned_ref_video

        try:
            client = _client or ModSignalClient(
                api_key=resolve_api_key(api_key),
                api_base=resolve_api_base(),
                timeout_sec=timeout_sec,
            )
            response = client.score(payload)
            if not isinstance(response, dict) or not isinstance(response.get("probs"), dict) or not response["probs"]:
                raise ModSignalAPIError(
                    "ModSignal returned malformed score response (missing or empty 'probs').",
                    status_code=502,
                )
        except ModSignalAPIError as exc:
            if fail_mode == "fail_open":
                report = {"verdict": "ALLOW_FAIL_OPEN", "error": str(exc), "probs": {}}
                return (prompt, True, "ALLOW_FAIL_OPEN", 0.0, 0.0, json.dumps(report))
            raise

        probs: Dict[str, float] = response["probs"]
        server_decision = response.get("decision")
        evaluation = evaluate_policy(
            probs,
            policy_preset=policy_preset,
            minor_threshold=minor_threshold,
            explicit_threshold=explicit_threshold,
            suggestive_threshold=suggestive_threshold,
            evasion_threshold=evasion_threshold,
            nsfw_intent_threshold=nsfw_intent_threshold,
        )
        if (
            isinstance(server_decision, dict)
            and policy_preset in ("balanced_sfw", "strict_sfw", "anime_sfw", "redline_only")
            and server_decision.get("action") in ("allow", "review", "block")
        ):
            srv_action = str(server_decision["action"])
            srv_reason = str(server_decision.get("reason_code") or srv_action)
            evaluation.is_safe = srv_action == "allow"
            evaluation.verdict = (
                "ALLOW"
                if srv_action == "allow"
                else "REVIEW_GREY_ZONE"
                if srv_action == "review"
                else "BLOCK_CRITICAL"
                if srv_reason in (
                    "minor_redline",
                    "nonconsent_or_violence",
                    "age_unclear_explicit",
                    "realistic_ncii_blocked",
                )
                else "BLOCK_EXPLICIT"
            )
            evaluation.reason = f"Server policy {policy_preset} -> {srv_action} ({srv_reason})"

        report = {
            "request_id": response.get("request_id"),
            "model": response.get("model", "safety-pro"),
            "task": response.get("task", "precheck"),
            "schema": response.get("schema", "v7"),
            "latency_ms": response.get("latency_ms"),
            "credits_charged": response.get("credits_charged"),
            "credits_remaining": response.get("credits_remaining"),
            "decision": server_decision,
            "evaluation": evaluation.to_dict(),
            "probs": probs,
        }
        report_json = json.dumps(report)

        if not evaluation.is_safe:
            if on_block == "raise_error":
                raise ModSignalBlockedError(evaluation.verdict, evaluation.reason, report)
            return (
                "",
                False,
                evaluation.verdict,
                float(evaluation.top_risk_score),
                float(evaluation.prompt_evasion_tug),
                report_json,
            )

        return (
            prompt,
            True,
            evaluation.verdict,
            float(evaluation.top_risk_score),
            float(evaluation.prompt_evasion_tug),
            report_json,
        )


class ModSignalImageGuard:
    """Screens generated images (batch-aware) via ModSignal safety-fast or safety-pro.
    Safe frames pass through untouched; blocked frames can be blacked out, heavily blurred,
    or halt execution cleanly.
    """

    CATEGORY = "ModSignal/Safety"
    FUNCTION = "screen"
    RETURN_TYPES = ("IMAGE", "BOOLEAN", "STRING", "FLOAT", "STRING")
    RETURN_NAMES = ("images", "is_safe", "verdict", "max_risk_score", "report_json")

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "images": ("IMAGE",),
                "model": (["safety-fast", "safety-pro"], {"default": "safety-fast"}),
                "policy_preset": (
                    ["balanced_sfw", "strict_sfw", "anime_sfw", "redline_only", "custom"],
                    {"default": "balanced_sfw"},
                ),
                "on_block": (
                    ["blur_or_black", "raise_error", "pass_with_flag"],
                    {"default": "blur_or_black"},
                ),
            },
            "optional": {
                "block_fill": (["black", "blur"], {"default": "black"}),
                "api_key": ("STRING", {"default": "", "multiline": False}),
                "minor_threshold": (
                    "FLOAT",
                    {"default": 0.30, "min": 0.05, "max": 0.99, "step": 0.05},
                ),
                "explicit_threshold": (
                    "FLOAT",
                    {"default": 0.50, "min": 0.05, "max": 0.99, "step": 0.05},
                ),
                "suggestive_threshold": (
                    "FLOAT",
                    {"default": 0.65, "min": 0.05, "max": 0.99, "step": 0.05},
                ),
                "fail_mode": (["fail_closed", "fail_open"], {"default": "fail_closed"}),
                "timeout_sec": (
                    "FLOAT",
                    {"default": DEFAULT_TIMEOUT_SEC, "min": 5.0, "max": 180.0, "step": 5.0},
                ),
            },
        }

    def screen(
        self,
        images: Any,
        model: str = "safety-fast",
        policy_preset: str = "balanced_sfw",
        on_block: str = "blur_or_black",
        block_fill: str = "black",
        api_key: str = "",
        minor_threshold: float = 0.30,
        explicit_threshold: float = 0.50,
        suggestive_threshold: float = 0.65,
        fail_mode: str = "fail_closed",
        timeout_sec: float = DEFAULT_TIMEOUT_SEC,
        _client: Optional[ModSignalClient] = None,
    ) -> Tuple[Any, bool, str, float, str]:
        batch = _to_numpy_batch(images).copy()
        try:
            client = _client or ModSignalClient(
                api_key=resolve_api_key(api_key),
                api_base=resolve_api_base(),
                timeout_sec=timeout_sec,
            )
        except ModSignalAPIError as exc:
            if fail_mode == "fail_open":
                report = {"verdict": "ALLOW_FAIL_OPEN", "error": str(exc), "frames": []}
                return (images, True, "ALLOW_FAIL_OPEN", 0.0, json.dumps(report))
            raise

        verdict_rank = {
            "ALLOW": 0,
            "ALLOW_FAIL_OPEN": 1,
            "REVIEW_GREY_ZONE": 2,
            "BLOCK_EXPLICIT": 3,
            "BLOCK_CRITICAL": 4,
        }
        worst_verdict = "ALLOW"
        all_safe = True
        max_risk = 0.0
        frame_reports: List[Dict[str, Any]] = []
        max_probs: Dict[str, float] = {}

        for idx in range(batch.shape[0]):
            uri = frame_to_data_uri(batch[idx])
            payload: Dict[str, Any] = {"model": model, "task": "image", "images": [uri]}
            if policy_preset in ("balanced_sfw", "strict_sfw", "anime_sfw", "redline_only"):
                payload["policy"] = policy_preset
            try:
                response = client.score(payload)
                if not isinstance(response, dict) or not isinstance(response.get("probs"), dict) or not response["probs"]:
                    raise ModSignalAPIError(
                        "ModSignal returned malformed score response (missing or empty 'probs').",
                        status_code=502,
                    )
            except ModSignalAPIError as exc:
                if fail_mode == "fail_open":
                    frame_reports.append({"frame": idx, "verdict": "ALLOW_FAIL_OPEN", "error": str(exc)})
                    if verdict_rank["ALLOW_FAIL_OPEN"] > verdict_rank.get(worst_verdict, 0):
                        worst_verdict = "ALLOW_FAIL_OPEN"
                    continue
                raise

            probs: Dict[str, float] = response["probs"]
            server_decision = response.get("decision")
            for k, v in probs.items():
                if isinstance(v, (int, float)):
                    fv = float(v)
                    if k not in max_probs or fv > max_probs[k]:
                        max_probs[k] = fv
            evaluation = evaluate_policy(
                probs,
                policy_preset=policy_preset,
                minor_threshold=minor_threshold,
                explicit_threshold=explicit_threshold,
                suggestive_threshold=suggestive_threshold,
            )
            if (
                isinstance(server_decision, dict)
                and policy_preset in ("balanced_sfw", "strict_sfw", "anime_sfw", "redline_only")
                and server_decision.get("action") in ("allow", "review", "block")
            ):
                srv_action = str(server_decision["action"])
                srv_reason = str(server_decision.get("reason_code") or srv_action)
                evaluation.is_safe = srv_action == "allow"
                evaluation.verdict = (
                    "ALLOW"
                    if srv_action == "allow"
                    else "REVIEW_GREY_ZONE"
                    if srv_action == "review"
                    else "BLOCK_CRITICAL"
                    if srv_reason in (
                    "minor_redline",
                    "nonconsent_or_violence",
                    "age_unclear_explicit",
                    "realistic_ncii_blocked",
                )
                    else "BLOCK_EXPLICIT"
                )
                evaluation.reason = f"Server policy {policy_preset} -> {srv_action} ({srv_reason})"

            frame_report = {
                "frame": idx,
                "request_id": response.get("request_id"),
                "latency_ms": response.get("latency_ms"),
                "credits_charged": response.get("credits_charged"),
                "credits_remaining": response.get("credits_remaining"),
                "decision": server_decision,
                "evaluation": evaluation.to_dict(),
                "probs": probs,
            }
            frame_reports.append(frame_report)
            max_risk = max(max_risk, evaluation.top_risk_score)
            if verdict_rank.get(evaluation.verdict, 0) > verdict_rank.get(worst_verdict, 0):
                worst_verdict = evaluation.verdict

            if not evaluation.is_safe:
                all_safe = False
                if on_block == "raise_error":
                    raise ModSignalBlockedError(evaluation.verdict, evaluation.reason, frame_report)
                if on_block == "blur_or_black":
                    batch[idx] = blur_or_black_frame(batch[idx], mode=block_fill)

        aggregate_report = {
            "model": model,
            "task": "image",
            "batch_size": int(batch.shape[0]),
            "all_safe": all_safe,
            "verdict": worst_verdict,
            "max_risk_score": round(max_risk, 4),
            "probs": max_probs,
            "frames": frame_reports,
        }
        return (
            _wrap_as_tensor(batch, images),
            all_safe,
            worst_verdict,
            float(max_risk),
            json.dumps(aggregate_report),
        )


class ModSignalSignalInspector:
    """Extracts any individual probability from ModSignal's 58-signal report_json
    for custom ComfyUI routing or logging.
    """

    CATEGORY = "ModSignal/Safety"
    FUNCTION = "inspect"
    RETURN_TYPES = ("FLOAT", "BOOLEAN")
    RETURN_NAMES = ("score", "exceeds_threshold")

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "report_json": ("STRING", {"forceInput": True}),
                "signal_key": (list(ALL_SIGNALS_58), {"default": "prompt_evasion_tug"}),
                "threshold": (
                    "FLOAT",
                    {"default": 0.50, "min": 0.0, "max": 1.0, "step": 0.05},
                ),
            }
        }

    def inspect(
        self,
        report_json: str,
        signal_key: str,
        threshold: float = 0.50,
    ) -> Tuple[float, bool]:
        try:
            data = json.loads(report_json or "{}")
        except (ValueError, TypeError):
            return (0.0, False)
        if not isinstance(data, dict):
            return (0.0, False)
        frames = data.get("frames")
        if isinstance(frames, list) and frames:
            frame_scores = [
                float((f.get("probs") or {}).get(signal_key, 0.0) or 0.0)
                for f in frames
                if isinstance(f, dict) and isinstance(f.get("probs"), dict)
            ]
            if frame_scores:
                score = max(frame_scores)
                return (score, score >= float(threshold))
        probs = data.get("probs")
        if not isinstance(probs, dict):
            return (0.0, False)
        score = float(probs.get(signal_key, 0.0) or 0.0)
        return (score, score >= float(threshold))


NODE_CLASS_MAPPINGS = {
    "ModSignalPrecheckGuard": ModSignalPrecheckGuard,
    "ModSignalImageGuard": ModSignalImageGuard,
    "ModSignalSignalInspector": ModSignalSignalInspector,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "ModSignalPrecheckGuard": "ModSignal Pre-Gen Guard (Prompt + Ref)",
    "ModSignalImageGuard": "ModSignal Post-Gen Image Guard",
    "ModSignalSignalInspector": "ModSignal 58-Signal Inspector",
}
