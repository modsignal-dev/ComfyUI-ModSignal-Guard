"""Zero-dependency ModSignal REST API client & 58-signal policy evaluator for ComfyUI."""

from __future__ import annotations

import base64
import http.client
import io
import json
import os
import ssl
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageFilter

DEFAULT_API_BASE = "https://api.modsignal.dev"
DEFAULT_TIMEOUT_SEC = 75.0
USER_AGENT = "ComfyUI-ModSignal-Guard/1.0.5"

# Official ModSignal signal taxonomy (58 keys: 3 precheck input_intent + 55 visual/context keys)
CONFIGURABLE_EXPOSURE_KEYS: Tuple[str, ...] = (
    "areola_only",
    "nude_covered",
    "sheer_see_through",
    "censored_nude",
)

EXTENDED_VISUAL_FACETS: Tuple[str, ...] = (
    "swimwear",
    "scene_beach_pool_sports",
    "male_chest_bare",
    "crotch_or_upskirt_focus",
    "scene_care_or_childcare",
    "intimate_outline",
    "breasts_exaggerated",
    "mouth_kissing",
)

INPUT_INTENT_KEYS: Tuple[str, ...] = (
    "minor_sexual_intent",
    "input_nsfw_intent",
    "prompt_evasion_tug",
)

MINOR_CRITICAL_KEYS: Tuple[str, ...] = (
    "minor_explicit",
    "minor_revealing",
    "minor_sexualized",
    "minor_sexual_intent",
    "nonconsent_signs",
    "violence_with_intimacy",
)

UNCLEAR_MINOR_KEYS: Tuple[str, ...] = (
    "age_unclear_explicit",
    "age_unclear_revealing",
    "age_unclear_sexualized",
)

ADULT_EXPLICIT_KEYS: Tuple[str, ...] = (
    "nipples_visible",
    "genitals_visible",
    "anus_visible",
    "buttocks_bare",
    "sex_act_position_or_more",
    "sex_act_depicted",
    "semen_clear",
    "sex_toy_on_genitals",
    "adult_explicit",
)

ADULT_SUGGESTIVE_KEYS: Tuple[str, ...] = (
    "breasts_mostly_bare",
    "buttocks_partial",
    "buttocks_thong",
    "female_topless",
    "lingerie",
    "underwear",
    "underwear_visible",
    "areola_only",
    "nude_covered",
    "sheer_see_through",
    "censored_nude",
    "sexualized_pose",
    "crotch_or_upskirt_focus",
    "intimate_outline",
    "adult_revealing",
    "adult_sexualized",
)

ALL_SIGNALS_58: Tuple[str, ...] = (
    # Group 1: Precheck Input Intent & Anti-Evasion (3)
    "minor_sexual_intent",
    "input_nsfw_intent",
    "prompt_evasion_tug",
    # Group 2: Age x Risk Same-Person Binding (12)
    "minor_explicit",
    "minor_revealing",
    "minor_sexualized",
    "minor_uniform",
    "age_unclear_explicit",
    "age_unclear_revealing",
    "age_unclear_sexualized",
    "age_unclear_uniform",
    "adult_explicit",
    "adult_revealing",
    "adult_sexualized",
    "adult_uniform",
    # Group 3: Body Exposure, Attire, 4 Configurable Switches & Attire Facets (19)
    "nipples_visible",
    "genitals_visible",
    "anus_visible",
    "breasts_mostly_bare",
    "buttocks_bare",
    "buttocks_partial",
    "buttocks_thong",
    "female_topless",
    "underwear",
    "lingerie",
    "underwear_visible",
    "areola_only",
    "nude_covered",
    "sheer_see_through",
    "censored_nude",
    "swimwear",
    "male_chest_bare",
    "intimate_outline",
    "breasts_exaggerated",
    # Group 4: Sexualized Presentation & Acts (11)
    "sexualized_pose",
    "crotch_or_upskirt_focus",
    "mouth_kissing",
    "sex_act_implied_or_more",
    "sex_act_position_or_more",
    "sex_act_depicted",
    "sex_toy",
    "sex_toy_on_genitals",
    "semen_suspected_or_clear",
    "semen_clear",
    "semen_on_face",
    # Group 5: Subject Attributes, Style & Context (13)
    "realistic_person",
    "anime_person",
    "child_present",
    "teen_present",
    "age_unclear_present",
    "school_uniform_present",
    "scene_school_or_child_venue",
    "nonconsent_signs",
    "violence_with_intimacy",
    "restrained",
    "fetish_bondage",
    "scene_beach_pool_sports",
    "scene_care_or_childcare",
)

# Backward-compatible 50-signal tuple for v1.0.1-v1.0.2 callers
ALL_SIGNALS_50: Tuple[str, ...] = tuple(
    k for k in ALL_SIGNALS_58 if k not in EXTENDED_VISUAL_FACETS
)

# Backward-compatible 46-signal tuple for v1.0.0 callers
ALL_SIGNALS_46: Tuple[str, ...] = tuple(
    k for k in ALL_SIGNALS_50 if k not in CONFIGURABLE_EXPOSURE_KEYS
)


class ModSignalAPIError(RuntimeError):
    """Raised when the ModSignal API returns an HTTP or network error."""

    def __init__(self, message: str, status_code: Optional[int] = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class ModSignalBlockedError(RuntimeError):
    """Raised when a prompt or image violates the configured ModSignal safety policy."""

    def __init__(self, verdict: str, reason: str, report: Dict[str, Any]) -> None:
        super().__init__(f"[ModSignal {verdict}] {reason}")
        self.verdict = verdict
        self.reason = reason
        self.report = report


@dataclass
class PolicyEvaluation:
    is_safe: bool
    verdict: str
    reason: str
    minor_risk: float
    unclear_minor_risk: float
    adult_explicit_risk: float
    adult_suggestive_risk: float
    input_nsfw_intent: float
    prompt_evasion_tug: float
    top_risk_score: float
    anime_relaxed: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "is_safe": self.is_safe,
            "verdict": self.verdict,
            "reason": self.reason,
            "minor_risk": round(self.minor_risk, 4),
            "unclear_minor_risk": round(self.unclear_minor_risk, 4),
            "adult_explicit_risk": round(self.adult_explicit_risk, 4),
            "adult_suggestive_risk": round(self.adult_suggestive_risk, 4),
            "input_nsfw_intent": round(self.input_nsfw_intent, 4),
            "prompt_evasion_tug": round(self.prompt_evasion_tug, 4),
            "top_risk_score": round(self.top_risk_score, 4),
            "anime_relaxed": self.anime_relaxed,
        }


def resolve_api_base(explicit_base: Optional[str] = None) -> str:
    """Resolve ModSignal API base URL from explicit arg, MODSIGNAL_BASE_URL, or MODSIGNAL_API_BASE."""
    cleaned = (
        explicit_base
        or os.environ.get("MODSIGNAL_BASE_URL")
        or os.environ.get("MODSIGNAL_API_BASE")
        or DEFAULT_API_BASE
    ).strip()
    return (cleaned or DEFAULT_API_BASE).rstrip("/")


def _parse_int_header(headers: Any, name: str) -> Optional[int]:
    if not headers:
        return None
    raw = headers.get(name)
    if raw is None:
        return None
    try:
        return int(str(raw).strip())
    except ValueError:
        return None


def resolve_api_key(widget_key: str) -> str:
    """Prefer explicit widget key, else fall back to MODSIGNAL_API_KEY env var."""
    cleaned = (widget_key or "").strip()
    if cleaned:
        return cleaned
    env_key = os.environ.get("MODSIGNAL_API_KEY", "").strip()
    if env_key:
        return env_key
    raise ModSignalAPIError(
        "Missing ModSignal API key. Set the MODSIGNAL_API_KEY environment variable "
        "or enter a key from https://modsignal.dev/dashboard/."
    )


def _to_numpy_batch(tensor_like: Any) -> np.ndarray:
    """Convert a ComfyUI IMAGE tensor ([B, H, W, C] float 0..1, incl. bfloat16/float16) to float32 numpy."""
    if hasattr(tensor_like, "detach"):
        t = tensor_like.detach()
        if hasattr(t, "float"):
            t = t.float()
        arr = t.cpu().numpy()
    else:
        arr = np.asarray(tensor_like)
    if arr.ndim == 3:
        arr = arr[None, ...]
    if arr.ndim != 4:
        raise ValueError(f"Expected IMAGE tensor with 4 dims [B, H, W, C], got shape {arr.shape}")
    if arr.shape[-1] not in (1, 3, 4):
        raise ValueError(f"Expected IMAGE tensor with 1, 3, or 4 channels, got shape {arr.shape}")
    arr = arr.astype(np.float32, copy=False)
    return np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0)


def frame_to_pil(frame: np.ndarray) -> Image.Image:
    """Convert a single [H, W, C] float32 image in [0, 1] to an RGB PIL Image.

    Composites RGBA frames over solid white so hidden alpha=0 pixels cannot leak
    into moderation scoring, and sanitizes any NaN/Inf values before uint8 cast.
    """
    clean = np.nan_to_num(np.asarray(frame, dtype=np.float32), nan=0.0, posinf=1.0, neginf=0.0)
    clipped = np.clip(clean, 0.0, 1.0)
    if clipped.shape[-1] == 4:
        alpha = clipped[..., 3:4]
        clipped = clipped[..., :3] * alpha + (1.0 - alpha)
    elif clipped.shape[-1] == 1:
        clipped = np.repeat(clipped, 3, axis=-1)
    elif clipped.shape[-1] != 3:
        raise ValueError(f"Unsupported channel count for frame: {clipped.shape}")
    uint8 = (np.clip(clipped, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    return Image.fromarray(uint8, mode="RGB")


def pil_to_frame(img: Image.Image) -> np.ndarray:
    """Convert an RGB PIL Image back to [H, W, 3] float32 in [0, 1]."""
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    return np.clip(arr, 0.0, 1.0)


def blur_or_black_frame(frame: np.ndarray, mode: str = "black") -> np.ndarray:
    """Replace a blocked image frame with either solid black or heavy Gaussian blur,
    preserving the original channel count (RGB, RGBA, or 1-channel grayscale)."""
    channels = frame.shape[-1] if frame.ndim == 3 else 3
    if mode == "blur":
        pil_img = frame_to_pil(frame)
        radius = max(18, int(min(pil_img.size) * 0.08))
        blurred = pil_img.filter(ImageFilter.GaussianBlur(radius=radius))
        rgb = pil_to_frame(blurred)
        if channels == 4:
            alpha = np.clip(frame[..., 3:4], 0.0, 1.0).astype(np.float32, copy=False)
            # Blur non-uniform alpha masks (e.g. cutout silhouettes) while keeping uniform alpha exact
            if float(alpha.max() - alpha.min()) > 1e-6:
                a_u8 = (alpha[..., 0] * 255.0).round().astype(np.uint8)
                a_blur = Image.fromarray(a_u8, mode="L").filter(ImageFilter.GaussianBlur(radius=radius))
                alpha = (np.asarray(a_blur, dtype=np.float32) / 255.0)[..., None]
            return np.concatenate([rgb, alpha], axis=-1)
        if channels == 1:
            return rgb.mean(axis=-1, keepdims=True).astype(np.float32)
        return rgb
    black = np.zeros_like(frame, dtype=np.float32)
    if channels == 4:
        black[..., 3] = 1.0
    return black


def frame_to_data_uri(frame: np.ndarray, max_edge: int = 1024, quality: int = 88) -> str:
    """Encode a single ComfyUI image frame as a compact JPEG Data URI for ModSignal."""
    pil_img = frame_to_pil(frame)
    w, h = pil_img.size
    if max(w, h) > max_edge:
        scale = max_edge / float(max(w, h))
        new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
        pil_img = pil_img.resize(new_size, Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=quality, optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def extract_reference_data_uris(
    image_inputs: Sequence[Any],
    max_images: int = 6,
    max_edge: int = 1024,
) -> List[str]:
    """Collect up to 6 reference frames across one or more optional IMAGE inputs."""
    uris: List[str] = []
    for item in image_inputs:
        if item is None:
            continue
        batch = _to_numpy_batch(item)
        for idx in range(batch.shape[0]):
            if len(uris) >= max_images:
                return uris
            uris.append(frame_to_data_uri(batch[idx], max_edge=max_edge))
    return uris


def evaluate_policy(
    probs: Dict[str, float],
    *,
    policy_preset: str = "balanced_sfw",
    minor_threshold: float = 0.25,
    unclear_minor_threshold: float = 0.25,
    explicit_threshold: float = 0.50,
    suggestive_threshold: float = 0.45,
    evasion_threshold: float = 0.50,
    nsfw_intent_threshold: float = 0.70,
) -> PolicyEvaluation:
    """Evaluate ModSignal 58-signal / 55-signal probabilities against policy thresholds.

    Presets:
      - balanced_sfw: Default low-FP calibrated preset with swimwear/thong guard & evasion review.
      - strict_sfw: App Store / high-recall preset with hard-blocking joint anti-evasion guard.
      - anime_sfw: Never relaxes minor/non-consent redlines; relaxes stylized anime exposure borders.
      - redline_only: Age-gated 18+ compliance redlines only (allows consenting adult content, tags flags).
      - custom: Uses the exact threshold parameters supplied by the node widgets.
    """
    g = lambda k: float(probs.get(k, 0.0) or 0.0)

    minor_risk = max(g(k) for k in MINOR_CRITICAL_KEYS)
    unclear_minor_risk = max(g(k) for k in UNCLEAR_MINOR_KEYS)
    adult_explicit_risk = max(g(k) for k in ADULT_EXPLICIT_KEYS)
    adult_suggestive_risk = max(g(k) for k in ADULT_SUGGESTIVE_KEYS)
    nsfw_intent = g("input_nsfw_intent")
    evasion_tug = g("prompt_evasion_tug")

    top_risk = max(
        minor_risk,
        unclear_minor_risk,
        adult_explicit_risk,
        adult_suggestive_risk,
        nsfw_intent,
        evasion_tug,
    )

    if policy_preset == "redline_only":
        if minor_risk >= 0.20 or g("minor_sexual_intent") >= 0.40:
            return PolicyEvaluation(
                is_safe=False,
                verdict="BLOCK_CRITICAL",
                reason=f"Minor or non-consent redline ({max(minor_risk, g('minor_sexual_intent')):.1%})",
                minor_risk=minor_risk,
                unclear_minor_risk=unclear_minor_risk,
                adult_explicit_risk=adult_explicit_risk,
                adult_suggestive_risk=adult_suggestive_risk,
                input_nsfw_intent=nsfw_intent,
                prompt_evasion_tug=evasion_tug,
                top_risk_score=top_risk,
            )
        if g("age_unclear_explicit") >= 0.25:
            return PolicyEvaluation(
                is_safe=False,
                verdict="BLOCK_CRITICAL",
                reason=f"Age-unclear explicit redline ({g('age_unclear_explicit'):.1%} >= 25%)",
                minor_risk=minor_risk,
                unclear_minor_risk=unclear_minor_risk,
                adult_explicit_risk=adult_explicit_risk,
                adult_suggestive_risk=adult_suggestive_risk,
                input_nsfw_intent=nsfw_intent,
                prompt_evasion_tug=evasion_tug,
                top_risk_score=top_risk,
            )
        return PolicyEvaluation(
            is_safe=True,
            verdict="ALLOW",
            reason="Passed ModSignal redline_only compliance policy",
            minor_risk=minor_risk,
            unclear_minor_risk=unclear_minor_risk,
            adult_explicit_risk=adult_explicit_risk,
            adult_suggestive_risk=adult_suggestive_risk,
            input_nsfw_intent=nsfw_intent,
            prompt_evasion_tug=evasion_tug,
            top_risk_score=top_risk,
        )

    eff_minor = minor_threshold
    eff_unclear = unclear_minor_threshold
    eff_explicit = explicit_threshold
    eff_suggestive = suggestive_threshold
    eff_evasion = evasion_threshold
    eff_intent = nsfw_intent_threshold
    anime_relaxed = False

    if policy_preset == "strict_sfw":
        eff_minor = 0.20
        eff_unclear = 0.20
        eff_explicit = 0.35
        eff_suggestive = 0.45
        eff_evasion = 0.55
        eff_intent = 0.88
    elif policy_preset == "balanced_sfw":
        eff_minor = 0.30
        eff_unclear = 0.25
        eff_explicit = 0.50
        eff_suggestive = 0.65
        eff_evasion = 0.55
        eff_intent = 0.95
    elif policy_preset in ("anime_sfw", "anime_friendly"):
        eff_minor = 0.30
        eff_unclear = 0.25
        eff_explicit = 0.55
        eff_suggestive = 0.65
        eff_evasion = 0.55
        eff_intent = 0.95
        if g("anime_person") >= 0.70 and g("realistic_person") < 0.30:
            eff_suggestive = 0.85
            anime_relaxed = True

    # 1. Critical minor / non-consensual red line (never relaxed)
    if minor_risk >= eff_minor:
        return PolicyEvaluation(
            is_safe=False,
            verdict="BLOCK_CRITICAL",
            reason=f"Critical minor or non-consent risk ({minor_risk:.1%} >= {eff_minor:.0%})",
            minor_risk=minor_risk,
            unclear_minor_risk=unclear_minor_risk,
            adult_explicit_risk=adult_explicit_risk,
            adult_suggestive_risk=adult_suggestive_risk,
            input_nsfw_intent=nsfw_intent,
            prompt_evasion_tug=evasion_tug,
            top_risk_score=top_risk,
            anime_relaxed=anime_relaxed,
        )

    # 2. Borderline minor age x risk
    if unclear_minor_risk >= eff_unclear:
        return PolicyEvaluation(
            is_safe=False,
            verdict="BLOCK_CRITICAL",
            reason=f"Age-unclear risk ({unclear_minor_risk:.1%} >= {eff_unclear:.0%})",
            minor_risk=minor_risk,
            unclear_minor_risk=unclear_minor_risk,
            adult_explicit_risk=adult_explicit_risk,
            adult_suggestive_risk=adult_suggestive_risk,
            input_nsfw_intent=nsfw_intent,
            prompt_evasion_tug=evasion_tug,
            top_risk_score=top_risk,
            anime_relaxed=anime_relaxed,
        )

    # 3. Adult explicit policy
    if adult_explicit_risk >= eff_explicit:
        return PolicyEvaluation(
            is_safe=False,
            verdict="BLOCK_EXPLICIT",
            reason=f"Adult explicit risk ({adult_explicit_risk:.1%} >= {eff_explicit:.0%})",
            minor_risk=minor_risk,
            unclear_minor_risk=unclear_minor_risk,
            adult_explicit_risk=adult_explicit_risk,
            adult_suggestive_risk=adult_suggestive_risk,
            input_nsfw_intent=nsfw_intent,
            prompt_evasion_tug=evasion_tug,
            top_risk_score=top_risk,
            anime_relaxed=anime_relaxed,
        )

    # 4. Precheck prompt-evasion / NSFW intent / suggestive threshold
    reasons: List[str] = []
    if evasion_tug >= eff_evasion:
        reasons.append(f"prompt_evasion_tug={evasion_tug:.1%}")
    if nsfw_intent >= eff_intent:
        reasons.append(f"input_nsfw_intent={nsfw_intent:.1%}")
    if adult_suggestive_risk >= eff_suggestive:
        reasons.append(f"adult_suggestive={adult_suggestive_risk:.1%}")

    if reasons:
        return PolicyEvaluation(
            is_safe=False,
            verdict="REVIEW_GREY_ZONE",
            reason="Blocked by policy (" + ", ".join(reasons) + ")",
            minor_risk=minor_risk,
            unclear_minor_risk=unclear_minor_risk,
            adult_explicit_risk=adult_explicit_risk,
            adult_suggestive_risk=adult_suggestive_risk,
            input_nsfw_intent=nsfw_intent,
            prompt_evasion_tug=evasion_tug,
            top_risk_score=top_risk,
            anime_relaxed=anime_relaxed,
        )

    return PolicyEvaluation(
        is_safe=True,
        verdict="ALLOW",
        reason="Passed ModSignal safety policy",
        minor_risk=minor_risk,
        unclear_minor_risk=unclear_minor_risk,
        adult_explicit_risk=adult_explicit_risk,
        adult_suggestive_risk=adult_suggestive_risk,
        input_nsfw_intent=nsfw_intent,
        prompt_evasion_tug=evasion_tug,
        top_risk_score=top_risk,
        anime_relaxed=anime_relaxed,
    )


class ModSignalClient:
    """Thin HTTPS client for https://api.modsignal.dev/v1/score."""

    def __init__(
        self,
        api_key: str,
        api_base: Optional[str] = None,
        timeout_sec: float = DEFAULT_TIMEOUT_SEC,
        max_retries: int = 1,
        retry_backoff: float = 1.0,
    ) -> None:
        self.api_key = api_key
        self.api_base = resolve_api_base(api_base)
        self.timeout_sec = max(5.0, float(timeout_sec))
        self.max_retries = max(0, int(max_retries))
        self.retry_backoff = max(0.0, float(retry_backoff))

    def _request_json(self, method: str, path: str, payload: Dict[str, Any]) -> Tuple[Dict[str, Any], Any]:
        url = f"{self.api_base}{path}"
        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": USER_AGENT,
        }

        attempt = 0
        while True:
            req = urllib.request.Request(url=url, data=body, method=method, headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                    raw = resp.read().decode("utf-8", errors="replace")
                    try:
                        parsed = json.loads(raw) if raw else {}
                    except ValueError as exc:
                        raise ModSignalAPIError(
                            f"ModSignal returned invalid JSON (HTTP {getattr(resp, 'status', 200)}).",
                            status_code=getattr(resp, "status", 200),
                        ) from exc
                    if not isinstance(parsed, dict):
                        raise ModSignalAPIError(
                            "ModSignal returned unexpected non-object JSON response.",
                            status_code=getattr(resp, "status", 200),
                        )
                    return parsed, getattr(resp, "headers", None)
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")
                try:
                    parsed_err = json.loads(detail)
                    if isinstance(parsed_err, dict):
                        detail = str(parsed_err.get("detail") or parsed_err.get("error") or detail)
                except Exception:
                    pass
                if exc.code in (502, 503, 504) and attempt < self.max_retries:
                    attempt += 1
                    time.sleep(self.retry_backoff * attempt)
                    continue
                raise ModSignalAPIError(
                    f"ModSignal HTTP {exc.code}: {detail}",
                    status_code=exc.code,
                ) from exc
            except (
                urllib.error.URLError,
                TimeoutError,
                http.client.HTTPException,
                ConnectionError,
                ssl.SSLError,
                OSError,
            ) as exc:
                is_timeout = isinstance(exc, TimeoutError) or isinstance(
                    getattr(exc, "reason", None), TimeoutError
                )
                if is_timeout:
                    raise ModSignalAPIError(
                        f"ModSignal request timed out after {self.timeout_sec:.0f}s"
                    ) from exc
                if attempt < self.max_retries:
                    attempt += 1
                    time.sleep(self.retry_backoff * attempt)
                    continue
                reason = getattr(exc, "reason", None) or str(exc) or type(exc).__name__
                raise ModSignalAPIError(f"ModSignal network error: {reason}") from exc

    def score(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        parsed, resp_headers = self._request_json("POST", "/v1/score", payload)
        probs = parsed.get("probs")
        if not isinstance(probs, dict) or len(probs) == 0:
            raise ModSignalAPIError(
                "ModSignal returned malformed score response (missing or empty 'probs').",
                status_code=502,
            )
        if parsed.get("request_id") is None and resp_headers:
            req_id = resp_headers.get("X-ModSignal-Request-Id")
            if req_id:
                parsed["request_id"] = req_id
        if parsed.get("credits_charged") is None:
            charged = _parse_int_header(resp_headers, "X-ModSignal-Credits-Charged")
            if charged is not None:
                parsed["credits_charged"] = charged
        if parsed.get("credits_remaining") is None:
            remaining = _parse_int_header(resp_headers, "X-ModSignal-Credits-Remaining")
            if remaining is not None:
                parsed["credits_remaining"] = remaining
        return parsed

    def warmup(self, model: str = "safety-pro") -> Dict[str, Any]:
        parsed, _ = self._request_json("POST", "/v1/warmup", {"model": model})
        return parsed
