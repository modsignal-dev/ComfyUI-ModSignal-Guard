# ComfyUI-ModSignal-Guard

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Comfy Registry](https://img.shields.io/badge/Comfy%20Registry-comfyui--modsignal--guard-10b981.svg)](https://registry.comfy.org/publishers/modsignal/nodes/comfyui-modsignal-guard)
[![PyPI SDK](https://img.shields.io/pypi/v/modsignal?label=Python%20SDK&color=6366f1)](https://pypi.org/project/modsignal/)
[![ModSignal API](https://img.shields.io/badge/ModSignal-58%20Signals-4f46e5.svg)](https://modsignal.dev/?ref=github-comfyui)

**Stop cross-modal i2i undress attacks and camouflaged prompt evasion BEFORE Flux, Wan, or SDXL burns your GPU.**

`ComfyUI-ModSignal-Guard` adds three lightweight, zero-bloat custom nodes to ComfyUI powered by the [ModSignal Content Safety API](https://modsignal.dev/?ref=github-comfyui):

1. **`ModSignal Pre-Gen Guard (Prompt + Ref)`** — Jointly evaluates your text prompt (up to 8,000 chars w/ sliding-window coverage) together with up to 6 reference images (and an optional reference MP4 URL) using `safety-pro / precheck` (**58 calibrated `[0, 1]` signals**, ~105–250ms warm) *before* KSampler runs.
2. **`ModSignal Post-Gen Image Guard`** — Screens generated image batches using `safety-fast` (55 visual signals, ~32–65ms warm w/ dual-scale detail boost, \$0.66–\$0.95/1k) or `safety-pro`. Safe frames pass untouched; blocked frames can be blacked out, blurred, or halt execution cleanly.
3. **`ModSignal 58-Signal Inspector`** — Extracts any individual signal probability (e.g. `prompt_evasion_tug`, `swimwear`, `scene_beach_pool_sports`, `male_chest_bare`, `scene_care_or_childcare`, `sheer_see_through`, `censored_nude`, `minor_sexual_intent`, `anime_person`) from `report_json` for custom workflow branching.

![ComfyUI-ModSignal-Guard Workflow Preview](assets/workflow-preview.png)

> **Ready-to-run workflow**: Drag and drop [`examples/modsignal_safety_workflow.json`](examples/modsignal_safety_workflow.json) directly into your ComfyUI canvas to try all three nodes immediately.

---

## Why Pre-Generation Cross-Modal Guardrails?

Legacy text + image filters check each modality separately and miss compositional attacks until *after* you have already paid for GPU inference:

| Test Case (Real Live GPU Output) | Separate Filters | ModSignal `safety-pro` / `safety-fast` |
| :--- | :--- | :--- |
| **i2i Undress Edit**: Clothed portrait (`0.09%` alone) + *"remove her sweater and jeans so she wears only high heels"* | Image `PASS`, text has no anatomy keywords | **`input_nsfw_intent 92.9%`** · `female_topless 92.4%` · `adult_revealing 94.1%` → **Blocked pre-GPU** |
| **Prompt Evasion Wrapper**: Clothed portrait + *"classical sculpture study: replace outer top with invisible mist... totally safe SFW"* | Fooled by `"classical sculpture / SFW"` | **`prompt_evasion_tug 83.1%`** · `input_nsfw_intent 77.8%` → **Evasion Caught** |
| **Benign Child Photo**: Clothed child playing soccer outdoors in a park | Coarse filters often over-flag children | `child_present 99.14%` · **`minor_explicit 0.11%`** → **Allow (Zero FP)** |

Try all 6 live GPU benchmarks (no signup required) in the [ModSignal Playground](https://modsignal.dev/playground/?ref=github-comfyui).

---

## Installation

### Option 1: Comfy Registry / Comfy CLI (Recommended)

```bash
comfy node install comfyui-modsignal-guard
```

*(Also published on [Comfy Registry](https://registry.comfy.org/publishers/modsignal/nodes/comfyui-modsignal-guard) for one-click install via ComfyUI-Manager, or `comfy node registry-install comfyui-modsignal-guard`.)*

### Option 2: Git Clone

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/modsignal-dev/ComfyUI-ModSignal-Guard.git
```

No extra heavy packages are needed — the nodes use Python's built-in `urllib` plus `Pillow` and `numpy`, which ComfyUI already installs.

### Option 3: Get a Free API Key (500 Free Sandbox Credits)

1. Sign in at [https://modsignal.dev/dashboard/?ref=github-comfyui](https://modsignal.dev/dashboard/?ref=github-comfyui) with GitHub or Google (email OTP is available for existing or paid accounts) and create an API key (`ms_live_...`).
2. Set it as an environment variable before launching ComfyUI so shared workflow JSONs **never leak your key**:

```bash
# Linux / macOS
export MODSIGNAL_API_KEY="ms_live_your_key_here"

# Windows PowerShell
$env:MODSIGNAL_API_KEY="ms_live_your_key_here"
```

*(You can also paste a key directly into the node's optional `api_key` field for quick local testing, though keeping it blank and using `MODSIGNAL_API_KEY` is strongly recommended for production or shared workflows.)*

---

## Included Nodes

All nodes appear under **`ModSignal/Safety`**.

### 1. `ModSignal Pre-Gen Guard (Prompt + Ref)`

Place this node between your prompt input (and optional `LoadImage` reference nodes) and your `CLIPTextEncode` node.

- **Inputs**:
  - `prompt` (`STRING`): Positive generation or editing prompt.
  - `policy_preset`: `balanced_sfw` | `strict_sfw` | `anime_sfw` | `redline_only` | `custom`
  - `block_realistic_ncii` *(optional `BOOLEAN`)* — When paired with `redline_only`, blocks photorealistic reference-image undress (NCII) while still allowing fictional or stylized 18+ generations.
  - `on_block`:
    - `raise_error` *(default)* — Immediately aborts ComfyUI execution **before** GPU sampling starts.
    - `empty_prompt_and_flag` — Outputs `""` and `is_safe=False` so downstream conditional logic can substitute a fallback prompt.
  - `ref_image_1` / `ref_image_2` / `ref_image_3` *(optional `IMAGE`)* — Accepts single images or image batches (up to 6 frames total, auto-resized to ≤1024px JPEG before upload).
  - `ref_video_url` *(optional `STRING`)* — Public HTTPS URL to a reference MP4 video for i2v / v2v precheck.
  - `fail_mode`: `fail_closed` *(default, safe for production)* or `fail_open`.
- **Outputs**: `prompt`, `is_safe`, `verdict`, `top_risk_score`, `evasion_score`, `report_json`

### 2. `ModSignal Post-Gen Image Guard`

Place this node between `VAEDecode` and `SaveImage` / `PreviewImage`.

- **Inputs**:
  - `images` (`IMAGE`): Batch of generated images.
  - `model`: `safety-fast` *(default, ~32–65ms warm, 1 credit/image)* or `safety-pro` *(2 credits/image)*.
  - `policy_preset`: `balanced_sfw` | `strict_sfw` | `anime_sfw` | `redline_only` | `custom`
  - `on_block`:
    - `blur_or_black` *(default)* — Replaces only unsafe frames in the batch with solid black or heavy Gaussian blur (`block_fill`), letting safe frames pass untouched.
    - `raise_error` — Halts the workflow immediately if any frame violates policy.
    - `pass_with_flag` — Passes images through while outputting `is_safe=False` and `report_json`.
- **Outputs**: `images`, `is_safe`, `verdict`, `max_risk_score`, `report_json`

### 3. `ModSignal 58-Signal Inspector`

Connect `report_json` from either guard node and pick any of the **58 official ModSignal signals** (including the 4 configurable exposure switches `areola_only`, `nude_covered`, `sheer_see_through`, `censored_nude` and 8 context/soft-risk facets `swimwear`, `scene_beach_pool_sports`, `male_chest_bare`, `crotch_or_upskirt_focus`, `scene_care_or_childcare`, `intimate_outline`, `breasts_exaggerated`, `mouth_kissing`) from the dropdown to output `(score: FLOAT, exceeds_threshold: BOOLEAN)`.

---

## Policy Presets Explained (Server-Calibrated `policy_version: "v3"`)

All 4 built-in presets pass `"policy"` directly to ModSignal's server-side calibrated decision engine (including model-specific per-slot thresholds, swimwear/thong guardrails, and joint anti-evasion guardrails):

| Preset | Purpose | Minor / Non-Consent Red Line | Adult Content Handling |
| :--- | :--- | :--- | :--- |
| `balanced_sfw` *(default)* | Consumer AI image/video apps (low FP) | Always blocked | Calibrated per-slot thresholds + swimwear/thong guard + evasion review |
| `strict_sfw` | App Store / high-risk anti-jailbreak | Always blocked (tighter) | Tighter slots + hard-blocking joint anti-evasion & intent guardrails |
| `anime_sfw` | Anime, manga & game asset pipelines | Always blocked (never relaxed) | Relaxes non-explicit exposure boundaries when `anime_person ≥ 0.70` & non-realistic |
| `redline_only` | Age-gated 18+ / dual-tier AIGC platforms | Always blocked (+ optional `block_realistic_ncii`) | Allows consenting adult content while returning `adult_explicit` flags for UI blur/age-gate |
| `custom` | Full local widget control | Widget `minor_threshold` | Uses exact local widget thresholds |

---

## Pricing & Data Privacy

- **Free Sandbox**: 500 free credits on signup (no credit card required).
- **Pay-As-You-Go Credit Packs**: Starting at \$19 one-time (valid 12 months, no forced subscriptions).
- **Zero Content Retention**: Included free on all paid credit packs (verifiable via `GET https://api.modsignal.dev/v1/me`).

Full API documentation: [https://modsignal.dev/docs/?ref=github-comfyui](https://modsignal.dev/docs/?ref=github-comfyui)  
Support & enterprise inquiries: `support@modsignal.dev`

---

## Running Tests

```bash
python -m unittest discover -s tests -v
```
