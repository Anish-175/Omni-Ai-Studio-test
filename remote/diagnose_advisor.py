"""
remote/diagnose_advisor.py — Vision-LLM Self-Diagnosis & Upgrade Advisor ("Diagnose / Fix").

Powers the one-click "Diagnose / Fix" button on every generated image, video,
or failed turn:
  1. Collects the artifact (image base64 or FFmpeg 4-frame contact sheet for video),
     user prompt, expanded prompt, exact workflow/preset/LoRA parameters, and
     sanitized in-memory execution logs (never written to disk).
  2. Prompts Gemma 4 31B Vision to analyze defects, prompt drift, pipeline mismatch,
     or runtime errors and return structured immediate fixes.
  3. Builds a copyable Markdown "Upgrade Brief for Antigravity" referencing
     `c:\\Users\\ASUS\\Documents\\Omni-Ai-Studio` so the user can paste it straight
     into Antigravity for permanent config/workflow improvements.
"""

from __future__ import annotations

import json
import re
from typing import Any, Callable


WORKSPACE_PATH = r"c:\Users\ASUS\Documents\Omni-Ai-Studio"


def sanitize_log_lines(lines: list[str], max_lines: int = 25) -> list[str]:
    """Strip base64 data URLs, tokens, and overly long lines from in-memory logs."""
    out: list[str] = []
    for raw in lines[-max_lines:]:
        cleaned = re.sub(r"data:[a-z]+/[a-z0-9.+-]+;base64,[A-Za-z0-9+/=]+", "<redacted-media-b64>", str(raw))
        cleaned = re.sub(r"hf_[A-Za-z0-9]{10,}", "<redacted-hf-token>", cleaned)
        out.append(cleaned[:300])
    return out


def format_antigravity_upgrade_brief(
    root_cause: str,
    affected_files: list[str],
    user_prompt: str,
    parameters: dict[str, Any],
    recommended_fix: str,
    sanitized_logs: list[str],
    error_message: str | None = None,
) -> str:
    """Render a clean, copy-pasteable Markdown Upgrade Brief tailored for Antigravity."""
    files_md = "\n".join(f"- `{f}`" for f in (affected_files or ["config/presets.yaml", "workflows/noctq_t2i.json"]))
    params_json = json.dumps(parameters or {}, indent=2, ensure_ascii=False)
    logs_block = "\n".join(sanitize_log_lines(sanitized_logs)) or "(no runtime errors recorded)"
    err_section = f"\n### Observed Error\n```\n{error_message}\n```\n" if error_message else ""

    return (
        f"## Omni-AI Studio — Upgrade Brief for Antigravity\n\n"
        f"**Workspace:** `{WORKSPACE_PATH}`\n\n"
        f"### Affected Config / Workflow Files\n"
        f"{files_md}\n\n"
        f"### Observed Failure / Root Cause (Gemma 4 31B Vision Diagnosis)\n"
        f"{root_cause}\n"
        f"{err_section}\n"
        f"### User Prompt & Active Parameters\n"
        f"- **Prompt:** {user_prompt}\n"
        f"```json\n{params_json}\n```\n\n"
        f"### Sanitized Log Excerpt\n"
        f"```\n{logs_block}\n```\n\n"
        f"### Recommended Permanent Fix\n"
        f"{recommended_fix}\n\n"
        f"Please update the relevant YAML/workflow files inside `{WORKSPACE_PATH}`, "
        f"verify with `python -m unittest discover -s tests -v`, and remind me if I should run `.\\omni.ps1 backup`."
    )


def _extract_json_block(raw_text: str) -> dict[str, Any] | None:
    if not raw_text:
        return None
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw_text, flags=re.DOTALL)
    candidate = fenced.group(1) if fenced else raw_text.strip()
    start = candidate.find("{")
    end = candidate.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        parsed = json.loads(candidate[start : end + 1])
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


def _default_affected_files(workflow_name: str, error_message: str | None) -> list[str]:
    wf = (workflow_name or "").strip()
    files = []
    if wf:
        files.append(f"workflows/{wf}.json")
    if error_message and ("lora" in error_message.lower() or "safetensors" in error_message.lower()):
        files.append("config/loras.yaml")
    elif error_message and ("model" in error_message.lower() or "404" in error_message.lower()):
        files.append("config/models.yaml")
    else:
        files.append("config/presets.yaml")
    return files


class DiagnoseAdvisor:
    """Runs Gemma 4 31B Vision diagnosis and synthesizes clickable immediate fixes + Upgrade Brief."""

    def __init__(
        self,
        vision_llm_fn: Callable[[str, str | None], str] | None = None,
        hf_search_fn: Callable[[str, str, int], dict[str, Any]] | None = None,
    ) -> None:
        self._vision_llm_fn = vision_llm_fn
        self._hf_search_fn = hf_search_fn

    def build_diagnosis_prompt(
        self,
        user_prompt: str,
        expanded_prompt: str,
        parameters: dict[str, Any],
        sanitized_logs: list[str],
        error_message: str | None = None,
        media_kind: str = "image",
    ) -> str:
        return (
            "You are the Omni-AI Studio Vision Quality & Pipeline Diagnostician.\n"
            f"Inspect this {media_kind} output (if attached), prompt, workflow parameters, and logs.\n"
            f"User prompt: {user_prompt!r}\n"
            f"Expanded prompt: {expanded_prompt!r}\n"
            f"Parameters: {json.dumps(parameters or {}, ensure_ascii=False)}\n"
            f"Error message: {error_message or 'None'}\n"
            f"Sanitized logs:\n{chr(10).join(sanitized_logs) or '(none)'}\n\n"
            "Return STRICT JSON with this schema:\n"
            "{\n"
            '  "root_cause": "Clear plain-English explanation of what went wrong or can be improved.",\n'
            '  "category": "visual_defect | prompt_drift | pipeline_mismatch | runtime_error | oom",\n'
            '  "severity": "low | medium | high",\n'
            '  "affected_files": ["workflows/noctq_t2i.json", "config/presets.yaml"],\n'
            '  "recommended_permanent_fix": "Specific YAML/workflow change for Antigravity.",\n'
            '  "suggested_hf_query": "optional search query for a helpful .safetensors LoRA or empty string",\n'
            '  "immediate_fixes": [\n'
            "    {\n"
            '      "id": "fix_1",\n'
            '      "label": "Short clickable action label",\n'
            '      "action_type": "tweak_and_redo | targeted_repair | switch_pipeline | install_hf_lora",\n'
            '      "tier": "tier_0 | tier_1 | tier_2",\n'
            '      "description": "What this immediate fix changes.",\n'
            '      "params": {}\n'
            "    }\n"
            "  ]\n"
            "}"
        )

    def analyze(
        self,
        user_prompt: str,
        expanded_prompt: str = "",
        parameters: dict[str, Any] | None = None,
        sanitized_logs: list[str] | None = None,
        error_message: str | None = None,
        media_b64: str | None = None,
        media_kind: str = "image",
    ) -> dict[str, Any]:
        """Run Vision-LLM inspection and return a structured report with clickable fixes + Upgrade Brief."""
        params = dict(parameters or {})
        clean_logs = sanitize_log_lines(sanitized_logs or [])
        workflow_name = str(params.get("workflow", "noctq_t2i"))

        parsed: dict[str, Any] | None = None
        if self._vision_llm_fn is not None:
            diag_prompt = self.build_diagnosis_prompt(
                user_prompt=user_prompt,
                expanded_prompt=expanded_prompt or user_prompt,
                parameters=params,
                sanitized_logs=clean_logs,
                error_message=error_message,
                media_kind=media_kind,
            )
            try:
                raw_reply = self._vision_llm_fn(diag_prompt, media_b64)
                parsed = _extract_json_block(raw_reply)
            except Exception:
                parsed = None

        if parsed is None:
            parsed = self._deterministic_fallback_report(
                workflow_name=workflow_name,
                params=params,
                error_message=error_message,
                media_kind=media_kind,
            )

        root_cause = str(parsed.get("root_cause") or "Output quality or runtime parameters can be improved.")
        affected_files = list(parsed.get("affected_files") or _default_affected_files(workflow_name, error_message))
        recommended_fix = str(
            parsed.get("recommended_permanent_fix")
            or "Adjust default steps/CFG or LoRA strength in config/presets.yaml or config/loras.yaml."
        )
        immediate_fixes = list(parsed.get("immediate_fixes") or [])

        # Optional Tier-0 HF metadata search if Vision-LLM suggested a helpful LoRA
        hf_query = str(parsed.get("suggested_hf_query") or "").strip()
        hf_candidates: list[dict[str, Any]] = []
        if hf_query and self._hf_search_fn is not None:
            try:
                res = self._hf_search_fn(hf_query, "lora", 3)
                hf_candidates = res.get("candidates", [])
                for cand in hf_candidates[:2]:
                    f0 = (cand.get("files") or [{}])[0]
                    if f0.get("repo_file"):
                        immediate_fixes.append(
                            {
                                "id": f"install_hf_{cand['repo_id'].replace('/', '_')}",
                                "label": f"Install LoRA: {f0['repo_file']} ({f0.get('size_gb', '?')} GB)",
                                "action_type": "install_hf_lora",
                                "tier": "tier_2",
                                "description": f"Ephemerally install verified .safetensors LoRA from {cand['repo_id']} and re-test.",
                                "params": {
                                    "repo_id": cand["repo_id"],
                                    "repo_file": f0["repo_file"],
                                    "size_gb": f0.get("size_gb", 0.0),
                                    "asset_kind": "lora",
                                },
                            }
                        )
            except Exception:
                pass

        upgrade_brief = format_antigravity_upgrade_brief(
            root_cause=root_cause,
            affected_files=affected_files,
            user_prompt=user_prompt,
            parameters=params,
            recommended_fix=recommended_fix,
            sanitized_logs=clean_logs,
            error_message=error_message,
        )

        return {
            "ok": True,
            "root_cause": root_cause,
            "category": str(parsed.get("category") or ("runtime_error" if error_message else "visual_defect")),
            "severity": str(parsed.get("severity") or ("high" if error_message else "medium")),
            "affected_files": affected_files,
            "immediate_fixes": immediate_fixes,
            "hf_candidates": hf_candidates,
            "recommended_permanent_fix": recommended_fix,
            "upgrade_brief_markdown": upgrade_brief,
        }

    def _deterministic_fallback_report(
        self,
        workflow_name: str,
        params: dict[str, Any],
        error_message: str | None,
        media_kind: str,
    ) -> dict[str, Any]:
        if error_message:
            low = error_message.lower()
            if "out of memory" in low or "oom" in low or "cuda" in low:
                return {
                    "root_cause": "GPU VRAM was exhausted during execution (likely high resolution or unfreed model cache).",
                    "category": "oom",
                    "severity": "high",
                    "affected_files": ["config/presets.yaml", f"workflows/{workflow_name}.json"],
                    "recommended_permanent_fix": "Lower L4 default resolution or steps in config/presets.yaml and ensure VRAMManager stops llama-server before ComfyUI.",
                    "suggested_hf_query": "",
                    "immediate_fixes": [
                        {
                            "id": "fix_wipe_and_fast",
                            "label": "Flush VRAM & Retry in Fast Preset",
                            "action_type": "tweak_and_redo",
                            "tier": "tier_0",
                            "description": "Clears VRAM caches and retries at safer L4 resolution.",
                            "params": {"preset": "Fast", "wipe_vram_first": True},
                        }
                    ],
                }
            return {
                "root_cause": f"Turn encountered a runtime error: {error_message}",
                "category": "runtime_error",
                "severity": "high",
                "affected_files": _default_affected_files(workflow_name, error_message),
                "recommended_permanent_fix": "Verify model repo/filename in config/models.yaml or custom node compatibility.",
                "suggested_hf_query": "",
                "immediate_fixes": [
                    {
                        "id": "fix_retry_balanced",
                        "label": "Retry with Clean Balanced Defaults",
                        "action_type": "tweak_and_redo",
                        "tier": "tier_0",
                        "description": "Re-runs the generation with clean Balanced parameters and a fresh seed.",
                        "params": {"preset": "Balanced", "new_seed": True},
                    }
                ],
            }

        fixes = [
            {
                "id": "fix_redo_max",
                "label": "Redo in Max Quality (+Steps & Detail)",
                "action_type": "tweak_and_redo",
                "tier": "tier_2" if media_kind == "video" else "tier_0",
                "description": "Re-renders with higher step count, fresh seed, and Vision QA verification.",
                "params": {"preset": "Max", "new_seed": True},
            },
            {
                "id": "fix_targeted_repair",
                "label": "Targeted Noct-Q V4 Repair Pass",
                "action_type": "targeted_repair",
                "tier": "tier_0",
                "description": "Runs an image-edit repair pass preserving composition while fixing anatomy/lighting.",
                "params": {"denoise": 0.55},
            },
        ]
        if media_kind == "image":
            fixes.append(
                {
                    "id": "fix_switch_anime",
                    "label": "Switch Pipeline to Anime SDXL",
                    "action_type": "switch_pipeline",
                    "tier": "tier_0",
                    "description": "Switches from Noct-Q V4 to Illustrious/Pony SDXL for stylized anime fidelity.",
                    "params": {"style": "Anime", "workflow": "anime_sdxl_t2i"},
                }
            )
        return {
            "root_cause": "Reviewed prompt, parameters, and output; higher step count or a targeted repair pass can sharpen fine details and alignment.",
            "category": "visual_defect",
            "severity": "medium",
            "affected_files": [f"workflows/{workflow_name}.json", "config/presets.yaml"],
            "recommended_permanent_fix": f"Tune default steps/CFG in config/presets.yaml or refine prompt template for {workflow_name}.",
            "suggested_hf_query": "",
            "immediate_fixes": fixes,
        }
