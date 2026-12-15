"""
remote/comfy_runner.py — Config-Driven ComfyUI Workflow Hydrator & Executor.

Loads declarative JSON templates from `workflows/*.json`, resolves active model
filenames and presets from `config/models.yaml`, `config/loras.yaml`, and
`config/presets.yaml`, dynamically chains active LoRAs (`LoraLoaderModelOnly`),
guarantees 16-pixel-aligned dimensions and `save_metadata: false`, and submits
to the local headless ComfyUI API (`127.0.0.1:8188`).
"""

from __future__ import annotations

import copy
import json
import random
import re
import time
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Callable

from host.config_loader import ConfigLoader


PLACEHOLDER_RE = re.compile(r"^\{\{([A-Z0-9_]+)\}\}$")
ANY_PLACEHOLDER_RE = re.compile(r"\{\{[A-Z0-9_]+\}\}")


def align_16(value: int, minimum: int = 256) -> int:
    """Round an image/video dimension down to the nearest multiple of 16."""
    v = max(minimum, int(value))
    return v - (v % 16)


class WorkflowError(ValueError):
    """Raised when a ComfyUI workflow template fails hydration or validation."""


class ComfyWorkflowRunner:
    """Hydrates declarative ComfyUI workflow JSON templates and executes them."""

    def __init__(
        self,
        project_root: str | Path,
        comfy_url: str = "http://127.0.0.1:8188",
        quant_tier: str = "l4",
    ) -> None:
        self.project_root = Path(project_root)
        self.comfy_url = comfy_url.rstrip("/")
        self.quant_tier = quant_tier
        self.loader = ConfigLoader(self.project_root)
        self.reload_configs()

    def reload_configs(self) -> None:
        bundle = self.loader.load_bundle()
        self.models_cfg = bundle["models"]
        self.loras_cfg = bundle["loras"]
        self.presets_cfg = bundle["presets"]
        self.workflows = bundle["workflows"]

    def resolve_dimensions(
        self,
        aspect_ratio: str = "16:9",
        kind: str = "image",
        preset_name: str = "Balanced",
    ) -> tuple[int, int]:
        """Resolve 16-pixel-aligned `(width, height)` from `config/presets.yaml`."""
        ratios = self.presets_cfg["aspect_ratios"]
        chosen_ratio = aspect_ratio if aspect_ratio in ratios else "16:9"
        base_w, base_h = ratios[chosen_ratio][kind]
        preset = self.presets_cfg["presets"].get(preset_name) or self.presets_cfg["presets"]["Balanced"]
        if kind == "image":
            scale = float(preset["image"].get("resolution_scale", 1.0))
            return align_16(int(base_w * scale)), align_16(int(base_h * scale))
        # Video: respect Max 720p target while keeping aspect ratio divisible by 16
        if preset["video"].get("upscale_720p"):
            scale = 1.5
            return align_16(int(base_w * scale)), align_16(int(base_h * scale))
        return align_16(int(base_w)), align_16(int(base_h))

    def _model_role_filename(self, model_id: str, role: str, tier: str | None = None) -> str:
        t = tier or self.quant_tier
        entry = self.models_cfg["models"][model_id]
        specs = entry.get(t) or entry["l4"]
        for spec in specs:
            if spec.get("role") == role:
                return Path(str(spec["target_path"])).name
        raise WorkflowError(f"Role {role!r} not found in model {model_id!r} ({t}).")

    def _lora_by_role(self, compatible_tag: str, role: str) -> tuple[str, float]:
        for lora in self.loras_cfg.get("loras", []):
            if compatible_tag in (lora.get("compatible_with") or []) and lora.get("role") == role:
                return Path(str(lora["target_path"])).name, float(lora.get("default_strength", 1.0))
        raise WorkflowError(f"LoRA for {compatible_tag!r} role {role!r} not found in config/loras.yaml.")

    def build_default_tokens(
        self,
        workflow_name: str,
        overrides: dict[str, Any] | None = None,
        preset_name: str = "Balanced",
        style_name: str = "Auto",
        aspect_ratio: str = "16:9",
        tier: str | None = None,
    ) -> dict[str, Any]:
        """Construct the complete token dictionary for any of the 8 workflow templates."""
        ov = dict(overrides or {})
        preset = self.presets_cfg["presets"].get(preset_name) or self.presets_cfg["presets"]["Balanced"]
        style = self.presets_cfg["styles"].get(style_name) or self.presets_cfg["styles"]["Auto"]
        seed = int(ov.get("seed", random.randint(1, 2**31 - 1)))

        raw_pos = str(ov.get("positive_prompt", "")).strip()
        # `style_applied` = the prompt enhancer already folded the style into the prompt,
        # and edit instructions are never wrapped with t2i style boosters.
        if ov.get("style_applied") or workflow_name == "noctq_edit":
            pos_prompt = raw_pos
        else:
            pos_prompt = f"{style.get('prompt_prefix', '')}{raw_pos}{style.get('prompt_suffix', '')}".strip()
        neg_prompt = str(ov.get("negative_prompt", style.get("negative_prompt", "")))

        if workflow_name in ("noctq_t2i", "noctq_edit"):
            w, h = self.resolve_dimensions(aspect_ratio, "image", preset_name)
            # Official Qwen-Image 2.1 graph: t2i uses preset["image"] (cfg 3.0 for Noct-Q V4),
            # edit uses preset["edit"] (cfg 1.0, reference-latent conditioning, full denoise).
            sect_name = "edit" if workflow_name == "noctq_edit" else "image"
            sect = preset.get(sect_name) or {"steps": 25, "cfg": 1.0 if sect_name == "edit" else 3.0,
                                             "sampler": "euler", "scheduler": "simple", "resolution": 1536}
            tokens: dict[str, Any] = {
                "DIFFUSION_MODEL": self._model_role_filename("image_noctq_v4", "diffusion", tier),
                "TEXT_ENCODER": self._model_role_filename("image_noctq_v4", "text_encoder", tier),
                "VAE_MODEL": self._model_role_filename("image_noctq_v4", "vae", tier),
                "POSITIVE_PROMPT": pos_prompt,
                "NEGATIVE_PROMPT": neg_prompt if workflow_name == "noctq_t2i" else str(ov.get("negative_prompt", "")),
                "WIDTH": align_16(int(ov.get("width", w))),
                "HEIGHT": align_16(int(ov.get("height", h))),
                "SEED": seed,
                "STEPS": int(ov.get("steps", sect["steps"])),
                "CFG": float(ov.get("cfg", sect["cfg"])),
                "SAMPLER": str(ov.get("sampler", sect["sampler"])),
                "SCHEDULER": str(ov.get("scheduler", sect["scheduler"])),
                "OUTPUT_PREFIX": str(ov.get("output_prefix", f"omni_{workflow_name}_{seed}")),
            }
            if workflow_name == "noctq_edit":
                tokens["REF_IMAGE_1"] = str(ov.get("ref_image_1", "input_ref_1.png"))
                tokens["REF_IMAGE_2"] = str(ov.get("ref_image_2", ""))
                tokens["REF_IMAGE_3"] = str(ov.get("ref_image_3", ""))
                tokens["EDIT_RESOLUTION"] = int(ov.get("edit_resolution", sect.get("resolution", 1536)))
            return tokens

        if workflow_name == "anime_sdxl_t2i":
            w, h = self.resolve_dimensions(aspect_ratio, "image", preset_name)
            return {
                "CHECKPOINT_MODEL": self._model_role_filename("image_anime_sdxl", "checkpoint", tier),
                "POSITIVE_PROMPT": pos_prompt,
                "NEGATIVE_PROMPT": neg_prompt,
                "WIDTH": align_16(int(ov.get("width", w))),
                "HEIGHT": align_16(int(ov.get("height", h))),
                "SEED": seed,
                "STEPS": int(ov.get("steps", preset["anime"]["steps"])),
                "CFG": float(ov.get("cfg", preset["anime"]["cfg"])),
                "SAMPLER": str(ov.get("sampler", preset["anime"]["sampler"])),
                "SCHEDULER": str(ov.get("scheduler", preset["anime"]["scheduler"])),
                "OUTPUT_PREFIX": str(ov.get("output_prefix", f"omni_anime_{seed}")),
            }

        if workflow_name in ("wan22_i2v", "wan22_t2v"):
            w, h = self.resolve_dimensions(aspect_ratio, "video", preset_name)
            model_id = "video_wan22_i2v" if workflow_name == "wan22_i2v" else "video_wan22_t2v"
            lora_tag = "wan22_i2v" if workflow_name == "wan22_i2v" else "wan22_t2v"
            lora_hi, str_hi = self._lora_by_role(lora_tag, "high_noise")
            lora_lo, str_lo = self._lora_by_role(lora_tag, "low_noise")
            steps = int(ov.get("steps", preset["video"]["i2v_steps"]))
            tokens = {
                "DIFFUSION_HIGH": self._model_role_filename(model_id, "diffusion_high", tier),
                "DIFFUSION_LOW": self._model_role_filename(model_id, "diffusion_low", tier),
                "LORA_HIGH": lora_hi,
                "LORA_HIGH_STRENGTH": float(ov.get("lora_high_strength", str_hi)),
                "LORA_LOW": lora_lo,
                "LORA_LOW_STRENGTH": float(ov.get("lora_low_strength", str_lo)),
                "TEXT_ENCODER": self._model_role_filename("video_wan22_core", "text_encoder", tier),
                "VAE_MODEL": self._model_role_filename("video_wan22_core", "vae", tier),
                "POSITIVE_PROMPT": pos_prompt,
                "NEGATIVE_PROMPT": neg_prompt,
                "WIDTH": align_16(int(ov.get("width", w))),
                "HEIGHT": align_16(int(ov.get("height", h))),
                "NUM_FRAMES": int(ov.get("num_frames", preset["video"]["frames_per_chunk"])),
                "FPS": int(ov.get("fps", preset["video"]["fps"])),
                "SEED": seed,
                "STEPS": steps,
                "SPLIT_STEP": max(1, steps // 2),
                "OUTPUT_PREFIX": str(ov.get("output_prefix", f"omni_{workflow_name}_{seed}")),
            }
            if workflow_name == "wan22_i2v":
                tokens["START_IMAGE"] = str(ov.get("start_image", "start_frame.png"))
            return tokens

        if workflow_name in ("wan22_char_replace", "wan22_restyle"):
            w, h = self.resolve_dimensions(aspect_ratio, "video", preset_name)
            relight_file, relight_str = self._lora_by_role("wan22_animate", "relight")
            distill_file, distill_str = self._lora_by_role("wan22_animate", "distill")
            use_distill = bool(ov.get("use_distill", preset["video"]["animate_use_distill"]))
            tokens = {
                "DIFFUSION_MODEL": self._model_role_filename("video_wan22_animate", "diffusion", tier),
                "LORA_RELIGHT": relight_file,
                "LORA_RELIGHT_STRENGTH": float(ov.get("lora_relight_strength", relight_str)),
                "LORA_DISTILL": distill_file,
                "LORA_DISTILL_STRENGTH": float(distill_str if use_distill else 0.0),
                "TEXT_ENCODER": self._model_role_filename("video_wan22_core", "text_encoder", tier),
                "VAE_MODEL": self._model_role_filename("video_wan22_core", "vae", tier),
                "CLIP_VISION": self._model_role_filename("video_wan22_core", "clip_vision", tier),
                "SOURCE_VIDEO": str(ov.get("source_video", "source.mp4")),
                "POSITIVE_PROMPT": pos_prompt,
                "NEGATIVE_PROMPT": neg_prompt,
                "WIDTH": align_16(int(ov.get("width", w))),
                "HEIGHT": align_16(int(ov.get("height", h))),
                "NUM_FRAMES": int(ov.get("num_frames", preset["video"]["frames_per_chunk"])),
                "SKIP_FRAMES": int(ov.get("skip_frames", 0)),
                "FPS": int(ov.get("fps", preset["video"]["fps"])),
                "CONTINUE_MOTION": bool(ov.get("continue_motion", False)),
                "SEED": seed,
                "STEPS": int(ov.get("steps", preset["video"]["animate_steps"])),
                "CFG": float(ov.get("cfg", 1.0)),
                "OUTPUT_PREFIX": str(ov.get("output_prefix", f"omni_{workflow_name}_{seed}")),
            }
            if workflow_name == "wan22_char_replace":
                tokens["REF_CHARACTER_IMAGE"] = str(ov.get("ref_character_image", "ref_char.png"))
                tokens["SAM2_POSITIVE_COORDS"] = json.dumps(ov.get("sam2_positive_coords", [{"x": 416, "y": 240}]))
                tokens["SAM2_NEGATIVE_COORDS"] = json.dumps(ov.get("sam2_negative_coords", [{"x": 16, "y": 16}]))
                tokens["ANIMATE_MODE"] = str(ov.get("animate_mode", "replace"))
            else:
                tokens["STYLED_KEYFRAME"] = str(ov.get("styled_keyframe", "styled_frame0.png"))
            return tokens

        if workflow_name == "mmaudio_mux":
            return {
                "MMAUDIO_MODEL": self._model_role_filename("audio_mmaudio_v2", "mmaudio_model", tier),
                "MMAUDIO_VAE": self._model_role_filename("audio_mmaudio_v2", "mmaudio_vae", tier),
                "MMAUDIO_SYNCHFORMER": self._model_role_filename("audio_mmaudio_v2", "mmaudio_synchformer", tier),
                "MMAUDIO_CLIP": self._model_role_filename("audio_mmaudio_v2", "mmaudio_clip", tier),
                "SOURCE_VIDEO": str(ov.get("source_video", "silent.mp4")),
                "FPS": int(ov.get("fps", preset["video"]["fps"])),
                "DURATION_SECONDS": float(ov.get("duration_seconds", 4.8)),
                "STEPS": int(ov.get("steps", 25)),
                "CFG": float(ov.get("cfg", 4.5)),
                "SEED": seed,
                "AUDIO_PROMPT": str(ov.get("audio_prompt", pos_prompt or "natural ambient sound matching the scene")),
                "NEGATIVE_AUDIO_PROMPT": str(ov.get("negative_audio_prompt", "distortion, loud static, harsh clipping")),
                "OUTPUT_PREFIX": str(ov.get("output_prefix", f"omni_mmaudio_{seed}")),
            }

        raise WorkflowError(f"Unknown workflow template: {workflow_name!r}")

    def _substitute_recursive(self, obj: Any, tokens: dict[str, Any]) -> Any:
        if isinstance(obj, dict):
            return {k: self._substitute_recursive(v, tokens) for k, v in obj.items()}
        if isinstance(obj, list):
            return [self._substitute_recursive(v, tokens) for v in obj]
        if isinstance(obj, str):
            m = PLACEHOLDER_RE.match(obj)
            if m:
                key = m.group(1)
                if key not in tokens:
                    raise WorkflowError(f"Missing workflow placeholder token: {key}")
                return tokens[key]
            # Inline string placeholder replacement if embedded inside a longer string
            def _repl(match: re.Match[str]) -> str:
                k = match.group(0)[2:-2]
                if k not in tokens:
                    raise WorkflowError(f"Missing workflow placeholder token: {k}")
                return str(tokens[k])

            return ANY_PLACEHOLDER_RE.sub(_repl, obj)
        return obj

    @staticmethod
    def _prune_empty_image_loaders(graph: dict[str, Any]) -> dict[str, Any]:
        """Drop optional `LoadImage` nodes whose image token is empty, plus every input wired to them."""
        empty = {
            nid
            for nid, node in graph.items()
            if node.get("class_type") == "LoadImage" and not str(node.get("inputs", {}).get("image", "")).strip()
        }
        if not empty:
            return graph
        for nid in empty:
            graph.pop(nid, None)
        for node in graph.values():
            inputs = node.get("inputs", {})
            for key in [
                k for k, v in inputs.items()
                if isinstance(v, list) and len(v) == 2 and str(v[0]) in empty
            ]:
                inputs.pop(key, None)
        return graph

    def _inject_dynamic_loras(
        self,
        graph: dict[str, Any],
        meta: dict[str, Any],
        extra_loras: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Dynamically splice `LoraLoaderModelOnly` nodes into the model wire defined by `_omni_meta.lora_hook`."""
        if not extra_loras:
            return graph
        hook = meta.get("lora_hook")
        if not hook:
            return graph

        current_src = [str(hook["model_source_node"]), int(hook.get("model_source_slot", 0))]
        consumer_id = str(hook["model_consumer_node"])
        consumer_input = str(hook["model_consumer_input"])

        numeric_ids = [int(k) for k in graph.keys() if k.isdigit()]
        next_id = max(numeric_ids, default=100) + 1

        for lora in extra_loras:
            lora_file = Path(str(lora.get("filename") or lora.get("target_path") or lora.get("repo_file", ""))).name
            if not lora_file.lower().endswith(".safetensors"):
                raise WorkflowError(f"Dynamic LoRA must be .safetensors, got {lora_file!r}")
            strength = float(lora.get("strength", lora.get("default_strength", 0.8)))
            node_id = str(next_id)
            next_id += 1
            graph[node_id] = {
                "class_type": "LoraLoaderModelOnly",
                "inputs": {
                    "model": current_src,
                    "lora_name": lora_file,
                    "strength_model": strength,
                },
                "_meta": {"title": f"Dynamic LoRA: {lora_file}"},
            }
            current_src = [node_id, 0]

        graph[consumer_id]["inputs"][consumer_input] = current_src
        return graph

    def hydrate(
        self,
        workflow_name: str,
        overrides: dict[str, Any] | None = None,
        extra_loras: list[dict[str, Any]] | None = None,
        preset_name: str = "Balanced",
        style_name: str = "Auto",
        aspect_ratio: str = "16:9",
        tier: str | None = None,
    ) -> dict[str, Any]:
        """
        Produce a clean, submission-ready ComfyUI API prompt dict:
          - Substitutes all `{{PLACEHOLDER}}` tokens.
          - Chains any `extra_loras` dynamically via `LoraLoaderModelOnly`.
          - Validates zero remaining placeholders, dimensions % 16 == 0, and `save_metadata: false`.
          - Strips `_omni_meta` so ComfyUI receives pure node definitions.
        """
        if workflow_name not in self.workflows:
            raise WorkflowError(f"Workflow template {workflow_name!r} not found.")

        raw_tpl = copy.deepcopy(self.workflows[workflow_name])
        meta = raw_tpl.pop("_omni_meta", {})
        if meta.get("save_metadata") is not False:
            raise WorkflowError(f"Workflow {workflow_name!r} must enforce `_omni_meta.save_metadata: false`.")

        tokens = self.build_default_tokens(
            workflow_name=workflow_name,
            overrides=overrides,
            preset_name=preset_name,
            style_name=style_name,
            aspect_ratio=aspect_ratio,
            tier=tier,
        )
        hydrated = self._substitute_recursive(raw_tpl, tokens)
        hydrated = self._prune_empty_image_loaders(hydrated)
        if extra_loras:
            hydrated = self._inject_dynamic_loras(hydrated, meta, extra_loras)

        # Final verification checks
        serialized = json.dumps(hydrated)
        if ANY_PLACEHOLDER_RE.search(serialized):
            raise WorkflowError(f"Unresolved placeholder found in hydrated workflow {workflow_name!r}.")

        for node_id, node in hydrated.items():
            inputs = node.get("inputs", {})
            if node.get("class_type") == "VHS_VideoCombine" and inputs.get("save_metadata") is not False:
                raise WorkflowError(f"Node {node_id} (VHS_VideoCombine) must set save_metadata=false.")
            if "width" in inputs and isinstance(inputs["width"], int) and inputs["width"] % 16 != 0:
                raise WorkflowError(f"Node {node_id} width {inputs['width']} is not divisible by 16.")
            if "height" in inputs and isinstance(inputs["height"], int) and inputs["height"] % 16 != 0:
                raise WorkflowError(f"Node {node_id} height {inputs['height']} is not divisible by 16.")

        return hydrated

    def submit_and_wait(
        self,
        prompt_graph: dict[str, Any],
        on_progress: Callable[[int, int, str], None] | None = None,
        timeout_seconds: int = 600,
    ) -> dict[str, Any]:
        """Submit a hydrated prompt graph to ComfyUI `:8188` and wait for output filenames."""
        client_id = str(uuid.uuid4())
        payload = json.dumps({"prompt": prompt_graph, "client_id": client_id}).encode("utf-8")
        req = urllib.request.Request(
            f"{self.comfy_url}/prompt",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            res = json.loads(resp.read().decode("utf-8"))
        prompt_id = res["prompt_id"]

        deadline = time.time() + timeout_seconds
        step_hint = 0
        while time.time() < deadline:
            with urllib.request.urlopen(f"{self.comfy_url}/history/{prompt_id}", timeout=15) as h_resp:
                hist = json.loads(h_resp.read().decode("utf-8"))
            if prompt_id in hist:
                entry = hist[prompt_id]
                outputs = entry.get("outputs", {})
                files: list[dict[str, Any]] = []
                for node_out in outputs.values():
                    for key in ("images", "gifs", "videos"):
                        for item in node_out.get(key, []):
                            files.append(item)
                return {"ok": True, "prompt_id": prompt_id, "files": files}
            step_hint = min(95, step_hint + 5)
            if on_progress:
                on_progress(step_hint, 100, "Rendering in ComfyUI...")
            time.sleep(1.0)
        raise TimeoutError(f"ComfyUI prompt {prompt_id} timed out after {timeout_seconds}s.")
