"""
remote/tools/hf_hub_tools.py — Safe On-Demand Hugging Face Hub Search & Ephemeral Installer.

Strict Security Rules:
  - Allowlist ONLY `.safetensors`, `.gguf`, and `.onnx` weight files.
  - Automatically REJECTS `.ckpt`, `.pt`, `.pth`, `.bin`, `.pkl`, `.pickle`
    files to eliminate arbitrary code execution risks from third-party uploads.
  - Installs approved assets strictly ephemerally into `/content/ComfyUI/models/...`
    and wipes `/root/.cache/huggingface` immediately after download.
  - Emits a ready-to-save config payload so the user can click
    "Save to config/loras.yaml" in the Studio UI after verifying the result.
"""

from __future__ import annotations

import os
import re
import shutil
import urllib.request
from pathlib import Path
from typing import Any


ALLOWED_WEIGHT_EXTENSIONS = (".safetensors", ".gguf", ".onnx")
BLOCKED_WEIGHT_EXTENSIONS = (".ckpt", ".pt", ".pth", ".bin", ".pkl", ".pickle")

ASSET_SUBDIRS = {
    "lora": "models/loras",
    "diffusion": "models/diffusion_models",
    "checkpoint": "models/checkpoints",
    "text_encoder": "models/text_encoders",
    "vae": "models/vae",
    "detection": "models/detection",
}


class UnsafeWeightError(ValueError):
    """Raised when a requested Hugging Face weight file violates the safety allowlist."""


def validate_weight_filename(filename: str, asset_kind: str = "lora") -> None:
    """Enforce `.safetensors`/`.gguf`/`.onnx` allowlist (and `.safetensors` only for LoRAs)."""
    low = (filename or "").strip().lower()
    if not low:
        raise UnsafeWeightError("Filename cannot be empty.")
    if any(low.endswith(ext) for ext in BLOCKED_WEIGHT_EXTENSIONS):
        raise UnsafeWeightError(
            f"Blocked unsafe pickle/binary weight {filename!r}. "
            f"Omni-AI Studio strictly rejects {', '.join(BLOCKED_WEIGHT_EXTENSIONS)} files."
        )
    if asset_kind == "lora" and not low.endswith(".safetensors"):
        raise UnsafeWeightError(f"LoRA files must use .safetensors, got {filename!r}.")
    if not any(low.endswith(ext) for ext in ALLOWED_WEIGHT_EXTENSIONS):
        raise UnsafeWeightError(
            f"Unsupported weight extension for {filename!r}. "
            f"Allowed extensions: {', '.join(ALLOWED_WEIGHT_EXTENSIONS)}."
        )


def search_hf_assets(
    query: str,
    asset_kind: str = "lora",
    limit: int = 5,
    hf_api: Any | None = None,
) -> dict[str, Any]:
    """
    Search Hugging Face Hub metadata (Tier 0, read-only) for safe `.safetensors`/`.gguf`/`.onnx` files.
    """
    if hf_api is None:
        from huggingface_hub import HfApi  # type: ignore

        hf_api = HfApi(token=os.environ.get("HF_TOKEN") or None)

    models = hf_api.list_models(search=query, limit=max(1, min(int(limit) * 2, 20)), sort="downloads", direction=-1)
    candidates: list[dict[str, Any]] = []
    for m in models:
        repo_id = getattr(m, "id", None) or getattr(m, "modelId", None)
        if not repo_id:
            continue
        try:
            info = hf_api.model_info(repo_id, files_metadata=True)
            siblings = getattr(info, "siblings", None) or []
        except Exception:
            continue

        safe_files = []
        for s in siblings:
            fname = getattr(s, "rfilename", "") or ""
            try:
                validate_weight_filename(fname, asset_kind=asset_kind)
            except UnsafeWeightError:
                continue
            size_bytes = getattr(s, "size", None) or 0
            safe_files.append(
                {
                    "repo_file": fname,
                    "size_gb": round(size_bytes / (1024**3), 3) if size_bytes else 0.0,
                }
            )
        if safe_files:
            candidates.append(
                {
                    "repo_id": repo_id,
                    "downloads": getattr(m, "downloads", 0) or 0,
                    "likes": getattr(m, "likes", 0) or 0,
                    "files": safe_files[:5],
                }
            )
        if len(candidates) >= limit:
            break

    return {
        "ok": True,
        "query": query,
        "asset_kind": asset_kind,
        "candidates": candidates,
    }


def install_hf_asset(
    repo_id: str,
    repo_file: str,
    asset_kind: str = "lora",
    compatible_with: list[str] | None = None,
    comfy_dir: str | Path = "/content/ComfyUI",
    download_fn: Any | None = None,
    comfy_url: str = "http://127.0.0.1:8188",
) -> dict[str, Any]:
    """
    Download an approved safe weight file ephemerally into ComfyUI's model folder (Tier 2).

    Wipes `/root/.cache/huggingface` immediately afterward and returns a ready-to-save
    YAML entry payload for one-click persistence in `config/loras.yaml`.
    """
    validate_weight_filename(repo_file, asset_kind=asset_kind)
    subdir = ASSET_SUBDIRS.get(asset_kind, "models/loras")
    dest_dir = Path(comfy_dir) / subdir
    dest_dir.mkdir(parents=True, exist_ok=True)
    final_name = Path(repo_file).name
    dest_path = dest_dir / final_name

    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    if download_fn is None:
        from huggingface_hub import hf_hub_download  # type: ignore

        download_fn = hf_hub_download

    tmp_dir = Path("/dev/shm/omni_tmp/hf_dl") if Path("/dev/shm").exists() else dest_dir / ".tmp_dl"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    try:
        downloaded = Path(
            download_fn(
                repo_id=repo_id,
                filename=repo_file,
                local_dir=str(tmp_dir),
                token=os.environ.get("HF_TOKEN") or None,
            )
        )
        if downloaded.resolve() != dest_path.resolve():
            shutil.move(str(downloaded), str(dest_path))
    finally:
        shutil.rmtree("/root/.cache/huggingface", ignore_errors=True)
        shutil.rmtree(tmp_dir, ignore_errors=True)

    # Best-effort ComfyUI model-list refresh
    try:
        req = urllib.request.Request(f"{comfy_url}/object_info", method="GET")
        urllib.request.urlopen(req, timeout=3).read()
    except Exception:
        pass

    size_gb = round(dest_path.stat().st_size / (1024**3), 3) if dest_path.exists() else 0.0
    stem = re.sub(r"[^a-zA-Z0-9_]+", "_", Path(final_name).stem).strip("_").lower()
    suggested_config_entry = {
        "id": stem or "custom_lora",
        "name": f"{Path(final_name).stem} ({repo_id})",
        "compatible_with": compatible_with or ["noctq_v4"],
        "role": "style",
        "repo_id": repo_id,
        "repo_file": repo_file,
        "target_path": f"{subdir}/{final_name}",
        "size_gb": size_gb,
        "default_strength": 0.8,
        "trigger_words": [],
        "auto_apply": False,
        "notes": "Installed on-the-fly via Omni-AI Studio.",
    }
    return {
        "ok": True,
        "ephemeral": True,
        "asset_kind": asset_kind,
        "installed_path": str(dest_path),
        "filename": final_name,
        "size_gb": size_gb,
        "suggested_config_entry": suggested_config_entry,
    }
