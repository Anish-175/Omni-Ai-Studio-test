"""
remote/model_downloader.py — Config-Driven HF-First Downloader, Lazy Custom Nodes & Drive Vault 404 Fallback.

Privacy & Security Rules:
  - Reads model & LoRA specs strictly from `config/models.yaml` and `config/loras.yaml`.
  - Uses `HF_XET_HIGH_PERFORMANCE=1` & `HF_HUB_ENABLE_HF_TRANSFER=1` and wipes
    `/root/.cache/huggingface` immediately after EVERY downloaded file.
  - Enforces `.safetensors`, `.gguf`, and `.onnx` extensions only.
  - NEVER mounts Google Drive during normal downloads. ONLY mounts Google Drive
    transiently if Hugging Face returns HTTP 404 / EntryNotFoundError, verifies
    SHA-256 against `vault_manifest.json`, copies the weight into ephemeral
    storage, and IMMEDIATELY unmounts Google Drive.
  - Installs only `boot` ComfyUI custom nodes at startup; `video` and `audio`
    custom nodes (`ComfyUI-segment-anything-2`, `ComfyUI-WanAnimatePreprocess`,
    `ComfyUI-MMAudio`) are installed lazily on first video/audio use or during
    background Pre-Fetch Video.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Any, Callable

from host.config_loader import ConfigLoader
from remote.tools.hf_hub_tools import validate_weight_filename


FILTERED_PIP_PACKAGES = frozenset({"torch", "torchvision", "torchaudio", "xformers"})


def pip_install_filtered(req_path: Path) -> bool:
    """Install a ComfyUI or custom-node requirements.txt while preserving Colab's CUDA PyTorch."""
    if not req_path.is_file():
        return False
    kept: list[str] = []
    for ln in req_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        pkg = re.split(r"[=<>!~;\s\[]", s, maxsplit=1)[0].lower()
        if pkg in FILTERED_PIP_PACKAGES:
            continue
        kept.append(s)
    if not kept:
        return False
    tmp = Path(f"/tmp/req_{req_path.parent.name}_{os.getpid()}.txt")
    tmp.write_text("\n".join(kept) + "\n", encoding="utf-8")
    try:
        subprocess.run(
            ["pip", "install", "-q", "-r", str(tmp)],
            check=False,
            capture_output=True,
            text=True,
        )
        return True
    finally:
        tmp.unlink(missing_ok=True)


class ModelDownloader:
    """Config-driven model, Brain GGUF, LoRA & lazy custom-node manager for the ephemeral Colab runtime."""

    def __init__(
        self,
        config_dir: str | Path,
        comfy_dir: str | Path = "/content/ComfyUI",
        vault_dir: str = "OmniAI_Model_Vault",
        download_fn: Callable[..., str] | None = None,
        node_install_fn: Callable[[str, str, Path], None] | None = None,
    ) -> None:
        self.config_dir = Path(config_dir)
        self.project_root = self.config_dir.parent
        self.comfy_dir = Path(comfy_dir)
        self.vault_dir = vault_dir
        self._download_fn = download_fn
        self._node_install_fn = node_install_fn
        self._lock = threading.Lock()
        self._node_lock = threading.Lock()
        self.installed_node_groups: set[str] = set()
        self.prefetch_state: dict[str, Any] = {
            "active": False,
            "completed": False,
            "current_file": None,
            "progress_pct": 0,
            "error": None,
        }
        self._reload_configs()

    def _reload_configs(self) -> None:
        loader = ConfigLoader(self.project_root)
        self.models_cfg = loader.load_models()
        self.loras_cfg = loader.load_loras()

    def reload(self) -> None:
        with self._lock:
            self._reload_configs()

    def get_custom_nodes(self, groups: tuple[str, ...] = ("boot",)) -> list[tuple[str, str]]:
        out: list[tuple[str, str]] = []
        for node in self.models_cfg.get("comfyui_custom_nodes", []):
            if node.get("group") in groups:
                out.append((str(node["name"]), str(node["repo"])))
        return out

    def _default_install_custom_node(self, node_name: str, repo_url: str, dest: Path) -> None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", repo_url, str(dest)],
            check=False,
            capture_output=True,
            text=True,
        )
        pip_install_filtered(dest / "requirements.txt")

    def install_custom_node_groups(
        self,
        groups: tuple[str, ...] = ("boot",),
    ) -> list[str]:
        """
        Clone & install only custom nodes belonging to `groups` that are not yet present.
        Returns the list of newly installed node directory names.
        """
        newly_installed: list[str] = []
        nodes_dir = self.comfy_dir / "custom_nodes"
        nodes_dir.mkdir(parents=True, exist_ok=True)
        installer = self._node_install_fn or self._default_install_custom_node

        with self._node_lock:
            for node_name, repo_url in self.get_custom_nodes(groups=groups):
                dest = nodes_dir / node_name
                if dest.exists():
                    continue
                installer(node_name, repo_url, dest)
                newly_installed.append(node_name)
            for g in groups:
                self.installed_node_groups.add(g)
        return newly_installed

    def custom_nodes_status(self) -> dict[str, Any]:
        nodes_dir = self.comfy_dir / "custom_nodes"
        present: list[str] = []
        missing: dict[str, list[str]] = {}
        for node in self.models_cfg.get("comfyui_custom_nodes", []):
            name = str(node["name"])
            grp = str(node.get("group", "boot"))
            if (nodes_dir / name).exists():
                present.append(name)
            else:
                missing.setdefault(grp, []).append(name)
        return {
            "installed_groups": sorted(self.installed_node_groups),
            "present": sorted(present),
            "deferred_missing": missing,
        }

    def _wipe_hf_cache(self) -> None:
        for d in ("/root/.cache/huggingface", "/dev/shm/omni_tmp/hf_dl"):
            shutil.rmtree(d, ignore_errors=True)

    @staticmethod
    def _sha256_file(path: Path) -> str:
        h = hashlib.sha256()
        with path.open("rb") as fh:
            while True:
                chunk = fh.read(8 * 1024 * 1024)
                if not chunk:
                    break
                h.update(chunk)
        return h.hexdigest()

    def _fallback_from_drive_vault(self, target_relpath: str, dest_path: Path) -> bool:
        """
        Transiently mount Google Drive on HF 404, verify SHA-256 against
        `vault_manifest.json`, copy into ephemeral storage, and unmount immediately.
        """
        try:
            from google.colab import drive  # type: ignore
        except ImportError:
            return False

        drive.mount("/content/drive", force_remount=True)
        try:
            vault_root = Path("/content/drive/MyDrive") / self.vault_dir
            src_file = vault_root / target_relpath
            if not src_file.exists():
                return False

            manifest_path = vault_root / "vault_manifest.json"
            expected_sha = None
            if manifest_path.exists():
                try:
                    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                    rec = manifest.get("files", {}).get(target_relpath)
                    if rec:
                        expected_sha = rec.get("sha256")
                except Exception:
                    expected_sha = None

            dest_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_file, dest_path)

            if expected_sha:
                actual_sha = self._sha256_file(dest_path)
                if actual_sha != expected_sha:
                    dest_path.unlink(missing_ok=True)
                    raise RuntimeError(
                        f"Drive Vault SHA-256 mismatch for {target_relpath}: "
                        f"expected {expected_sha[:12]}, got {actual_sha[:12]}"
                    )
            return True
        finally:
            drive.flush_and_unmount()

    def ensure_file(
        self,
        repo_id: str,
        repo_file: str,
        target_relpath: str,
        asset_kind: str = "model",
        dest_root: str | Path | None = None,
    ) -> Path:
        """Ensure a single verified weight file exists directly in place (zero duplicate copy)."""
        validate_weight_filename(repo_file, asset_kind="lora" if asset_kind == "lora" else "model")
        validate_weight_filename(target_relpath, asset_kind="lora" if asset_kind == "lora" else "model")

        base_dir = Path(dest_root) if dest_root is not None else self.comfy_dir
        dest_path = base_dir / target_relpath
        if dest_path.exists() and dest_path.stat().st_size > 0:
            return dest_path

        dest_path.parent.mkdir(parents=True, exist_ok=True)
        os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
        os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"

        dl_fn = self._download_fn
        if dl_fn is None:
            from huggingface_hub import hf_hub_download  # type: ignore

            dl_fn = hf_hub_download

        # Download directly into dest_path's parent directory to avoid cross-filesystem copies
        tmp_dir = dest_path.parent / ".tmp_hf"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        try:
            downloaded = Path(
                dl_fn(
                    repo_id=repo_id,
                    filename=repo_file,
                    local_dir=str(tmp_dir),
                    token=os.environ.get("HF_TOKEN") or None,
                )
            )
            if downloaded.resolve() != dest_path.resolve():
                shutil.move(str(downloaded), str(dest_path))
            return dest_path
        except Exception as exc:
            msg = str(exc)
            is_404 = "404" in msg or "EntryNotFound" in type(exc).__name__ or "RepositoryNotFound" in type(exc).__name__
            if is_404 and self._fallback_from_drive_vault(target_relpath, dest_path):
                return dest_path
            raise
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            self._wipe_hf_cache()

    def ensure_brain_files(
        self,
        brain_id: str,
        tier: str = "l4",
        dest_root: str | Path = "/content/llama_models",
    ) -> dict[str, Any]:
        """
        Download the selected Brain's `.gguf` and optional `--mmproj` directly in place
        from `config/models.yaml` (no Ollama staging copy or re-hash).
        """
        entry = self.models_cfg["models"][brain_id]
        specs = entry.get(tier) or entry.get("l4") or []
        llm_path: Path | None = None
        mmproj_path: Path | None = None
        for spec in specs:
            p = self.ensure_file(
                repo_id=str(spec["repo_id"]),
                repo_file=str(spec["repo_file"]),
                target_relpath=str(spec["target_path"]),
                asset_kind="model",
                dest_root=dest_root,
            )
            if spec.get("role") == "llm_gguf":
                llm_path = p
            elif spec.get("role") == "mmproj":
                mmproj_path = p
        if llm_path is None:
            raise RuntimeError(f"Brain {brain_id!r} ({tier}) has no llm_gguf spec in config/models.yaml.")
        return {
            "brain_id": brain_id,
            "model_path": str(llm_path),
            "mmproj_path": str(mmproj_path) if mmproj_path else None,
            "model_alias": str(entry.get("model_alias") or entry.get("ollama_alias") or "omni-brain"),
            "sampling": dict(entry.get("sampling") or {"temperature": 1.0, "top_p": 0.95, "top_k": 64}),
        }

    def list_group_specs(self, group_name: str, tier: str = "l4") -> list[dict[str, Any]]:
        """Return ComfyUI model file specs matching `group_name` at the given quant tier."""
        out: list[dict[str, Any]] = []
        for model_id, entry in self.models_cfg["models"].items():
            if entry.get("group") != group_name and model_id != group_name:
                continue
            if entry.get("engine") in ("ollama", "llama_server"):
                continue
            for spec in entry.get(tier) or entry.get("l4") or []:
                out.append(dict(spec))
        return out

    def ensure_model_group(
        self,
        group_name: str,
        tier: str = "l4",
        on_file_progress: Callable[[int, int, str], None] | None = None,
    ) -> list[Path]:
        """Download all ComfyUI files for models matching `group_name` at the given quant tier (`l4` or `max`)."""
        specs = self.list_group_specs(group_name, tier=tier)
        total = max(1, len(specs))
        downloaded: list[Path] = []
        for idx, spec in enumerate(specs, start=1):
            fname = Path(str(spec["target_path"])).name
            if on_file_progress is not None:
                on_file_progress(idx - 1, total, fname)
            p = self.ensure_file(
                repo_id=str(spec["repo_id"]),
                repo_file=str(spec["repo_file"]),
                target_relpath=str(spec["target_path"]),
                asset_kind="model",
            )
            downloaded.append(p)
            if on_file_progress is not None:
                on_file_progress(idx, total, fname)
        return downloaded

    def ensure_compatible_loras(self, compatible_tag: str) -> list[Path]:
        """Download all `auto_apply` LoRAs compatible with the specified pipeline tag."""
        out: list[Path] = []
        for lora in self.loras_cfg.get("loras", []):
            if compatible_tag in (lora.get("compatible_with") or []) and lora.get("auto_apply"):
                p = self.ensure_file(
                    repo_id=str(lora["repo_id"]),
                    repo_file=str(lora["repo_file"]),
                    target_relpath=str(lora["target_path"]),
                    asset_kind="lora",
                )
                out.append(p)
        return out

    def start_background_video_prefetch(
        self,
        tier: str = "l4",
        on_prepare_nodes: Callable[[], list[str]] | None = None,
    ) -> dict[str, Any]:
        """
        Silently install deferred `video`/`audio` custom nodes (restarting ComfyUI via callback
        if newly installed) and pre-fetch Wan 2.2 Core + I2V + Animate + MMAudio in a background thread.
        """
        with self._lock:
            if self.prefetch_state["active"]:
                return dict(self.prefetch_state)
            self.prefetch_state = {
                "active": True,
                "completed": False,
                "current_file": "starting",
                "progress_pct": 1,
                "error": None,
            }

        def worker() -> None:
            groups = ("lazy_video_core", "lazy_video_i2v", "lazy_video_animate", "lazy_audio")
            tasks: list[tuple[str, str, str, str]] = []
            for g in groups:
                for entry in self.models_cfg["models"].values():
                    if entry.get("group") == g:
                        for spec in entry.get(tier) or entry.get("l4") or []:
                            tasks.append((spec["repo_id"], spec["repo_file"], spec["target_path"], "model"))
            for lora in self.loras_cfg.get("loras", []):
                if lora.get("auto_apply"):
                    tasks.append((lora["repo_id"], lora["repo_file"], lora["target_path"], "lora"))

            total = max(1, len(tasks))
            try:
                if on_prepare_nodes is not None:
                    with self._lock:
                        self.prefetch_state["current_file"] = "installing video/audio custom nodes"
                        self.prefetch_state["progress_pct"] = 2
                    on_prepare_nodes()
                for idx, (repo_id, repo_file, target_path, kind) in enumerate(tasks, start=1):
                    with self._lock:
                        self.prefetch_state["current_file"] = Path(target_path).name
                        self.prefetch_state["progress_pct"] = max(5, int(((idx - 1) / total) * 100))
                    self.ensure_file(repo_id, repo_file, target_path, asset_kind=kind)
                with self._lock:
                    self.prefetch_state["active"] = False
                    self.prefetch_state["completed"] = True
                    self.prefetch_state["current_file"] = None
                    self.prefetch_state["progress_pct"] = 100
            except Exception as exc:
                with self._lock:
                    self.prefetch_state["active"] = False
                    self.prefetch_state["error"] = str(exc)

        threading.Thread(target=worker, daemon=True, name="omni-video-prefetch").start()
        return dict(self.prefetch_state)
