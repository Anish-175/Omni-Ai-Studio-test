"""
remote/vram_manager.py — GPU Tier Auto-Detection, CUDA `llama-server` Lifecycle & VRAM State Machine.

Hardware Scaling Behavior:
  - **L4 (`<= 32 GB` VRAM):** Enforces strict mutual exclusion between engines
    (`LLM_HOT` <-> `IMAGE_HOT` <-> `VIDEO_HOT`). Before loading ComfyUI models,
    stops `llama-server` cleanly to release 100% of VRAM; before returning to
    the Brain, calls ComfyUI `/free` (`unload_models: true`, `free_memory: true`)
    and restarts `llama-server` directly in place from Colab's ~50 GB RAM page
    cache (~2-5s reload) with automatic `q8_0 -> q4_0` KV-cache fallback.
  - **A100 (`>= 60 GB` VRAM):** Studio Mode! Keeps `llama-server` (Brain) and
    ComfyUI Image resident simultaneously (`BRAIN_AND_IMAGE_HOT`) for instant
    Chat <-> Image turnaround without unloading either model, and automatically
    selects `max` tier quants (`65536` context) from `config/models.yaml`. Only
    stops `llama-server` and frees Image when entering `VIDEO_HOT`.
"""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable


DEFAULT_LLAMA_RUNTIME_CONFIG_PATH = Path("/content/omni_remote/llama_runtime.json")


class VRAMState:
    IDLE = "IDLE"
    LLM_HOT = "LLM_HOT"
    IMAGE_HOT = "IMAGE_HOT"
    VIDEO_HOT = "VIDEO_HOT"
    BRAIN_AND_IMAGE_HOT = "BRAIN_AND_IMAGE_HOT"


def _loopback_opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def detect_gpu_vram_gb() -> tuple[str, float, float]:
    """Query `nvidia-smi` for `(gpu_name, total_vram_gb, used_vram_gb)`."""
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            line = proc.stdout.strip().splitlines()[0]
            name, total_mb, used_mb = [p.strip() for p in line.split(",")[:3]]
            return name, round(float(total_mb) / 1024.0, 2), round(float(used_mb) / 1024.0, 2)
    except Exception:
        pass
    return "Unknown-GPU", 24.0, 0.0


def build_llama_library_path(binary_path: str | Path, existing: str = "") -> str:
    """
    Build `LD_LIBRARY_PATH` for `llama-server`, including companion `cudart-*`
    subdirectories extracted alongside the binary under `/content/llama_bin`.
    """
    bin_dir = Path(binary_path).resolve().parent
    roots = [bin_dir.parent, Path("/content/llama_bin")]
    candidates: list[str] = [str(bin_dir)]
    for root in roots:
        if not root.exists():
            continue
        candidates.append(str(root))
        try:
            for child in sorted(root.iterdir()):
                if child.is_dir():
                    candidates.append(str(child))
        except OSError:
            pass
    candidates.extend(["/usr/lib64-nvidia", "/usr/local/cuda/lib64"])
    parts = [d for d in candidates if Path(d).exists()]
    if existing:
        parts.append(existing)
    return ":".join(dict.fromkeys(parts))


def build_llama_server_command(
    model_path: str | Path,
    mmproj_path: str | Path | None = None,
    *,
    llama_server_bin: str = "/content/llama_bin/llama-server",
    host: str = "127.0.0.1",
    port: int = 11434,
    ctx_size: int = 16384,
    kv_cache_type: str = "q8_0",
    sampling: dict[str, Any] | None = None,
    model_alias: str = "omni-brain",
    n_gpu_layers: int = 99,
) -> list[str]:
    """
    Build the exact direct CUDA `llama-server` command line from `config/models.yaml`.

    Loads the selected Brain `.gguf` (+ optional `--mmproj`) directly in place
    with zero duplicate copy or re-hash. Applies Flash Attention, quantized KV
    cache (`q8_0` default, `q4_0` fallback), Jinja chat templates, and sampling
    flags (`--temp`, `--top-p`, `--top-k`).
    """
    samp = sampling or {}
    temperature = float(samp.get("temperature", 1.0))
    top_p = float(samp.get("top_p", 0.95))
    top_k = int(samp.get("top_k", 64))
    kv = str(kv_cache_type or "q8_0").strip().lower()
    if kv not in ("q8_0", "q4_0", "f16"):
        kv = "q8_0"

    cmd = [
        str(llama_server_bin),
        "-m",
        str(model_path),
    ]
    if mmproj_path:
        cmd.extend(["--mmproj", str(mmproj_path)])

    cmd.extend(
        [
            "--alias",
            str(model_alias or "omni-brain"),
            "--host",
            str(host),
            "--port",
            str(int(port)),
            "--no-webui",
            "--jinja",
            "--flash-attn",
            "on",
            "--ctx-size",
            str(int(ctx_size)),
            "-ctk",
            kv,
            "-ctv",
            kv,
            "-ngl",
            str(int(n_gpu_layers)),
            "--temp",
            str(temperature),
            "--top-p",
            str(top_p),
            "--top-k",
            str(top_k),
        ]
    )
    return cmd


def select_llama_cuda_release_assets(
    assets: list[dict[str, Any]],
    driver_cuda_major: int = 12,
    driver_cuda_minor: int = 8,
) -> dict[str, dict[str, Any] | None]:
    """
    Select the best prebuilt Ubuntu x64 CUDA `llama-server` release archive
    (and matching companion `cudart` archive) from `ggml-org/llama.cpp` releases.

    Compares full `(major, minor)` against the host NVIDIA driver's max supported
    CUDA version so e.g. a CUDA 13.0 driver selects `cuda-12.8` rather than an
    incompatible `cuda-13.5` build.
    """
    driver_ver = (int(driver_cuda_major), int(driver_cuda_minor))
    primary_candidates: list[tuple[tuple[int, int, int, int], tuple[int, int], dict[str, Any]]] = []
    cudart_candidates: list[tuple[tuple[int, int, int, int], tuple[int, int], dict[str, Any]]] = []

    for asset in assets:
        name = str(asset.get("name") or "")
        url = str(asset.get("browser_download_url") or "")
        low = name.lower()
        if not url or not (low.endswith(".tar.gz") or low.endswith(".tgz") or low.endswith(".zip")):
            continue
        if "ubuntu" not in low or "cuda" not in low:
            continue
        if not ("x64" in low or "x86_64" in low):
            continue
        if "arm64" in low or "s390x" in low or "aarch64" in low:
            continue

        m_ver = re.search(r"cuda[-_]?(\d+)(?:\.(\d+))?", low)
        major = int(m_ver.group(1)) if m_ver else 0
        minor = int(m_ver.group(2) or 0) if m_ver else 0
        asset_ver = (major, minor)
        compatible = 1 if (major == 0 or asset_ver <= driver_ver) else 0
        is_tgz = 1 if (low.endswith(".tar.gz") or low.endswith(".tgz")) else 0
        score = (compatible, major, minor, is_tgz)

        if low.startswith("cudart-"):
            cudart_candidates.append((score, asset_ver, asset))
        else:
            primary_candidates.append((score, asset_ver, asset))

    if primary_candidates:
        best_primary = max(primary_candidates, key=lambda x: x[0])
        primary = best_primary[2]
        primary_ver = best_primary[1]
        # Match companion cudart to primary's exact CUDA version if present
        matching_cudart = [c for c in cudart_candidates if c[1] == primary_ver]
        cudart = max(matching_cudart, key=lambda x: x[0])[2] if matching_cudart else (
            max(cudart_candidates, key=lambda x: x[0])[2] if cudart_candidates else None
        )
    elif cudart_candidates:
        primary = max(cudart_candidates, key=lambda x: x[0])[2]
        cudart = None
    else:
        primary = None
        cudart = None

    return {"primary": primary, "cudart": cudart}


def load_llama_runtime_config(path: str | Path | None = None) -> dict[str, Any] | None:
    cfg_path = Path(path or os.environ.get("OMNI_LLAMA_CONFIG") or DEFAULT_LLAMA_RUNTIME_CONFIG_PATH)
    if not cfg_path.is_file():
        return None
    try:
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def save_llama_runtime_config(config: dict[str, Any], path: str | Path | None = None) -> Path:
    cfg_path = Path(path or os.environ.get("OMNI_LLAMA_CONFIG") or DEFAULT_LLAMA_RUNTIME_CONFIG_PATH)
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    return cfg_path


class VRAMManager:
    """Thread-safe VRAM residency state machine for L4 (24 GB) and A100 (80 GB) with `llama-server`."""

    def __init__(
        self,
        total_vram_gb: float | None = None,
        gpu_name: str | None = None,
        llama_url: str = "http://127.0.0.1:11434",
        comfy_url: str = "http://127.0.0.1:8188",
        brain_model: str = "omni-brain",
        llama_config: dict[str, Any] | None = None,
        llama_config_path: str | Path | None = None,
        stop_llama_fn: Callable[[], None] | None = None,
        start_llama_fn: Callable[[str], bool] | None = None,
        free_comfy_fn: Callable[[], None] | None = None,
    ) -> None:
        self._lock = threading.Lock()
        detected_name, detected_total, _ = detect_gpu_vram_gb() if total_vram_gb is None else (
            gpu_name or "Simulated-GPU",
            float(total_vram_gb),
            0.0,
        )
        self.gpu_name = gpu_name or detected_name
        self.total_vram_gb = float(detected_total)
        self.llama_url = llama_url.rstrip("/")
        self.comfy_url = comfy_url.rstrip("/")
        self.brain_model = brain_model
        self.llama_config_path = Path(
            llama_config_path or os.environ.get("OMNI_LLAMA_CONFIG") or DEFAULT_LLAMA_RUNTIME_CONFIG_PATH
        )
        self.llama_config: dict[str, Any] = dict(llama_config or load_llama_runtime_config(self.llama_config_path) or {})
        self.kv_cache_type: str = str(self.llama_config.get("kv_cache_type") or "q8_0")

        self._stop_llama_fn = stop_llama_fn or self._default_stop_llama
        self._start_llama_fn = start_llama_fn or self._default_start_llama
        self._free_comfy_fn = free_comfy_fn or self._default_free_comfy
        self._llama_proc: subprocess.Popen[Any] | None = None

        self.state = VRAMState.IDLE
        self.llama_loaded = False
        self.comfy_image_loaded = False
        self.comfy_video_loaded = False
        self.swap_count = 0

    @property
    def is_studio_high_vram(self) -> bool:
        """True on A100 80 GB (`>= 60 GB` VRAM): enables simultaneous Brain + Image residency."""
        return self.total_vram_gb >= 60.0

    @property
    def quant_tier(self) -> str:
        """Automatically select `max` quants on A100 and `l4` quants on 24 GB GPUs."""
        return "max" if self.is_studio_high_vram else "l4"

    @property
    def default_ctx_size(self) -> int:
        return 65536 if self.is_studio_high_vram else 16384

    def is_llama_healthy(self, timeout: float = 2.0) -> bool:
        """Return True iff `llama-server` responds HTTP 200 on `/health`."""
        try:
            with _loopback_opener().open(f"{self.llama_url}/health", timeout=timeout) as resp:
                return resp.status == 200
        except Exception:
            return False

    def _build_llama_env(self, binary_path: str) -> dict[str, str]:
        env = os.environ.copy()
        env["LD_LIBRARY_PATH"] = build_llama_library_path(binary_path, env.get("LD_LIBRARY_PATH", ""))
        env["TMPDIR"] = "/dev/shm/llama_tmp"
        env["TEMP"] = "/dev/shm/llama_tmp"
        env["TMP"] = "/dev/shm/llama_tmp"
        return env

    def _default_stop_llama(self) -> None:
        """Terminate `llama-server` cleanly so 100% of VRAM is released before ComfyUI loads."""
        if self._llama_proc is not None and self._llama_proc.poll() is None:
            try:
                self._llama_proc.terminate()
                self._llama_proc.wait(timeout=8)
            except Exception:
                try:
                    self._llama_proc.kill()
                except Exception:
                    pass
            finally:
                self._llama_proc = None

        # Also stop any bootstrap-launched llama-server process
        try:
            subprocess.run(["pkill", "-TERM", "-f", "llama-server"], check=False, capture_output=True, timeout=5)
        except Exception:
            pass

        deadline = time.time() + 10.0
        while time.time() < deadline:
            if not self.is_llama_healthy(timeout=1.0):
                break
            time.sleep(0.25)

        if self.is_llama_healthy(timeout=1.0):
            try:
                subprocess.run(["pkill", "-KILL", "-f", "llama-server"], check=False, capture_output=True, timeout=5)
            except Exception:
                pass
            time.sleep(0.5)

    def _launch_and_wait_llama(self, kv_cache_type: str, wait_timeout: float = 120.0) -> bool:
        cfg = self.llama_config or load_llama_runtime_config(self.llama_config_path) or {}
        if not cfg.get("model_path"):
            return self.is_llama_healthy(timeout=2.0)

        self.llama_config = dict(cfg)
        self._default_stop_llama()
        os.makedirs("/dev/shm/llama_tmp", exist_ok=True)

        cmd = build_llama_server_command(
            model_path=cfg["model_path"],
            mmproj_path=cfg.get("mmproj_path"),
            llama_server_bin=str(cfg.get("llama_server_bin") or "/content/llama_bin/llama-server"),
            host=str(cfg.get("host") or "127.0.0.1"),
            port=int(cfg.get("port") or 11434),
            ctx_size=int(cfg.get("ctx_size") or self.default_ctx_size),
            kv_cache_type=kv_cache_type,
            sampling=cfg.get("sampling"),
            model_alias=str(cfg.get("model_alias") or self.brain_model),
            n_gpu_layers=int(cfg.get("n_gpu_layers", 99)),
        )
        env = self._build_llama_env(cmd[0])
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=env,
            start_new_session=True,
        )
        self._llama_proc = proc

        deadline = time.time() + wait_timeout
        while time.time() < deadline:
            if proc.poll() is not None:
                return False
            if self.is_llama_healthy(timeout=2.0):
                self.kv_cache_type = kv_cache_type
                self.llama_config["kv_cache_type"] = kv_cache_type
                try:
                    save_llama_runtime_config(self.llama_config, self.llama_config_path)
                except Exception:
                    pass
                return True
            time.sleep(0.5)
        return False

    def _default_start_llama(self, kv_cache_type: str | None = None) -> bool:
        """
        Ensure `llama-server` is running and healthy.
        On L4, automatically falls back from `q8_0` to `q4_0` KV cache if VRAM is tight.
        """
        target_kv = kv_cache_type or self.kv_cache_type or "q8_0"
        if kv_cache_type is None and self.is_llama_healthy(timeout=1.5):
            return True

        if self._launch_and_wait_llama(target_kv):
            return True

        if not self.is_studio_high_vram and target_kv != "q4_0":
            if self._launch_and_wait_llama("q4_0"):
                return True

        raise RuntimeError(f"llama-server failed to start cleanly (kv_cache_type={target_kv}).")

    def fallback_to_q4_kv_cache(self) -> bool:
        """Explicitly restart `llama-server` on L4 with `q4_0` KV cache when VRAM pressure is detected."""
        with self._lock:
            self._stop_llama_fn()
            ok = self._start_llama_fn("q4_0")
            if ok is not False:
                self.kv_cache_type = "q4_0"
                self.llama_loaded = True
                self.state = (
                    VRAMState.BRAIN_AND_IMAGE_HOT
                    if (self.is_studio_high_vram and self.comfy_image_loaded)
                    else VRAMState.LLM_HOT
                )
                return True
            return False

    def _default_free_comfy(self) -> None:
        payload = json.dumps({"unload_models": True, "free_memory": True}).encode("utf-8")
        req = urllib.request.Request(
            f"{self.comfy_url}/free",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            _loopback_opener().open(req, timeout=10).read()
        except Exception:
            pass

    def mark_brain_running(self, kv_cache_type: str | None = None) -> None:
        """Record that `llama-server` is already resident (e.g., after async boot warmup)."""
        with self._lock:
            if kv_cache_type:
                self.kv_cache_type = kv_cache_type
            self.llama_loaded = True
            if self.is_studio_high_vram and self.comfy_image_loaded:
                self.state = VRAMState.BRAIN_AND_IMAGE_HOT
            else:
                self.state = VRAMState.LLM_HOT

    def mark_comfy_restarted(self) -> None:
        """Reset ComfyUI residency flags after a clean ComfyUI restart."""
        with self._lock:
            self.comfy_image_loaded = False
            self.comfy_video_loaded = False
            self.state = VRAMState.LLM_HOT if self.llama_loaded else VRAMState.IDLE

    def acquire_brain(self) -> dict[str, Any]:
        """Prepare VRAM for the direct CUDA `llama-server` Brain (`omni-brain`)."""
        with self._lock:
            actions: list[str] = []
            if self.is_studio_high_vram:
                # A100: Keep Image resident alongside Brain; only free Video if loaded
                if self.comfy_video_loaded:
                    self._free_comfy_fn()
                    self.comfy_video_loaded = False
                    self.comfy_image_loaded = False
                    self.swap_count += 1
                    actions.append("freed_comfy_video")
                if not self.llama_loaded:
                    self._start_llama_fn(self.kv_cache_type)
                    actions.append("started_llama_server")
                self.llama_loaded = True
                self.state = (
                    VRAMState.BRAIN_AND_IMAGE_HOT if self.comfy_image_loaded else VRAMState.LLM_HOT
                )
            else:
                # L4: Mutual exclusion — free ComfyUI before starting 16.7 GB Brain
                if self.comfy_image_loaded or self.comfy_video_loaded:
                    self._free_comfy_fn()
                    self.comfy_image_loaded = False
                    self.comfy_video_loaded = False
                    self.swap_count += 1
                    actions.append("freed_comfy_for_l4_brain")
                if not self.llama_loaded:
                    self._start_llama_fn(self.kv_cache_type)
                    actions.append("started_llama_server")
                self.llama_loaded = True
                self.state = VRAMState.LLM_HOT
            return {
                "state": self.state,
                "actions": actions,
                "quant_tier": self.quant_tier,
                "kv_cache_type": self.kv_cache_type,
            }

    def acquire_image(self) -> dict[str, Any]:
        """Prepare VRAM for Noct-Q V4 or Anime SDXL (ComfyUI Image)."""
        with self._lock:
            actions: list[str] = []
            if self.is_studio_high_vram:
                if self.comfy_video_loaded:
                    self._free_comfy_fn()
                    self.comfy_video_loaded = False
                    self.swap_count += 1
                    actions.append("freed_comfy_video")
                self.comfy_image_loaded = True
                self.state = (
                    VRAMState.BRAIN_AND_IMAGE_HOT if self.llama_loaded else VRAMState.IMAGE_HOT
                )
            else:
                if self.llama_loaded:
                    self._stop_llama_fn()
                    self.llama_loaded = False
                    self.swap_count += 1
                    actions.append("stopped_llama_server_for_l4_image")
                if self.comfy_video_loaded:
                    self._free_comfy_fn()
                    self.comfy_video_loaded = False
                    self.swap_count += 1
                    actions.append("freed_comfy_video")
                self.comfy_image_loaded = True
                self.state = VRAMState.IMAGE_HOT
            return {"state": self.state, "actions": actions, "quant_tier": self.quant_tier}

    def acquire_video(self) -> dict[str, Any]:
        """Prepare VRAM for Wan 2.2 14B Video / Animate / MMAudio (ComfyUI Video)."""
        with self._lock:
            actions: list[str] = []
            if self.llama_loaded:
                self._stop_llama_fn()
                self.llama_loaded = False
                self.swap_count += 1
                actions.append("stopped_llama_server_for_video")
            if self.comfy_image_loaded:
                self._free_comfy_fn()
                self.comfy_image_loaded = False
                self.swap_count += 1
                actions.append("freed_comfy_image_for_video")
            self.comfy_video_loaded = True
            self.state = VRAMState.VIDEO_HOT
            return {"state": self.state, "actions": actions, "quant_tier": self.quant_tier}

    def release_all(self) -> dict[str, Any]:
        """Stop `llama-server` and flush ComfyUI VRAM cleanly (used on Wipe / Stop)."""
        with self._lock:
            self._stop_llama_fn()
            self._free_comfy_fn()
            self.llama_loaded = False
            self.comfy_image_loaded = False
            self.comfy_video_loaded = False
            self.state = VRAMState.IDLE
            return {"state": self.state, "wiped": True}

    def status(self) -> dict[str, Any]:
        _, total_gb, used_gb = detect_gpu_vram_gb()
        with self._lock:
            eff_total = self.total_vram_gb or total_gb
            return {
                "gpu_name": self.gpu_name,
                "total_vram_gb": eff_total,
                "used_vram_gb": used_gb,
                "quant_tier": self.quant_tier,
                "studio_simultaneous_mode": self.is_studio_high_vram,
                "active_engine": self.state,
                "brain_engine": "llama-server",
                "kv_cache_type": self.kv_cache_type,
                "llama_loaded": self.llama_loaded,
                "comfy_image_loaded": self.comfy_image_loaded,
                "comfy_video_loaded": self.comfy_video_loaded,
                "swap_count": self.swap_count,
            }
