#!/usr/bin/env python3
r"""
host/run_omni_studio.py — Standalone WSL2 Lifecycle CLI for Omni-AI Studio.

Subcommands:
  start   [--gpu L4|A100] [--prefetch-video] [--idle-min 30] [--reuse]
          [--stop-existing] [--port 8090] [--remote-port 8091] [--smoke-test]
  backup  [--vault-dir OmniAI_Model_Vault] [--gpu CPU|T4] [--dry-run]
  meter   [--wipe]
  refresh Rotate local SSH tunnel ports if WSL2 localhost forwarding stalls
  stop    15s-capped remote wipe + `colab stop -s omni-studio` + verify 0 active

Key Guarantees:
  - Always targets `--gpu L4` (24 GB VRAM) by default and retries L4 until
    provisioned (never silently degrades to T4). Uses `--high-mem` on A100.
  - Uses verified `google-colab-cli` commands (`colab new`, `colab upload`,
    `colab exec -f --env`, `ssh -o ProxyCommand="colab ssh --proxy-mode"`).
  - Zero Google Drive mount during normal sessions; ephemeral `/content/omni_remote`
    and volatile `/dev/shm/omni_*` only.
  - Forwards `HF_TOKEN` strictly in-memory via `colab exec --env`—never written to Colab disk.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import signal
import socket
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

# Ensure repo root is importable regardless of current working directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from host.bridge_server import (  # noqa: E402
    DEFAULT_CU_RATE_USD,
    OmniBridgeContext,
    create_bridge_server,
    parse_colab_usage_output,
)
from host.config_loader import ConfigLoader  # noqa: E402
from host.vault_backup import run_vault_backup  # noqa: E402
from remote.vram_manager import build_llama_server_command  # noqa: E402


COLAB_BIN = os.environ.get("OMNI_COLAB_BIN", "/home/asus/.local/bin/colab")
SESSION_NAME = "omni-studio"
STATE_FILE = PROJECT_ROOT / ".omni_studio_state.json"
TUNNEL_SCRIPT_FILE = Path("/tmp/_omni_studio_tunnel.sh")
TUNNEL_PID_FILE = Path("/tmp/_omni_studio_tunnel.pid")


def _loopback_opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _load_state() -> dict[str, Any]:
    if STATE_FILE.exists():
        try:
            return json.loads(STATE_FILE.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _save_state(state: dict[str, Any]) -> None:
    STATE_FILE.write_text(json.dumps(state, indent=2), encoding="utf-8")


def _run_colab(args: list[str], check: bool = True, capture: bool = True, timeout: int | None = None) -> subprocess.CompletedProcess[str]:
    cmd = [COLAB_BIN] + args
    return subprocess.run(cmd, text=True, capture_output=capture, check=check, timeout=timeout)


def _check_active_sessions() -> tuple[int, str]:
    res = _run_colab(["usage"], check=False, capture=True, timeout=15)
    out = (res.stdout or "") + "\n" + (res.stderr or "")
    parsed = parse_colab_usage_output(out)
    return int(parsed["active_assignments"] or 0), out


def _package_remote_bundle(project_root: Path) -> bytes:
    """Create an in-memory gzip tarball containing `remote/`, `host/config_loader.py`, `config/`, and `workflows/`."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for folder in ("remote", "config", "workflows"):
            src = project_root / folder
            if not src.exists():
                continue
            for path in sorted(src.rglob("*")):
                if "__pycache__" in path.parts or ".backups" in path.parts or path.suffix == ".pyc":
                    continue
                if path.is_file():
                    rel = path.relative_to(project_root).as_posix()
                    tar.add(str(path), arcname=rel)
        # Include host/__init__.py & host/config_loader.py ONLY (NEVER host/local_search.py!)
        for host_rel in ("host/__init__.py", "host/config_loader.py"):
            hp = project_root / host_rel
            if hp.is_file():
                tar.add(str(hp), arcname=host_rel)
    return buf.getvalue()


def _provision_gpu_with_retry(gpu: str, max_attempts: int = 12, retry_delay: int = 15) -> None:
    """Allocate the requested GPU tier via `colab new`, retrying L4 instead of silently downgrading to T4."""
    gpu_upper = gpu.upper()
    new_cmd = ["new", "-s", SESSION_NAME, "--gpu", gpu_upper]
    if gpu_upper == "A100":
        new_cmd.append("--high-mem")

    for attempt in range(1, max_attempts + 1):
        print(f"[omni] Provisioning Colab {gpu_upper} runtime (attempt {attempt}/{max_attempts})...", flush=True)
        res = _run_colab(new_cmd, check=False, capture=True, timeout=180)
        if res.returncode == 0:
            print(f"[omni] Colab {gpu_upper} runtime online ({SESSION_NAME}).", flush=True)
            return
        combined = ((res.stdout or "") + "\n" + (res.stderr or "")).strip()
        print(f"[omni] {gpu_upper} unavailable yet: {combined[-300:]}", flush=True)
        if attempt < max_attempts:
            print(f"[omni] Waiting {retry_delay}s before retrying {gpu_upper} (never downgrading to T4)...", flush=True)
            time.sleep(retry_delay)
    raise RuntimeError(f"Failed to provision Colab {gpu_upper} after {max_attempts} attempts.")


def _resolve_hf_token() -> str:
    tok = os.environ.get("HF_TOKEN", "").strip()
    if tok:
        return tok
    token_file = Path.home() / ".cache" / "huggingface" / "token"
    if token_file.is_file():
        try:
            return token_file.read_text(encoding="utf-8").strip()
        except Exception:
            pass
    return ""


def _build_remote_bootstrap_script(
    prefetch_video: bool,
    gpu_tier: str,
    bundle_b64: str,
    brain_model_id: str = "brain_gemma4_heretic",
) -> str:
    """
    Return the self-contained UI-First remote Python bootstrap script executed via `colab exec -f`.

    Minimizes time-to-UI:
      1. Downloads prebuilt CUDA `llama-server` binary (no `apt-get zstd`, no Ollama install)
         in parallel with lightweight Python orchestrator deps.
      2. Downloads the selected Brain `.gguf` + `--mmproj` directly in place from `config/models.yaml`
         (no `ollama create` duplicate copy/re-hash).
      3. Launches `llama-server` and FastAPI (`:8091`) immediately with `OMNI_AUTO_BOOT_BG=1`,
         running Brain warmup, `boot` custom nodes, `boot_image` (`Noct-Q V4`) download,
         and headless ComfyUI startup asynchronously in the background.
    """
    return f"""#!/usr/bin/env python3
import base64, concurrent.futures, io, json, os, re, shutil, stat, subprocess, sys, tarfile, time, urllib.request, zipfile
from pathlib import Path

t_boot_start = time.time()
os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
ROOT = Path("/content/omni_remote")
COMFY_DIR = Path("/content/ComfyUI")
LLAMA_BIN_DIR = Path("/content/llama_bin")
LLAMA_MODELS_DIR = Path("/content/llama_models")
SHM_DIRS = ["/dev/shm/omni_in", "/dev/shm/omni_out", "/dev/shm/omni_tmp", "/dev/shm/llama_tmp"]

for d in SHM_DIRS:
    os.makedirs(d, exist_ok=True)
LLAMA_BIN_DIR.mkdir(parents=True, exist_ok=True)
LLAMA_MODELS_DIR.mkdir(parents=True, exist_ok=True)

# Unpack embedded ephemeral bundle directly from memory (no separate colab upload needed)
shutil.rmtree(ROOT, ignore_errors=True)
ROOT.mkdir(parents=True, exist_ok=True)
_tar_bytes = base64.b64decode({bundle_b64!r})
with tarfile.open(fileobj=io.BytesIO(_tar_bytes), mode="r:gz") as tf:
    tf.extractall(ROOT, filter="data")
del _tar_bytes

sys.path.insert(0, str(ROOT))
for _mod_name in [k for k in list(sys.modules) if k == "remote" or k.startswith("remote.") or k == "host" or k.startswith("host.")]:
    sys.modules.pop(_mod_name, None)
from remote.vram_manager import (
    build_llama_library_path,
    build_llama_server_command,
    save_llama_runtime_config,
    select_llama_cuda_release_assets,
)

def sh(cmd, check=True, env=None):
    r = subprocess.run(cmd, shell=True, text=True, capture_output=True, env=env)
    if check and r.returncode != 0:
        raise RuntimeError(f"Command failed ({{r.returncode}}): {{cmd}}\\n{{r.stderr[-1200:]}}")
    return r

def detect_driver_cuda_version() -> tuple[int, int]:
    try:
        out = sh("nvidia-smi", check=False).stdout
        m = re.search(r"CUDA Version:\\s*(\\d+)\\.(\\d+)", out)
        if m:
            return int(m.group(1)), int(m.group(2))
    except Exception:
        pass
    return 12, 8

def find_llama_server_bin() -> Path | None:
    for cand in sorted(LLAMA_BIN_DIR.rglob("llama-server")):
        if cand.is_file():
            return cand
    return None

def download_and_extract_archive(url: str, dest_dir: Path) -> None:
    tmp_arch = Path("/tmp/_llama_dl_archive")
    req = urllib.request.Request(url, headers={{"User-Agent": "Omni-AI-Studio/1.0"}})
    with urllib.request.urlopen(req, timeout=180) as resp, tmp_arch.open("wb") as fh:
        shutil.copyfileobj(resp, fh)
    try:
        if url.lower().endswith(".zip"):
            with zipfile.ZipFile(tmp_arch, "r") as zf:
                zf.extractall(dest_dir)
        else:
            with tarfile.open(tmp_arch, "r:*") as tf:
                tf.extractall(dest_dir, filter="data")
    finally:
        tmp_arch.unlink(missing_ok=True)

def _discover_llama_cpp_release_assets() -> list[dict]:
    # 1. Scrape GitHub HTML releases page + expanded_assets (immune to 60/hr unauthenticated API rate limits
    #    and skips version-only tags like v1.1.1 that only contain nightly-tag.txt).
    try:
        req = urllib.request.Request(
            "https://github.com/ggml-org/llama.cpp/releases",
            headers={{"User-Agent": "Mozilla/5.0"}},
        )
        html = urllib.request.urlopen(req, timeout=20).read().decode("utf-8", errors="ignore")
        b_tags = sorted(
            set(re.findall(r"/ggml-org/llama\\.cpp/releases/tag/(b\\d+)", html)),
            key=lambda t: int(t[1:]),
            reverse=True,
        )
        for tag in b_tags[:5]:
            req_a = urllib.request.Request(
                f"https://github.com/ggml-org/llama.cpp/releases/expanded_assets/{{tag}}",
                headers={{"User-Agent": "Mozilla/5.0"}},
            )
            ahtml = urllib.request.urlopen(req_a, timeout=20).read().decode("utf-8", errors="ignore")
            rel_paths = sorted(set(re.findall(r"/ggml-org/llama\\.cpp/releases/download/[A-Za-z0-9._/-]+", ahtml)))
            assets = [
                {{"name": rp.rsplit("/", 1)[-1], "browser_download_url": "https://github.com" + rp}}
                for rp in rel_paths
            ]
            if any("ubuntu" in a["name"].lower() and "cuda" in a["name"].lower() for a in assets):
                print(f"[remote][llama] Resolved llama.cpp build tag {{tag}} ({{len(assets)}} assets).", flush=True)
                return assets
    except Exception as exc:
        print(f"[remote][llama] HTML release discovery fallback ({{exc}}); trying GitHub API...", flush=True)

    # 2. Fallback: GitHub API releases list (scan recent b-tag releases)
    req = urllib.request.Request(
        "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10",
        headers={{"User-Agent": "Omni-AI-Studio/1.0", "Accept": "application/vnd.github+json"}},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        releases = json.loads(resp.read().decode("utf-8"))
    for rel in releases:
        assets = rel.get("assets") or []
        if any("ubuntu" in str(a.get("name", "")).lower() and "cuda" in str(a.get("name", "")).lower() for a in assets):
            return assets
    return []

def install_llama_server_binary() -> str:
    existing = find_llama_server_bin()
    if existing is not None:
        return str(existing)
    t0 = time.time()
    cuda_major, cuda_minor = detect_driver_cuda_version()
    print(f"[remote][llama] Fetching prebuilt CUDA <= {{cuda_major}}.{{cuda_minor}} llama-server binary...", flush=True)
    assets = _discover_llama_cpp_release_assets()
    picked = select_llama_cuda_release_assets(assets, driver_cuda_major=cuda_major, driver_cuda_minor=cuda_minor)
    primary = picked.get("primary")
    if not primary:
        raise RuntimeError("Could not find prebuilt Ubuntu CUDA x64 llama-server archive in ggml-org/llama.cpp releases.")
    print(f"[remote][llama] Downloading {{primary['name']}}...", flush=True)
    download_and_extract_archive(primary["browser_download_url"], LLAMA_BIN_DIR)
    cudart = picked.get("cudart")
    if cudart:
        print(f"[remote][llama] Downloading companion {{cudart['name']}}...", flush=True)
        download_and_extract_archive(cudart["browser_download_url"], LLAMA_BIN_DIR)
    server_bin = find_llama_server_bin()
    if server_bin is None:
        raise RuntimeError("Extracted llama.cpp archive did not contain a llama-server binary.")
    server_bin.chmod(server_bin.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    print(f"[remote][llama] CUDA llama-server ready at {{server_bin}} in {{round(time.time()-t0,1)}}s.", flush=True)
    return str(server_bin)

def install_python_deps() -> None:
    t0 = time.time()
    print("[remote] Installing FastAPI/Uvicorn/PyYAML/hf_transfer dependencies...", flush=True)
    sh("pip install -q fastapi uvicorn pyyaml huggingface_hub hf_transfer httpx websocket-client pillow numpy", check=True)
    print(f"[remote] Python dependencies ready in {{round(time.time()-t0,1)}}s.", flush=True)

with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
    f_deps = pool.submit(install_python_deps)
    f_bin = pool.submit(install_llama_server_binary)
    f_deps.result()
    llama_bin = f_bin.result()

from remote.model_downloader import ModelDownloader
downloader = ModelDownloader(config_dir=ROOT / "config", comfy_dir=COMFY_DIR)

brain_id = {brain_model_id!r}
tier = "max" if {gpu_tier!r} == "A100" else "l4"
ctx_size = 65536 if tier == "max" else 16384
print(f"[remote][brain] Downloading {{brain_id}} ({{tier}}) directly in place (zero duplicate copy)...", flush=True)
t_dl = time.time()
brain_files = downloader.ensure_brain_files(brain_id, tier=tier, dest_root=LLAMA_MODELS_DIR)
print(f"[remote][brain] Downloaded {{Path(brain_files['model_path']).name}} in {{round(time.time()-t_dl,1)}}s.", flush=True)

llama_cfg = {{
    "brain_id": brain_id,
    "gpu_tier": {gpu_tier!r},
    "llama_server_bin": llama_bin,
    "model_path": brain_files["model_path"],
    "mmproj_path": brain_files["mmproj_path"],
    "model_alias": brain_files["model_alias"],
    "host": "127.0.0.1",
    "port": 11434,
    "ctx_size": ctx_size,
    "kv_cache_type": "q8_0",
    "sampling": brain_files["sampling"],
    "n_gpu_layers": 99,
}}
llama_cfg_path = save_llama_runtime_config(llama_cfg, ROOT / "llama_runtime.json")

# Launch direct CUDA llama-server immediately (async warmup handled by FastAPI orchestrator)
sh("pkill -TERM -f 'llama-server' || true", check=False)
llama_cmd = build_llama_server_command(
    model_path=llama_cfg["model_path"],
    mmproj_path=llama_cfg["mmproj_path"],
    llama_server_bin=llama_bin,
    host="127.0.0.1",
    port=11434,
    ctx_size=ctx_size,
    kv_cache_type="q8_0",
    sampling=llama_cfg["sampling"],
    model_alias=llama_cfg["model_alias"],
    n_gpu_layers=99,
)
llama_env = os.environ.copy()
llama_env["LD_LIBRARY_PATH"] = build_llama_library_path(llama_bin, llama_env.get("LD_LIBRARY_PATH", ""))
llama_env["TMPDIR"] = "/dev/shm/llama_tmp"
llama_env["TEMP"] = "/dev/shm/llama_tmp"
llama_env["TMP"] = "/dev/shm/llama_tmp"
subprocess.Popen(
    llama_cmd,
    stdin=subprocess.DEVNULL,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
    env=llama_env,
    start_new_session=True,
)
print(f"[remote][brain] Launched CUDA llama-server (ctx={{ctx_size}}, kv=q8_0); starting FastAPI UI-First...", flush=True)

# Launch FastAPI Orchestrator strictly on 127.0.0.1:8091 (async warmup + background Noct-Q V4 boot)
sh("pkill -TERM -f 'uvicorn remote.server:app' || true; sleep 0.6", check=False)
env = os.environ.copy()
env["OMNI_REMOTE_ROOT"] = str(ROOT)
env["OMNI_COMFY_DIR"] = str(COMFY_DIR)
env["OMNI_LLAMA_CONFIG"] = str(llama_cfg_path)
env["OMNI_AUTO_BOOT_BG"] = "1"
env["OMNI_PREFETCH_VIDEO"] = "1" if {bool(prefetch_video)!r} else "0"
env["PYTHONPATH"] = str(ROOT)
subprocess.Popen(
    [sys.executable, "-m", "uvicorn", "remote.server:app", "--host", "127.0.0.1", "--port", "8091", "--log-level", "warning"],
    cwd=str(ROOT),
    stdin=subprocess.DEVNULL,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
    env=env,
    start_new_session=True,
)
for _ in range(30):
    try:
        with urllib.request.urlopen("http://127.0.0.1:8091/api/status", timeout=2) as r:
            if r.status == 200:
                st = json.loads(r.read().decode("utf-8"))
                print("BOOT_STATUS_JSON=" + json.dumps(st), flush=True)
                print(f"[remote] Omni-AI Orchestrator online on 127.0.0.1:8091 in {{round(time.time()-t_boot_start,1)}}s (Noct-Q V4 + ComfyUI loading in background).", flush=True)
                sys.exit(0)
    except Exception:
        time.sleep(1)
raise RuntimeError("Omni-AI Orchestrator failed to start on 127.0.0.1:8091")
"""


def _upload_and_bootstrap_remote(
    prefetch_video: bool,
    gpu_tier: str,
    brain_model_id: str = "brain_gemma4_heretic",
) -> dict[str, Any]:
    """Embed ephemeral remote bundle and boot services via `colab exec -f` with handshake retry."""
    import base64

    tar_bytes = _package_remote_bundle(PROJECT_ROOT)
    bundle_b64 = base64.b64encode(tar_bytes).decode("ascii")
    tmp_boot = Path(tempfile.gettempdir()) / f"_omni_remote_boot_{os.getpid()}.py"
    boot_status: dict[str, Any] = {}
    try:
        boot_script = _build_remote_bootstrap_script(
            prefetch_video=prefetch_video,
            gpu_tier=gpu_tier,
            bundle_b64=bundle_b64,
            brain_model_id=brain_model_id,
        )
        tmp_boot.write_text(boot_script, encoding="utf-8")

        exec_cmd = [COLAB_BIN, "exec", "-s", SESSION_NAME, "--timeout", "1800", "-f", str(tmp_boot)]
        hf_token = _resolve_hf_token()
        if hf_token:
            exec_cmd += ["--env", f"HF_TOKEN={hf_token}"]

        last_rc = 1
        for attempt in range(1, 4):
            print(
                f"[omni] UI-First bootstrap: CUDA llama-server + FastAPI orchestrator "
                f"({len(tar_bytes) // 1024} KB bundle, attempt {attempt}/3)...",
                flush=True,
            )
            proc = subprocess.Popen(exec_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            assert proc.stdout is not None
            saw_conn_lost = False
            for line in proc.stdout:
                print(line, end="", flush=True)
                if "Connection was lost" in line:
                    saw_conn_lost = True
                if line.startswith("BOOT_STATUS_JSON="):
                    try:
                        boot_status = json.loads(line.split("=", 1)[1].strip())
                    except Exception:
                        pass
            last_rc = proc.wait()
            if last_rc == 0:
                return boot_status
            if saw_conn_lost and attempt < 3:
                print("[omni] Transient Colab kernel WebSocket drop; retrying bootstrap in 4s...", flush=True)
                time.sleep(4)
                continue
            break
        raise RuntimeError(f"Remote bootstrap failed (exit {last_rc}).")
    finally:
        tmp_boot.unlink(missing_ok=True)


def _stop_ssh_tunnel(ports: list[int] | None = None) -> None:
    if TUNNEL_PID_FILE.exists():
        try:
            pid = int(TUNNEL_PID_FILE.read_text(encoding="utf-8").strip())
            os.kill(pid, signal.SIGKILL)
        except Exception:
            pass
        TUNNEL_PID_FILE.unlink(missing_ok=True)
    subprocess.run("pkill -9 -f '_omni_studio_tunnel.sh' || true", shell=True, capture_output=True)
    subprocess.run(f"pkill -9 -f 'colab ssh -s {SESSION_NAME}' || true", shell=True, capture_output=True)
    for p in (ports or [8091, 8092, 8093, 8094]):
        subprocess.run(f"pkill -9 -f '127\\.0\\.0\\.1:{p}:127\\.0\\.0\\.1:8091' || true", shell=True, capture_output=True)


def _check_tunnel_status(port: int, timeout: float = 2.0) -> bool:
    try:
        with _loopback_opener().open(f"http://127.0.0.1:{port}/api/status", timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


def _start_ssh_tunnel(primary_port: int, backup_port: int) -> int:
    """Launch an auto-reconnecting encrypted SSH port-forward using `colab ssh --proxy-mode`."""
    _stop_ssh_tunnel([primary_port, backup_port])
    script = f"""#!/usr/bin/env bash
set -u
while true; do
  ssh -N \\
    -o UserKnownHostsFile=/dev/null \\
    -o StrictHostKeyChecking=no \\
    -o ServerAliveInterval=20 \\
    -o ServerAliveCountMax=3 \\
    -o ExitOnForwardFailure=yes \\
    -o "ProxyCommand={COLAB_BIN} ssh -s {SESSION_NAME} --proxy-mode --force" \\
    -L 127.0.0.1:{primary_port}:127.0.0.1:8091 \\
    -L 127.0.0.1:{backup_port}:127.0.0.1:8091 \\
    root@colab >/dev/null 2>&1
  sleep 2
done
"""
    TUNNEL_SCRIPT_FILE.write_text(script, encoding="utf-8")
    os.chmod(TUNNEL_SCRIPT_FILE, 0o700)
    devnull = open("/dev/null", "wb")
    proc = subprocess.Popen(
        ["bash", str(TUNNEL_SCRIPT_FILE)],
        stdin=subprocess.DEVNULL,
        stdout=devnull,
        stderr=devnull,
        start_new_session=True,
    )
    TUNNEL_PID_FILE.write_text(str(proc.pid), encoding="utf-8")

    for _ in range(35):
        if _check_tunnel_status(primary_port, timeout=2.0):
            return proc.pid
        time.sleep(1.0)
    _stop_ssh_tunnel([primary_port, backup_port])
    raise RuntimeError(f"SSH tunnel did not reach Colab orchestrator on 127.0.0.1:{primary_port} within 35s.")


def cmd_stop(args: argparse.Namespace | None = None) -> int:
    """15s-capped remote wipe + `colab stop -s omni-studio` + verify `Active assignments: 0`."""
    state = _load_state()
    remote_port = int(state.get("remote_port", 8091))

    # 1. Best-effort fast wipe via HTTP tunnel (capped to 5s)
    try:
        req = urllib.request.Request(f"http://127.0.0.1:{remote_port}/api/wipe", data=b"{}", method="POST")
        _loopback_opener().open(req, timeout=5).read()
        print("[stop] Remote /dev/shm & VRAM wiped via tunnel.", flush=True)
    except Exception:
        pass

    # 2. Best-effort remote RAM/cache wipe via colab exec -f (capped to 10s)
    tmp_wipe = Path(tempfile.gettempdir()) / f"_omni_wipe_{os.getpid()}.py"
    try:
        tmp_wipe.write_text(
            "import shutil\n"
            "for p in ['/dev/shm/omni_in','/dev/shm/omni_out','/dev/shm/omni_tmp','/dev/shm/llama_tmp','/dev/shm/ollama_tmp','/root/.cache/huggingface','/content/omni_remote']:\n"
            "    shutil.rmtree(p, ignore_errors=True)\n",
            encoding="utf-8",
        )
        _run_colab(["exec", "-s", SESSION_NAME, "--timeout", "10", "-f", str(tmp_wipe)], check=False, capture=True, timeout=12)
    except Exception:
        pass
    finally:
        tmp_wipe.unlink(missing_ok=True)

    # 3. Terminate local SSH tunnel
    _stop_ssh_tunnel([remote_port, int(state.get("backup_port", remote_port + 1))])

    # 4. Stop Colab runtime
    print(f"[stop] Stopping Colab runtime ({SESSION_NAME})...", flush=True)
    _run_colab(["stop", "-s", SESSION_NAME], check=False, capture=False, timeout=60)
    time.sleep(2)

    # 5. Verify Active assignments: 0
    active, usage_text = _check_active_sessions()
    print("[stop] Colab usage verification:", flush=True)
    print(usage_text.strip(), flush=True)
    if active > 0:
        print(f"[stop][WARN] Active assignments is still {active}! Check `colab usage`.", flush=True)
        return 1

    if STATE_FILE.exists():
        STATE_FILE.unlink()
    print("[stop] Confirmed Active assignments: 0. Zero idle GPU burn.", flush=True)
    return 0


def cmd_meter(args: argparse.Namespace) -> int:
    """Print live CU balance, dollar cost, and optional VRAM/RAM wipe."""
    state = _load_state()
    if args.wipe:
        remote_port = int(state.get("remote_port", 8091))
        try:
            req = urllib.request.Request(f"http://127.0.0.1:{remote_port}/api/wipe", data=b"{}", method="POST")
            with _loopback_opener().open(req, timeout=10) as r:
                print("[meter] Wipe response:", r.read().decode("utf-8"))
        except Exception as exc:
            print(f"[meter] Remote wipe skipped (tunnel offline): {exc}")

    active, text = _check_active_sessions()
    parsed = parse_colab_usage_output(text)
    bal = parsed["balance_cu"]
    rate = parsed["burn_rate_cu_hr"]
    print(text.strip())
    if bal is not None:
        print(f"[meter] Balance value: {bal:.2f} CU (~${bal * DEFAULT_CU_RATE_USD:.2f} at ${DEFAULT_CU_RATE_USD}/CU)")
    if rate is not None:
        print(f"[meter] Burn rate: {rate:.2f} CU/hr (~${rate * DEFAULT_CU_RATE_USD:.3f}/hr)")
    print(f"[meter] Active assignments: {active}")
    return 0


def cmd_refresh(args: argparse.Namespace) -> int:
    """Rotate local SSH tunnel ports if WSL2 localhost forwarding stalls."""
    state = _load_state()
    old_port = int(state.get("remote_port", 8091))
    new_primary = 8093 if old_port == 8091 else 8091
    new_backup = new_primary + 1
    print(f"[refresh] Rotating encrypted SSH tunnel to 127.0.0.1:{new_primary} (backup :{new_backup})...")
    pid = _start_ssh_tunnel(new_primary, new_backup)
    state["remote_port"] = new_primary
    state["backup_port"] = new_backup
    state["tunnel_pid"] = pid
    _save_state(state)
    print(f"[refresh] Tunnel active on 127.0.0.1:{new_primary} (PID {pid}).")
    return 0


def cmd_start(args: argparse.Namespace) -> int:
    """Provision GPU, bootstrap remote orchestrator, start SSH tunnel & local bridge server."""
    loader = ConfigLoader(PROJECT_ROOT)
    loader.load_bundle()
    print("[omni] Verified config/*.yaml and workflows/*.json locally (0 CU burned).", flush=True)

    active, usage_text = _check_active_sessions()
    if active > 0 and not args.reuse:
        if args.stop_existing:
            print("[omni] Existing Colab assignment detected; stopping it cleanly first...", flush=True)
            _run_colab(["stop", "--all"], check=False, capture=False)
            time.sleep(2)
        else:
            print(usage_text.strip())
            raise SystemExit(
                "[omni] Active Colab assignment already running! Pass --reuse to attach or --stop-existing to replace."
            )

    if not args.reuse or active == 0:
        _provision_gpu_with_retry(args.gpu)
        _upload_and_bootstrap_remote(
            prefetch_video=args.prefetch_video,
            gpu_tier=args.gpu.upper(),
            brain_model_id=args.brain,
        )
    elif args.rebootstrap:
        _upload_and_bootstrap_remote(
            prefetch_video=args.prefetch_video,
            gpu_tier=args.gpu.upper(),
            brain_model_id=args.brain,
        )

    primary_port = int(args.remote_port)
    backup_port = primary_port + 1
    tunnel_pid = _start_ssh_tunnel(primary_port, backup_port)
    _save_state(
        {
            "gpu": args.gpu.upper(),
            "ui_port": int(args.port),
            "remote_port": primary_port,
            "backup_port": backup_port,
            "tunnel_pid": tunnel_pid,
            "started_at": time.time(),
        }
    )

    server_ref: list[Any] = []
    shutdown_requested = {"flag": False}

    def handle_clean_shutdown() -> None:
        print("\n[omni] Triggering clean shutdown (stopping HTTP bridge, then terminating Colab GPU)...", flush=True)
        shutdown_requested["flag"] = True
        if server_ref:
            server_ref[0].shutdown()

    ctx = OmniBridgeContext(
        project_root=PROJECT_ROOT,
        remote_host="127.0.0.1",
        remote_port=primary_port,
        gpu_tier=args.gpu.upper(),
        idle_minutes=int(args.idle_min),
        colab_bin=COLAB_BIN,
        on_shutdown=handle_clean_shutdown,
    )
    httpd = create_bridge_server(ctx, host="127.0.0.1", port=int(args.port))
    server_ref.append(httpd)

    print(f"[omni] Omni-AI Studio UI ready at: http://127.0.0.1:{args.port}", flush=True)
    print(f"[omni] Idle auto-shutdown: {args.idle_min}m | GPU: {args.gpu.upper()} | Press Ctrl+C to stop.", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[omni] Ctrl+C received — stopping local bridge (run `.\\omni.ps1 stop` to terminate Colab GPU).", flush=True)
    finally:
        ctx.stop_background_threads()
        httpd.server_close()
        if shutdown_requested["flag"]:
            # Run synchronously on the main thread so Colab GPU termination & 0-active check always finish
            cmd_stop()
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Omni-AI Studio WSL2 Control Plane CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_start = sub.add_parser("start", help="Start Colab GPU runtime, SSH tunnel, and local Studio UI")
    p_start.add_argument("--gpu", default="L4", choices=["L4", "A100"], help="GPU tier (default: L4)")
    p_start.add_argument(
        "--brain",
        default="brain_gemma4_heretic",
        help="Brain model ID from config/models.yaml (default: brain_gemma4_heretic)",
    )
    p_start.add_argument("--prefetch-video", action="store_true", help="Silently pre-fetch Wan 2.2 + MMAudio after boot")
    p_start.add_argument("--idle-min", type=int, default=30, help="Idle auto-shutdown minutes (0=Never, default 30)")
    p_start.add_argument("--reuse", action="store_true", help="Reuse an already running omni-studio runtime")
    p_start.add_argument("--rebootstrap", action="store_true", help="Re-upload and bootstrap remote services when using --reuse")
    p_start.add_argument("--stop-existing", action="store_true", help="Stop an existing session before starting")
    p_start.add_argument("--port", type=int, default=8090, help="Local Studio UI port (default 8090)")
    p_start.add_argument("--remote-port", type=int, default=8091, help="Local SSH tunnel port (default 8091)")

    p_backup = sub.add_parser("backup", help="Mirror L4 + Max quants & LoRAs into 5 TB Google Drive Vault")
    p_backup.add_argument("--vault-dir", default="OmniAI_Model_Vault", help="Drive folder inside MyDrive")
    p_backup.add_argument("--gpu", default="CPU", help="Low-cost runtime tier for Drive backup (default CPU, or T4)")
    p_backup.add_argument("--dry-run", action="store_true", help="Validate manifest without launching Colab")

    p_meter = sub.add_parser("meter", help="Show live Colab CU balance & dollar burn")
    p_meter.add_argument("--wipe", action="store_true", help="Also wipe remote VRAM KV cache and /dev/shm")

    sub.add_parser("refresh", help="Rotate encrypted SSH tunnel ports if WSL2 forwarding stalls")
    sub.add_parser("stop", help="Wipe remote RAM/cache, stop Colab GPU, and verify Active assignments: 0")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.command == "start":
        return cmd_start(args)
    if args.command == "backup":
        run_vault_backup(
            project_root=PROJECT_ROOT,
            vault_dir=args.vault_dir,
            gpu=args.gpu,
            colab_bin=COLAB_BIN,
            dry_run=args.dry_run,
        )
        return 0
    if args.command == "meter":
        return cmd_meter(args)
    if args.command == "refresh":
        return cmd_refresh(args)
    if args.command == "stop":
        return cmd_stop(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
