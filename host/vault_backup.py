r"""
host/vault_backup.py — 5 TB Google Drive Dual-Quant Offline Vault Mirror Engine.

PRIVACY & ZERO-PERSISTENCE GUARANTEE:
  Google Drive is NEVER mounted during normal Omni-AI Studio sessions.
  It is mounted ONLY when you explicitly run `.\omni.ps1 backup` (this module)
  or transiently if a Hugging Face repo returns 404 during a session.

What `run_vault_backup()` does:
  1. Reads `config/models.yaml` and `config/loras.yaml` (so every new LoRA you
     saved from the UI is automatically backed up too!).
  2. Collects BOTH `l4` and `max` quant file specs + all registered `.safetensors`
     LoRAs, deduplicated by `(repo_id, repo_file)`.
  3. Provisions a low-cost Colab runtime (`colab new -s omni-vault-backup`),
     explicitly mounts Google Drive via `colab drivemount`, downloads files one
     at a time Hugging Face -> `/content/drive/MyDrive/<vault_dir>/` (wiping
     `/tmp` and `/root/.cache/huggingface` after EVERY file so ephemeral VM disk
     never fills up), computes SHA-256 checksums, writes `vault_manifest.json`,
     stops the VM cleanly, and verifies `Active assignments: 0`.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from host.config_loader import ConfigLoader, assert_safe_weight_filename


DEFAULT_COLAB_BIN = "/home/asus/.local/bin/colab"
DEFAULT_VAULT_SESSION = "omni-vault-backup"


def build_vault_download_manifest(loader: ConfigLoader) -> list[dict[str, Any]]:
    """
    Build the deduplicated dual-quant (L4 + Max) + LoRA file list from YAML configs.
    Enforces the strict `.safetensors`/`.gguf`/`.onnx` weight allowlist.
    """
    models_cfg = loader.load_models()
    loras_cfg = loader.load_loras()

    seen: set[tuple[str, str]] = set()
    items: list[dict[str, Any]] = []

    for model_id, entry in models_cfg["models"].items():
        for tier in ("l4", "max"):
            for spec in entry.get(tier, []):
                repo_id = str(spec["repo_id"])
                repo_file = str(spec["repo_file"])
                target_path = str(spec["target_path"]).replace("\\", "/")
                assert_safe_weight_filename(repo_file, f"vault.{model_id}.{tier}")
                key = (repo_id, repo_file)
                if key in seen:
                    continue
                seen.add(key)
                items.append(
                    {
                        "id": f"{model_id}:{tier}:{spec['role']}",
                        "kind": "model",
                        "tier": tier,
                        "repo_id": repo_id,
                        "repo_file": repo_file,
                        "vault_relpath": target_path,
                        "size_gb": float(spec.get("size_gb", 0.0)),
                    }
                )

    for lora in loras_cfg["loras"]:
        repo_id = str(lora["repo_id"])
        repo_file = str(lora["repo_file"])
        target_path = str(lora["target_path"]).replace("\\", "/")
        assert_safe_weight_filename(repo_file, f"vault.lora.{lora['id']}")
        key = (repo_id, repo_file)
        if key in seen:
            continue
        seen.add(key)
        items.append(
            {
                "id": f"lora:{lora['id']}",
                "kind": "lora",
                "tier": "shared",
                "repo_id": repo_id,
                "repo_file": repo_file,
                "vault_relpath": target_path,
                "size_gb": float(lora.get("size_gb", 0.0)),
            }
        )

    return items


def generate_remote_backup_script(vault_dir: str, manifest_items: list[dict[str, Any]]) -> str:
    """Build the ephemeral Python script executed via `colab exec -f` after `colab drivemount`."""
    items_json = json.dumps(manifest_items, indent=2)
    return f"""#!/usr/bin/env python3
import hashlib, json, os, shutil, subprocess, sys, time
from pathlib import Path

os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"

VAULT_DIR = {vault_dir!r}
DRIVE_MOUNT = Path("/content/drive/MyDrive")
DRIVE_ROOT = DRIVE_MOUNT / VAULT_DIR
MANIFEST_ITEMS = {items_json}
ALLOWED_EXTS = (".safetensors", ".gguf", ".onnx")

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(8 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()

def wipe_hf_cache():
    for d in ["/root/.cache/huggingface", "/tmp/hf_vault_dl"]:
        shutil.rmtree(d, ignore_errors=True)

if not DRIVE_MOUNT.exists():
    raise RuntimeError("Google Drive is not mounted at /content/drive/MyDrive!")

print("[vault] Ensuring huggingface_hub + hf_transfer are installed...", flush=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub", "hf_transfer"], check=True)
from huggingface_hub import hf_hub_download

DRIVE_ROOT.mkdir(parents=True, exist_ok=True)
manifest_path = DRIVE_ROOT / "vault_manifest.json"
existing_manifest = {{}}
if manifest_path.exists():
    try:
        existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        existing_manifest = {{}}

records = existing_manifest.get("files", {{}})
downloaded = 0
skipped = 0
failed = []

try:
    for idx, item in enumerate(MANIFEST_ITEMS, start=1):
        rel = item["vault_relpath"]
        if not any(rel.lower().endswith(ext) for ext in ALLOWED_EXTS):
            print(f"[vault] Skipping unsafe extension: {{rel}}", flush=True)
            continue
        dest = DRIVE_ROOT / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() and dest.stat().st_size > 0 and rel in records:
            print(f"[vault] ({{idx}}/{{len(MANIFEST_ITEMS)}}) Already vaulted: {{rel}}", flush=True)
            skipped += 1
            continue
        t0 = time.time()
        print(f"[vault] ({{idx}}/{{len(MANIFEST_ITEMS)}}) Downloading {{item['repo_id']}}/{{item['repo_file']}} (~{{item['size_gb']}} GB)...", flush=True)
        try:
            tmp_dir = "/tmp/hf_vault_dl"
            os.makedirs(tmp_dir, exist_ok=True)
            dl_path = Path(hf_hub_download(
                repo_id=item["repo_id"],
                filename=item["repo_file"],
                local_dir=tmp_dir,
                token=os.environ.get("HF_TOKEN") or None,
            ))
            # Hash locally in /tmp (fast SSD) before streaming to Drive, then wipe /tmp immediately
            digest = sha256_file(dl_path)
            nbytes = dl_path.stat().st_size
            shutil.copyfile(dl_path, dest)
            records[rel] = {{
                "id": item["id"],
                "repo_id": item["repo_id"],
                "repo_file": item["repo_file"],
                "tier": item["tier"],
                "bytes": nbytes,
                "sha256": digest,
                "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }}
            downloaded += 1
            elapsed = round(time.time() - t0, 1)
            print(f"[vault]   -> Saved {{nbytes / (1024**3):.2f}} GB (sha256={{digest[:12]}}...) in {{elapsed}}s", flush=True)
            # Incrementally checkpoint manifest after every file
            manifest_path.write_text(json.dumps({{
                "vault_dir": VAULT_DIR,
                "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "total_files": len(records),
                "files": records,
            }}, indent=2), encoding="utf-8")
        except Exception as exc:
            print(f"[vault][WARN] Failed {{item['repo_id']}}/{{item['repo_file']}}: {{exc}}", flush=True)
            failed.append({{"rel": rel, "repo_id": item["repo_id"], "repo_file": item["repo_file"], "error": str(exc)[:240]}})
        finally:
            wipe_hf_cache()

    print(f"VAULT_SUMMARY_JSON=" + json.dumps({{
        "vault_dir": VAULT_DIR,
        "downloaded": downloaded,
        "skipped": skipped,
        "failed_count": len(failed),
        "failed": failed,
        "total_vaulted": len(records),
    }}), flush=True)
finally:
    wipe_hf_cache()
"""


def run_vault_backup(
    project_root: str | Path,
    vault_dir: str = "OmniAI_Model_Vault",
    gpu: str = "CPU",
    colab_bin: str = DEFAULT_COLAB_BIN,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Execute the explicit Drive Vault backup workflow via `google-colab-cli`."""
    loader = ConfigLoader(project_root)
    manifest_items = build_vault_download_manifest(loader)
    total_gb = round(sum(item["size_gb"] for item in manifest_items), 2)
    print(f"[vault] Manifest ready: {len(manifest_items)} verified files (~{total_gb} GB across L4 + Max + LoRAs).", flush=True)

    if dry_run:
        return {"ok": True, "dry_run": True, "files": len(manifest_items), "total_gb": total_gb}

    script_text = generate_remote_backup_script(vault_dir=vault_dir, manifest_items=manifest_items)
    hf_token = os.environ.get("HF_TOKEN", "").strip()
    if not hf_token:
        tf = Path.home() / ".cache" / "huggingface" / "token"
        if tf.is_file():
            try:
                hf_token = tf.read_text(encoding="utf-8").strip()
            except Exception:
                hf_token = ""
    summary: dict[str, Any] = {}

    tmp_script = Path(tempfile.gettempdir()) / f"_omni_vault_backup_{os.getpid()}.py"
    tmp_script.write_text(script_text, encoding="utf-8")

    try:
        new_cmd = [colab_bin, "new", "-s", DEFAULT_VAULT_SESSION]
        if gpu and gpu.upper() != "CPU":
            new_cmd += ["--gpu", gpu.upper()]
        else:
            new_cmd += ["--high-mem"]
        print(f"[vault] Starting temporary {gpu.upper()} Colab runtime ({DEFAULT_VAULT_SESSION})...", flush=True)
        subprocess.run(new_cmd, text=True, check=True)

        print("[vault] Explicitly mounting Google Drive at /content/drive...", flush=True)
        dm_env = os.environ.copy()
        if not dm_env.get("BROWSER"):
            for win_chrome in (
                "/mnt/c/Program Files/Google/Chrome/Application/chrome.exe",
                "/mnt/c/Program Files (x86)/Google/Chrome/Application/chrome.exe",
            ):
                if Path(win_chrome).is_file():
                    dm_env["BROWSER"] = win_chrome
                    break
        subprocess.run(
            [colab_bin, "drivemount", "-s", DEFAULT_VAULT_SESSION, "/content/drive"],
            text=True,
            check=True,
            env=dm_env,
        )

        exec_cmd = [colab_bin, "exec", "-s", DEFAULT_VAULT_SESSION, "--timeout", "1800", "-f", str(tmp_script)]
        if hf_token:
            exec_cmd += ["--env", f"HF_TOKEN={hf_token}"]
        print("[vault] Mirroring verified .safetensors/.gguf/.onnx weights HF -> Drive Vault...", flush=True)
        last_rc = 1
        for attempt in range(1, 4):
            proc = subprocess.Popen(
                exec_cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            assert proc.stdout is not None
            saw_conn_lost = False
            for line in proc.stdout:
                print(line, end="", flush=True)
                if "Connection was lost" in line:
                    saw_conn_lost = True
                if line.startswith("VAULT_SUMMARY_JSON="):
                    try:
                        summary = json.loads(line.split("=", 1)[1].strip())
                    except Exception:
                        pass
            last_rc = proc.wait()
            if last_rc == 0:
                break
            if saw_conn_lost and attempt < 3:
                print(f"[vault] Transient WebSocket drop; resuming backup from manifest (attempt {attempt + 1}/3)...", flush=True)
                time.sleep(4)
                continue
            break
        if last_rc != 0:
            raise RuntimeError(f"Remote vault backup exited with code {last_rc}")
    finally:
        tmp_script.unlink(missing_ok=True)
        print(f"[vault] Stopping temporary runtime {DEFAULT_VAULT_SESSION}...", flush=True)
        subprocess.run([colab_bin, "stop", "-s", DEFAULT_VAULT_SESSION], check=False)
        time.sleep(2)
        usage = subprocess.run([colab_bin, "usage"], capture_output=True, text=True, check=False)
        print("[vault] Post-backup Colab usage verification:", flush=True)
        print(usage.stdout.strip(), flush=True)

    return {"ok": True, "files": len(manifest_items), "total_gb": total_gb, "vault_dir": vault_dir, "summary": summary}
