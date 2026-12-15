# Workspace Instructions — Omni-AI Studio

This workspace (`c:\Users\ASUS\Documents\Omni-Ai-Studio`) is a standalone, config-driven, privacy-hardened multimodal AI studio running on Google Colab via your existing WSL2 `google-colab-cli` (`/home/asus/.local/bin/colab` inside `Ubuntu-24.04`).

## Core Operational Rules

1. **Default GPU Policy (`L4` Default, `A100` Studio Mode):**
   - Always default to `--gpu L4` (24 GB VRAM, ~2.33 CU/hr, `~$0.23/hr` at `$0.0999/CU`) with imatrix `brain_gemma4_heretic` (`i1-IQ4_XS`, 16.7 GB) + `mmproj Q8_0`.
   - **Never silently downgrade to T4** when L4 is busy; wait and retry `--gpu L4`.
   - Use `--gpu A100` (automatically passes `--high-mem`) only when explicitly requested for simultaneous Brain + Image residency and `max` tier quants (`Q8_0` or `--brain brain_qwen4_35b_a3b_a100`).

2. **Zero Idle GPU Burn:**
   - Always check `.\omni.ps1 meter` or `/home/asus/.local/bin/colab usage` before and after live runs.
   - Always shut down cleanly with `.\omni.ps1 stop` and verify `Active assignments: 0`.
   - Translate Compute Units into dollars/cents (`1 CU = $0.0999`) in every session summary.

3. **Split-Host Privacy & Zero-Persistence Invariants:**
   - **Never mount Google Drive** during normal sessions. Drive mounts strictly for `.\omni.ps1 backup` (`host/vault_backup.py`) or transient HF 404 fallback (`remote/model_downloader.py`).
   - **Colab VM never performs general web browsing:** `host/local_search.py` runs strictly on the local PC/WSL2 bridge (`host/bridge_server.py`) and only when Web Search is toggled On. `remote/tools/python_sandbox.py` blocks all outbound network sockets.
   - **Strict Weight Allowlist:** Only `.safetensors`, `.gguf`, and `.onnx` files are allowed. Reject `.ckpt`, `.pt`, `.pth`, `.bin`, `.pkl`.
   - Keep all runtime media I/O inside `/dev/shm/omni_*` with `--disable-metadata`, `--dont-print-server`, and `save_metadata: false`.

4. **Config-Driven Upgrades & Antigravity Upgrade Briefs:**
   When the user pastes a **"Diagnose / Fix — Upgrade Brief"** from the Studio UI:
   - Inspect the cited files in `config/models.yaml`, `config/loras.yaml`, `config/presets.yaml`, `config/agent_tools.yaml`, or `workflows/*.json`.
   - Apply the permanent YAML/JSON fix (never hardcode model paths in Python).
   - Run the zero-CU verification suite:
     ```powershell
     python -m unittest discover -s tests -v
     ```
   - Remind the user to run `.\omni.ps1 backup` if a new base model or LoRA was added so their 5 TB Google Drive Vault stays in sync.

5. **Mandatory Self-Maintaining Documentation & Changelog Discipline:**
   Whenever any session modifies architecture, Python modules, UI files, YAML configs, or ComfyUI workflow templates:
   - **Log the change + rationale in `docs/CHANGELOG.md`** (recording **What changed**, **Why it was implemented**, and **Affected files**).
   - **Run `python docs/build_manual.py`** (or `.\omni.ps1 docs`) to auto-sync the live tables, file map, API contract, and recent changelog entries in `docs/ARCHITECTURE.md` and rebuild `docs/Omni-AI-Owners-Manual.pdf`.
   - **Run `python -m unittest discover -s tests -v`** — `tests/test_docs_sync.py` will fail if any new module is undocumented or if auto-synced sections in `docs/ARCHITECTURE.md` are stale.

## Quick Commands

| Task | Command |
| :--- | :--- |
| Start Studio (L4 default, imatrix Gemma 4) | `.\omni.ps1 start` |
| Start Studio + Silent Video Pre-Fetch | `.\omni.ps1 start --prefetch-video` |
| Start Studio with Alternate Brain | `.\omni.ps1 start --brain brain_gemma4_31b_lower_refusal` |
| Start Studio on A100 (Studio Mode + Qwen4 MoE) | `.\omni.ps1 start --gpu A100 --brain brain_qwen4_35b_a3b_a100` |
| Open Studio UI in Chrome | `.\omni.ps1 open` |
| Check Live CU & `$` Usage | `.\omni.ps1 meter` |
| Mirror L4 + Max Quants & LoRAs to 5 TB Drive Vault | `.\omni.ps1 backup` |
| Rotate Stalled WSL2 SSH Tunnel | `.\omni.ps1 refresh` |
| Wipe & Stop GPU (Verify 0 Active) | `.\omni.ps1 stop` |
| Sync `ARCHITECTURE.md` & Rebuild/Open Owner's Manual PDF | `.\omni.ps1 docs` |
| Run Local Zero-CU Test Suite (incl. Doc Drift Guard) | `python -m unittest discover -s tests -v` |
