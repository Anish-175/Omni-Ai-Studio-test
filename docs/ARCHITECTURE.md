# Omni-AI Studio — System Architecture & Developer Guide

This document explains how **Omni-AI Studio** (`c:\Users\ASUS\Documents\Omni-Ai-Studio`) works under the hood—from Windows/WSL2 launch and encrypted SSH tunneling to the Split-Host Privacy Boundary, L4/A100 VRAM state machine, bounded multi-step agent loop, ComfyUI template hydration, Vision-LLM Diagnose/Fix advisor, and the 5 TB offline Google Drive Vault.

> **Self-Maintaining Documentation:** The tables and inventory blocks enclosed in `<!-- AUTO:*:START --> ... <!-- AUTO:*:END -->` markers are regenerated automatically by `python docs/build_manual.py` (or `.\omni.ps1 docs`) directly from live `config/*.yaml`, `host/`, `remote/`, and `docs/CHANGELOG.md`. Hand-written deep-dive architecture prose outside those markers is always preserved.

---

## 1. High-Level Split-Host Architecture

Omni-AI Studio deliberately splits responsibilities across **four trust zones** so sensitive user history, general web traffic, and durable cloud backups never collide with the ephemeral GPU runtime:

```mermaid
flowchart LR
    subgraph PC["Windows PC + WSL2 Ubuntu-24.04 (Local Host)"]
        UI["ui/index.html + styles.css + app.js<br/>Local IndexedDB History | Live CU/$ Bar<br/>Tier 1/2 Approval Cards | Diagnose/Fix"]
        PS["omni.ps1 + host/run_omni_studio.py<br/>start | open | meter | backup | refresh | stop | docs"]
        BRIDGE["host/bridge_server.py (127.0.0.1:8090)<br/>SSE Proxy | colab usage Poller<br/>Idle Watchdog | Atomic YAML Saver"]
        SEARCH["host/local_search.py<br/>Keyless DuckDuckGo + Text Sanitizer<br/>Off by Default · NEVER deployed to Colab"]
        CFG["config/*.yaml + workflows/*.json<br/>Single Source of Truth"]
    end

    subgraph TUNNEL["Private Encrypted SSH Tunnel"]
        SSH["ssh -o ProxyCommand='colab ssh --proxy-mode'<br/>127.0.0.1:8091 (backup :8092) <-> Colab :8091"]
    end

    subgraph COLAB["Google Colab GPU VM (Zero-Persistence /content + /dev/shm)"]
        ORCH["remote/server.py (FastAPI 127.0.0.1:8091)<br/>AgentLoop | DiagnoseAdvisor<br/>VRAMManager | Auto-Wiper"]
        BRAIN["CUDA llama-server (127.0.0.1:11434)<br/>omni-brain: Gemma 4 31B Heretic (i1-IQ4_XS / Q8_0)<br/>OpenAI Vision + Per-Request Thinking + Gemma 4 Sampling"]
        COMFY["ComfyUI Headless API (127.0.0.1:8188)<br/>Noct-Q V4 | Anime SDXL | Wan 2.2 I2V/T2V/Animate<br/>SAM2/ViTPose | MMAudio | Dynamic LoRAs"]
        TOOLS["Colab Isolated Tools (/dev/shm/omni_* ONLY)<br/>ffmpeg_tools | python_sandbox (No-Net)<br/>hf_hub_tools (.safetensors/.gguf/.onnx ONLY)"]
    end

    subgraph VAULT["5 TB Google Drive (Offline Vault ONLY)"]
        GD["/MyDrive/OmniAI_Model_Vault/<br/>L4 + Max Quants + LoRAs + SHA-256 Manifest<br/>Mounted ONLY on `backup` or HF 404 fallback"]
    end

    PS --> BRIDGE
    CFG --> BRIDGE
    UI <-->|"HTTP / SSE (:8090)"| BRIDGE
    BRIDGE <-->|"Clean plain-text snippets ONLY"| SEARCH
    BRIDGE <-->|"Encrypted SSH"| SSH <--> ORCH
    ORCH <--> BRAIN
    ORCH <--> COMFY
    ORCH <--> TOOLS
    VAULT -.->|"Explicit `backup` or transient HF 404 only"| COLAB
```

---

## 2. Complete Repository Map (Auto-Synced)

<!-- AUTO:REPO_MAP:START -->
| File | Role |
| :--- | :--- |
| `omni.ps1` | Windows PowerShell one-line launcher (`start`, `open`, `meter`, `backup`, `refresh`, `stop`, `docs`). |
| `AGENTS.md` | Workspace operational rules, zero-burn guardrails, Upgrade Brief handling & mandatory doc-sync policy. |
| `README.md` | Quick-start guide, feature overview, and links to Architecture, Changelog & Owner's Manual. |
| `config/agent_tools.yaml` | Agent max step budget, sandbox caps, weight safety allowlist, and Tier 0/1/2 tool policies. |
| `config/loras.yaml` | Declarative registry of built-in and UI-saved `.safetensors` LoRAs. |
| `config/models.yaml` | Declarative registry of L4 & Max base models, alternate Brains, sampling params & ComfyUI custom nodes. |
| `config/presets.yaml` | Fast/Balanced/Max presets, style boosters, 16px-aligned aspect ratios, CU pricing & idle defaults. |
| `config/prompts/pe_i2i_system.txt` | Official Qwen-Image 2.1 edit prompt-enhancer system prompt (from pottokao PE); drives the Gemma vision edit rewrite. |
| `config/prompts/pe_studio_addendum.txt` | Studio rules appended to both PE prompts (never refuse, honour user constraints, adults only, JSON-only output). |
| `config/prompts/pe_t2i_system.txt` | Official Qwen-Image 2.1 T2I prompt-enhancer system prompt (from informedviewz PE); drives the Gemma T2I rewrite. |
| `workflows/anime_sdxl_t2i.json` | ComfyUI API template: Uncensored Illustrious/Pony Anime SDXL (`save_metadata: false`). |
| `workflows/mmaudio_mux.json` | ComfyUI API template: MMAudio Large 44k v2 Synced Video Audio (`save_metadata: false`). |
| `workflows/noctq_edit.json` | ComfyUI API template: Noct-Q V4 Multi-Reference Image Edit (official Qwen-Image 2.1 edit graph) (`save_metadata: false`). |
| `workflows/noctq_t2i.json` | ComfyUI API template: Noct-Q V4 Uncensored Text-to-Image (official Qwen-Image 2.1 graph) (`save_metadata: false`). |
| `workflows/wan22_char_replace.json` | ComfyUI API template: Wan 2.2 Animate Automated Character Replacement (`save_metadata: false`). |
| `workflows/wan22_i2v.json` | ComfyUI API template: Wan 2.2 14B High/Low Image-to-Video (`save_metadata: false`). |
| `workflows/wan22_restyle.json` | ComfyUI API template: Wan 2.2 Pose-Locked Video Restyle (`save_metadata: false`). |
| `workflows/wan22_t2v.json` | ComfyUI API template: Wan 2.2 14B Native Text-to-Video (Max Mode) (`save_metadata: false`). |
| `host/__init__.py` | Local host control plane, privacy bridge, and Drive Vault engine for Omni-AI Studio. |
| `host/bridge_server.py` | host/bridge_server.py — Local Host Privacy Bridge, Telemetry Poller & Idle Watchdog. |
| `host/config_loader.py` | host/config_loader.py — Declarative YAML & Workflow Config Loader for Omni-AI Studio. |
| `host/local_search.py` | host/local_search.py — Privacy-First Local-Host-Only Web Search & Text Reader. |
| `host/run_omni_studio.py` | host/run_omni_studio.py — Standalone WSL2 Lifecycle CLI for Omni-AI Studio. |
| `host/vault_backup.py` | host/vault_backup.py — 5 TB Google Drive Dual-Quant Offline Vault Mirror Engine. |
| `remote/__init__.py` | Remote Colab orchestrator, VRAM state machine, agentic loop, and sandboxed tools. |
| `remote/agent_loop.py` | remote/agent_loop.py — Bounded Multi-Step Plan-Act-Observe Agent with Tiered Trust. |
| `remote/char_replace_auto.py` | remote/char_replace_auto.py — Automated 4-Stage Zero-Click Video Character Replacement. |
| `remote/comfy_runner.py` | remote/comfy_runner.py — Config-Driven ComfyUI Workflow Hydrator & Executor. |
| `remote/diagnose_advisor.py` | remote/diagnose_advisor.py — Vision-LLM Self-Diagnosis & Upgrade Advisor ("Diagnose / Fix"). |
| `remote/model_downloader.py` | remote/model_downloader.py — Config-Driven HF-First Downloader, Lazy Custom Nodes & Drive Vault 404 Fallback. |
| `remote/prompt_enhancer.py` | Gemma-brain Prompt Enhancer: official Qwen PE prompts, JSON parsing, refusal retry, graceful fallback to the raw prompt. |
| `remote/server.py` | remote/server.py — Zero-Persistence FastAPI + SSE Orchestrator (Colab :8091). |
| `remote/tools/__init__.py` | Colab-side isolated utility tools (FFmpeg, no-network Python sandbox, safe HF Hub installer). |
| `remote/tools/ffmpeg_tools.py` | remote/tools/ffmpeg_tools.py — Safe Parameterized FFmpeg & FFprobe Media Helpers. |
| `remote/tools/hf_hub_tools.py` | remote/tools/hf_hub_tools.py — Safe On-Demand Hugging Face Hub Search & Ephemeral Installer. |
| `remote/tools/python_sandbox.py` | remote/tools/python_sandbox.py — Network-Isolated Python Execution Sandbox (Colab VM). |
| `remote/vram_manager.py` | remote/vram_manager.py — GPU Tier Auto-Detection, CUDA `llama-server` Lifecycle & VRAM State Machine. |
| `ui/app.js` | Client-side IndexedDB history, AbortController mid-stream Stop, safe DOM Markdown renderer, live CU balance & telemetry popover, and Diagnose modal. |
| `ui/index.html` | Gemini-style dark workspace with customizable `<select>` model picker, anchored session popover, floating pill composer, and `closedby="any"` dialogs. |
| `ui/styles.css` | Zero-build Gemini Web dark stylesheet (`#131314`/`#1e1f20`), `base-select`, anchor positioning, `field-sizing: content` & `@starting-style` top-layer transitions. |
| `docs/ARCHITECTURE.md` | Deep-dive system architecture & developer guide with auto-synced live tables. |
| `docs/build_manual.py` | docs/build_manual.py — Self-Maintaining Architecture Sync & PDF Owner's Manual Builder. |
| `docs/CHANGELOG.md` | Decision-aware build & configuration changelog recording what changed, why, and affected files. |
| `docs/Omni-AI-Owners-Manual.pdf` | Generated illustrated PDF Owner's Manual (`python docs/build_manual.py`). |
| `tests/__init__.py` | Automated zero-CU local verification suite for Omni-AI Studio. |
| `tests/test_agent_and_diagnose.py` | Tests for the bounded multi-step AgentLoop, Tiered Approvals, DiagnoseAdvisor, and CharReplace. |
| `tests/test_configs_and_workflows.py` | Tests for YAML configuration registries, workflow hydration, dynamic LoRA wiring & atomic config saving. |
| `tests/test_docs_sync.py` | Tests that catch undocumented project files, stale ARCHITECTURE.md auto-sections, and malformed CHANGELOG.md. |
| `tests/test_host_bridge_and_search.py` | Tests for Host Bridge telemetry CU/$ interpolation, Idle Watchdog, Split-Host Local Search, and Manual PDF. |
| `tests/test_prompt_enhancer_and_edit.py` | Zero-CU tests for the prompt enhancer, official Qwen-Image 2.1 graphs, chat memory seeding and edit-reference handling. |
| `tests/test_vram_and_security.py` | Tests for VRAMManager (L4 vs A100), No-Network Python Sandbox, HF Weight Allowlist, and FFmpeg Path Guard. |
<!-- AUTO:REPO_MAP:END -->

---

## 3. End-to-End Runtime & Data-Flow Walkthroughs

### 3.1 UI-First Boot, Direct CUDA `llama-server`, Background ComfyUI & Dual-Port SSH Tunnel
1. **PowerShell Entry (`omni.ps1`):** Converts the Windows workspace path to a space-safe WSL2 `/mnt/...` path, forwards `HF_TOKEN` via `WSLENV` (if set on Windows), and invokes `host/run_omni_studio.py` inside `Ubuntu-24.04` via a login `bash` wrapper so WSL2 `~/.profile` and `~/.cache/huggingface/token` are available in-memory without writing secrets to Colab disk.
2. **Pre-Flight Zero-CU Validation:** `run_omni_studio.py` runs `ConfigLoader.load_bundle()` locally before calling `colab`, catching any YAML typo, unsafe weight extension, or unaligned resolution before spending a single Compute Unit.
3. **GPU Provisioning Policy:** Checks `colab usage` for existing active assignments (aborting unless `--reuse` or `--stop-existing` is passed). Calls `colab new -s omni-studio --gpu L4` by default and retries up to 12 times if L4 capacity is busy (**never silently downgrades to T4**). Passing `--gpu A100` adds `--high-mem`.
4. **In-Memory Bundle & UI-First Boot:** `_package_remote_bundle()` builds an in-memory `.tar.gz` containing `remote/`, `config/`, `workflows/`, and `host/config_loader.py` (explicitly **excluding** `host/local_search.py`), embeds it inside a single `colab exec -f --timeout 1800` bootstrap script (with 3x WebSocket-drop retry), and forwards `HF_TOKEN` solely via `--env`.
   - **Prebuilt CUDA `llama-server` (No Ollama / No `zstd` / Zero Duplicate Copy):** In parallel with lightweight Python deps, downloads the latest prebuilt Ubuntu x64 CUDA `llama-server` archive from `ggml-org/llama.cpp` releases into `/content/llama_bin`. Downloads the selected Brain `.gguf` (`brain_gemma4_heretic` `i1-IQ4_XS` on L4 or `Q8_0` on A100) + Vision `--mmproj` directly in place into `/content/llama_models/` via `HF_XET_HIGH_PERFORMANCE=1` & `HF_HUB_ENABLE_HF_TRANSFER=1` (wiping `/root/.cache/huggingface` immediately with zero 17.5 GB staging copy/re-hash). Saves `llama_runtime.json` and launches `llama-server` bound strictly to `127.0.0.1:11434` (`--no-webui --jinja --flash-attn on --ctx-size 16384` or `65536` on A100, `-ctk q8_0 -ctv q8_0`, `-ngl 99`, `--alias omni-brain`, `--temp 1.0 --top-p 0.95 --top-k 64`, stdout/stderr -> `/dev/null`).
   - **Immediate FastAPI & Tunnel (`OMNI_AUTO_BOOT_BG=1`):** Starts `uvicorn remote.server:app` strictly on `127.0.0.1:8091` as soon as `llama-server` is launched so the SSH tunnel and local Studio UI (`http://127.0.0.1:8090`) come online immediately without blocking on Brain warmup or image downloads.
   - **Async Brain Warmup (`start_background_brain_warmup`):** Polls `http://127.0.0.1:11434/health` in the background and runs a minimal 4-token warmup (`enable_thinking: false`, `reasoning_budget: 0`), automatically falling back from `q8_0` to `q4_0` KV cache on L4 if VRAM is tight.
   - **Background ComfyUI + `boot_image` (`start_background_image_boot`):** Clones ComfyUI and installs **only `boot` custom nodes** (`ComfyUI-VideoHelperSuite`, `ComfyUI-KJNodes`) while filtering `torch`/`torchvision`/`torchaudio`/`xformers` from pip requirements; downloads `boot_image` (`Noct-Q V4` + Heretic CLIP + Qwen-Image 2.1 VAE) while updating live `image_ready` / `image_boot` progress in `GET /api/status` (rendered in the UI header pill); starts headless ComfyUI on `127.0.0.1:8188` with `/dev/shm/omni_*`, `--disable-metadata`, `--dont-print-server`, and `--preview-method none`. If an image tool is triggered early, it cleanly waits on `_image_ready_event`.
   - **Deferred `video` & `audio` Custom Nodes:** `ComfyUI-segment-anything-2`, `ComfyUI-WanAnimatePreprocess`, and `ComfyUI-MMAudio` are skipped at boot and installed lazily on first video/audio use or when **Pre-Fetch Video** (`--prefetch-video` / `POST /api/prefetch/video`) runs, restarting ComfyUI cleanly to register them.
5. **Encrypted Dual-Port SSH Tunnel:** Launches an auto-reconnecting `ssh -N` supervisor using `-o ProxyCommand="/home/asus/.local/bin/colab ssh -s omni-studio --proxy-mode --force"` forwarding both primary `127.0.0.1:8091` and backup `127.0.0.1:8092` to Colab `:8091`. If WSL2 localhost forwarding ever stalls, `.\omni.ps1 refresh` rotates to ports `8093`/`8094` without restarting the GPU.

### 3.2 Local Privacy Bridge (`host/bridge_server.py`) & Split-Host Search (`host/local_search.py`)
- Serves the vanilla frontend (`ui/`) on `http://127.0.0.1:8090` and proxies `/api/*` over loopback (`ProxyHandler({})` prevents corporate/system `HTTP_PROXY` interception).
- **Live CU/$ Telemetry (`TelemetryTracker`):** Background daemon thread polls `/home/asus/.local/bin/colab usage` every 15s and interpolates per-second CU & USD burn (`1 CU = $0.0999`) between polls.
- **Idle Auto-Shutdown (`IdleWatchdog`):** Resets on every user chat, approval, SSE token, or keepalive. Surfaces `warning_active: true` at 5 minutes remaining (triggering the browser countdown modal) and runs clean shutdown (`cmd_stop`) if idle expires.
- **Split-Host Web Search Relay (`SplitHostSearchRelay`):** When `POST /api/chat` streams a `host_tool_request` SSE event (`web_search` or `read_webpage_text`), `bridge_server.py` checks the user's `Web Search` toggle (Off by default). If Off, it immediately returns `blocked: true` (`HTTP 403` on direct calls). If On, it executes `host/local_search.py` strictly on your Windows/WSL2 host (keyless DuckDuckGo HTML search or stateless zero-cookie text sanitizer stripping `<script>`, `<style>`, `<iframe>`, forms, trackers, and `utm_*`/`fbclid`/`gclid` query params) and POSTs **only clean plain-text snippets** to Colab's `POST /api/tool_result/{call_id}`.
- **Atomic Config Saver:** `POST /api/host/config/save-asset` validates `.safetensors`/`.gguf`/`.onnx`, creates a timestamped backup inside `config/.backups/`, atomically rewrites `config/loras.yaml` or `config/models.yaml`, and hot-syncs the remote bundle via `POST /api/config/reload`.

### 3.3 Hardware-Aware VRAM State Machine (`remote/vram_manager.py`)
- **L4 (`<= 32 GB` VRAM):** Enforces strict mutual exclusion across `LLM_HOT <-> IMAGE_HOT <-> VIDEO_HOT`. Calling `acquire_image()` or `acquire_video()` cleanly terminates `llama-server` to release 100% of VRAM; calling `acquire_brain()` posts `{"unload_models": true, "free_memory": true}` to ComfyUI `/free` and restarts `llama-server` in place from Colab's ~50 GB host RAM page cache (~2–5s reload, with automatic `q8_0 -> q4_0` KV-cache fallback if VRAM is tight).
- **A100 (`>= 60 GB` VRAM — Studio Mode):** Automatically sets `quant_tier = "max"` (`65536` context) and keeps `llama-server` + ComfyUI Image simultaneously resident in **`BRAIN_AND_IMAGE_HOT`** for zero-swap Chat <-> Image turnaround. Only stops `llama-server` and frees Image when entering `VIDEO_HOT`.

### 3.4 Bounded Multi-Step Agent Loop, Per-Request Thinking & Tiered Approvals (`remote/agent_loop.py`)
- Runs a bounded **Plan -> Act -> Observe** loop (`max_steps: 6`, cancellable mid-turn) powered by direct CUDA `llama-server` OpenAI-compatible `/v1/chat/completions` JSON actions (`{"action": "tool_call", ...}`, `{"action": "chat", ...}`, or `{"action": "final", ...}`).
- **Per-Request Thinking Control (`remote/server.py`):** Internal fast JSON tool-routing steps pass `chat_template_kwargs.enable_thinking = false` and `reasoning_budget = 0` for snappy routing latency, while user-facing Chat turns (`mode == "Chat"` or pure chat in `Auto`) and Vision `Diagnose / Fix` keep full Thinking enabled (`enable_thinking = true`, `reasoning_budget = -1`) and surface `reasoning_content` via `thinking` SSE events.
- **Tiered Trust Enforcement (`AgentPolicyManager` + `PendingCallGate`):**
  - **Tier 0 (`tier_0`):** Auto-executes immediately with a live `stage` pill.
  - **Tier 1 (`tier_1`):** Pauses on first use per session, emitting `tool_approval_required` (`call_id`, `tool`, `tier`, `execution_target`, `args`). The UI posts `approve_once`, `always_allow_session`, or `cancel` to `POST /api/approve/{call_id}` to unblock the `threading.Event` gate. Chained media generations beyond step 1 automatically escalate from `tier_0` to `tier_1` (`tier_if_chained`).
  - **Tier 2 (`tier_2`):** Always pauses—`always_allow_session` is explicitly refused for Tier-2 actions (`install_hf_asset`, `diagnose_expensive_rerender`, `save_config_asset`).
- **Lean LLM Observations:** Large base64 `media` blobs are streamed straight to the browser as `media` SSE events and replaced with a compact `media_delivered` metadata summary before appending to Gemma's scratchpad.

### 3.5 Declarative ComfyUI Hydration & Dynamic LoRA Injection (`remote/comfy_runner.py`)
- Loads JSON prompt graphs from `workflows/*.json`, resolves active filenames for the current `quant_tier` (`l4` or `max`) from `config/models.yaml` and `config/loras.yaml`, and aligns every width/height to multiples of 16.
- Substitutes typed `{{PLACEHOLDER}}` tokens recursively and verifies zero unresolved tokens remain.
- Dynamically splices user-selected or session-installed `.safetensors` LoRAs as sequential `LoraLoaderModelOnly` nodes along the model wire declared in `_omni_meta.lora_hook`.
- Enforces `_omni_meta.save_metadata == false` and `VHS_VideoCombine.inputs.save_metadata == false`, then strips `_omni_meta` right before submitting to `POST http://127.0.0.1:8188/prompt`.

### 3.6 Automated 4-Stage Video Character Replacement (`remote/char_replace_auto.py`)
1. **Stage 1 (Detect):** Extracts Frame 0 into `/dev/shm/omni_tmp` via FFmpeg and runs `yolov10m.onnx` + `vitpose-l-wholebody.onnx` (`onnxruntime`).
2. **Stage 2 (Target Lock):** If 1 person is found, auto-locks immediately. If 2+ people are found, draws numbered `[1]`, `[2]`, ... bounding boxes in memory and asks Gemma 4 31B Vision which ID matches the user's prompt (`target_id` vs. `keep_ids`).
3. **Stage 3 (SAM2 Coordinates):** Converts `target_id` keypoints into `coordinates_positive` and `keep_ids` + background corners into `coordinates_negative`, injecting both into `workflows/wan22_char_replace.json`.
4. **Stage 4 (Chunked Animate & Audio):** Splits clips > 5s into sequential 77-frame chunks (`continue_motion=True` after chunk 0), renders with Relight + optional Distill LoRAs, stitches chunks via `ffmpeg_concat`, and preserves original audio (or flags MMAudio v2 if silent and Audio On).

### 3.7 Diagnose / Fix Vision Advisor (`remote/diagnose_advisor.py`)
- Collects the image (or an FFmpeg 2x2 contact sheet extracted in `/dev/shm` for video), user prompt, workflow parameters, and the volatile in-memory `SanitizedLogBuffer` (which redacts base64 blobs and `hf_*` tokens).
- Prompts Gemma 4 31B Vision for structured JSON (`root_cause`, `category`, `severity`, `affected_files`, `immediate_fixes`, `suggested_hf_query`, `recommended_permanent_fix`), optionally runs Tier-0 `search_hf_assets` for verified `.safetensors` LoRAs, and formats a copy-pasteable **Upgrade Brief for Antigravity** citing `c:\Users\ASUS\Documents\Omni-Ai-Studio`.

### 3.8 No-Network Python Sandbox & 5 TB Offline Drive Vault
- **`remote/tools/python_sandbox.py`:** Launches agent-written code in an isolated `python -I` subprocess whose bootstrap wrapper replaces `socket.socket`, `create_connection`, `create_server`, `getaddrinfo`, and `gethostbyname` with `PermissionError`, strips all `*_PROXY` and `HF_TOKEN` env vars, sets Linux `RLIMIT_AS` (`2048 MB`), and enforces a `60s` timeout inside `/dev/shm/omni_tmp`.
- **`host/vault_backup.py` & `remote/model_downloader.py`:** Drive stays unmounted during normal runs. `.\omni.ps1 backup` boots a low-cost CPU `--high-mem` Colab runtime, mounts `/content/drive` via `colab drivemount`, mirrors all deduplicated `l4` + `max` + LoRA weights one file at a time (hashing SHA-256 on fast `/tmp`, copying to `/MyDrive/OmniAI_Model_Vault/`, checkpointing `vault_manifest.json` after every file, and immediately wiping `/tmp` + `/root/.cache/huggingface`), stops the VM, and verifies `Active assignments: 0`. If Hugging Face ever returns HTTP 404 during a live session, `ModelDownloader` transiently mounts Drive, verifies the SHA-256 digest, copies into `/content/ComfyUI/`, and unmounts immediately.

---

## 4. Model, LoRA, Preset & Agent Tool Registries (Auto-Synced)

### 4.1 Base Models (`config/models.yaml`)

<!-- AUTO:MODELS_TABLE:START -->
| Model ID | Display Name | Timing | L4 Quant & Size | Max / A100 Quant & Size | Notes / Sampling |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `brain_gemma4_heretic` | Gemma 4 31B Heretic (imatrix Vision + Thinking) | `boot` | `gemma-4-31B-it-heretic.i1-IQ4_XS.gguf, mmproj-gemma-4-31B-it-Q8_0.gguf` (17.55 GB) | `gemma-4-31B-it-heretic.Q8_0.gguf, mmproj-gemma-4-31B-it-BF16.gguf` (33.8 GB) | temp=1.0, top_p=0.95, top_k=64; UGI 65.69, NatInt 36.53, 10/10 Willingness, KL 0.0434 (coder3101/gemma-4-31B-it-heretic) |
| `brain_gemma4_31b_lower_refusal` | Gemma 4 31B Uncensored Heretic (Lower Refusal) | `lazy` | `gemma-4-31B-it-uncensored-heretic.IQ4_XS.gguf, gemma-4-31B-it-uncensored-heretic.mmproj-Q8_0.gguf` (17.66 GB) | `gemma-4-31B-it-uncensored-heretic.Q8_0.gguf, gemma-4-31B-it-uncensored-heretic.mmproj-f16.gguf` (33.83 GB) | temp=1.0, top_p=0.95, top_k=64; UGI 64.99, NatInt 36.41, 10/10 Willingness, 10/100 extreme refusals (llmfan46/gemma-4-31B-it-uncensored-heretic) |
| `brain_qwen4_35b_a3b_a100` | Qwen4 35B-A3B Heretic MoE (A100 High-Speed Studio) | `lazy` | `Qwen4-35B-A3B-heretic-uncensored.IQ4_XS.gguf, Qwen4-35B-A3B-heretic-uncensored.mmproj-Q8_0.gguf` (32.32 GB) | `Qwen4-35B-A3B-heretic-uncensored.Q4_K_M.gguf, Qwen4-35B-A3B-heretic-uncensored.mmproj-f16.gguf` (37.48 GB) | temp=0.7, top_p=0.9, top_k=40; 3B active MoE, Vision + Thinking, direct CUDA llama-server GGUF (A100 80 GB recommended) |
| `image_noctq_v4` | Noct-Q V4 Uncensored (Qwen-Image 2.1) | `boot` | `NoctQ_V4_int8_convrot.safetensors, qwen3vl_8b_int8_convrot_heretic.safetensors, qwen_image_2.1_vae_bf16.safetensors` (16.15 GB) | `NoctQ_V4_int8_convrot.safetensors, qwen3vl_8b_int8_convrot_heretic.safetensors, qwen_image_2.1_vae_bf16.safetensors` (16.15 GB) | comfyui |
| `image_anime_sdxl` | Uncensored Illustrious/Pony SDXL | `lazy` | `Illustrious-XL-v0.1.safetensors` (6.46 GB) | `Illustrious-XL-v0.1.safetensors` (6.46 GB) | comfyui |
| `video_wan22_core` | Wan 2.2 Shared Video Core (UMT5 + VAE + CLIP-H) | `lazy_prefetch` | `umt5_xxl_fp8_e4m3fn_scaled.safetensors, wan_2.1_vae.safetensors, clip_vision_h.safetensors` (7.77 GB) | `umt5_xxl_fp16.safetensors, wan_2.1_vae.safetensors, clip_vision_h.safetensors` (12.0 GB) | comfyui |
| `video_wan22_i2v` | Wan 2.2 14B Image-to-Video (High + Low Noise) | `lazy_prefetch` | `wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors, wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors` (26.62 GB) | `wan2.2_i2v_high_noise_14B_fp16.safetensors, wan2.2_i2v_low_noise_14B_fp16.safetensors` (54.0 GB) | comfyui |
| `video_wan22_t2v` | Wan 2.2 14B Native Text-to-Video (Max Mode) | `lazy` | `wan2.2_t2v_high_noise_14B_fp8_scaled.safetensors, wan2.2_t2v_low_noise_14B_fp8_scaled.safetensors` (26.62 GB) | `wan2.2_t2v_high_noise_14B_fp16.safetensors, wan2.2_t2v_low_noise_14B_fp16.safetensors` (54.0 GB) | comfyui |
| `video_wan22_animate` | Wan 2.2 Animate 14B + YOLOv10 + ViTPose + SAM2 | `lazy_prefetch` | `wan2.2_animate_14B_int8_convrot.safetensors, yolov10m.onnx, vitpose-l-wholebody.onnx` (18.45 GB) | `wan2.2_animate_14B_bf16.safetensors, yolov10m.onnx, vitpose-l-wholebody.onnx` (28.3 GB) | comfyui |
| `audio_mmaudio_v2` | MMAudio Large 44k v2 (Synced Video Audio) | `lazy_prefetch` | `mmaudio_large_44k_v2_fp16.safetensors, mmaudio_synchformer_fp16.safetensors, mmaudio_vae_44k_fp16.safetensors, apple_DFN5B-CLIP-ViT-H-14-384_fp16.safetensors` (3.51 GB) | `mmaudio_large_44k_v2_fp16.safetensors, mmaudio_synchformer_fp16.safetensors, mmaudio_vae_44k_fp16.safetensors, apple_DFN5B-CLIP-ViT-H-14-384_fp16.safetensors` (3.51 GB) | comfyui |
<!-- AUTO:MODELS_TABLE:END -->

### 4.2 LoRA Registry (`config/loras.yaml`)

<!-- AUTO:LORAS_TABLE:START -->
| LoRA ID | Name | Compatible Pipelines | Strength | Auto-Apply | Repo / File |
| :--- | :--- | :--- | ---: | :--- | :--- |
| `wan22_i2v_lightx2v_high` | Wan 2.2 I2V LightX2V 4-Step (High Noise) | `wan22_i2v` | 1.0 | Yes | `Comfy-Org/Wan_2.2_ComfyUI_Repackaged` / `wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors` |
| `wan22_i2v_lightx2v_low` | Wan 2.2 I2V LightX2V 4-Step (Low Noise) | `wan22_i2v` | 1.0 | Yes | `Comfy-Org/Wan_2.2_ComfyUI_Repackaged` / `wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors` |
| `wan22_t2v_lightx2v_high` | Wan 2.2 T2V LightX2V 4-Step (High Noise) | `wan22_t2v` | 1.0 | Yes | `Comfy-Org/Wan_2.2_ComfyUI_Repackaged` / `wan2.2_t2v_lightx2v_4steps_lora_v1.1_high_noise.safetensors` |
| `wan22_t2v_lightx2v_low` | Wan 2.2 T2V LightX2V 4-Step (Low Noise) | `wan22_t2v` | 1.0 | Yes | `Comfy-Org/Wan_2.2_ComfyUI_Repackaged` / `wan2.2_t2v_lightx2v_4steps_lora_v1.1_low_noise.safetensors` |
| `wan22_animate_distill` | Wan 2.2 Animate 480p Step Distill | `wan22_animate` | 1.0 | Yes | `Comfy-Org/Wan-Animate-2` / `lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors` |
| `wan22_animate_relight` | Wan 2.2 Animate Relight LoRA (BF16) | `wan22_animate` | 0.85 | Yes | `Comfy-Org/Wan_2.2_ComfyUI_Repackaged` / `wan2.2_animate_14B_relight_lora_bf16.safetensors` |
<!-- AUTO:LORAS_TABLE:END -->

### 4.3 Quality Presets & 16px-Aligned Aspect Ratios (`config/presets.yaml`)

<!-- AUTO:PRESETS_TABLE:START -->
| Preset | Image Steps / Vision QA | Anime Steps / CFG | Video Resolution / Steps / Mode | MMAudio |
| :--- | :--- | :--- | :--- | :--- |
| **Fast** | 18 steps / QA Off | 20 steps / CFG 5.5 | 640x480 / 4 steps / Hero-Frame I2V | Off |
| **Balanced** | 25 steps / QA On | 28 steps / CFG 6.0 | 832x480 / 6 steps / Hero-Frame I2V | On |
| **Max** | 32 steps / QA On | 36 steps / CFG 6.5 | 1280x720 / 12 steps / Native T2V | On |

**16px-Aligned Aspect Ratios:** `1:1` (img 1328x1328, vid 640x640), `16:9` (img 1664x928, vid 832x480), `9:16` (img 928x1664, vid 480x832), `2:3` (img 1024x1536, vid 512x768), `3:2` (img 1536x1024, vid 768x512), `3:4` (img 1152x1536, vid 576x768), `4:3` (img 1536x1152, vid 768x576)
<!-- AUTO:PRESETS_TABLE:END -->

### 4.4 Agentic Tool Policy & Trust Tiers (`config/agent_tools.yaml`)

<!-- AUTO:TOOLS_TABLE:START -->
| Tool | Tier | Execution Target | Toggle Gate | Description |
| :--- | :--- | :--- | :--- | :--- |
| `spatial_prompt_architect` | `tier_0` | `colab_gpu` | None | Expands concise natural prompts into spatially grounded prompts without altering user intent. |
| `vision_qa_inspect` | `tier_0` | `colab_gpu` | None | Inspects generated images or video contact sheets with Gemma 4 31B Vision for defects. |
| `ffprobe_inspect` | `tier_0` | `colab_no_net` | None | Reads media resolution, duration, FPS, and audio streams strictly inside /dev/shm. |
| `gpu_telemetry_read` | `tier_0` | `colab_no_net` | None | Reads read-only GPU VRAM and RAM telemetry. |
| `search_hf_assets` | `tier_0` | `colab_gpu` | None | Searches Hugging Face Hub metadata for safe .safetensors/.gguf/.onnx LoRAs or models. |
| `diagnose_analyze` | `tier_0` | `colab_gpu` | None | Read-only Vision-LLM diagnosis of an image, video, or failed turn. |
| `generate_image` | `tier_0` (chained: `tier_1`) | `colab_gpu` | None | Generates an image with Noct-Q V4 (Gemma-refined prompt via the official Qwen-Image 2.1 PE) or Anime SDXL. |
| `edit_image` | `tier_0` (chained: `tier_1`) | `colab_gpu` | None | Edits attached (or previous-chat) reference images with Noct-Q V4 Edit; Gemma vision rewrites the instruction first. |
| `generate_video` | `tier_0` (chained: `tier_1`) | `colab_gpu` | None | Generates I2V, T2V, Restyle, or Character Replacement video via Wan 2.2. |
| `add_audio` | `tier_0` (chained: `tier_1`) | `colab_gpu` | None | Generates and muxes synced audio onto a video using MMAudio v2. |
| `run_python` | `tier_1` | `colab_no_net` | None | Executes network-isolated Python code strictly inside /dev/shm/omni_* (Pillow, NumPy, OpenCV). |
| `ffmpeg_process` | `tier_1` | `colab_no_net` | None | Runs parameterized FFmpeg operations (trim, cut, concat, resize, speed, contact sheet, audio mux) in /dev/shm. |
| `web_search` | `tier_1` | `local_host` | `web_search` | Runs keyless DuckDuckGo search strictly on your local PC/WSL2 bridge and sends clean text snippets only. |
| `read_webpage_text` | `tier_1` | `local_host` | `web_search` | Fetches a URL strictly on your local PC/WSL2 bridge, strips HTML/JS/trackers, and returns plain text. |
| `install_hf_asset` | `tier_2` | `colab_gpu` | None | Downloads an approved .safetensors/.gguf/.onnx LoRA or model from Hugging Face into the live ephemeral session. |
| `diagnose_expensive_rerender` | `tier_2` | `colab_gpu` | None | Runs a multi-pass or Max-tier video re-render recommended by Diagnose / Fix. |
| `save_config_asset` | `tier_2` | `local_host` | None | Permanently appends a tested LoRA or model into local config/loras.yaml or config/models.yaml (with backup). |
<!-- AUTO:TOOLS_TABLE:END -->

---

## 5. HTTP & SSE API Contract Reference (Auto-Synced)

<!-- AUTO:API_ENDPOINTS:START -->
| Method | Endpoint | Host Layer | Purpose |
| :--- | :--- | :--- | :--- |
| `GET` | `/api/host/telemetry` | Local Host (`host/bridge_server.py`) | Merged live CU/$ burn ticker, idle countdown & remote Colab GPU/VRAM status. |
| `GET` | `/api/host/config` | Local Host (`host/bridge_server.py`) | Validated `models`, `loras`, `presets`, `agent_tools`, and `web_search_enabled`. |
| `POST` | `/api/host/idle` | Local Host (`host/bridge_server.py`) | Updates idle auto-shutdown timeout (`15 / 30 / 60 / 0` min). |
| `POST` | `/api/host/keepalive` | Local Host (`host/bridge_server.py`) | Resets idle watchdog timer from the 5-minute warning dialog. |
| `POST` | `/api/host/web-search` | Local Host (`host/bridge_server.py`) | Toggles Local-PC-Only web search permission (`Off` by default). |
| `POST` | `/api/host/local-search` | Local Host (`host/bridge_server.py`) | Executes sanitized local DuckDuckGo search or text reader (`403` when Off). |
| `POST` | `/api/host/config/save-asset` | Local Host (`host/bridge_server.py`) | Atomically saves a tested `.safetensors` LoRA/model into YAML (with backup) & hot-reloads Colab. |
| `POST` | `/api/host/stop` | Local Host (`host/bridge_server.py`) | Triggers clean remote wipe + Colab GPU shutdown (`Active assignments: 0`). |
| `GET` | `/api/status` | Colab VM (`remote/server.py`) | Returns GPU VRAM, active engine state, `image_ready`/`image_boot` & `brain_boot` progress, prefetch progress, custom nodes, privacy audit & Tier-1 permissions. |
| `POST` | `/api/chat` | Colab VM (`remote/server.py`) | SSE stream executing bounded multi-step `AgentLoop` (`stage`, `thinking`, `tool_approval_required`, `host_tool_request`, `media`, `token`, `done`). |
| `POST` | `/api/chat/cancel/{turn_id}` | Colab VM (`remote/server.py`) | Sets `active_cancel_events[turn_id]`, aborts any in-flight `llama-server` call, and interrupts active ComfyUI renders (`POST /interrupt`). |
| `POST` | `/api/approve/{call_id}` | Colab VM (`remote/server.py`) | Resolves paused Tier-1/Tier-2 approval gate (`approve_once` | `always_allow_session` | `cancel`). |
| `POST` | `/api/tool_result/{call_id}` | Colab VM (`remote/server.py`) | Receives sanitized plain-text search results relayed from `host/bridge_server.py`. |
| `POST` | `/api/diagnose` | Colab VM (`remote/server.py`) | Runs Gemma 4 31B Vision inspection (with full Thinking enabled) on an image/video/error and builds an Antigravity Upgrade Brief. |
| `POST` | `/api/diagnose/apply` | Colab VM (`remote/server.py`) | Applies an immediate fix or Tier-2 confirmed ephemeral HF LoRA install. |
| `POST` | `/api/prefetch/video` | Colab VM (`remote/server.py`) | Installs deferred `video`/`audio` custom nodes (restarting ComfyUI if added) & pre-fetches Wan 2.2 Core + I2V + Animate + MMAudio. |
| `POST` | `/api/config/reload` | Colab VM (`remote/server.py`) | Hot-reloads pushed YAML configs & workflow templates inside ephemeral `/content/omni_remote`. |
| `POST` | `/api/permissions/reset` | Colab VM (`remote/server.py`) | Revokes one or all session Tier-1 'Always Allow' grants. |
| `POST` | `/api/wipe` | Colab VM (`remote/server.py`) | Stops `llama-server` & flushes ComfyUI VRAM, wipes `/dev/shm/omni_*`, `/dev/shm/llama_tmp`, HF cache, and volatile log ring buffer. |
<!-- AUTO:API_ENDPOINTS:END -->

### SSE Event Types (`POST /api/chat`)

| Event `type` | Emitted By | Purpose |
| :--- | :--- | :--- |
| `stage` | `AgentLoop` | Live status pill text (`Planning step 1/6...`, `Running generate_image...`) |
| `thinking` | `AgentLoop` | Collapsible Gemma 4 reasoning trace |
| `tool_approval_required` | `AgentLoop` | Pauses turn for Tier 1 (`Approve Once` / `Always Allow` / `Cancel`) or Tier 2 (`Approve Once` / `Cancel`) |
| `host_tool_request` | `AgentLoop` -> `bridge_server.py` | Delegates `web_search` / `read_webpage_text` strictly to local Windows/WSL2 host |
| `tool_result` | `AgentLoop` | Compact tool completion summary (with base64 blobs stripped) |
| `media` | `AgentLoop` | Streamed PNG/MP4 payload (`kind`, `mime`, `workflow`, `filename`, `bytes`, `data_b64`, `params`) |
| `token` | `AgentLoop` | Final assistant response text |
| `meta` | `AgentLoop` | Step count, budget status, and full `tool_trace` |
| `error` | `remote/server.py` | Structured turn error triggering the UI's **Diagnose / Fix** error card |
| `done` | `AgentLoop` | Clean end-of-turn signal |

---

## 6. Recent Architectural Decisions & Changelog (Auto-Synced)

<!-- AUTO:CHANGELOG_RECENT:START -->
- **2026-12-13 — Chat Memory, Gemma Prompt Enhancer (official Qwen PE), Real Image Edit & Official Qwen-Image 2.1 Graphs** — - The Studio had no conversational memory (every turn was stateless), edits could not use uploaded images, and image quality was generic because the graphs used the wrong text-encode path, cfg 1.0, low resolutions, and the raw one-line prompt with no PE. This restores the standalone ComfyUI behaviour (PE-driven polished prompts, official edit graph) while letting the smarter Gemma brain do the enhancing with per-message Refine/Thinking control.
- **2026-12-13 — Live Thinking & Token Streaming, Honest Stage Labels, Faster Routing & CUDA `LD_LIBRARY_PATH` Fix** — - Plain-text prompts previously appeared stuck on `"Planning step 1/6..."` for the entire turn because `llama-server` was missing `libcuda.so.1` / `cudart` in `LD_LIBRARY_PATH` (silently running on CPU) and because responses were non-streamed (`stream=False`) with the thinking box collapsed by default. Streaming both reasoning and answer tokens on GPU with honest stage labels gives immediate Gemini-style visual feedback.
- **2026-12-13 — Gemini Web UI Redesign, Mid-Stream Stop Cancellation & Live CU Balance Popover** — - Gives the Studio a calm, uncluttered Gemini Web workflow while adding true mid-stream cancellation (preventing wasted GPU time on aborted turns), instant visibility of remaining Colab CU/dollar balance, and accessible, progressive-enhancement native HTML/CSS controls aligned with Modern Web Guidance.
- **2026-12-13 — Direct CUDA `llama-server`, Per-Request Thinking Control, UI-First Boot & Deferred Custom Nodes** — - Cuts time-to-UI dramatically by removing Ollama install/re-hash overhead, shifting Noct-Q V4 + ComfyUI startup to the background, and deferring heavy video/audio node clones until needed—while preserving all zero-persistence, Split-Host privacy, Drive Vault path compatibility, and config-driven YAML invariants. - Disabling Thinking on internal JSON tool-routing steps eliminates multi-second chain-of-thought overhead before tool execution while keeping full reasoning quality for user-facing Chat and Vision `Diagnose / Fix`.
- **2026-12-13 — Fix UI "Stop GPU" & Idle Auto-Shutdown Race Condition** — - Caught during a live L4 session: previously `handle_clean_shutdown()` ran inside a daemon thread (`daemon=True`), so `httpd.shutdown()` let the main thread exit Python before `cmd_stop()` finished calling `colab stop -s omni-studio`. Running `cmd_stop()` synchronously on the main thread guarantees Colab GPU termination and `Active assignments: 0` verification always complete.
<!-- AUTO:CHANGELOG_RECENT:END -->
