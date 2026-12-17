# Omni-AI Studio — Architecture & Configuration Changelog

This log tracks every architectural milestone, model/config upgrade, and live-verified fix in `c:\Users\ASUS\Documents\Omni-Ai-Studio`, capturing **what changed**, **why it was implemented**, and **which files were affected**.

> **Maintenance Rule:** Future sessions MUST add an entry here whenever architecture, configs, workflows, or runtime behavior change, then run `python docs/build_manual.py` (or `.\omni.ps1 docs`) to sync `docs/ARCHITECTURE.md` and `docs/Omni-AI-Owners-Manual.pdf`.

---

## 2026-12-13 — Chat Memory, Gemma Prompt Enhancer (official Qwen PE), Real Image Edit & Official Qwen-Image 2.1 Graphs

- **What changed:**
  - **Chat memory:** `ui/app.js` now sends `history` (text-only replay of the open chat, incl. short `[Generated image — final prompt: …]` notes), `context_image` (last generated/uploaded image), `last_final_prompt`, and the new `pe_refine` / `pe_thinking` toggles with each `/api/chat`. `AgentLoop._history_messages()` seeds the scratchpad (bounded by `agent_limits.history_max_messages/history_max_chars`); the router and Chat prompts are told they can see earlier turns. Chat-mode follow-ups can see the previous image.
  - **Prompt enhancer:** new `remote/prompt_enhancer.py` runs the *official* Qwen-Image 2.1 PE system prompts (downloaded into `config/prompts/pe_t2i_system.txt` from informedviewz, `pe_i2i_system.txt` from pottokao, plus `pe_studio_addendum.txt`) on the resident Gemma 4 brain (vision-enabled for edits, optional thinking). Output JSON (`rewritten_prompt`, `wh_ratio`, `ratio_follow`) is parsed; refusals retry once with thinking off, then fall back to the user's raw prompt. `wh_ratio` picks the aspect when the UI aspect is `Auto`. The router now only passes the user's intent; the enhancer does the expansion. Anime SDXL skips it (tag prompts).
  - **Image edit actually works:** attachments (or the chat's previous image) are staged into `/dev/shm/omni_in` as ComfyUI `LoadImage` inputs (up to 3 refs, deleted after the run). Previously `edit_image` never uploaded anything and always loaded a non-existent `input_ref_1.png`. The same staging now feeds Wan I2V start frame / restyle keyframe / character ref.
  - **Workflows rebuilt to the official Qwen-Image 2.1 graph** (`workflows/noctq_t2i.json`, `noctq_edit.json`): `TextEncodeQwenImage21` (+negative, reference latents, `resolution`) → `QwenImage21Cache` → `KSampler`, matching the proven `batch_edit_folder.py` graph. Removed `CLIPTextEncode`, `ModelSamplingAuraFlow` shift, and the img2img `VAEEncode` + `denoise 0.78` edit path. LoRA hook now splices before the cache node. Empty optional `LoadImage` slots are pruned in `remote/comfy_runner.py`.
  - **Presets:** T2I `cfg` 1.0 → 3.0 (Noct-Q V4; at cfg 1.0 the negative prompt was ignored), new per-preset `edit` section (cfg 1.0, steps, `resolution` 1024/1536/1792), Noct-Q negative prompt for `Auto`, native Qwen-Image 2.1 sizes (~1.6–2 MP; e.g. 2:3 = 1024×1536 instead of 832×1248), new `3:4` / `4:3` ratios, `styles.*.pe_direction`, and a `prompt_enhancer` block (refine/thinking defaults, temperature, token caps).
  - UI: `Refine: On/Off` and `Think: On/Off` composer toggles; media cards show a collapsible refined prompt / instruction.
- **Why it was implemented:**
  - The Studio had no conversational memory (every turn was stateless), edits could not use uploaded images, and image quality was generic because the graphs used the wrong text-encode path, cfg 1.0, low resolutions, and the raw one-line prompt with no PE. This restores the standalone ComfyUI behaviour (PE-driven polished prompts, official edit graph) while letting the smarter Gemma brain do the enhancing with per-message Refine/Thinking control.
- **Affected files:**
  - `remote/prompt_enhancer.py`, `remote/server.py`, `remote/agent_loop.py`, `remote/comfy_runner.py`, `workflows/noctq_t2i.json`, `workflows/noctq_edit.json`, `config/presets.yaml`, `config/agent_tools.yaml`, `config/prompts/*.txt`, `ui/app.js`, `ui/index.html`, `docs/build_manual.py`, `docs/CHANGELOG.md`, `docs/ARCHITECTURE.md`, `docs/Omni-AI-Owners-Manual.pdf`, `tests/test_prompt_enhancer_and_edit.py`, `tests/test_configs_and_workflows.py`

---

## 2026-12-13 — Live Thinking & Token Streaming, Honest Stage Labels, Faster Routing & CUDA `LD_LIBRARY_PATH` Fix

- **What changed:**
  - Added `build_llama_library_path()` in `remote/vram_manager.py` (shared with `host/run_omni_studio.py`) to include companion `cudart-*` subdirectories under `/content/llama_bin` and Colab's `/usr/lib64-nvidia` (`libcuda.so.1`) in `LD_LIBRARY_PATH`, fixing silent CPU fallback (`Available devices: (none)`) so `llama-server` reliably offloads to `NVIDIA L4` (`19.88 GB` VRAM, `q8_0` KV cache). Also ensured `--rebootstrap` terminates any prior `uvicorn remote.server:app` before starting the updated orchestrator.
  - Switched `remote/server.py` (`_default_chat_stream`, `_stream_chat`, `call_llama_chat(..., on_delta=...)`, `_call_direct_chat_with_thinking`) to `stream: true` on `/v1/chat/completions`, relaying live `thinking_delta`, `stage`, and `token` SSE events through `AgentLoop._run_planner()` with an `InlineThinkingSplitter` fallback if raw `<|channel>thought` / `<think>` tags ever appear in `content`.
  - Replaced misleading `"Planning step 1/6..."` labels on plain chat in `remote/agent_loop.py` with honest stage transitions (`Routing...` -> `Thinking...` -> `Answering...`, showing `Step N/6 · Running <tool>...` only once a tool actually executes).
  - Capped the fast JSON routing call via `agent_limits.router_max_tokens: 256` in `config/agent_tools.yaml` and added early stream abort (`_ROUTE_CHAT_PREFIX`) so pure-chat routing finishes in <1s.
  - Updated `ui/app.js` and `ui/styles.css` so the thinking `<details>` panel opens live (`Thinking...`) with a scrollable body and smooth `::details-content` animation while reasoning streams in, then auto-collapses to `Show thinking` once the first answer token arrives.
- **Why it was implemented:**
  - Plain-text prompts previously appeared stuck on `"Planning step 1/6..."` for the entire turn because `llama-server` was missing `libcuda.so.1` / `cudart` in `LD_LIBRARY_PATH` (silently running on CPU) and because responses were non-streamed (`stream=False`) with the thinking box collapsed by default. Streaming both reasoning and answer tokens on GPU with honest stage labels gives immediate Gemini-style visual feedback.
- **Affected files:**
  - `remote/vram_manager.py`, `remote/server.py`, `remote/agent_loop.py`, `host/run_omni_studio.py`, `config/agent_tools.yaml`, `ui/app.js`, `ui/styles.css`, `docs/CHANGELOG.md`, `docs/ARCHITECTURE.md`, `docs/Omni-AI-Owners-Manual.pdf`, `tests/test_agent_and_diagnose.py`, `tests/test_vram_and_security.py`

---

## 2026-12-13 — Gemini Web UI Redesign, Mid-Stream Stop Cancellation & Live CU Balance Popover

- **What changed:**
  - Added `POST /api/chat/cancel/{turn_id}` and `cancel_turn()` in `remote/server.py`, tracking active `turn_id` cancel events, in-flight `http.client.HTTPConnection` handles to `llama-server`, and active ComfyUI render turns so clicking Stop immediately aborts in-flight LLM generation and calls ComfyUI `POST http://127.0.0.1:8188/interrupt`.
  - Exposed `active_brain` metadata (ID, display name, quant tag, KV cache, context size) in `GET /api/status` and `balance_usd` alongside `balance_cu` in `host/bridge_server.py` (`TelemetryTracker.snapshot()`).
  - Redesigned `ui/index.html`, `ui/styles.css`, and `ui/app.js` in Gemini Web's calm dark aesthetic (`#131314` canvas, `#1e1f20` collapsible sidebar & floating rounded-pill composer, `#282a2c` hover surfaces, centered `780px` reading column):
    - Morphing circular Send / Stop (`■`) button wired with `AbortController` + `POST /api/chat/cancel/{turn_id}`, preserving partial streamed text in IndexedDB.
    - Top-right live available CU balance & dollar pill (`132.99 CU · $13.29 left`) triggering an anchored **Session & GPU Popover** (`popover="auto"`, `@supports (position-area: block-end)` + `position-try-fallbacks`, and non-anchor fallback) housing VRAM telemetry, multimodal stack readiness, Video Pre-Fetch, Idle Auto-Shutdown, Privacy & Trust audit, and Wipe RAM.
    - Prominent top-left customizable native `<select>` Model & Pipeline dropdown (`appearance: base-select` + `<selectedcontent>` with accessible fallback text) displaying the active Brain, quant/status badge, image pipeline switcher (`Noct-Q V4` vs `Anime SDXL`), and Video/Audio readiness (`Wan 2.2`, `MMAudio`).
    - Floating composer using `field-sizing: content` (with `@supports not` CSS Grid mirror fallback), IME-safe Enter (`!e.isComposing && e.keyCode !== 229`), inline `+` attachment/media popover, safe DOM-based Markdown renderer (headings, lists, blockquotes, inline code, links, fenced code blocks with one-click Copy — zero `innerHTML`), and `@starting-style` + `transition-behavior: allow-discrete` top-layer animations with `closedby="any"` light-dismiss and cross-browser fallbacks.
- **Why it was implemented:**
  - Gives the Studio a calm, uncluttered Gemini Web workflow while adding true mid-stream cancellation (preventing wasted GPU time on aborted turns), instant visibility of remaining Colab CU/dollar balance, and accessible, progressive-enhancement native HTML/CSS controls aligned with Modern Web Guidance.
- **Affected files:**
  - `remote/server.py`, `host/bridge_server.py`, `ui/index.html`, `ui/styles.css`, `ui/app.js`, `docs/CHANGELOG.md`, `docs/ARCHITECTURE.md`, `docs/build_manual.py`, `docs/Omni-AI-Owners-Manual.pdf`, `tests/test_agent_and_diagnose.py`, `tests/test_host_bridge_and_search.py`

---

## 2026-12-13 — Direct CUDA `llama-server`, Per-Request Thinking Control, UI-First Boot & Deferred Custom Nodes

- **What changed:**
  - Replaced Ollama with prebuilt direct CUDA `llama-server` (`llama.cpp`) across `host/run_omni_studio.py`, `remote/vram_manager.py`, `remote/server.py`, `remote/model_downloader.py`, and `config/models.yaml` (`engine: "llama_server"`, `model_alias: "omni-brain"`). Eliminated `apt-get zstd`, Ollama installation, and the `17.5 GB` `ollama create` duplicate copy/re-hash by loading the selected Brain `.gguf` + `--mmproj` directly in place with `--host 127.0.0.1 --port 11434 --no-webui --jinja --flash-attn on --ctx-size 16384` (`65536` on A100), `-ctk q8_0 -ctv q8_0` (with automatic `q4_0` L4 fallback), and sampling flags (`--temp`, `--top-p`, `--top-k`) from `config/models.yaml`, redirecting stdout/stderr to `/dev/null`.
  - Hardened `ggml-org/llama.cpp` prebuilt CUDA binary discovery (live-verified on L4): resolves latest `bNNNNN` build tags via GitHub HTML `expanded_assets` (immune to unauthenticated GitHub API rate limits and skipping `v1.1.1`-style `nightly-tag.txt` releases), compares full CUDA `(major, minor)` against `nvidia-smi` so CUDA 13.0 drivers pick compatible `cuda-12.8` + matching `cudart`, and clears cached `remote.*`/`host.*` modules on `--rebootstrap`.
  - Updated `remote/server.py` and `remote/vram_manager.py` to call `http://127.0.0.1:11434/v1/chat/completions` (OpenAI-compatible Vision `image_url` + Thinking format) and manage clean `llama-server` stop/start VRAM handoffs on L4 while keeping `llama-server` + ComfyUI Image simultaneously resident (`BRAIN_AND_IMAGE_HOT`) on A100 80 GB.
  - Added per-request Thinking control in `remote/server.py` (`build_chat_completion_payload`): disables thinking (`chat_template_kwargs.enable_thinking: false`, `reasoning_budget: 0`) on internal fast JSON tool-routing steps while preserving full Thinking (`enable_thinking: true`, `reasoning_budget: -1`) for Chat responses and `Diagnose / Fix`.
  - Implemented UI-First boot: FastAPI (`:8091`), the encrypted SSH tunnel, and local Studio UI (`http://127.0.0.1:8090`) launch as soon as the Brain is downloaded and starting up, while Brain warmup, `boot` custom nodes, `boot_image` (`Noct-Q V4` + Heretic CLIP + VAE), and headless ComfyUI initialize asynchronously in the background. Exposed live `image_ready` / `image_boot` progress in `GET /api/status` and a live `Image` status pill in `ui/`, with early image tool calls cleanly waiting for readiness.
  - Deferred `video` and `audio` ComfyUI custom nodes (`ComfyUI-segment-anything-2`, `ComfyUI-WanAnimatePreprocess`, `ComfyUI-MMAudio`) so boot installs only `boot` nodes (`ComfyUI-KJNodes`, `ComfyUI-VideoHelperSuite`); `video` and `audio` nodes install lazily on first video/audio use or when **Pre-Fetch Video** (`--prefetch-video`) is triggered, restarting ComfyUI cleanly to register them.
- **Why it was implemented:**
  - Cuts time-to-UI dramatically by removing Ollama install/re-hash overhead, shifting Noct-Q V4 + ComfyUI startup to the background, and deferring heavy video/audio node clones until needed—while preserving all zero-persistence, Split-Host privacy, Drive Vault path compatibility, and config-driven YAML invariants.
  - Disabling Thinking on internal JSON tool-routing steps eliminates multi-second chain-of-thought overhead before tool execution while keeping full reasoning quality for user-facing Chat and Vision `Diagnose / Fix`.
- **Affected files:**
  - `config/models.yaml`, `host/run_omni_studio.py`, `remote/vram_manager.py`, `remote/server.py`, `remote/model_downloader.py`, `remote/diagnose_advisor.py`, `ui/index.html`, `ui/styles.css`, `ui/app.js`, `docs/CHANGELOG.md`, `docs/ARCHITECTURE.md`, `docs/build_manual.py`, `docs/Omni-AI-Owners-Manual.pdf`, `README.md`, `tests/test_configs_and_workflows.py`, `tests/test_vram_and_security.py`, `tests/test_agent_and_diagnose.py`

---

## 2026-12-13 — Fix UI "Stop GPU" & Idle Auto-Shutdown Race Condition

- **What changed:**
  - Refactored `handle_clean_shutdown()` in `host/run_omni_studio.py` so triggering shutdown via the UI **Stop GPU** button (`POST /api/host/stop`) or the idle watchdog sets a flag, stops `httpd.serve_forever()`, and executes `cmd_stop()` synchronously on the main thread inside `finally:`.
- **Why it was implemented:**
  - Caught during a live L4 session: previously `handle_clean_shutdown()` ran inside a daemon thread (`daemon=True`), so `httpd.shutdown()` let the main thread exit Python before `cmd_stop()` finished calling `colab stop -s omni-studio`. Running `cmd_stop()` synchronously on the main thread guarantees Colab GPU termination and `Active assignments: 0` verification always complete.
- **Affected files:**
  - `host/run_omni_studio.py`, `docs/CHANGELOG.md`, `docs/ARCHITECTURE.md`, `docs/Omni-AI-Owners-Manual.pdf`

---

## 2026-12-13 — Brain Imatrix L4 Upgrade, Alternate Brains & Self-Maintaining Docs

- **What changed:**
  - Upgraded default `brain_gemma4_heretic` on `l4` from static `Q4_K_M` (`18.7 GB`) to imatrix `mradermacher/gemma-4-31B-it-heretic-i1-GGUF` (`gemma-4-31B-it-heretic.i1-IQ4_XS.gguf`, `16.7 GB`), while keeping `Q8_0` (`32.6 GB`) + `mmproj-gemma-4-31B-it-BF16.gguf` on `max` (A100 80 GB).
  - Added two optional lazy-loaded alternate Brains (`brain_gemma4_31b_lower_refusal` and `brain_qwen4_35b_a3b_a100`) and a `--brain <model_id>` launch flag.
  - Updated the `omni-brain` Modelfile builder to apply Google's recommended Gemma 4 sampling parameters (`temperature 1.0`, `top_p 0.95`, `top_k 64`), run a neutral boot warmup, and automatically fall back from `OLLAMA_KV_CACHE_TYPE=q8_0` to `q4_0` if L4 detects CPU layer spill or VRAM pressure.
  - Created `docs/ARCHITECTURE.md`, `docs/CHANGELOG.md`, auto-sync markers in `docs/build_manual.py`, mandatory doc-sync rules in `AGENTS.md`, and drift-detection tests in `tests/test_docs_sync.py`.
- **Why it was implemented:**
  - UGI Leaderboard (`51bodila/all-uncensored-ai`) and `hf.tst.eu` quant benchmarks show `coder3101/gemma-4-31B-it-heretic` leads overall uncensored Vision + Thinking (`UGI 65.69`, `NatInt 36.53`, `10/10 Willingness`), and the imatrix `i1-IQ4_XS` quant raises quality (`85` vs `83`) while freeing `2.0 GB` of L4 VRAM for `mmproj Q8_0` + 16K multi-step tool/Vision QA context.
  - Self-maintaining docs + CI-style drift tests guarantee `ARCHITECTURE.md` and `Omni-AI-Owners-Manual.pdf` never fall behind YAML or code changes.
- **Affected files:**
  - `config/models.yaml`, `host/config_loader.py`, `host/run_omni_studio.py`, `docs/ARCHITECTURE.md`, `docs/CHANGELOG.md`, `docs/build_manual.py`, `docs/Omni-AI-Owners-Manual.pdf`, `AGENTS.md`, `README.md`, `tests/test_configs_and_workflows.py`, `tests/test_docs_sync.py`

---

## 2026-12-13 — Live L4 Smoke Test & Drive Vault Hardening Fixes

- **What changed:**
  - Aligned `host/run_omni_studio.py` and `host/vault_backup.py` to exact installed `google-colab-cli` subcommands (`colab new`, `colab exec -f --env`, `colab drivemount`, and `ssh -o ProxyCommand="colab ssh --proxy-mode --force"`).
  - Embedded the 49 KB remote bundle directly inside the single bootstrap script with automatic WebSocket handshake retry, added `apt-get install -y -qq zstd pciutils curl` prior to Ollama install, enabled `HF_XET_HIGH_PERFORMANCE=1`, and filtered `torch`/`torchvision`/`torchaudio` out of ComfyUI/custom-node pip installs.
  - Corrected 4 verified Hugging Face filenames (`ggml-org/gemma-4-31B-it-GGUF` `mmproj` and `wan2.2_t2v_lightx2v_4steps_lora_v1.1_*`).
  - Stripped large base64 `media` payloads from LLM tool scratchpad observations in `remote/agent_loop.py` and raised cold-load Ollama timeout to `300s` in `remote/server.py`.
  - Auto-detected Windows Chrome via `BROWSER` in `host/vault_backup.py` so `colab drivemount` opens OAuth consent cleanly from WSL2, and added `~/.cache/huggingface/token` in-memory lookup.
- **Why it was implemented:**
  - Discovered during live NVIDIA L4 end-to-end testing and Google Drive Vault mirroring: eliminating the separate `colab upload` kernel handshake stopped transient WebSocket disconnects; installing `zstd` unblocked Ollama on minimal Colab containers; stripping base64 blobs prevented Gemma 4 31B from re-invoking `generate_image` when observing a 1.25 MB PNG result.
- **Affected files:**
  - `host/run_omni_studio.py`, `host/vault_backup.py`, `omni.ps1`, `config/models.yaml`, `config/loras.yaml`, `remote/agent_loop.py`, `remote/server.py`

---

## 2026-12-13 — Loopback Proxy Hardening & Initial Standalone Build

- **What changed:**
  - Built standalone **Omni-AI Studio** inside `c:\Users\ASUS\Documents\Omni-Ai-Studio` with declarative YAML configs (`config/*.yaml`), 8 ComfyUI API templates (`workflows/*.json`), local host privacy bridge (`host/bridge_server.py`, `host/local_search.py`), zero-persistence Colab orchestrator (`remote/server.py`, `remote/vram_manager.py`, `remote/agent_loop.py`, `remote/diagnose_advisor.py`, `remote/comfy_runner.py`, `remote/char_replace_auto.py`, `remote/tools/*`), vanilla Gemini-style UI (`ui/*`), PowerShell launcher (`omni.ps1`), illustrated PDF manual generator (`docs/build_manual.py`), and zero-CU test suite (`tests/*`).
  - Hardened all local loopback HTTP clients (`127.0.0.1`) with `urllib.request.ProxyHandler({})`.
- **Why it was implemented:**
  - Enforces the strict Split-Host Privacy Boundary (Colab VM never performs general web browsing or mounts Drive during normal runs; all media I/O stays in volatile `/dev/shm/omni_*`; only `.safetensors`, `.gguf`, and `.onnx` weights are permitted).
  - Explicit `ProxyHandler({})` prevents system or corporate `HTTP_PROXY` environment variables from hijacking local bridge <-> SSH tunnel traffic.
- **Affected files:**
  - `config/*.yaml`, `workflows/*.json`, `host/*.py`, `remote/*.py`, `remote/tools/*.py`, `ui/*`, `docs/build_manual.py`, `omni.ps1`, `AGENTS.md`, `README.md`, `tests/*.py`
