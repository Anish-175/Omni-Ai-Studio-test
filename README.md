# Omni-AI Studio (Standalone Config-Driven Agentic Edition)

A private, zero-persistence, uncensored multimodal AI studio running on Google Colab GPUs behind an encrypted local SSH tunnel, controlled through a Gemini-style web workspace at `http://127.0.0.1:8090`.

## Highlights
- **Direct CUDA `llama-server` Brain & UI-First Boot (`config/models.yaml`):**
  - **Default (`brain_gemma4_heretic`):** Loads `coder3101/gemma-4-31B-it-heretic` via imatrix `i1-IQ4_XS` (`16.7 GB`, Quality 85) + `--mmproj Q8_0` directly in place on CUDA `llama-server` (`--flash-attn on --jinja -ctk q8_0 -ctv q8_0` with automatic L4 `q4_0` fallback, `16384` ctx on L4 / `65536` ctx + `Q8_0` on A100), with per-request Thinking disabled on internal JSON tool-routing steps and full Thinking kept on for Chat and `Diagnose / Fix`.
  - **UI-First Startup:** Opens `http://127.0.0.1:8090` as soon as the Brain is downloaded and launching, while Brain warmup and `Noct-Q V4` + ComfyUI (`boot` nodes only) load asynchronously in the background with a live header status pill; `video`/`audio` custom nodes install lazily on first use or during Pre-Fetch Video.
  - **Optional Lazy Alternate Brains (`--brain <id>`):** `brain_gemma4_31b_lower_refusal` (`llmfan46/gemma-4-31B-it-uncensored-heretic`) and `brain_qwen4_35b_a3b_a100` (`Qwen4-35B-A3B` 3B-active MoE for high-speed A100 Studio Mode).
- **Full Multimodal ComfyUI Stack:** Noct-Q V4 Uncensored Image Gen & Multi-Ref Edit, Lazy Anime SDXL, Wan 2.2 14B Video (I2V, Native T2V, Restyle, and Automated 4-Stage Character Replacement), and MMAudio Large 44k v2.
- **Config-Driven Architecture:** Edit `config/models.yaml`, `config/loras.yaml`, `config/presets.yaml`, `config/agent_tools.yaml`, or `workflows/*.json` without rewriting Python.
- **Split-Host Privacy & Tiered Agentic Trust:** Outbound web search runs strictly on your Windows/WSL2 bridge (Off by default); Colab Python sandbox actively blocks outbound network sockets; Tier 0 / Tier 1 / Tier 2 confirmation gates protect every tool call.
- **Diagnose / Fix Vision Advisor:** Inspect any image, video, or failed turn with Gemma 4 31B Vision, apply immediate fixes or ephemeral `.safetensors` HF LoRAs (with one-click **Save to config/loras.yaml**), and copy an **Upgrade Brief** straight into Antigravity.
- **5 TB Google Drive Offline Vault:** Zero Drive mount during normal runs; explicit resumable `.\omni.ps1 backup` mirrors both L4 and Max quants + saved LoRAs with SHA-256 verification.

## Quick Start

```powershell
cd C:\Users\ASUS\Documents\Omni-Ai-Studio

# 1. Start L4 Studio (+ optional silent background video pre-fetch)
.\omni.ps1 start --prefetch-video

# Optional: switch to an alternate Brain from config/models.yaml
# .\omni.ps1 start --brain brain_gemma4_31b_lower_refusal
# .\omni.ps1 start --gpu A100 --brain brain_qwen4_35b_a3b_a100

# 2. Open the Gemini-style Studio UI in Chrome
.\omni.ps1 open

# 3. Always stop cleanly when finished (verifies Active assignments: 0)
.\omni.ps1 stop
```

## Documentation & Verification
- **Deep-Dive Architecture & API Guide:** [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) (auto-synced from live configs and source files).
- **Decision-Aware Changelog:** [docs/CHANGELOG.md](docs/CHANGELOG.md) (records what changed, why, and affected files).
- **Illustrated PDF Owner's Manual:** Run `.\omni.ps1 docs` (syncs `docs/ARCHITECTURE.md` and rebuilds/opens [docs/Omni-AI-Owners-Manual.pdf](docs/Omni-AI-Owners-Manual.pdf)).
- **Zero-CU Automated Test Suite (including doc-drift detection):**
  ```powershell
  python -m unittest discover -s tests -v
  ```
