#!/usr/bin/env python3
r"""
docs/build_manual.py — Self-Maintaining Architecture Sync & PDF Owner's Manual Builder.

When invoked via `python docs/build_manual.py` or `.\omni.ps1 docs`:
  1. Auto-syncs live generated sections inside `docs/ARCHITECTURE.md` between
     `<!-- AUTO:<NAME>:START -->` and `<!-- AUTO:<NAME>:END -->` markers
     (preserving all hand-written architecture prose intact):
       - REPO_MAP         : Complete file map across config/, workflows/, host/,
                            remote/, remote/tools/, ui/, docs/, tests/, omni.ps1
       - MODELS_TABLE     : Live L4 & Max/A100 quant table from config/models.yaml
       - LORAS_TABLE      : Live LoRA table from config/loras.yaml
       - PRESETS_TABLE    : Live Fast/Balanced/Max presets & aspect ratios
       - TOOLS_TABLE      : Live Tier 0/1/2 agent tool policy table
       - API_ENDPOINTS    : Live /api/host/* and /api/* endpoints extracted from code
       - CHANGELOG_RECENT : Latest architectural decisions from docs/CHANGELOG.md
  2. Builds `docs/Omni-AI-Owners-Manual.pdf` (plus HTML companion) via local
     headless Chrome/Edge with a zero-dependency pure-Python PDF 1.4 fallback.
"""

from __future__ import annotations

import ast
import html as _html
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from host.config_loader import ConfigLoader  # noqa: E402


OUTPUT_PDF = PROJECT_ROOT / "docs" / "Omni-AI-Owners-Manual.pdf"
ARCHITECTURE_MD = PROJECT_ROOT / "docs" / "ARCHITECTURE.md"
CHANGELOG_MD = PROJECT_ROOT / "docs" / "CHANGELOG.md"

TRACKED_DIRS = (
    "config",
    "workflows",
    "host",
    "remote",
    "ui",
    "docs",
    "tests",
)
TRACKED_ROOT_FILES = ("omni.ps1", "AGENTS.md", "README.md")

CURATED_FILE_NOTES: dict[str, str] = {
    "omni.ps1": "Windows PowerShell one-line launcher (`start`, `open`, `meter`, `backup`, `refresh`, `stop`, `docs`).",
    "AGENTS.md": "Workspace operational rules, zero-burn guardrails, Upgrade Brief handling & mandatory doc-sync policy.",
    "README.md": "Quick-start guide, feature overview, and links to Architecture, Changelog & Owner's Manual.",
    "config/models.yaml": "Declarative registry of L4 & Max base models, alternate Brains, sampling params & ComfyUI custom nodes.",
    "config/loras.yaml": "Declarative registry of built-in and UI-saved `.safetensors` LoRAs.",
    "config/presets.yaml": "Fast/Balanced/Max presets, style boosters, 16px-aligned aspect ratios, CU pricing & idle defaults.",
    "config/agent_tools.yaml": "Agent max step budget, sandbox caps, weight safety allowlist, and Tier 0/1/2 tool policies.",
    "config/prompts/pe_t2i_system.txt": "Official Qwen-Image 2.1 T2I prompt-enhancer system prompt (from informedviewz PE); drives the Gemma T2I rewrite.",
    "config/prompts/pe_i2i_system.txt": "Official Qwen-Image 2.1 edit prompt-enhancer system prompt (from pottokao PE); drives the Gemma vision edit rewrite.",
    "config/prompts/pe_studio_addendum.txt": "Studio rules appended to both PE prompts (never refuse, honour user constraints, adults only, JSON-only output).",
    "remote/prompt_enhancer.py": "Gemma-brain Prompt Enhancer: official Qwen PE prompts, JSON parsing, refusal retry, graceful fallback to the raw prompt.",
    "tests/test_prompt_enhancer_and_edit.py": "Zero-CU tests for the prompt enhancer, official Qwen-Image 2.1 graphs, chat memory seeding and edit-reference handling.",
    "ui/index.html": "Gemini-style dark workspace with customizable `<select>` model picker, anchored session popover, floating pill composer, and `closedby=\"any\"` dialogs.",
    "ui/styles.css": "Zero-build Gemini Web dark stylesheet (`#131314`/`#1e1f20`), `base-select`, anchor positioning, `field-sizing: content` & `@starting-style` top-layer transitions.",
    "ui/app.js": "Client-side IndexedDB history, AbortController mid-stream Stop, safe DOM Markdown renderer, live CU balance & telemetry popover, and Diagnose modal.",
    "docs/ARCHITECTURE.md": "Deep-dive system architecture & developer guide with auto-synced live tables.",
    "docs/CHANGELOG.md": "Decision-aware build & configuration changelog recording what changed, why, and affected files.",
    "docs/Omni-AI-Owners-Manual.pdf": "Generated illustrated PDF Owner's Manual (`python docs/build_manual.py`).",
    "docs/Omni-AI-Owners-Manual.html": "HTML + inline SVG companion source generated alongside the PDF Owner's Manual.",
}


def discover_project_files(project_root: Path = PROJECT_ROOT) -> list[str]:
    """Return sorted POSIX-relative paths of all tracked code, config, workflow, UI, doc & test files."""
    found: list[str] = []
    for root_name in TRACKED_ROOT_FILES:
        if (project_root / root_name).is_file():
            found.append(root_name)

    for folder in TRACKED_DIRS:
        base = project_root / folder
        if not base.exists():
            continue
        for path in sorted(base.rglob("*")):
            if not path.is_file():
                continue
            if "__pycache__" in path.parts or ".backups" in path.parts:
                continue
            if path.suffix in (".pyc", ".pyo", ".tmp"):
                continue
            rel = path.relative_to(project_root).as_posix()
            if rel.endswith("Omni-AI-Owners-Manual.html"):
                continue
            found.append(rel)
    return found


def _summarize_file_role(project_root: Path, rel_path: str) -> str:
    if rel_path in CURATED_FILE_NOTES:
        return CURATED_FILE_NOTES[rel_path]
    full = project_root / rel_path
    if rel_path.startswith("workflows/") and rel_path.endswith(".json"):
        try:
            import json

            meta = json.loads(full.read_text(encoding="utf-8")).get("_omni_meta", {})
            if meta.get("name"):
                return f"ComfyUI API template: {meta['name']} (`save_metadata: false`)."
        except Exception:
            pass
        return "Declarative ComfyUI API workflow template."
    if rel_path.endswith(".py"):
        try:
            tree = ast.parse(full.read_text(encoding="utf-8"))
            doc = ast.get_docstring(tree)
            if doc:
                first_line = next((ln.strip() for ln in doc.splitlines() if ln.strip()), "")
                if first_line:
                    return first_line
        except Exception:
            pass
        return "Python module."
    return "Project asset."


def extract_api_endpoints(project_root: Path = PROJECT_ROOT) -> list[tuple[str, str, str, str]]:
    """Extract live HTTP/SSE endpoints from `host/bridge_server.py` and `remote/server.py`."""
    endpoints: list[tuple[str, str, str, str]] = []

    bridge_path = project_root / "host" / "bridge_server.py"
    if bridge_path.exists():
        text = bridge_path.read_text(encoding="utf-8")
        # Scan do_GET and do_POST path checks
        method = "GET"
        seen: set[tuple[str, str]] = set()
        for line in text.splitlines():
            if "def do_GET" in line:
                method = "GET"
            elif "def do_POST" in line:
                method = "POST"
            m = re.search(r'self\.path(?:\.startswith\(| == )["\'](/api/host/[^"\']+)["\']', line)
            if m:
                path = m.group(1)
                if (method, path) not in seen:
                    seen.add((method, path))
                    endpoints.append((method, path, "Local Host (`host/bridge_server.py`)", _describe_endpoint(path)))

    remote_path = project_root / "remote" / "server.py"
    if remote_path.exists():
        text = remote_path.read_text(encoding="utf-8")
        for m in re.finditer(r'@app\.(get|post)\(["\'](/api/[^"\']+)["\']\)', text):
            method = m.group(1).upper()
            path = m.group(2)
            endpoints.append((method, path, "Colab VM (`remote/server.py`)", _describe_endpoint(path)))

    return endpoints


def _describe_endpoint(path: str) -> str:
    descriptions = {
        "/api/host/telemetry": "Merged live CU/$ burn ticker, idle countdown & remote Colab GPU/VRAM status.",
        "/api/host/config": "Validated `models`, `loras`, `presets`, `agent_tools`, and `web_search_enabled`.",
        "/api/host/idle": "Updates idle auto-shutdown timeout (`15 / 30 / 60 / 0` min).",
        "/api/host/keepalive": "Resets idle watchdog timer from the 5-minute warning dialog.",
        "/api/host/web-search": "Toggles Local-PC-Only web search permission (`Off` by default).",
        "/api/host/local-search": "Executes sanitized local DuckDuckGo search or text reader (`403` when Off).",
        "/api/host/config/save-asset": "Atomically saves a tested `.safetensors` LoRA/model into YAML (with backup) & hot-reloads Colab.",
        "/api/host/stop": "Triggers clean remote wipe + Colab GPU shutdown (`Active assignments: 0`).",
        "/api/status": "Returns GPU VRAM, active engine state, `image_ready`/`image_boot` & `brain_boot` progress, prefetch progress, custom nodes, privacy audit & Tier-1 permissions.",
        "/api/chat": "SSE stream executing bounded multi-step `AgentLoop` (`stage`, `thinking`, `tool_approval_required`, `host_tool_request`, `media`, `token`, `done`).",
        "/api/chat/cancel/{turn_id}": "Sets `active_cancel_events[turn_id]`, aborts any in-flight `llama-server` call, and interrupts active ComfyUI renders (`POST /interrupt`).",
        "/api/approve/{call_id}": "Resolves paused Tier-1/Tier-2 approval gate (`approve_once` | `always_allow_session` | `cancel`).",
        "/api/tool_result/{call_id}": "Receives sanitized plain-text search results relayed from `host/bridge_server.py`.",
        "/api/diagnose": "Runs Gemma 4 31B Vision inspection (with full Thinking enabled) on an image/video/error and builds an Antigravity Upgrade Brief.",
        "/api/diagnose/apply": "Applies an immediate fix or Tier-2 confirmed ephemeral HF LoRA install.",
        "/api/prefetch/video": "Installs deferred `video`/`audio` custom nodes (restarting ComfyUI if added) & pre-fetches Wan 2.2 Core + I2V + Animate + MMAudio.",
        "/api/config/reload": "Hot-reloads pushed YAML configs & workflow templates inside ephemeral `/content/omni_remote`.",
        "/api/permissions/reset": "Revokes one or all session Tier-1 'Always Allow' grants.",
        "/api/wipe": "Stops `llama-server` & flushes ComfyUI VRAM, wipes `/dev/shm/omni_*`, `/dev/shm/llama_tmp`, HF cache, and volatile log ring buffer.",
    }
    return descriptions.get(path, "API endpoint.")


def parse_changelog_entries(changelog_path: Path = CHANGELOG_MD, limit: int = 5) -> list[dict[str, str]]:
    """Parse structured `## <heading>` entries from `docs/CHANGELOG.md`."""
    if not changelog_path.exists():
        return []
    text = changelog_path.read_text(encoding="utf-8")
    raw_sections = re.split(r"(?m)^## ", text)
    entries: list[dict[str, str]] = []
    for sec in raw_sections[1 : limit + 1]:
        lines = sec.strip().splitlines()
        if not lines:
            continue
        title = lines[0].strip()
        body = "\n".join(lines[1:]).strip()
        # Extract concise summary line under Why if present
        why_match = re.search(r"\*\*Why it was implemented:\*\*\s*(.+?)(?=\n-\s+\*\*|\Z)", body, flags=re.DOTALL)
        why_text = re.sub(r"\s+", " ", (why_match.group(1) if why_match else "")).strip()
        entries.append({"title": title, "body": body, "why": why_text})
    return entries


def build_architecture_auto_blocks(project_root: Path = PROJECT_ROOT) -> dict[str, str]:
    """Compute all auto-synced Markdown blocks for `docs/ARCHITECTURE.md`."""
    loader = ConfigLoader(project_root)
    bundle = loader.load_bundle()

    # 1. REPO_MAP
    repo_rows = ["| File | Role |", "| :--- | :--- |"]
    for rel in discover_project_files(project_root):
        role = _summarize_file_role(project_root, rel).replace("|", "\\|")
        repo_rows.append(f"| `{rel}` | {role} |")

    # 2. MODELS_TABLE
    model_rows = [
        "| Model ID | Display Name | Timing | L4 Quant & Size | Max / A100 Quant & Size | Notes / Sampling |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for mid, m in bundle["models"]["models"].items():
        l4_files = ", ".join(Path(s["repo_file"]).name for s in m["l4"])
        l4_gb = round(sum(float(s["size_gb"]) for s in m["l4"]), 2)
        max_files = ", ".join(Path(s["repo_file"]).name for s in m["max"])
        max_gb = round(sum(float(s["size_gb"]) for s in m["max"]), 2)
        notes_parts = []
        if m.get("sampling"):
            s = m["sampling"]
            notes_parts.append(f"temp={s.get('temperature')}, top_p={s.get('top_p')}, top_k={s.get('top_k')}")
        if m.get("ugi_notes"):
            notes_parts.append(str(m["ugi_notes"]))
        notes = "; ".join(notes_parts) or m.get("engine", "")
        model_rows.append(
            f"| `{mid}` | {m['display_name']} | `{m['load_timing']}` | `{l4_files}` ({l4_gb} GB) | `{max_files}` ({max_gb} GB) | {notes} |"
        )

    # 3. LORAS_TABLE
    lora_rows = [
        "| LoRA ID | Name | Compatible Pipelines | Strength | Auto-Apply | Repo / File |",
        "| :--- | :--- | :--- | ---: | :--- | :--- |",
    ]
    for lo in bundle["loras"]["loras"]:
        compat = ", ".join(f"`{c}`" for c in (lo.get("compatible_with") or []))
        lora_rows.append(
            f"| `{lo['id']}` | {lo['name']} | {compat} | {lo.get('default_strength', 1.0)} | "
            f"{'Yes' if lo.get('auto_apply') else 'Manual'} | `{lo['repo_id']}` / `{Path(lo['repo_file']).name}` |"
        )

    # 4. PRESETS_TABLE
    preset_rows = [
        "| Preset | Image Steps / Vision QA | Anime Steps / CFG | Video Resolution / Steps / Mode | MMAudio |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ]
    for pname in ("Fast", "Balanced", "Max"):
        p = bundle["presets"]["presets"][pname]
        preset_rows.append(
            f"| **{pname}** | {p['image']['steps']} steps / QA {'On' if p['image']['vision_qa'] else 'Off'} | "
            f"{p['anime']['steps']} steps / CFG {p['anime']['cfg']} | "
            f"{p['video']['width']}x{p['video']['height']} / {p['video']['i2v_steps']} steps / "
            f"{'Native T2V' if p['video']['t2v_native'] else 'Hero-Frame I2V'} | "
            f"{'On' if p['video']['mmaudio_default'] else 'Off'} |"
        )
    ratios = ", ".join(
        f"`{k}` (img {v['image'][0]}x{v['image'][1]}, vid {v['video'][0]}x{v['video'][1]})"
        for k, v in bundle["presets"]["aspect_ratios"].items()
    )
    preset_rows.append("")
    preset_rows.append(f"**16px-Aligned Aspect Ratios:** {ratios}")

    # 5. TOOLS_TABLE
    tool_rows = [
        "| Tool | Tier | Execution Target | Toggle Gate | Description |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ]
    for tname, tspec in bundle["agent_tools"]["tools"].items():
        tier_str = f"`{tspec['tier']}`"
        if tspec.get("tier_if_chained"):
            tier_str += f" (chained: `{tspec['tier_if_chained']}`)"
        tog = f"`{tspec['requires_toggle']}`" if tspec.get("requires_toggle") else "None"
        tool_rows.append(
            f"| `{tname}` | {tier_str} | `{tspec['execution_target']}` | {tog} | {tspec.get('description', '')} |"
        )

    # 6. API_ENDPOINTS
    api_rows = [
        "| Method | Endpoint | Host Layer | Purpose |",
        "| :--- | :--- | :--- | :--- |",
    ]
    for method, path, layer, desc in extract_api_endpoints(project_root):
        api_rows.append(f"| `{method}` | `{path}` | {layer} | {desc} |")

    # 7. CHANGELOG_RECENT
    cl_entries = parse_changelog_entries(project_root / "docs" / "CHANGELOG.md", limit=5)
    cl_lines = []
    for entry in cl_entries:
        cl_lines.append(f"- **{entry['title']}** — {entry['why'] or 'See docs/CHANGELOG.md for full details.'}")
    if not cl_lines:
        cl_lines.append("- See `docs/CHANGELOG.md` for full change history.")

    return {
        "REPO_MAP": "\n".join(repo_rows),
        "MODELS_TABLE": "\n".join(model_rows),
        "LORAS_TABLE": "\n".join(lora_rows),
        "PRESETS_TABLE": "\n".join(preset_rows),
        "TOOLS_TABLE": "\n".join(tool_rows),
        "API_ENDPOINTS": "\n".join(api_rows),
        "CHANGELOG_RECENT": "\n".join(cl_lines),
    }


def render_synced_architecture_text(current_text: str, blocks: dict[str, str]) -> str:
    """Replace each `<!-- AUTO:<KEY>:START --> ... <!-- AUTO:<KEY>:END -->` block deterministically."""
    updated = current_text
    for key, content in blocks.items():
        start_tag = f"<!-- AUTO:{key}:START -->"
        end_tag = f"<!-- AUTO:{key}:END -->"
        pattern = re.compile(re.escape(start_tag) + r".*?" + re.escape(end_tag), flags=re.DOTALL)
        replacement = f"{start_tag}\n{content}\n{end_tag}"
        if not pattern.search(updated):
            raise ValueError(f"Missing auto-sync marker `{start_tag}` / `{end_tag}` in docs/ARCHITECTURE.md")
        updated = pattern.sub(lambda _: replacement, updated, count=1)
    return updated


def sync_architecture_doc(project_root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Refresh all auto-generated sections inside `docs/ARCHITECTURE.md` while keeping prose untouched."""
    arch_path = project_root / "docs" / "ARCHITECTURE.md"
    blocks = build_architecture_auto_blocks(project_root)
    original = arch_path.read_text(encoding="utf-8")
    updated = render_synced_architecture_text(original, blocks)
    changed = updated != original
    if changed:
        arch_path.write_text(updated, encoding="utf-8", newline="\n")
    return {"ok": True, "path": str(arch_path), "changed": changed, "blocks": list(blocks.keys())}


def build_manual_sections(loader: ConfigLoader) -> list[dict[str, str]]:
    """Build structured content for all 7 chapters directly from live YAML configs & CHANGELOG."""
    bundle = loader.load_bundle()
    models = bundle["models"]["models"]
    loras = bundle["loras"]["loras"]
    presets = bundle["presets"]["presets"]
    pricing = bundle["presets"]["pricing"]
    changelog_entries = parse_changelog_entries(loader.project_root / "docs" / "CHANGELOG.md", limit=4)

    model_rows = []
    for mid, m in models.items():
        l4_gb = round(sum(float(s["size_gb"]) for s in m["l4"]), 2)
        max_gb = round(sum(float(s["size_gb"]) for s in m["max"]), 2)
        l4_main = Path(m["l4"][0]["repo_file"]).name
        model_rows.append(
            f"<tr><td><code>{_html.escape(mid)}</code></td><td>{_html.escape(m['display_name'])}</td>"
            f"<td>{_html.escape(m['load_timing'])}</td>"
            f"<td><code>{_html.escape(l4_main)}</code> ({l4_gb} GB)</td><td>{max_gb} GB</td></tr>"
        )

    lora_rows = []
    for lo in loras:
        compat = ", ".join(lo.get("compatible_with") or [])
        lora_rows.append(
            f"<tr><td><code>{_html.escape(lo['id'])}</code></td><td>{_html.escape(lo['name'])}</td>"
            f"<td>{_html.escape(compat)}</td><td>{lo.get('default_strength', 1.0)}</td>"
            f"<td>{'Yes' if lo.get('auto_apply') else 'Manual'}</td></tr>"
        )

    preset_rows = []
    for pname in ("Fast", "Balanced", "Max"):
        p = presets[pname]
        preset_rows.append(
            f"<tr><td><strong>{pname}</strong></td>"
            f"<td>{p['image']['steps']} steps · Vision QA: {'On' if p['image']['vision_qa'] else 'Off'}</td>"
            f"<td>{p['video']['width']}x{p['video']['height']} · {p['video']['i2v_steps']} steps · "
            f"{'Native T2V' if p['video']['t2v_native'] else 'Hero-Frame I2V'}</td>"
            f"<td>{'On' if p['video']['mmaudio_default'] else 'Off'}</td></tr>"
        )

    cl_html_items = "".join(
        f"<li><strong>{_html.escape(e['title'])}</strong>: {_html.escape(e['why'] or 'See docs/CHANGELOG.md.')}</li>"
        for e in changelog_entries
    )
    cl_plain_lines = "\n".join(f"- {e['title']}: {e['why']}" for e in changelog_entries)

    return [
        {
            "title": "1. Quick-Start, Commands & Cost Control",
            "plain": (
                "Workspace: c:\\Users\\ASUS\\Documents\\Omni-Ai-Studio\n"
                "Default GPU: --gpu L4 (24 GB VRAM, ~2.33 CU/hr, ~$0.23/hr at $0.0999/CU).\n"
                "Default L4 Brain: Gemma 4 31B Heretic imatrix i1-IQ4_XS (16.7 GB, Quality 85) + mmproj Q8_0 + temp=1.0, top_p=0.95, top_k=64.\n"
                "Optional Alternate Brains (--brain <id>): brain_gemma4_31b_lower_refusal | brain_qwen4_35b_a3b_a100.\n"
                "Studio Mode: --gpu A100 (80 GB VRAM, ~6.80 CU/hr, ~$0.68/hr) keeps Brain + Image hot simultaneously and loads Max quants (Q8_0).\n"
                "Commands:\n"
                "  .\\omni.ps1 start [--gpu L4|A100] [--brain <id>] [--prefetch-video] [--idle-min 30]\n"
                "  .\\omni.ps1 open          Open http://127.0.0.1:8090 in Chrome\n"
                "  .\\omni.ps1 meter --wipe  Check live CU/$ balance and flush VRAM/RAM\n"
                "  .\\omni.ps1 backup        Mirror L4 + Max quants & LoRAs to 5 TB Google Drive Vault\n"
                "  .\\omni.ps1 refresh       Rotate SSH tunnel ports if WSL2 forwarding stalls\n"
                "  .\\omni.ps1 stop          Wipe remote RAM/cache, stop Colab GPU, verify Active assignments: 0\n"
                "  .\\omni.ps1 docs          Sync ARCHITECTURE.md and rebuild & open this PDF manual\n"
                "Idle Auto-Shutdown: Defaults to 30m (selectable 15m / 30m / 60m / Never) with a 5-minute countdown warning dialog."
            ),
            "html": f"""
            <p><strong>Workspace Root:</strong> <code>c:\\Users\\ASUS\\Documents\\Omni-Ai-Studio</code> (WSL2: <code>/mnt/c/Users/ASUS/Documents/Omni-Ai-Studio</code>)</p>
            <div class="callout">
              <strong>Cost Control &amp; GPU Policy:</strong> Compute Units are billed at <strong>${pricing['cu_rate_usd']}/CU</strong>.
              L4 (24 GB VRAM) burns ~2.33 CU/hr (<strong>~$0.23/hr</strong>) with imatrix Gemma 4 <code>i1-IQ4_XS</code> (16.7 GB, freeing 2 GB VRAM for Vision + 16K context) and is always retried by default.
              Pass <code>--gpu A100</code> for Studio Mode (simultaneous Brain + Image residency + Max <code>Q8_0</code> quants, ~$0.68/hr), or <code>--brain brain_qwen4_35b_a3b_a100</code> for the 3B-active Qwen4 MoE Brain.
            </div>
            <table>
              <thead><tr><th>Command</th><th>Action</th></tr></thead>
              <tbody>
                <tr><td><code>.\\omni.ps1 start --prefetch-video</code></td><td>Boots imatrix Gemma 4 31B + Noct-Q V4, opens SSH tunnel &amp; local UI, silently pre-fetches Wan 2.2 + MMAudio.</td></tr>
                <tr><td><code>.\\omni.ps1 start --brain brain_gemma4_31b_lower_refusal</code></td><td>Switches to the lazy lower-refusal Gemma 4 Heretic Brain without editing Python.</td></tr>
                <tr><td><code>.\\omni.ps1 open</code></td><td>Launches <code>http://127.0.0.1:8090</code> in Chrome.</td></tr>
                <tr><td><code>.\\omni.ps1 meter --wipe</code></td><td>Displays live CU &amp; USD balance and optionally flushes remote VRAM + <code>/dev/shm</code>.</td></tr>
                <tr><td><code>.\\omni.ps1 backup</code></td><td>Mirrors both L4 &amp; Max quants + saved LoRAs into <code>/MyDrive/OmniAI_Model_Vault/</code> with SHA-256 verification.</td></tr>
                <tr><td><code>.\\omni.ps1 refresh</code></td><td>Rotates encrypted SSH tunnel ports if WSL2 localhost forwarding stalls.</td></tr>
                <tr><td><code>.\\omni.ps1 stop</code></td><td>Runs 15s-capped wipe, terminates Colab runtime, and verifies <code>Active assignments: 0</code>.</td></tr>
                <tr><td><code>.\\omni.ps1 docs</code></td><td>Auto-syncs <code>docs/ARCHITECTURE.md</code> and rebuilds &amp; opens this PDF manual.</td></tr>
              </tbody>
            </table>
            <h3>Quality Presets (config/presets.yaml)</h3>
            <table>
              <thead><tr><th>Preset</th><th>Image Pipeline</th><th>Video Pipeline</th><th>MMAudio Default</th></tr></thead>
              <tbody>{''.join(preset_rows)}</tbody>
            </table>
            """,
        },
        {
            "title": "2. Architecture & Split-Host Privacy Boundaries",
            "plain": (
                "Full Developer & Architecture Deep Dive: see docs/ARCHITECTURE.md (auto-synced with this manual).\n"
                "Split-Host Privacy Boundary:\n"
                "- Local Windows PC + WSL2 (127.0.0.1:8090): Hosts Gemini-style UI, Browser IndexedDB history, live CU/$ poller, idle watchdog, YAML configs, and keyless local-only DuckDuckGo search (host/local_search.py). Local search is Off by default and NEVER runs on Colab.\n"
                "- Encrypted SSH Tunnel (127.0.0.1:8091 <-> Colab :8091): Private transport only via colab ssh --proxy-mode; zero public URLs or ngrok.\n"
                "- Google Colab GPU VM (/content + /dev/shm ONLY): Zero Google Drive mount during normal sessions, --disable-metadata, --dont-print-server, direct CUDA llama-server (--no-webui --jinja --flash-attn on -ctk q8_0 -ctv q8_0 with auto q4_0 L4 fallback, stdout/stderr -> /dev/null), UI-First background Noct-Q V4 loading, deferred video/audio custom nodes, immediate /root/.cache/huggingface wipes, and network-blocked Python sandbox.\n"
                "- 5 TB Google Drive Offline Vault: Mounted strictly on explicit `.\\omni.ps1 backup` or transient HF 404 fallback."
            ),
            "html": """
            <p>Omni-AI Studio enforces a strict <strong>Split-Host Privacy Boundary</strong> (see <code>docs/ARCHITECTURE.md</code> for complete runtime walkthroughs and the full HTTP/SSE API reference):</p>
            <svg viewBox="0 0 760 220" class="arch-svg" xmlns="http://www.w3.org/2000/svg">
              <rect x="8" y="14" width="220" height="192" rx="12" fill="#eef4ff" stroke="#3b82f6" stroke-width="2"/>
              <text x="118" y="38" text-anchor="middle" font-size="13" font-weight="bold" fill="#1e3a8a">Windows PC + WSL2 (Local)</text>
              <rect x="22" y="50" width="192" height="40" rx="7" fill="#ffffff" stroke="#93c5fd"/>
              <text x="118" y="68" text-anchor="middle" font-size="11" font-weight="bold" fill="#0f172a">Studio UI + IndexedDB</text>
              <text x="118" y="82" text-anchor="middle" font-size="9.5" fill="#475569">Local History · CU/$ Bar · Approvals</text>
              <rect x="22" y="100" width="192" height="40" rx="7" fill="#ffffff" stroke="#93c5fd"/>
              <text x="118" y="118" text-anchor="middle" font-size="11" font-weight="bold" fill="#0f172a">bridge_server.py (:8090)</text>
              <text x="118" y="132" text-anchor="middle" font-size="9.5" fill="#475569">CU Poller · Idle Watchdog · YAML Saver</text>
              <rect x="22" y="150" width="192" height="44" rx="7" fill="#ecfdf5" stroke="#10b981"/>
              <text x="118" y="168" text-anchor="middle" font-size="11" font-weight="bold" fill="#065f46">local_search.py (Off Default)</text>
              <text x="118" y="183" text-anchor="middle" font-size="9.5" fill="#047857">Keyless DDG · Clean Text Only</text>

              <line x1="228" y1="115" x2="296" y2="115" stroke="#0f172a" stroke-width="2.5"/>
              <polygon points="296,110 306,115 296,120" fill="#0f172a"/>
              <text x="266" y="103" text-anchor="middle" font-size="10" font-weight="bold" fill="#0f172a">Encrypted</text>
              <text x="266" y="131" text-anchor="middle" font-size="10" fill="#475569">SSH :8091</text>

              <rect x="308" y="14" width="248" height="192" rx="12" fill="#f8fafc" stroke="#475569" stroke-width="2"/>
              <text x="432" y="38" text-anchor="middle" font-size="13" font-weight="bold" fill="#0f172a">Colab GPU VM (Zero-Persistence)</text>
              <rect x="322" y="50" width="220" height="36" rx="7" fill="#ffffff" stroke="#cbd5e1"/>
              <text x="432" y="72" text-anchor="middle" font-size="11" font-weight="bold" fill="#0f172a">FastAPI Orchestrator + Agent Loop</text>
              <rect x="322" y="94" width="106" height="48" rx="7" fill="#ffffff" stroke="#cbd5e1"/>
              <text x="375" y="114" text-anchor="middle" font-size="10.5" font-weight="bold" fill="#0f172a">CUDA llama-server</text>
              <text x="375" y="130" text-anchor="middle" font-size="9" fill="#475569">Gemma 4 i1-IQ4_XS</text>
              <rect x="436" y="94" width="106" height="48" rx="7" fill="#ffffff" stroke="#cbd5e1"/>
              <text x="489" y="114" text-anchor="middle" font-size="10.5" font-weight="bold" fill="#0f172a">ComfyUI :8188</text>
              <text x="489" y="130" text-anchor="middle" font-size="9" fill="#475569">NoctQ · Wan 2.2</text>
              <rect x="322" y="150" width="220" height="44" rx="7" fill="#fff7ed" stroke="#f97316"/>
              <text x="432" y="168" text-anchor="middle" font-size="10.5" font-weight="bold" fill="#9a3412">/dev/shm Volatile RAM + No-Net Python</text>
              <text x="432" y="183" text-anchor="middle" font-size="9" fill="#c2410c">Zero Drive Mount · Auto-Wiped HF Cache</text>

              <line x1="556" y1="115" x2="606" y2="115" stroke="#94a3b8" stroke-width="2" stroke-dasharray="5,4"/>
              <rect x="608" y="54" width="144" height="122" rx="12" fill="#fefce8" stroke="#ca8a04" stroke-width="2" stroke-dasharray="5,3"/>
              <text x="680" y="82" text-anchor="middle" font-size="11.5" font-weight="bold" fill="#854d0e">5 TB Drive Vault</text>
              <text x="680" y="102" text-anchor="middle" font-size="9.5" fill="#713f12">Offline Only</text>
              <text x="680" y="122" text-anchor="middle" font-size="9" fill="#713f12">Mounted ONLY on</text>
              <text x="680" y="136" text-anchor="middle" font-size="9" font-weight="bold" fill="#713f12">omni.ps1 backup</text>
              <text x="680" y="152" text-anchor="middle" font-size="9" fill="#713f12">or HF 404 fallback</text>
            </svg>
            <ul>
              <li><strong>Strict Weight Allowlist:</strong> Only <code>.safetensors</code>, <code>.gguf</code>, and <code>.onnx</code> are permitted. Pickle formats (<code>.ckpt</code>, <code>.pt</code>, <code>.pth</code>, <code>.bin</code>) are automatically rejected.</li>
              <li><strong>Volatile Media I/O:</strong> Every input, output, and temp file lives in <code>/dev/shm/omni_*</code> and is deleted immediately after streaming to your browser.</li>
            </ul>
            """,
        },
        {
            "title": "3. Config-Driven Customization Guide (YAML & Workflows)",
            "plain": (
                "All models, alternate Brains, LoRAs, presets, agent rules, and ComfyUI workflows live outside Python:\n"
                "- config/models.yaml : Swap base models or L4/Max quants (default imatrix Gemma 4 i1-IQ4_XS, lazy lower-refusal Gemma 4, lazy A100 Qwen4-35B-A3B MoE).\n"
                "- config/loras.yaml  : Built-in + user-saved .safetensors LoRAs (backed up to config/.backups/ before UI edits).\n"
                "- config/presets.yaml: Fast/Balanced/Max steps, styles, 16px-aligned aspect ratios, CU pricing.\n"
                "- config/agent_tools.yaml: Max steps (6), timeouts, Tier 0/1/2 rules.\n"
                "- workflows/*.json   : 8 declarative ComfyUI API templates hydrated via {{PLACEHOLDER}} tokens."
            ),
            "html": f"""
            <p>Upgrade models, switch alternate Brains, or add LoRAs by editing YAML—zero Python rewrites required. Validate edits locally (0 CU burned) with <code>python -m unittest discover -s tests -v</code>.</p>
            <h3>Registered Base Models &amp; Alternate Brains (config/models.yaml)</h3>
            <table>
              <thead><tr><th>Model ID</th><th>Display Name</th><th>Timing</th><th>L4 Primary File &amp; Total</th><th>Max Total</th></tr></thead>
              <tbody>{''.join(model_rows)}</tbody>
            </table>
            <h3>Registered LoRAs (config/loras.yaml)</h3>
            <table>
              <thead><tr><th>ID</th><th>Name</th><th>Compatible With</th><th>Strength</th><th>Auto</th></tr></thead>
              <tbody>{''.join(lora_rows)}</tbody>
            </table>
            """,
        },
        {
            "title": "4. Agentic Tools, Tiered Approvals & Diagnose / Fix",
            "plain": (
                "Antigravity-Style Tiered Trust Model:\n"
                "- Tier 0 (Auto-Run): Spatial prompt architect, Vision QA, ffprobe, telemetry, HF metadata search, Diagnose analysis.\n"
                "- Tier 1 (Confirm First + Optional Session Always Allow): run_python (Colab no-net sandbox), ffmpeg_process, web_search / read_webpage_text (Local PC Only, requires toggle On), chained multi-step generations.\n"
                "- Tier 2 (Always Confirm): install_hf_asset (shows repo + GB size + .safetensors check), expensive video re-renders, permanent writes to config/loras.yaml or config/models.yaml.\n"
                "Diagnose / Fix Workflow:\n"
                "Click 'Diagnose / Fix' on any generated image, video, or error card. Gemma 4 31B Vision inspects the media + prompt + parameters + sanitized logs, presents clickable immediate fixes (including ephemeral HF LoRA testing -> one-click Save to config/loras.yaml), and generates a copyable 'Upgrade Brief for Antigravity'."
            ),
            "html": """
            <table>
              <thead><tr><th>Tier</th><th>Behavior</th><th>Tools &amp; Scope</th></tr></thead>
              <tbody>
                <tr><td><strong>Tier 0</strong></td><td>Auto-runs immediately with live status pill</td><td>Spatial prompt architect, Vision QA, <code>ffprobe_inspect</code>, VRAM telemetry, <code>search_hf_assets</code>, Diagnose analysis</td></tr>
                <tr><td><strong>Tier 1</strong></td><td>Pauses once per session (Approve Once / Always Allow / Cancel)</td><td><code>run_python</code> (Colab No-Net), <code>ffmpeg_process</code>, <code>web_search</code> / <code>read_webpage_text</code> (Local PC Only), chained generations</td></tr>
                <tr><td><strong>Tier 2</strong></td><td>Always pauses with explicit impact card</td><td><code>install_hf_asset</code>, expensive multi-pass video re-renders, permanent saves to <code>config/loras.yaml</code> or <code>config/models.yaml</code></td></tr>
              </tbody>
            </table>
            <h3>Using Diagnose / Fix + Antigravity Upgrade Briefs</h3>
            <ol>
              <li>Click <strong>Diagnose / Fix</strong> on any generated image, video, or error card.</li>
              <li>Review Gemma 4 31B Vision's root-cause analysis and click an immediate fix (tweak &amp; redo, targeted Noct-Q repair, pipeline switch, or Tier-2 ephemeral HF LoRA install).</li>
              <li>If an ephemeral HF LoRA works well, click <strong>Save to config/loras.yaml</strong> to persist it (an automatic backup is written to <code>config/.backups/</code>).</li>
              <li>For permanent pipeline upgrades, click <strong>Copy Upgrade Brief for Antigravity</strong> and paste it directly into Antigravity.</li>
            </ol>
            """,
        },
        {
            "title": "5. 5 TB Google Drive Dual-Quant Vault & HF 404 Fallback",
            "plain": (
                "Run `.\\omni.ps1 backup` to mirror BOTH L4 and Max-Quality quants plus every LoRA in config/loras.yaml directly from Hugging Face into /MyDrive/OmniAI_Model_Vault/ on a low-cost CPU runtime (~0.07 CU/hr).\n"
                "vault_backup.py computes SHA-256 checksums for every file, incrementally checkpoints vault_manifest.json (so interrupted runs resume automatically without re-downloading), stops the temporary VM, and confirms Active assignments: 0.\n"
                "During normal sessions Drive stays unmounted. Only if a Hugging Face repo returns HTTP 404 does remote/model_downloader.py transiently mount Drive, verify SHA-256, copy the file to /content/ComfyUI/, and unmount immediately."
            ),
            "html": """
            <p>Your 5 TB Google Drive serves strictly as an <strong>offline disaster-recovery mirror</strong>—never mounted during normal sessions.</p>
            <ul>
              <li><strong>One-Command Resumable Mirror:</strong> Run <code>.\\omni.ps1 backup</code> (runs on a low-cost CPU <code>--high-mem</code> runtime, ~0.07 CU/hr, and skips already-vaulted files from <code>vault_manifest.json</code>).</li>
              <li><strong>Dual-Quant Coverage:</strong> Mirrors both <code>l4</code> and <code>max</code> specs from <code>config/models.yaml</code> plus all LoRAs in <code>config/loras.yaml</code>.</li>
              <li><strong>Integrity Verification:</strong> Computes SHA-256 digests into <code>vault_manifest.json</code>. On an HF 404 fallback, the SHA-256 is verified before loading and Drive is unmounted immediately.</li>
            </ul>
            """,
        },
        {
            "title": "6. Troubleshooting & Fix-It Playbook",
            "plain": (
                "- Stalled UI / 502 Tunnel Error: Run `.\\omni.ps1 refresh` to rotate local SSH tunnel ports cleanly without restarting the GPU.\n"
                "- Gated Hugging Face 401/403: Save token to WSL2 ~/.cache/huggingface/token (chmod 600) or set $env:HF_TOKEN before `.\\omni.ps1 start` (forwarded in-memory only).\n"
                "- CUDA Out of Memory (OOM): llama-server automatically falls back from q8_0 to q4_0 KV cache on L4; click 'Wipe RAM' in the top bar (or `.\\omni.ps1 meter --wipe`) or drop from Max to Balanced.\n"
                "- Verify Zero Burn: Always confirm `Active assignments: 0` via `.\\omni.ps1 stop` or `.\\omni.ps1 meter`."
            ),
            "html": """
            <table>
              <thead><tr><th>Symptom</th><th>Recommended Fix</th></tr></thead>
              <tbody>
                <tr><td>Browser shows <code>502 Unreachable</code> or stalled stream</td><td>Run <code>.\\omni.ps1 refresh</code> to rotate WSL2 SSH tunnel ports without stopping the Colab GPU.</td></tr>
                <tr><td>Hugging Face download returns 401 / 403</td><td>Store your token in WSL2 <code>~/.cache/huggingface/token</code> (<code>chmod 600</code>) or set <code>$env:HF_TOKEN</code> before running <code>.\\omni.ps1 start</code> (forwarded in-memory only).</td></tr>
                <tr><td>CUDA Out of Memory on L4 (24 GB)</td><td>Async Brain warmup auto-switches <code>llama-server</code> KV cache from <code>q8_0</code> to <code>q4_0</code> if L4 VRAM pressure occurs; you can also click <strong>Wipe RAM</strong> (<code>.\\omni.ps1 meter --wipe</code>) or switch to Fast/Balanced.</td></tr>
                <tr><td>Want to verify zero ongoing CU burn</td><td>Run <code>.\\omni.ps1 stop</code> and confirm the terminal prints <code>Active assignments: 0</code>.</td></tr>
              </tbody>
            </table>
            """,
        },
        {
            "title": "7. Recent Architecture Decisions & Changelog",
            "plain": f"Full decision log: docs/CHANGELOG.md | Deep-dive guide: docs/ARCHITECTURE.md\n{cl_plain_lines}",
            "html": f"""
            <p>Synced automatically from <code>docs/CHANGELOG.md</code> (see <code>docs/ARCHITECTURE.md</code> for complete implementation details):</p>
            <ul>{cl_html_items}</ul>
            """,
        },
    ]


def render_manual_html(sections: list[dict[str, str]]) -> str:
    body_blocks = []
    for sec in sections:
        body_blocks.append(f'<section class="chapter"><h2>{sec["title"]}</h2>{sec["html"]}</section>')
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>Omni-AI Studio — Owner's Manual</title>
  <style>
    @page {{ size: A4; margin: 16mm 15mm; }}
    body {{ font-family: "Segoe UI", system-ui, sans-serif; color: #0f172a; line-height: 1.48; font-size: 10pt; margin: 0; }}
    .cover {{ background: linear-gradient(135deg, #0f172a, #1e3a8a); color: #fff; padding: 26px 24px; border-radius: 12px; margin-bottom: 16px; }}
    .cover h1 {{ margin: 0 0 6px; font-size: 22pt; }}
    .cover p {{ margin: 0; color: #cbd5e1; font-size: 10.5pt; }}
    .chapter {{ margin-bottom: 16px; page-break-inside: avoid; }}
    h2 {{ color: #1e3a8a; border-bottom: 2px solid #dbeafe; padding-bottom: 4px; font-size: 13.5pt; margin-top: 12px; }}
    h3 {{ color: #334155; font-size: 11pt; margin: 10px 0 6px; }}
    code {{ background: #f1f5f9; padding: 1px 4px; border-radius: 4px; font-family: Consolas, monospace; font-size: 8.6pt; }}
    .callout {{ background: #eff6ff; border-left: 4px solid #3b82f6; padding: 9px 11px; border-radius: 6px; margin: 8px 0; }}
    table {{ width: 100%; border-collapse: collapse; margin: 8px 0 11px; font-size: 8.6pt; }}
    th, td {{ border: 1px solid #cbd5e1; padding: 5px 7px; text-align: left; vertical-align: top; }}
    th {{ background: #f8fafc; font-weight: 700; color: #1e293b; }}
    .arch-svg {{ width: 100%; height: auto; margin: 8px 0; }}
    ul, ol {{ margin: 6px 0 10px 18px; padding: 0; }}
    li {{ margin-bottom: 4px; }}
  </style>
</head>
<body>
  <div class="cover">
    <h1>Omni-AI Studio — Owner's Manual</h1>
    <p>Standalone Config-Driven Agentic Edition · Zero-Persistence Private Colab GPU Stack</p>
  </div>
  {''.join(body_blocks)}
</body>
</html>
"""


def _pdf_escape(text: str) -> str:
    safe = text.encode("latin-1", errors="replace").decode("latin-1")
    return safe.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def write_pure_python_pdf(sections: list[dict[str, str]], output_path: Path) -> None:
    """Zero-dependency multi-page PDF 1.4 generator with clean typography and readable text streams."""
    pages_lines: list[list[tuple[str, int, bool]]] = []

    cover_page: list[tuple[str, int, bool]] = [
        ("Omni-AI Studio — Owner's Manual", 20, True),
        ("Standalone Config-Driven Agentic Edition", 12, False),
        ("Workspace: c:\\Users\\ASUS\\Documents\\Omni-Ai-Studio", 10, False),
        ("", 10, False),
        ("Table of Contents:", 13, True),
    ]
    for sec in sections:
        cover_page.append((f"  {sec['title']}", 11, False))
    pages_lines.append(cover_page)

    for sec in sections:
        page: list[tuple[str, int, bool]] = [(sec["title"], 15, True), ("", 10, False)]
        for raw_para in sec["plain"].splitlines():
            if not raw_para.strip():
                page.append(("", 10, False))
                continue
            wrapped = textwrap.wrap(raw_para, width=88, subsequent_indent="  ")
            for wline in wrapped:
                page.append((wline, 10, False))
        pages_lines.append(page)

    objects: list[bytes] = []

    def add_obj(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    add_obj(b"")
    add_obj(b"")
    font_reg_id = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    font_bold_id = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>")

    page_ids: list[int] = []
    for p_idx, lines in enumerate(pages_lines, start=1):
        stream_cmds = ["BT"]
        y = 780
        for text, size, is_bold in lines:
            if y < 56:
                break
            font_ref = "/F2" if is_bold else "/F1"
            stream_cmds.append(f"{font_ref} {size} Tf")
            stream_cmds.append(f"52 {y} Td ({_pdf_escape(text)}) Tj")
            stream_cmds.append(f"-52 {-y} Td")
            y -= int(size * 1.55)
        stream_cmds.append("/F1 9 Tf")
        stream_cmds.append(f"52 28 Td (Omni-AI Studio Owner's Manual — Page {p_idx} of {len(pages_lines)}) Tj")
        stream_cmds.append("ET")
        stream_bytes = ("\n".join(stream_cmds) + "\n").encode("latin-1")
        content_id = add_obj(
            f"<< /Length {len(stream_bytes)} >>\nstream\n".encode("ascii") + stream_bytes + b"endstream"
        )
        page_id = add_obj(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] "
            f"/Resources << /Font << /F1 {font_reg_id} 0 R /F2 {font_bold_id} 0 R >> >> "
            f"/Contents {content_id} 0 R >>".encode("ascii")
        )
        page_ids.append(page_id)

    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects[0] = b"<< /Type /Catalog /Pages 2 0 R >>"
    objects[1] = f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode("ascii")

    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for idx, obj in enumerate(objects, start=1):
        offsets.append(len(out))
        out.extend(f"{idx} 0 obj\n".encode("ascii"))
        out.extend(obj)
        out.extend(b"\nendobj\n")

    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    out.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    out.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(bytes(out))


def _try_headless_browser_pdf(html_content: str, output_path: Path) -> bool:
    """Attempt high-fidelity HTML+SVG rendering via local Chrome or Edge."""
    candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        shutil.which("google-chrome") or "",
        shutil.which("chromium") or "",
    ]
    browser = next((c for c in candidates if c and Path(c).exists()), None)
    if not browser:
        return False

    with tempfile.TemporaryDirectory(prefix="omni_manual_") as tmpdir:
        html_path = Path(tmpdir) / "manual.html"
        html_path.write_text(html_content, encoding="utf-8")
        file_url = html_path.resolve().as_uri()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            proc = subprocess.run(
                [
                    browser,
                    "--headless=new",
                    "--disable-gpu",
                    "--no-sandbox",
                    "--print-to-pdf-no-header",
                    f"--print-to-pdf={str(output_path.resolve())}",
                    file_url,
                ],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            return proc.returncode == 0 and output_path.exists() and output_path.stat().st_size > 4000
        except Exception:
            return False


def build_manual(
    output_path: Path = OUTPUT_PDF,
    prefer_browser: bool = True,
    sync_arch: bool = True,
) -> dict[str, object]:
    arch_sync = sync_architecture_doc(PROJECT_ROOT) if sync_arch else {"ok": True, "changed": False}
    loader = ConfigLoader(PROJECT_ROOT)
    sections = build_manual_sections(loader)
    html_text = render_manual_html(sections)

    html_out = output_path.with_suffix(".html")
    html_out.parent.mkdir(parents=True, exist_ok=True)
    html_out.write_text(html_text, encoding="utf-8")

    engine = "pure_python_pdf"
    if prefer_browser and _try_headless_browser_pdf(html_text, output_path):
        engine = "headless_browser_chrome_edge"
    else:
        write_pure_python_pdf(sections, output_path)

    return {
        "ok": True,
        "pdf_path": str(output_path),
        "html_path": str(html_out),
        "architecture_synced": arch_sync.get("ok", False),
        "engine": engine,
        "bytes": output_path.stat().st_size,
        "chapters": len(sections),
    }


if __name__ == "__main__":
    info = build_manual()
    print(
        f"[manual] Synced ARCHITECTURE.md + Built {info['pdf_path']} "
        f"({info['bytes']} bytes, {info['chapters']} chapters, engine={info['engine']})"
    )
