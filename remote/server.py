"""
remote/server.py — Zero-Persistence FastAPI + SSE Orchestrator (Colab :8091).

Bound strictly to `127.0.0.1:8091` on the Google Colab GPU VM (never exposed
publicly; reachable only over the user's private encrypted SSH tunnel).

Key Runtime Capabilities:
  - Direct CUDA `llama-server` (`127.0.0.1:11434/v1/chat/completions`) OpenAI-
    compatible Vision + Thinking client with per-request Thinking control
    (`enable_thinking: false` / `reasoning_budget: 0` for fast internal JSON
    tool routing; full Thinking enabled for Chat responses and Diagnose / Fix).
  - UI-First boot: FastAPI starts immediately once the Brain GGUF is downloaded
    and launching, running Brain warmup and background ComfyUI + `boot_image`
    (`Noct-Q V4`) loading asynchronously while exposing live `image_ready` /
    progress in `GET /api/status`.
  - Deferred `video` and `audio` ComfyUI custom nodes (`ComfyUI-segment-anything-2`,
    `ComfyUI-WanAnimatePreprocess`, `ComfyUI-MMAudio`) installed lazily on first
    video/audio use or Pre-Fetch Video with a clean ComfyUI restart.

Endpoints:
  - `POST /api/chat`                  Streams SSE events (`stage`, `thinking`, `token`,
                                      `tool_approval_required`, `host_tool_request`,
                                      `progress`, `media`, `meta`, `done`).
  - `POST /api/chat/cancel/{turn_id}` Cancels an active turn, aborts in-flight LLM calls, and interrupts ComfyUI.
  - `POST /api/approve/{call_id}`     Resumes paused Tier-1 / Tier-2 tool call.
  - `POST /api/tool_result/{call_id}` Receives sanitized local-host search text from PC bridge.
  - `POST /api/diagnose`              Runs Gemma 4 31B Vision Diagnose / Fix inspector.
  - `POST /api/diagnose/apply`        Applies an immediate fix (tweak, repair, or HF LoRA install).
  - `GET  /api/status`                Returns GPU VRAM, active engine, `image_ready`, boot/prefetch, & permissions state.
  - `POST /api/prefetch/video`        Installs deferred video/audio nodes & pre-fetches Wan 2.2 + MMAudio.
  - `POST /api/config/reload`         Hot-reloads YAML configs + workflow templates live.
  - `POST /api/permissions/reset`     Clears session Tier-1 "Always Allow" grants.
  - `POST /api/wipe`                  Wipes `/dev/shm/omni_*`, HF cache, VRAM caches, & log buffer.
"""

from __future__ import annotations

import base64
import collections
import http.client
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Callable

from host.config_loader import ConfigLoader, dump_yaml_text
from remote.agent_loop import AgentLoop, AgentPolicyManager, PendingCallGate, parse_agent_action
from remote.char_replace_auto import AutomatedCharReplacer
from remote.comfy_runner import ComfyWorkflowRunner
from remote.diagnose_advisor import DiagnoseAdvisor, sanitize_log_lines
from remote.model_downloader import ModelDownloader, pip_install_filtered
from remote.prompt_enhancer import PromptEnhancer, nearest_aspect_key
from remote.tools.ffmpeg_tools import ffmpeg_contact_sheet, ffprobe_inspect, run_ffmpeg_action
from remote.tools.hf_hub_tools import install_hf_asset, search_hf_assets
from remote.tools.python_sandbox import run_sandboxed_python
from remote.vram_manager import VRAMManager

try:
    from fastapi import FastAPI, HTTPException, Request  # type: ignore
    from fastapi.responses import JSONResponse, StreamingResponse  # type: ignore
except ImportError:  # pragma: no cover - local Windows Python without FastAPI installed
    FastAPI = None  # type: ignore
    HTTPException = Exception  # type: ignore
    Request = Any  # type: ignore
    JSONResponse = None  # type: ignore
    StreamingResponse = None  # type: ignore


SHM_IN = Path("/dev/shm/omni_in")
SHM_OUT = Path("/dev/shm/omni_out")
SHM_TMP = Path("/dev/shm/omni_tmp")


def _loopback_opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def build_openai_vision_content(
    text: str,
    images: list[tuple[str, str]] | None = None,
) -> str | list[dict[str, Any]]:
    """
    Build OpenAI-compatible message content for `llama-server` `/v1/chat/completions`.
    When images `[(mime, b64), ...]` are present, returns a multimodal content array.
    """
    if not images:
        return text
    parts: list[dict[str, Any]] = [{"type": "text", "text": text}]
    for mime, raw_b64 in images:
        if not raw_b64:
            continue
        if raw_b64.startswith("data:"):
            url = raw_b64
        else:
            clean_mime = mime if mime and "/" in mime else "image/png"
            clean_b64 = raw_b64.split(",", 1)[-1]
            url = f"data:{clean_mime};base64,{clean_b64}"
        parts.append({"type": "image_url", "image_url": {"url": url}})
    return parts


def build_chat_completion_payload(
    messages: list[dict[str, Any]],
    *,
    enable_thinking: bool = True,
    model: str = "omni-brain",
    temperature: float | None = None,
    max_tokens: int | None = None,
    stream: bool = False,
) -> dict[str, Any]:
    """
    Build an OpenAI-compatible `/v1/chat/completions` payload for `llama-server`.

    Per-request Thinking control:
      - `enable_thinking=False`: sets `chat_template_kwargs.enable_thinking = False`
        and `reasoning_budget = 0` for fast internal JSON tool-routing steps.
      - `enable_thinking=True`: sets `chat_template_kwargs.enable_thinking = True`
        and `reasoning_budget = -1` (unrestricted) for Chat responses and Diagnose / Fix.
    """
    payload: dict[str, Any] = {
        "model": model,
        "stream": bool(stream),
        "messages": messages,
        "chat_template_kwargs": {
            "enable_thinking": bool(enable_thinking),
        },
        "reasoning_budget": -1 if enable_thinking else 0,
    }
    if temperature is not None:
        payload["temperature"] = float(temperature)
    if max_tokens is not None:
        payload["max_tokens"] = int(max_tokens)
    return payload


def extract_chat_completion_response(data: dict[str, Any]) -> tuple[str, str]:
    """Extract `(content, reasoning_content)` from an OpenAI-compatible `llama-server` response."""
    choices = data.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        return "", ""
    msg = choices[0].get("message") or {}
    content = str(msg.get("content") or "")
    reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
    if not reasoning and content:
        reasoning, content = split_inline_thinking(content)
    return content, reasoning


# Raw thinking delimiters a chat template may leak into `content` when the server's
# reasoning parser does not split them into `reasoning_content` (Gemma 4 / DeepSeek-style).
_THINK_TAGS: tuple[tuple[str, str], ...] = (
    ("<|channel>thought", "<channel|>"),
    ("<|channel>", "<channel|>"),
    ("<think>", "</think>"),
)


def split_inline_thinking(content: str) -> tuple[str, str]:
    """Split leaked inline thinking (`<|channel>thought ... <channel|>` / `<think>...</think>`) -> `(reasoning, content)`."""
    stripped = content.lstrip()
    for open_tag, close_tag in _THINK_TAGS:
        if stripped.startswith(open_tag):
            rest = stripped[len(open_tag):]
            end = rest.find(close_tag)
            if end == -1:
                return rest.strip(), ""
            return rest[:end].strip(), rest[end + len(close_tag):].lstrip()
    return "", content


class InlineThinkingSplitter:
    """
    Streaming counterpart of `split_inline_thinking`: feed raw `content` deltas and get
    `[(kind, text), ...]` back, where kind is `"reasoning"` or `"content"`. Only used
    when `llama-server` does not already emit `delta.reasoning_content`.
    """

    def __init__(self) -> None:
        self._mode = "detect"
        self._buf = ""
        self._close = ""

    def feed(self, text: str) -> list[tuple[str, str]]:
        out: list[tuple[str, str]] = []
        self._buf += text
        if self._mode == "detect":
            probe = self._buf.lstrip()
            for open_tag, close_tag in _THINK_TAGS:
                if probe.startswith(open_tag):
                    self._mode, self._close = "reasoning", close_tag
                    self._buf = probe[len(open_tag):]
                    break
            else:
                if probe and any(tag.startswith(probe) for tag, _ in _THINK_TAGS):
                    return out  # still ambiguous; wait for more characters
                if not probe:
                    return out
                self._mode = "content"
        if self._mode == "reasoning":
            end = self._buf.find(self._close)
            if end == -1:
                keep = len(self._close) - 1
                emit, self._buf = self._buf[:-keep] if keep else self._buf, self._buf[-keep:] if keep else ""
                if emit:
                    out.append(("reasoning", emit))
                return out
            if self._buf[:end]:
                out.append(("reasoning", self._buf[:end]))
            self._buf = self._buf[end + len(self._close):].lstrip()
            self._mode = "content"
        if self._mode == "content" and self._buf:
            out.append(("content", self._buf))
            self._buf = ""
        return out

    def flush(self) -> list[tuple[str, str]]:
        if not self._buf:
            return []
        kind = "reasoning" if self._mode == "reasoning" else "content"
        text, self._buf = self._buf, ""
        return [(kind, text)]


def parse_chat_stream_line(line: str | bytes) -> dict[str, Any] | None:
    """Parse one OpenAI-compatible SSE line from `llama-server` (`data: {...}` / `data: [DONE]`)."""
    if isinstance(line, bytes):
        line = line.decode("utf-8", errors="replace")
    line = line.strip()
    if not line.startswith("data:"):
        return None
    body = line[5:].strip()
    if body == "[DONE]":
        return {"done": True}
    try:
        obj = json.loads(body)
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def extract_stream_delta(chunk: dict[str, Any]) -> tuple[str, str]:
    """Return `(content_delta, reasoning_delta)` from a streamed chat-completion chunk."""
    choices = chunk.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        return "", ""
    delta = choices[0].get("delta") or {}
    content = str(delta.get("content") or "")
    reasoning = str(delta.get("reasoning_content") or delta.get("reasoning") or "")
    return content, reasoning


# Matches the router's early `{"action":"chat"` decision so the routing call can stop
# after ~5 tokens and hand off to the full-Thinking Chat call immediately.
_ROUTE_CHAT_PREFIX = re.compile(r'"action"\s*:\s*"chat"')


class SanitizedLogBuffer:
    """Volatile in-memory ring buffer for Diagnose / Fix (never touches Colab disk)."""

    def __init__(self, maxlen: int = 120) -> None:
        self._lock = threading.Lock()
        self._buf: collections.deque[str] = collections.deque(maxlen=maxlen)

    def add(self, message: str) -> None:
        stamp = time.strftime("%H:%M:%S", time.gmtime())
        clean = sanitize_log_lines([message], max_lines=1)[0]
        with self._lock:
            self._buf.append(f"[{stamp}] {clean}")

    def tail(self, limit: int = 25) -> list[str]:
        with self._lock:
            return list(self._buf)[-limit:]

    def clear(self) -> None:
        with self._lock:
            self._buf.clear()


class OmniOrchestrator:
    """Core runtime wiring together VRAMManager, `llama-server` Brain, ComfyUI, AgentLoop & DiagnoseAdvisor."""

    def __init__(
        self,
        remote_root: str | Path | None = None,
        comfy_dir: str | Path | None = None,
        llama_url: str = "http://127.0.0.1:11434",
        comfy_url: str = "http://127.0.0.1:8188",
        vram_manager: VRAMManager | None = None,
        downloader: ModelDownloader | None = None,
        chat_completion_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        chat_stream_fn: Callable[[dict[str, Any]], Any] | None = None,
        comfy_launch_fn: Callable[[], None] | None = None,
        comfy_restart_fn: Callable[[], None] | None = None,
        comfy_interrupt_fn: Callable[[], bool] | None = None,
        auto_start_background: bool = False,
        initial_image_ready: bool | None = None,
    ) -> None:
        self.remote_root = Path(remote_root or os.environ.get("OMNI_REMOTE_ROOT") or Path(__file__).resolve().parent.parent)
        self.comfy_dir = Path(comfy_dir or os.environ.get("OMNI_COMFY_DIR") or "/content/ComfyUI")
        self.llama_url = llama_url.rstrip("/")
        self.comfy_url = comfy_url.rstrip("/")

        self.logs = SanitizedLogBuffer()
        self.loader = ConfigLoader(self.remote_root)
        bundle = self.loader.load_bundle()

        self.vram = vram_manager or VRAMManager(llama_url=self.llama_url, comfy_url=self.comfy_url)
        self.downloader = downloader or ModelDownloader(config_dir=self.remote_root / "config", comfy_dir=self.comfy_dir)
        self.runner = ComfyWorkflowRunner(
            project_root=self.remote_root,
            comfy_url=self.comfy_url,
            quant_tier=self.vram.quant_tier,
        )
        self.char_replacer = AutomatedCharReplacer(runner=self.runner, comfy_dir=self.comfy_dir)
        # Gemma-brain prompt enhancer (official Qwen-Image 2.1 PE system prompts in config/prompts/).
        # `chat_fn` is late-bound so tests / reloads that swap `call_llama_chat` keep working.
        self.prompt_enhancer = PromptEnhancer(
            chat_fn=lambda *a, **k: self.call_llama_chat(*a, **k),
            prompts_dir=self.remote_root / "config" / "prompts",
            settings_fn=lambda: self.runner.presets_cfg.get("prompt_enhancer") or {},
            vision_content_fn=build_openai_vision_content,
        )
        self.policy = AgentPolicyManager(bundle["agent_tools"])
        self.approval_gate = PendingCallGate()
        self.host_tool_gate = PendingCallGate()
        self._chat_completion_fn = chat_completion_fn or self._default_chat_completion
        # Streaming chunk source: injected (tests) or the real `llama-server` SSE stream when
        # the default HTTP client is active. Injected non-stream fakes fall back to one-shot deltas.
        self._chat_stream_fn = chat_stream_fn
        self._comfy_launch_fn = comfy_launch_fn
        self._comfy_restart_fn = comfy_restart_fn
        self._comfy_interrupt_fn = comfy_interrupt_fn or self._default_interrupt_comfy
        self._comfy_proc: subprocess.Popen[Any] | None = None
        self._comfy_restart_lock = threading.Lock()

        self.diagnose_advisor = DiagnoseAdvisor(
            vision_llm_fn=self.call_brain_vision,
            hf_search_fn=search_hf_assets,
        )
        self._cancel_lock = threading.Lock()
        self.active_cancel_events: dict[str, threading.Event] = {}
        self._active_llm_conns: dict[str, http.client.HTTPConnection] = {}
        self._active_comfy_turns: set[str] = set()

        # Async Brain warmup & background ComfyUI / Noct-Q V4 readiness state
        self._boot_lock = threading.Lock()
        self._brain_ready_event = threading.Event()
        self._image_ready_event = threading.Event()

        img_ready_default = (not auto_start_background) if initial_image_ready is None else bool(initial_image_ready)
        if img_ready_default:
            self._image_ready_event.set()
        if not auto_start_background:
            self._brain_ready_event.set()

        self.brain_boot_state: dict[str, Any] = {
            "ready": not auto_start_background,
            "warming": bool(auto_start_background),
            "stage": "Warming up Brain..." if auto_start_background else "Ready",
            "kv_cache_type": self.vram.kv_cache_type,
            "error": None,
        }
        self.image_boot_state: dict[str, Any] = {
            "image_ready": img_ready_default,
            "loading": not img_ready_default,
            "stage": "Noct-Q V4 Ready" if img_ready_default else "Queued for background boot",
            "current_file": None,
            "progress_pct": 100 if img_ready_default else 0,
            "error": None,
        }

        if auto_start_background:
            self.start_background_brain_warmup()
            self.start_background_image_boot(
                trigger_video_prefetch=(os.environ.get("OMNI_PREFETCH_VIDEO") == "1")
            )
        elif os.environ.get("OMNI_PREFETCH_VIDEO") == "1":
            self.start_video_prefetch()

    # ------------------------------------------------------------------
    # Direct CUDA `llama-server` OpenAI-Compatible Client
    # ------------------------------------------------------------------

    def _default_interrupt_comfy(self) -> bool:
        """Send `POST http://127.0.0.1:8188/interrupt` to abort an in-flight ComfyUI render."""
        req = urllib.request.Request(
            f"{self.comfy_url}/interrupt",
            data=b"{}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with _loopback_opener().open(req, timeout=5) as resp:
                resp.read()
                return resp.status == 200
        except Exception:
            return False

    def cancel_turn(self, turn_id: str) -> dict[str, Any]:
        """
        Cancel an active chat/generation turn:
          1. Sets `active_cancel_events[turn_id]`.
          2. Closes any in-flight `llama-server` HTTP connection for `turn_id`.
          3. Calls ComfyUI `POST /interrupt` if a ComfyUI render is active.
        """
        llm_aborted = False
        comfy_should_interrupt = False
        with self._cancel_lock:
            ev = self.active_cancel_events.get(turn_id)
            if ev is None:
                ev = threading.Event()
                self.active_cancel_events[turn_id] = ev
            ev.set()

            conn = self._active_llm_conns.pop(turn_id, None)
            if conn is not None:
                try:
                    if conn.sock is not None:
                        try:
                            conn.sock.shutdown(2)
                        except Exception:
                            pass
                    conn.close()
                    llm_aborted = True
                except Exception:
                    pass

            if turn_id in self._active_comfy_turns or bool(self._active_comfy_turns):
                comfy_should_interrupt = True

        comfy_interrupted = False
        if comfy_should_interrupt:
            comfy_interrupted = bool(self._comfy_interrupt_fn())

        self.logs.add(
            f"Cancelled turn {turn_id} (llm_aborted={llm_aborted}, comfy_interrupted={comfy_interrupted})."
        )
        return {
            "ok": True,
            "turn_id": turn_id,
            "cancelled": True,
            "llm_aborted": llm_aborted,
            "comfy_interrupted": comfy_interrupted,
        }

    def _default_chat_completion(self, payload: dict[str, Any], turn_id: str | None = None) -> dict[str, Any]:
        parsed = urllib.parse.urlparse(self.llama_url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 11434
        body = json.dumps(payload).encode("utf-8")
        conn = http.client.HTTPConnection(host, port, timeout=300)
        if turn_id:
            with self._cancel_lock:
                ev = self.active_cancel_events.get(turn_id)
                if ev is not None and ev.is_set():
                    conn.close()
                    raise RuntimeError("Turn cancelled by user.")
                self._active_llm_conns[turn_id] = conn
        try:
            conn.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            raw = resp.read()
            if resp.status >= 400:
                raise RuntimeError(f"llama-server HTTP {resp.status}: {raw.decode('utf-8', errors='replace')[:300]}")
            return json.loads(raw.decode("utf-8"))
        finally:
            if turn_id:
                with self._cancel_lock:
                    if self._active_llm_conns.get(turn_id) is conn:
                        self._active_llm_conns.pop(turn_id, None)
            try:
                conn.close()
            except Exception:
                pass

    def _default_chat_stream(self, payload: dict[str, Any], turn_id: str | None = None) -> Any:
        """Yield parsed SSE chunks from `llama-server` (`stream: true`). Closing the generator aborts the request."""
        parsed = urllib.parse.urlparse(self.llama_url)
        conn = http.client.HTTPConnection(parsed.hostname or "127.0.0.1", parsed.port or 11434, timeout=300)
        if turn_id:
            with self._cancel_lock:
                ev = self.active_cancel_events.get(turn_id)
                if ev is not None and ev.is_set():
                    conn.close()
                    raise RuntimeError("Turn cancelled by user.")
                self._active_llm_conns[turn_id] = conn
        try:
            conn.request(
                "POST",
                "/v1/chat/completions",
                body=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
            )
            resp = conn.getresponse()
            if resp.status >= 400:
                raw = resp.read()
                raise RuntimeError(f"llama-server HTTP {resp.status}: {raw.decode('utf-8', errors='replace')[:300]}")
            while True:
                line = resp.readline()
                if not line:
                    break
                chunk = parse_chat_stream_line(line)
                if chunk is None:
                    continue
                if chunk.get("done"):
                    break
                yield chunk
        finally:
            if turn_id:
                with self._cancel_lock:
                    if self._active_llm_conns.get(turn_id) is conn:
                        self._active_llm_conns.pop(turn_id, None)
            try:
                conn.close()
            except Exception:
                pass

    def _stream_chat(
        self,
        payload: dict[str, Any],
        turn_id: str | None,
        on_delta: Callable[[str, str], bool | None],
    ) -> tuple[str, str]:
        """
        Stream a chat completion, forwarding `("reasoning" | "content", text)` deltas to
        `on_delta`. If `on_delta` returns True the request is aborted early (router fast-path).
        """
        if self._chat_stream_fn is not None:
            chunks = self._chat_stream_fn(payload)
        else:
            chunks = self._default_chat_stream(payload, turn_id=turn_id)
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        splitter = InlineThinkingSplitter()
        native_reasoning = False
        stop = False

        def forward(kind: str, text: str) -> bool:
            (reasoning_parts if kind == "reasoning" else content_parts).append(text)
            return bool(on_delta(kind, text))

        try:
            for chunk in chunks:
                c_delta, r_delta = extract_stream_delta(chunk)
                if r_delta:
                    native_reasoning = True
                    if forward("reasoning", r_delta):
                        stop = True
                        break
                if c_delta:
                    pieces = [("content", c_delta)] if native_reasoning else splitter.feed(c_delta)
                    for kind, text in pieces:
                        if forward(kind, text):
                            stop = True
                            break
                    if stop:
                        break
            if not stop and not native_reasoning:
                for kind, text in splitter.flush():
                    forward(kind, text)
        finally:
            close = getattr(chunks, "close", None)
            if callable(close):
                close()
        return "".join(content_parts), "".join(reasoning_parts)

    def call_llama_chat(
        self,
        messages: list[dict[str, Any]],
        *,
        enable_thinking: bool = True,
        temperature: float | None = None,
        max_tokens: int | None = None,
        turn_id: str | None = None,
        on_delta: Callable[[str, str], bool | None] | None = None,
    ) -> tuple[str, str]:
        """
        Call `llama-server` `/v1/chat/completions` and return `(content, reasoning_content)`.

        When `on_delta` is given the call streams (`stream: true`) and forwards each
        `("reasoning" | "content", text)` delta live; returning True from `on_delta`
        aborts generation early. Injected non-stream fakes emit one delta per field.
        """
        if turn_id:
            with self._cancel_lock:
                ev = self.active_cancel_events.get(turn_id)
                if ev is not None and ev.is_set():
                    raise RuntimeError("Turn cancelled by user.")
        self.wait_for_brain_ready(timeout=240.0)
        self.vram.acquire_brain()
        can_stream = self._chat_stream_fn is not None or self._chat_completion_fn == self._default_chat_completion
        payload = build_chat_completion_payload(
            messages=messages,
            enable_thinking=enable_thinking,
            model=self.vram.brain_model,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=bool(on_delta is not None and can_stream),
        )
        if on_delta is not None and can_stream:
            return self._stream_chat(payload, turn_id, on_delta)
        if self._chat_completion_fn == self._default_chat_completion:
            data = self._default_chat_completion(payload, turn_id=turn_id)
        else:
            data = self._chat_completion_fn(payload)
        content, reasoning = extract_chat_completion_response(data)
        if on_delta is not None:
            if reasoning and not on_delta("reasoning", reasoning) and content:
                on_delta("content", content)
            elif not reasoning and content:
                on_delta("content", content)
        return content, reasoning

    def call_brain_vision(self, prompt: str, image_b64: str | None = None) -> str:
        """
        Run Vision + full Thinking analysis on `llama-server` (used by `Diagnose / Fix`
        and automated Vision inspection). Keeps full Thinking enabled.
        """
        images = [("image/png", image_b64)] if image_b64 else None
        msg = {"role": "user", "content": build_openai_vision_content(prompt, images)}
        content, _ = self.call_llama_chat(
            [msg],
            enable_thinking=True,
            temperature=0.3,
        )
        return content

    # Backwards-compatible alias if external callers reference the old method name
    call_ollama_vision = call_brain_vision

    def _attach_images_to_messages(
        self,
        messages: list[dict[str, Any]],
        attachments: list[dict[str, Any]] | None,
    ) -> list[dict[str, Any]]:
        if not attachments or not messages:
            return messages
        imgs: list[tuple[str, str]] = []
        for att in attachments:
            mime = str(att.get("mime", ""))
            if mime.startswith("image/") and att.get("data_b64"):
                imgs.append((mime, str(att["data_b64"])))
        if not imgs:
            return messages
        updated = [dict(m) for m in messages]
        last_text = str(updated[-1].get("content") or "")
        updated[-1]["content"] = build_openai_vision_content(last_text, imgs[:3])
        return updated

    def _call_direct_chat_with_thinking(
        self,
        scratchpad: list[dict[str, Any]],
        ctx: dict[str, Any],
    ) -> str:
        """Run a full-Thinking conversational Chat turn and wrap it cleanly for `AgentLoop`."""
        system_prompt = (
            "You are Omni-AI Studio, an uncensored multimodal assistant powered by Gemma 4 31B Heretic.\n"
            "Provide a clear, thorough, direct answer to the user's request. "
            "You can see the earlier turns of this conversation; use them to resolve references like 'it' or 'that image'."
        )
        messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        for item in scratchpad:
            role = "assistant" if item["role"] == "tool" else item["role"]
            content = (
                f"[Tool {item.get('tool')} observation]\n{item['content']}"
                if item["role"] == "tool"
                else str(item["content"])
            )
            messages.append({"role": role, "content": content})
        chat_atts = ctx.get("attachments")
        if not chat_atts:
            # Follow-up like "what's wrong with that image?": let the brain see the last image of this chat.
            prev = self._context_image_attachment(ctx)
            chat_atts = [prev] if prev else None
        messages = self._attach_images_to_messages(messages, chat_atts)

        emit = ctx.get("emit") if callable(ctx.get("emit")) else None
        answering = {"started": False}

        def on_delta(kind: str, text: str) -> bool:
            if emit is None:
                return False
            if kind == "reasoning":
                emit({"type": "thinking_delta", "text": text})
            else:
                if not answering["started"]:
                    answering["started"] = True
                    emit({"type": "stage", "text": "Answering..."})
                emit({"type": "token", "text": text})
            return False

        if emit is not None:
            emit({"type": "stage", "text": "Thinking..."})
        answer, reasoning = self.call_llama_chat(
            messages,
            enable_thinking=True,
            turn_id=str(ctx.get("turn_id") or "") or None,
            on_delta=on_delta if emit is not None else None,
        )
        return json.dumps(
            {
                "action": "final",
                "thought": reasoning,
                "response": answer,
                # Tells AgentLoop the thinking + answer already reached the UI live.
                "streamed": emit is not None,
            },
            ensure_ascii=False,
        )

    def _context_image_attachment(self, ctx: dict[str, Any]) -> dict[str, Any] | None:
        """Most recent image of this chat (generated or uploaded) sent by the UI as `context_image`."""
        img = ctx.get("context_image")
        if isinstance(img, dict) and img.get("data_b64"):
            return {"mime": str(img.get("mime") or "image/png"), "data_b64": str(img["data_b64"])}
        return None

    def collect_reference_images(self, ctx: dict[str, Any], limit: int = 3) -> list[tuple[str, str]]:
        """Images to edit/animate: this turn's attachments, else the previous image of the chat."""
        refs: list[tuple[str, str]] = []
        for att in ctx.get("attachments") or []:
            if str(att.get("mime", "")).startswith("image/") and att.get("data_b64"):
                refs.append((str(att["mime"]), str(att["data_b64"])))
        if not refs:
            prev = self._context_image_attachment(ctx)
            if prev:
                refs.append((prev["mime"], prev["data_b64"]))
        return refs[:limit]

    def stage_reference_images(self, refs: list[tuple[str, str]]) -> list[Path]:
        """Write reference images into ComfyUI's RAM input dir (`/dev/shm/omni_in`) as PNG."""
        SHM_IN.mkdir(parents=True, exist_ok=True)
        tag = uuid.uuid4().hex[:8]
        staged: list[Path] = []
        for idx, (_mime, data) in enumerate(refs, start=1):
            raw = base64.b64decode(data.split(",", 1)[-1])
            path = SHM_IN / f"omni_ref_{tag}_{idx}.png"
            try:
                from PIL import Image  # type: ignore

                import io as _io

                with Image.open(_io.BytesIO(raw)) as im:
                    im.load()
                    has_alpha = "A" in im.mode or "transparency" in im.info
                    im.convert("RGBA" if has_alpha else "RGB").save(path, format="PNG")
            except Exception:
                path.write_bytes(raw)
            staged.append(path)
        return staged

    @staticmethod
    def _unstage(paths: list[Path]) -> None:
        for p in paths:
            try:
                p.unlink()
            except Exception:
                pass

    def _planner_fn(self, scratchpad: list[dict[str, Any]], ctx: dict[str, Any]) -> str:
        """
        Agent planner with per-request Thinking control:
          - Explicit Chat mode (`mode == "Chat"`): full Thinking enabled (`enable_thinking=True`).
          - Internal fast JSON tool-routing steps: Thinking disabled (`enable_thinking=False`,
            `reasoning_budget=0`) for minimal per-turn latency.
          - If the fast router classifies a step-1 prompt as pure conversational chat
            (`{"action": "chat"}`), escalates cleanly to full-Thinking Chat generation.
        """
        mode = str(ctx.get("mode", "Auto"))
        if mode == "Chat":
            return self._call_direct_chat_with_thinking(scratchpad, ctx)

        n_att = sum(1 for a in (ctx.get("attachments") or []) if str(a.get("mime", "")).startswith("image/"))
        has_prev_image = self._context_image_attachment(ctx) is not None
        system_prompt = (
            "You are the fast JSON tool router for Omni-AI Studio (Gemma 4 31B Heretic).\n"
            f"Studio toggles: quality={ctx.get('quality','Balanced')}, mode={mode}, "
            f"style={ctx.get('style','Auto')}, audio={ctx.get('audio','Auto')}, "
            f"aspect={ctx.get('aspect','Auto')}, web_search={ctx.get('web_search',False)}, "
            f"active_loras={ctx.get('active_loras',[])}.\n"
            f"Images attached to this message: {n_att}. "
            f"Previous image from this chat available as an edit reference: {'yes' if has_prev_image else 'no'}.\n"
            "You can see the earlier turns of this conversation; resolve references such as 'it', 'her' or 'that image' from them.\n"
            "Available tools: generate_image, edit_image, generate_video, add_audio, ffprobe_inspect, "
            "ffmpeg_process, run_python, search_hf_assets, install_hf_asset, web_search, read_webpage_text.\n"
            "Image rules:\n"
            "- edit_image (args {\"prompt\": \"<edit request>\"}) when the user wants an attached image, or the previous image of this chat, changed. "
            "It needs an image: only use it when one is attached or available.\n"
            "- generate_image (args {\"prompt\": \"<request>\", \"continue_previous\": true|false}) for a brand-new picture; "
            "set continue_previous=true only when iterating on the previous GENERATED image without a reference image.\n"
            "- `prompt` = the user's own intent in plain words (resolve references from the conversation, keep named details, under 120 words). "
            "Do NOT embellish, translate, or add quality tags: a dedicated prompt enhancer expands it afterwards. "
            "If the user says not to refine/enhance their prompt, add \"refine\": false to args.\n"
            "- After a tool result contains media_delivered, finish with ONE short sentence; never repeat the prompt.\n"
            "Respond STRICTLY as a single JSON object (no prose outside JSON):\n"
            '- If a tool is needed: {"action":"tool_call","thought":"brief plan","tool":"<name>","args":{...}}\n'
            '- If NO tool is needed and this is a direct conversational/reasoning question: {"action":"chat","thought":"direct chat"}\n'
            '- Once media_delivered is confirmed or tools finished: {"action":"final","thought":"brief summary","response":"your helpful direct answer"}\n'
        )
        messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        for item in scratchpad:
            role = "assistant" if item["role"] == "tool" else item["role"]
            content = (
                f"[Tool {item.get('tool')} observation]\n{item['content']}"
                if item["role"] == "tool"
                else str(item["content"])
            )
            messages.append({"role": role, "content": content})
        messages = self._attach_images_to_messages(messages, ctx.get("attachments"))

        # Fast JSON routing step: thinking disabled (`enable_thinking=False`, `reasoning_budget=0`),
        # output capped at `agent_limits.router_max_tokens`, and streamed so a
        # `{"action":"chat"` decision aborts generation after a handful of tokens.
        route_buf: list[str] = []

        def route_watch(kind: str, text: str) -> bool:
            if kind != "content":
                return False
            route_buf.append(text)
            return bool(_ROUTE_CHAT_PREFIX.search("".join(route_buf)))

        raw_reply, _ = self.call_llama_chat(
            messages,
            enable_thinking=False,
            temperature=0.3,
            max_tokens=self.policy.router_max_tokens,
            turn_id=str(ctx.get("turn_id") or "") or None,
            on_delta=route_watch,
        )

        # If the fast router decided this is pure Chat (no tools required), run full-Thinking Chat
        if _ROUTE_CHAT_PREFIX.search(raw_reply):
            return self._call_direct_chat_with_thinking(scratchpad, ctx)
        try:
            stripped = raw_reply.strip()
            s, e = stripped.find("{"), stripped.rfind("}")
            if s != -1 and e > s:
                parsed = json.loads(stripped[s : e + 1])
                if isinstance(parsed, dict) and parsed.get("action") == "chat":
                    return self._call_direct_chat_with_thinking(scratchpad, ctx)
        except Exception:
            pass

        # If parse_agent_action falls back to plain text on step 1 with no tool calls, return as-is
        _ = parse_agent_action(raw_reply)
        return raw_reply

    # ------------------------------------------------------------------
    # UI-First Async Brain Warmup & Background ComfyUI / Noct-Q V4 Boot
    # ------------------------------------------------------------------

    def start_background_brain_warmup(self) -> None:
        """Asynchronously wait for `llama-server` health and run a fast 1-token warmup (with L4 q8_0->q4_0 fallback)."""
        with self._boot_lock:
            self._brain_ready_event.clear()
            self.brain_boot_state = {
                "ready": False,
                "warming": True,
                "stage": "Starting CUDA llama-server...",
                "kv_cache_type": self.vram.kv_cache_type,
                "error": None,
            }

        def _warmup_request() -> None:
            payload = build_chat_completion_payload(
                messages=[{"role": "user", "content": "Reply OK."}],
                enable_thinking=False,
                model=self.vram.brain_model,
                max_tokens=4,
                temperature=0.1,
            )
            self._chat_completion_fn(payload)

        def worker() -> None:
            try:
                deadline = time.time() + 180.0
                healthy = False
                while time.time() < deadline:
                    if self.vram.is_llama_healthy(timeout=2.0):
                        healthy = True
                        break
                    time.sleep(0.5)

                if not healthy:
                    with self._boot_lock:
                        self.brain_boot_state["stage"] = "Starting llama-server (auto-retry)..."
                    self.vram.acquire_brain()

                with self._boot_lock:
                    self.brain_boot_state["stage"] = "Running async Brain warmup..."

                try:
                    _warmup_request()
                    self.vram.mark_brain_running(self.vram.kv_cache_type)
                except Exception as warm_exc:
                    if not self.vram.is_studio_high_vram and self.vram.kv_cache_type != "q4_0":
                        self.logs.add(f"L4 VRAM pressure during warmup ({warm_exc}); falling back to q4_0 KV cache.")
                        with self._boot_lock:
                            self.brain_boot_state["stage"] = "Falling back to q4_0 KV cache on L4..."
                        self.vram.fallback_to_q4_kv_cache()
                        _warmup_request()
                    else:
                        raise

                with self._boot_lock:
                    self.brain_boot_state = {
                        "ready": True,
                        "warming": False,
                        "stage": "Brain Ready",
                        "kv_cache_type": self.vram.kv_cache_type,
                        "error": None,
                    }
            except Exception as exc:
                self.logs.add(f"Async Brain warmup error: {exc}")
                with self._boot_lock:
                    self.brain_boot_state = {
                        "ready": False,
                        "warming": False,
                        "stage": "Warmup failed",
                        "kv_cache_type": self.vram.kv_cache_type,
                        "error": str(exc),
                    }
            finally:
                self._brain_ready_event.set()

        threading.Thread(target=worker, daemon=True, name="omni-brain-warmup").start()

    def wait_for_brain_ready(self, timeout: float = 240.0) -> None:
        if self._brain_ready_event.is_set():
            return
        if not self._brain_ready_event.wait(timeout=timeout):
            raise TimeoutError(f"Brain warmup did not complete within {timeout}s.")

    def _is_comfy_healthy(self, timeout: float = 2.0) -> bool:
        try:
            with _loopback_opener().open(f"{self.comfy_url}/system_stats", timeout=timeout) as r:
                return r.status == 200
        except Exception:
            return False

    def _launch_comfyui_process(self) -> None:
        if self._comfy_launch_fn is not None:
            self._comfy_launch_fn()
            return

        for d in (SHM_IN, SHM_OUT, SHM_TMP):
            d.mkdir(parents=True, exist_ok=True)

        proc = subprocess.Popen(
            [
                sys.executable,
                "main.py",
                "--listen",
                "127.0.0.1",
                "--port",
                "8188",
                "--input-directory",
                str(SHM_IN),
                "--output-directory",
                str(SHM_OUT),
                "--temp-directory",
                str(SHM_TMP),
                "--disable-metadata",
                "--dont-print-server",
                "--preview-method",
                "none",
            ],
            cwd=str(self.comfy_dir),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        self._comfy_proc = proc
        for _ in range(90):
            if self._is_comfy_healthy(timeout=2.0):
                return
            time.sleep(1.0)
        raise RuntimeError("ComfyUI headless API failed to come online on 127.0.0.1:8188.")

    def restart_comfyui(self) -> None:
        """Stop and cleanly relaunch ComfyUI so lazily installed custom nodes are registered."""
        with self._comfy_restart_lock:
            if self._comfy_restart_fn is not None:
                self._comfy_restart_fn()
                self.vram.mark_comfy_restarted()
                return

            if self._comfy_proc is not None and self._comfy_proc.poll() is None:
                try:
                    self._comfy_proc.terminate()
                    self._comfy_proc.wait(timeout=8)
                except Exception:
                    try:
                        self._comfy_proc.kill()
                    except Exception:
                        pass
                finally:
                    self._comfy_proc = None

            try:
                subprocess.run(["pkill", "-TERM", "-f", "ComfyUI/main.py"], check=False, capture_output=True, timeout=5)
                subprocess.run(["pkill", "-TERM", "-f", "main.py --listen 127.0.0.1 --port 8188"], check=False, capture_output=True, timeout=5)
            except Exception:
                pass

            deadline = time.time() + 10.0
            while time.time() < deadline:
                if not self._is_comfy_healthy(timeout=1.0):
                    break
                time.sleep(0.3)

            self._launch_comfyui_process()
            self.vram.mark_comfy_restarted()
            self.logs.add("Restarted ComfyUI cleanly to register newly installed custom nodes.")

    def ensure_custom_nodes_and_restart(self, groups: tuple[str, ...]) -> list[str]:
        """Install missing ComfyUI custom nodes for `groups` and restart ComfyUI if any were added."""
        newly_installed = self.downloader.install_custom_node_groups(groups=groups)
        if newly_installed:
            self.logs.add(f"Lazily installed ComfyUI custom nodes {newly_installed}; restarting ComfyUI...")
            self.restart_comfyui()
        return newly_installed

    def start_background_image_boot(self, trigger_video_prefetch: bool = False) -> dict[str, Any]:
        """
        Download `boot_image` (`Noct-Q V4` + Heretic CLIP + VAE), install ONLY `boot`
        ComfyUI custom nodes (`ComfyUI-VideoHelperSuite`, `ComfyUI-KJNodes`), and
        launch ComfyUI in the background while reporting live progress via `GET /api/status`.
        """
        with self._boot_lock:
            self._image_ready_event.clear()
            self.image_boot_state = {
                "image_ready": False,
                "loading": True,
                "stage": "Setting up ComfyUI...",
                "current_file": None,
                "progress_pct": 5,
                "error": None,
            }

        def _update_img_state(**kwargs: Any) -> None:
            with self._boot_lock:
                self.image_boot_state.update(kwargs)

        def worker() -> None:
            try:
                if not self.comfy_dir.exists():
                    _update_img_state(stage="Cloning ComfyUI...", progress_pct=10)
                    subprocess.run(
                        ["git", "clone", "--depth", "1", "https://github.com/comfyanonymous/ComfyUI.git", str(self.comfy_dir)],
                        check=True,
                        capture_output=True,
                        text=True,
                    )
                    _update_img_state(stage="Installing ComfyUI deps...", progress_pct=20)
                    pip_install_filtered(self.comfy_dir / "requirements.txt")

                # Boot installs ONLY `boot` custom nodes; `video` and `audio` nodes are deferred!
                _update_img_state(stage="Installing boot custom nodes...", progress_pct=25)
                self.downloader.install_custom_node_groups(groups=("boot",))

                def on_dl_progress(done_count: int, total_count: int, filename: str) -> None:
                    pct = 30 + int((done_count / max(1, total_count)) * 55)
                    _update_img_state(
                        stage=f"Downloading {filename}...",
                        current_file=filename,
                        progress_pct=min(85, pct),
                    )

                _update_img_state(stage="Downloading Noct-Q V4...", progress_pct=30)
                self.downloader.ensure_model_group(
                    "boot_image",
                    tier=self.vram.quant_tier,
                    on_file_progress=on_dl_progress,
                )

                _update_img_state(stage="Launching headless ComfyUI...", current_file=None, progress_pct=90)
                self._launch_comfyui_process()

                _update_img_state(
                    image_ready=True,
                    loading=False,
                    stage="Noct-Q V4 Ready",
                    current_file=None,
                    progress_pct=100,
                    error=None,
                )
                self._image_ready_event.set()
                self.logs.add("Background ComfyUI + Noct-Q V4 boot complete.")

                if trigger_video_prefetch:
                    self.start_video_prefetch()
            except Exception as exc:
                self.logs.add(f"Background ComfyUI/Noct-Q V4 boot failed: {exc}")
                _update_img_state(
                    image_ready=False,
                    loading=False,
                    stage="Image boot failed",
                    error=str(exc),
                )
                self._image_ready_event.set()

        threading.Thread(target=worker, daemon=True, name="omni-image-boot").start()
        with self._boot_lock:
            return dict(self.image_boot_state)

    def wait_for_image_ready(self, timeout: float = 600.0) -> None:
        """Block cleanly until background Noct-Q V4 + ComfyUI boot finishes if triggered early."""
        if not self._image_ready_event.is_set():
            self.logs.add("Waiting for background Noct-Q V4 & ComfyUI initialization...")
            signaled = self._image_ready_event.wait(timeout=timeout)
            if not signaled:
                raise TimeoutError(f"Background Noct-Q V4 / ComfyUI boot timed out after {timeout}s.")
        with self._boot_lock:
            if not self.image_boot_state.get("image_ready"):
                err = self.image_boot_state.get("error") or "ComfyUI / Noct-Q V4 is not ready."
                raise RuntimeError(f"Image engine failed to initialize: {err}")

    def start_video_prefetch(self) -> dict[str, Any]:
        """Trigger background installation of deferred video/audio custom nodes + Wan 2.2 & MMAudio weights."""
        def _prepare_deferred_nodes() -> list[str]:
            # Ensure base ComfyUI boot is finished before restarting ComfyUI for lazy video/audio nodes
            self.wait_for_image_ready(timeout=600.0)
            return self.ensure_custom_nodes_and_restart(("video", "audio"))

        return self.downloader.start_background_video_prefetch(
            tier=self.vram.quant_tier,
            on_prepare_nodes=_prepare_deferred_nodes,
        )

    # ------------------------------------------------------------------
    # Tool Executors
    # ------------------------------------------------------------------

    def _read_and_wipe_output(self, filepath: Path, mime: str) -> dict[str, Any]:
        raw = filepath.read_bytes()
        b64 = base64.b64encode(raw).decode("ascii")
        try:
            filepath.unlink()
        except Exception:
            pass
        return {"mime": mime, "filename": filepath.name, "data_b64": b64, "bytes": len(raw)}

    def _build_tool_executors(self, ctx: dict[str, Any]) -> dict[str, Any]:
        turn_id = str(ctx.get("turn_id") or "")
        preset = str(ctx.get("quality", "Balanced"))
        style = str(ctx.get("style", "Auto"))
        preferred_image_pipeline = str(ctx.get("image_pipeline", "")).strip()
        aspect = str(ctx.get("aspect", "16:9"))
        if aspect == "Auto":
            aspect = "16:9"
        extra_loras = ctx.get("active_loras") or []

        def _submit_comfy(graph: dict[str, Any]) -> dict[str, Any]:
            if turn_id:
                with self._cancel_lock:
                    self._active_comfy_turns.add(turn_id)
            try:
                return self.runner.submit_and_wait(graph)
            finally:
                if turn_id:
                    with self._cancel_lock:
                        self._active_comfy_turns.discard(turn_id)

        pe_cfg = dict(self.runner.presets_cfg.get("prompt_enhancer") or {})
        raw_aspect = str(ctx.get("aspect", "Auto"))

        def _ui_flag(key: str, default: bool) -> bool:
            val = ctx.get(key)
            return default if val is None else bool(val)

        # UI toggles ("Refine prompt" / "Thinking") win; an explicit "don't refine" in the
        # user's words (router sets args.refine=false) can only turn refinement off.
        def _want_refine(args: dict[str, Any]) -> bool:
            return _ui_flag("pe_refine", bool(pe_cfg.get("refine", True))) and args.get("refine") is not False

        _NON_RENDER_ARGS = {"prompt", "positive_prompt", "refine", "thinking", "continue_previous", "style_applied"}

        def exec_generate_image(args: dict[str, Any]) -> dict[str, Any]:
            use_anime = (
                style == "Anime"
                or preferred_image_pipeline == "image_anime_sdxl"
                or str(args.get("workflow", "")).startswith("anime")
            )
            wf_name = "anime_sdxl_t2i" if use_anime else "noctq_t2i"
            user_prompt = str(args.get("prompt", "")).strip()

            # 1) Prompt enhancement on the Gemma brain (the brain is resident; no VRAM swap needed yet).
            #    Anime SDXL needs tag-style prompts, so the Qwen paragraph rewriter is skipped there.
            enh = None
            if user_prompt and not use_anime and _want_refine(args):
                style_cfg = (self.runner.presets_cfg.get("styles") or {}).get(style) or {}
                direction = str(style_cfg.get("pe_direction") or "")
                prior = str(ctx.get("last_final_prompt") or "") if args.get("continue_previous") else ""
                self.logs.add("Refining image prompt with Gemma (T2I prompt enhancer)")
                enh = self.prompt_enhancer.enhance_t2i(
                    user_prompt,
                    style_direction=direction,
                    prior_prompt=prior,
                    aspect_hint="" if raw_aspect == "Auto" else raw_aspect,
                    thinking=_ui_flag("pe_thinking", bool(pe_cfg.get("thinking_t2i", True))),
                    turn_id=turn_id or None,
                )
                if not enh.refined:
                    self.logs.add(f"Prompt enhancer fallback: {enh.note}")
            refined = bool(enh and enh.refined)
            final_prompt = enh.prompt if refined and enh else user_prompt

            # 2) Aspect: explicit UI choice > enhancer's wh_ratio (Auto) > 16:9
            eff_aspect = aspect
            if raw_aspect == "Auto" and refined and enh and enh.wh_ratio:
                eff_aspect = nearest_aspect_key(enh.wh_ratio, list(self.runner.presets_cfg["aspect_ratios"])) or aspect

            self.wait_for_image_ready()
            if use_anime:
                self.downloader.ensure_model_group("lazy_anime", tier=self.vram.quant_tier)
            self.vram.acquire_image()
            self.logs.add(f"Generating image via {wf_name} ({preset}, {eff_aspect})")
            render_args = {k: v for k, v in args.items() if k not in _NON_RENDER_ARGS}
            graph = self.runner.hydrate(
                wf_name,
                overrides={"positive_prompt": final_prompt, "style_applied": refined, **render_args},
                extra_loras=extra_loras,
                preset_name=preset,
                style_name=style,
                aspect_ratio=eff_aspect,
            )
            res = _submit_comfy(graph)
            if not res["files"]:
                return {"ok": False, "error": "ComfyUI returned no output image."}
            out_file = SHM_OUT / res["files"][0]["filename"]
            media = self._read_and_wipe_output(out_file, "image/png")
            media.update(
                {
                    "kind": "image",
                    "workflow": wf_name,
                    "original_prompt": user_prompt,
                    "final_prompt": final_prompt,
                    "prompt_refined": refined,
                    "pe_note": enh.note if enh else "",
                    "pe_thinking": (enh.thinking if enh else "")[:6000],
                    "params": {"preset": preset, "style": style, "aspect": eff_aspect, **args},
                }
            )
            tail = f" Refined prompt: {final_prompt[:700]}" if refined else (f" (enhancer: {enh.note})" if enh else "")
            return {"ok": True, "summary": f"Generated image ({wf_name}).{tail}", "media": media}

        def exec_edit_image(args: dict[str, Any]) -> dict[str, Any]:
            refs = self.collect_reference_images(ctx)
            if not refs:
                return {
                    "ok": False,
                    "error": "edit_image needs an image: attach one (paperclip / drag-drop / paste) or use an image generated earlier in this chat.",
                }
            instruction = str(args.get("prompt", "")).strip()
            if not instruction:
                return {"ok": False, "error": "edit_image needs a prompt describing the edit."}

            enh = None
            if _want_refine(args):
                self.logs.add(f"Refining edit instruction with Gemma vision ({len(refs)} image(s))")
                enh = self.prompt_enhancer.enhance_edit(
                    instruction,
                    refs,
                    thinking=_ui_flag("pe_thinking", bool(pe_cfg.get("thinking_edit", True))),
                    turn_id=turn_id or None,
                )
                if not enh.refined:
                    self.logs.add(f"Prompt enhancer fallback: {enh.note}")
            refined = bool(enh and enh.refined)
            final_prompt = enh.prompt if refined and enh else instruction

            self.wait_for_image_ready()
            self.vram.acquire_image()
            staged = self.stage_reference_images(refs)
            try:
                self.logs.add(f"Editing image via noctq_edit ({preset}, {len(staged)} ref image(s))")
                render_args = {k: v for k, v in args.items() if k not in _NON_RENDER_ARGS}
                for idx, path in enumerate(staged, start=1):
                    render_args[f"ref_image_{idx}"] = path.name
                graph = self.runner.hydrate(
                    "noctq_edit",
                    overrides={"positive_prompt": final_prompt, "style_applied": True, **render_args},
                    extra_loras=extra_loras,
                    preset_name=preset,
                    style_name=style,
                    aspect_ratio=aspect,
                )
                res = _submit_comfy(graph)
            finally:
                self._unstage(staged)
            if not res["files"]:
                return {"ok": False, "error": "ComfyUI edit returned no image."}
            out_file = SHM_OUT / res["files"][0]["filename"]
            media = self._read_and_wipe_output(out_file, "image/png")
            media.update(
                {
                    "kind": "image",
                    "workflow": "noctq_edit",
                    "original_prompt": instruction,
                    "final_prompt": final_prompt,
                    "prompt_refined": refined,
                    "pe_note": enh.note if enh else "",
                    "pe_thinking": (enh.thinking if enh else "")[:6000],
                    "params": {"preset": preset, **{k: v for k, v in args.items() if k != "refine"}},
                }
            )
            tail = f" Refined instruction: {final_prompt[:700]}" if refined else (f" (enhancer: {enh.note})" if enh else "")
            return {"ok": True, "summary": f"Edited image with Noct-Q V4.{tail}", "media": media}

        def exec_generate_video(args: dict[str, Any]) -> dict[str, Any]:
            self.wait_for_image_ready()
            wf_name = str(args.get("workflow", "wan22_i2v"))
            # Lazily install deferred `video` custom nodes & restart ComfyUI if newly added
            self.ensure_custom_nodes_and_restart(("video",))
            self.downloader.ensure_model_group("lazy_video_core", tier=self.vram.quant_tier)
            if wf_name == "wan22_t2v":
                self.downloader.ensure_model_group("lazy_video_t2v", tier=self.vram.quant_tier)
                self.downloader.ensure_compatible_loras("wan22_t2v")
            elif wf_name in ("wan22_char_replace", "wan22_restyle"):
                self.downloader.ensure_model_group("lazy_video_animate", tier=self.vram.quant_tier)
                self.downloader.ensure_compatible_loras("wan22_animate")
            else:
                self.downloader.ensure_model_group("lazy_video_i2v", tier=self.vram.quant_tier)
                self.downloader.ensure_compatible_loras("wan22_i2v")
            self.vram.acquire_video()
            self.logs.add(f"Generating video via {wf_name} ({preset}, {aspect})")
            vid_overrides: dict[str, Any] = {"positive_prompt": args.get("prompt", ""), **args}
            # Attached image (or the chat's previous image) becomes the start frame / keyframe / character ref.
            ref_key = {
                "wan22_i2v": "start_image",
                "wan22_restyle": "styled_keyframe",
                "wan22_char_replace": "ref_character_image",
            }.get(wf_name)
            staged_vid: list[Path] = []
            if ref_key and ref_key not in vid_overrides:
                vid_refs = self.collect_reference_images(ctx, limit=1)
                if vid_refs:
                    staged_vid = self.stage_reference_images(vid_refs)
                    vid_overrides[ref_key] = staged_vid[0].name
            try:
                graph = self.runner.hydrate(
                    wf_name,
                    overrides=vid_overrides,
                    extra_loras=extra_loras,
                    preset_name=preset,
                    style_name=style,
                    aspect_ratio=aspect,
                )
                res = _submit_comfy(graph)
            finally:
                self._unstage(staged_vid)
            if not res["files"]:
                return {"ok": False, "error": "ComfyUI video returned no MP4."}
            out_file = SHM_OUT / res["files"][0]["filename"]
            media = self._read_and_wipe_output(out_file, "video/mp4")
            media.update({"kind": "video", "workflow": wf_name, "params": {"preset": preset, "aspect": aspect, **args}})
            return {"ok": True, "summary": f"Generated video ({wf_name}).", "media": media}

        def exec_add_audio(args: dict[str, Any]) -> dict[str, Any]:
            self.wait_for_image_ready()
            # Lazily install deferred `audio` custom nodes & restart ComfyUI if newly added
            self.ensure_custom_nodes_and_restart(("audio",))
            self.downloader.ensure_model_group("lazy_audio", tier=self.vram.quant_tier)
            self.vram.acquire_video()
            graph = self.runner.hydrate("mmaudio_mux", overrides=args, preset_name=preset)
            res = _submit_comfy(graph)
            if not res["files"]:
                return {"ok": False, "error": "MMAudio returned no output."}
            out_file = SHM_OUT / res["files"][0]["filename"]
            media = self._read_and_wipe_output(out_file, "video/mp4")
            media.update({"kind": "video", "workflow": "mmaudio_mux", "params": args})
            return {"ok": True, "summary": "Synthesized and muxed MMAudio v2 track.", "media": media}

        def exec_ffprobe(args: dict[str, Any]) -> dict[str, Any]:
            return ffprobe_inspect(args["input_path"])

        def exec_ffmpeg(args: dict[str, Any]) -> dict[str, Any]:
            return run_ffmpeg_action(str(args.get("action", "")), args)

        def exec_python(args: dict[str, Any]) -> dict[str, Any]:
            return run_sandboxed_python(
                code=str(args.get("code", "")),
                timeout_seconds=int(self.policy.limits.get("python_timeout_seconds", 60)),
                max_memory_mb=int(self.policy.limits.get("python_max_memory_mb", 2048)),
            )

        def exec_search_hf(args: dict[str, Any]) -> dict[str, Any]:
            return search_hf_assets(
                query=str(args.get("query", "")),
                asset_kind=str(args.get("asset_kind", "lora")),
                limit=int(args.get("limit", 5)),
            )

        def exec_install_hf(args: dict[str, Any]) -> dict[str, Any]:
            self.logs.add(f"Installing ephemeral HF asset {args.get('repo_id')}/{args.get('repo_file')}")
            return install_hf_asset(
                repo_id=str(args["repo_id"]),
                repo_file=str(args["repo_file"]),
                asset_kind=str(args.get("asset_kind", "lora")),
                compatible_with=args.get("compatible_with"),
                comfy_dir=self.comfy_dir,
                comfy_url=self.comfy_url,
            )

        return {
            "generate_image": exec_generate_image,
            "edit_image": exec_edit_image,
            "generate_video": exec_generate_video,
            "add_audio": exec_add_audio,
            "ffprobe_inspect": exec_ffprobe,
            "ffmpeg_process": exec_ffmpeg,
            "run_python": exec_python,
            "search_hf_assets": exec_search_hf,
            "install_hf_asset": exec_install_hf,
        }

    # ------------------------------------------------------------------
    # Maintenance, Wipe & Config Hot-Reload
    # ------------------------------------------------------------------

    def wipe_all_ephemeral(self) -> dict[str, Any]:
        """Wipe `/dev/shm/omni_*`, `/dev/shm/llama_tmp`, HF caches, VRAM caches, and volatile log ring buffer."""
        self.vram.release_all()
        self.logs.clear()
        for folder in (
            SHM_IN,
            SHM_OUT,
            SHM_TMP,
            Path("/dev/shm/llama_tmp"),
            Path("/dev/shm/ollama_tmp"),
            Path("/root/.cache/huggingface"),
        ):
            if folder.exists():
                shutil.rmtree(folder, ignore_errors=True)
            if str(folder).startswith("/dev/shm/omni_"):
                folder.mkdir(parents=True, exist_ok=True)
        return {
            "ok": True,
            "drive_mounted": Path("/content/drive/MyDrive").exists(),
            "hf_cache_exists": Path("/root/.cache/huggingface").exists(),
            "logs_count": len(self.logs.tail()),
        }

    def reload_bundle(self, bundle: dict[str, Any]) -> dict[str, Any]:
        """Write refreshed YAML configs + workflows into ephemeral `/content/omni_remote` and reload."""
        cfg_dir = self.remote_root / "config"
        wf_dir = self.remote_root / "workflows"
        cfg_dir.mkdir(parents=True, exist_ok=True)
        wf_dir.mkdir(parents=True, exist_ok=True)
        for name in ("models", "loras", "presets", "agent_tools"):
            if name in bundle:
                (cfg_dir / f"{name}.yaml").write_text(dump_yaml_text(bundle[name]), encoding="utf-8")
        for wf_name, wf_data in (bundle.get("workflows") or {}).items():
            (wf_dir / f"{wf_name}.json").write_text(json.dumps(wf_data, indent=2), encoding="utf-8")
        self.downloader.reload()
        self.runner.reload_configs()
        new_bundle = self.loader.load_bundle()
        self.policy = AgentPolicyManager(new_bundle["agent_tools"])
        return {"ok": True, "remote_synced": True}

    def _active_brain_summary(self) -> dict[str, Any]:
        cfg = self.vram.llama_config or {}
        brain_id = str(cfg.get("brain_id") or "brain_gemma4_heretic")
        models = self.downloader.models_cfg.get("models", {})
        entry = models.get(brain_id) or {}
        tier = self.vram.quant_tier
        specs = entry.get(tier) or entry.get("l4") or []
        llm_file = Path(str(cfg.get("model_path") or (specs[0]["repo_file"] if specs else ""))).name
        # Derive compact quant tag such as i1-IQ4_XS or Q8_0
        quant_tag = tier.upper()
        for part in llm_file.replace(".gguf", "").split("."):
            if any(k in part.upper() for k in ("IQ", "Q4", "Q5", "Q6", "Q8", "BF16", "F16")):
                quant_tag = part
        return {
            "id": brain_id,
            "display_name": str(entry.get("display_name") or brain_id),
            "quant_file": llm_file,
            "quant_tag": quant_tag,
            "quant_tier": tier,
            "kv_cache_type": self.vram.kv_cache_type,
            "ctx_size": int(cfg.get("ctx_size") or self.vram.default_ctx_size),
        }

    def status(self) -> dict[str, Any]:
        with self._boot_lock:
            brain_boot = dict(self.brain_boot_state)
            image_boot = dict(self.image_boot_state)
        return {
            "connected": True,
            "brain_ready": bool(brain_boot.get("ready")),
            "brain_boot": brain_boot,
            "active_brain": self._active_brain_summary(),
            "image_ready": bool(image_boot.get("image_ready")),
            "image_boot": image_boot,
            "vram": self.vram.status(),
            "prefetch": dict(self.downloader.prefetch_state),
            "custom_nodes": self.downloader.custom_nodes_status(),
            "permissions": {
                "always_allowed_tier1": self.policy.list_always_allowed(),
            },
            "privacy": {
                "drive_mounted": Path("/content/drive/MyDrive").exists(),
                "hf_cache_exists": Path("/root/.cache/huggingface").exists(),
                "shm_ephemeral_only": True,
            },
        }


# ---------------------------------------------------------------------------
# FastAPI App Factory (active on Colab where FastAPI/Uvicorn are installed)
# ---------------------------------------------------------------------------

def create_app() -> Any:
    if FastAPI is None:
        return None

    app = FastAPI(title="Omni-AI Studio Remote Orchestrator", docs_url=None, redoc_url=None)
    auto_bg = os.environ.get("OMNI_AUTO_BOOT_BG") == "1"
    orch = OmniOrchestrator(auto_start_background=auto_bg)

    @app.get("/api/status")
    async def api_status() -> dict[str, Any]:
        return orch.status()

    @app.post("/api/chat")
    async def api_chat(request: Request) -> Any:
        body = await request.json()
        message = str(body.get("message", "")).strip()
        turn_id = str(body.get("turn_id") or f"turn_{int(time.time() * 1000)}")
        body["turn_id"] = turn_id
        with orch._cancel_lock:
            cancel_ev = orch.active_cancel_events.get(turn_id) or threading.Event()
            orch.active_cancel_events[turn_id] = cancel_ev

        loop = AgentLoop(
            policy=orch.policy,
            planner_fn=orch._planner_fn,
            tool_executors=orch._build_tool_executors(body),
            approval_gate=orch.approval_gate,
            host_tool_gate=orch.host_tool_gate,
        )

        def event_stream():
            try:
                for evt in loop.run_turn(message, context=body, cancel_event=cancel_ev):
                    yield f"data: {json.dumps(evt, ensure_ascii=False)}\n\n"
            except Exception as exc:
                if cancel_ev.is_set():
                    yield f"data: {json.dumps({'type': 'done', 'cancelled': True})}\n\n"
                else:
                    orch.logs.add(f"Chat turn error: {exc}")
                    yield f"data: {json.dumps({'type': 'error', 'error': str(exc)})}\n\n"
            finally:
                with orch._cancel_lock:
                    orch.active_cancel_events.pop(turn_id, None)

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    @app.post("/api/chat/cancel/{turn_id}")
    async def api_chat_cancel(turn_id: str) -> dict[str, Any]:
        return orch.cancel_turn(turn_id)

    @app.post("/api/approve/{call_id}")
    async def api_approve(call_id: str, request: Request) -> dict[str, Any]:
        body = await request.json()
        decision = str(body.get("decision", "cancel"))
        ok = orch.approval_gate.resolve(call_id, decision)
        if not ok:
            raise HTTPException(status_code=404, detail=f"No pending approval for {call_id}")
        return {"ok": True, "call_id": call_id, "decision": decision}

    @app.post("/api/tool_result/{call_id}")
    async def api_tool_result(call_id: str, request: Request) -> dict[str, Any]:
        body = await request.json()
        ok = orch.host_tool_gate.resolve(call_id, body)
        if not ok:
            raise HTTPException(status_code=404, detail=f"No pending host tool call {call_id}")
        return {"ok": True, "call_id": call_id}

    @app.post("/api/diagnose")
    async def api_diagnose(request: Request) -> dict[str, Any]:
        body = await request.json()
        media_b64 = body.get("media_b64")
        media_kind = str(body.get("media_kind", "image"))
        # If video base64 is supplied, extract a 4-frame contact sheet strictly in /dev/shm
        if media_kind == "video" and media_b64:
            SHM_TMP.mkdir(parents=True, exist_ok=True)
            tmp_vid = SHM_TMP / "diag_input.mp4"
            tmp_sheet = SHM_TMP / "diag_sheet.png"
            try:
                tmp_vid.write_bytes(base64.b64decode(media_b64.split(",", 1)[-1]))
                ffmpeg_contact_sheet(tmp_vid, tmp_sheet)
                media_b64 = base64.b64encode(tmp_sheet.read_bytes()).decode("ascii")
            except Exception:
                media_b64 = None
            finally:
                tmp_vid.unlink(missing_ok=True)
                tmp_sheet.unlink(missing_ok=True)

        return orch.diagnose_advisor.analyze(
            user_prompt=str(body.get("user_prompt", "")),
            expanded_prompt=str(body.get("expanded_prompt", "")),
            parameters=body.get("parameters") or {},
            sanitized_logs=orch.logs.tail(25),
            error_message=body.get("error_message"),
            media_b64=media_b64,
            media_kind=media_kind,
        )

    @app.post("/api/diagnose/apply")
    async def api_diagnose_apply(request: Request) -> dict[str, Any]:
        body = await request.json()
        fix = body.get("fix") or {}
        action_type = str(fix.get("action_type", "tweak_and_redo"))
        params = fix.get("params") or {}
        if action_type == "install_hf_lora":
            if not body.get("tier2_confirmed"):
                return {
                    "ok": False,
                    "requires_tier2_confirmation": True,
                    "message": "Explicit Tier-2 approval required before downloading any HF asset.",
                    "params": params,
                }
            return install_hf_asset(
                repo_id=str(params["repo_id"]),
                repo_file=str(params["repo_file"]),
                asset_kind=str(params.get("asset_kind", "lora")),
                comfy_dir=orch.comfy_dir,
                comfy_url=orch.comfy_url,
            )
        if params.get("wipe_vram_first"):
            orch.vram.release_all()
        return {"ok": True, "action_type": action_type, "applied_params": params}

    @app.post("/api/prefetch/video")
    async def api_prefetch_video() -> dict[str, Any]:
        return orch.start_video_prefetch()

    @app.post("/api/config/reload")
    async def api_config_reload(request: Request) -> dict[str, Any]:
        bundle = await request.json()
        return orch.reload_bundle(bundle)

    @app.post("/api/permissions/reset")
    async def api_permissions_reset(request: Request) -> dict[str, Any]:
        try:
            body = await request.json()
        except Exception:
            body = {}
        remaining = orch.policy.reset_permissions(body.get("tool"))
        return {"ok": True, "always_allowed_tier1": remaining}

    @app.post("/api/wipe")
    async def api_wipe() -> dict[str, Any]:
        return orch.wipe_all_ephemeral()

    return app


app = create_app()
