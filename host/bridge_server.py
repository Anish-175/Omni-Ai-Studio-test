"""
host/bridge_server.py — Local Host Privacy Bridge, Telemetry Poller & Idle Watchdog.

Runs strictly on the user's PC / WSL2 host on `http://127.0.0.1:8090`:
  1. Serves the vanilla Gemini-style frontend from `ui/`.
  2. Proxies `/api/*` requests & SSE streams over the encrypted SSH tunnel
     (`127.0.0.1:8091 -> Colab :8091`).
  3. Polls `/home/asus/.local/bin/colab usage` every 15s in a background thread
     and interpolates live per-second CU & USD burn (`$0.0999/CU`).
  4. Enforces the Split-Host Privacy Boundary: intercepts `host_tool_request`
     SSE events (`web_search`, `read_webpage_text`), verifies the user's Web Search
     toggle is On, runs `host/local_search.py` locally, and sends ONLY clean text
     snippets back over SSH to Colab's `POST /api/tool_result/{call_id}`.
  5. Runs the Idle Auto-Shutdown Watchdog (`15 / 30 / 60 / 0` min, with a 5-min
     warning countdown) and triggers clean GPU shutdown on expiry.
  6. Exposes `POST /api/host/config/save-asset` to atomically save tested HF
     LoRAs/models into `config/loras.yaml` or `config/models.yaml` and hot-reload
     the remote Colab config bundle.
"""

from __future__ import annotations

import http.client
import json
import mimetypes
import re
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

from host.config_loader import ConfigError, ConfigLoader
from host.local_search import local_read_webpage_text, local_web_search


DEFAULT_CU_RATE_USD = 0.0999
DEFAULT_GPU_BURN_RATES = {
    "L4": 2.33,
    "A100": 6.80,
    "T4": 1.17,
}


def parse_colab_usage_output(text: str) -> dict[str, Any]:
    """Parse stdout from `/home/asus/.local/bin/colab usage` into structured metrics."""
    balance = None
    burn_rate = None
    active_assignments = None

    m_bal = re.search(r"(?:balance|compute\s+units?)\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)", text, re.I)
    if m_bal:
        balance = float(m_bal.group(1))

    m_rate = re.search(r"(?:consumption\s+rate|burn\s+rate|rate)\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)", text, re.I)
    if m_rate:
        burn_rate = float(m_rate.group(1))

    m_act = re.search(r"active\s+assignments?\s*[:=]\s*(\d+)", text, re.I)
    if m_act:
        active_assignments = int(m_act.group(1))

    return {
        "balance_cu": balance,
        "burn_rate_cu_hr": burn_rate,
        "active_assignments": active_assignments,
    }


class TelemetryTracker:
    """Tracks real-time Compute Units (CU) and dollar burn with smooth per-second interpolation."""

    def __init__(
        self,
        gpu_tier: str = "L4",
        cu_rate_usd: float = DEFAULT_CU_RATE_USD,
        gpu_rates: dict[str, float] | None = None,
        colab_bin: str = "/home/asus/.local/bin/colab",
        now_fn: Callable[[], float] = time.time,
    ) -> None:
        self._lock = threading.Lock()
        self._now = now_fn
        self.gpu_tier = gpu_tier.upper()
        self.cu_rate_usd = float(cu_rate_usd)
        self.gpu_rates = dict(gpu_rates or DEFAULT_GPU_BURN_RATES)
        self.colab_bin = colab_bin

        self.session_start_ts = self._now()
        self.initial_balance_cu: float | None = None
        self.last_polled_balance_cu: float | None = None
        self.last_poll_ts: float = self.session_start_ts
        self.polled_burn_rate_cu_hr: float | None = None
        self.active_assignments: int | None = None
        self.last_poll_error: str | None = None

    @property
    def effective_burn_rate_cu_hr(self) -> float:
        if self.polled_burn_rate_cu_hr and self.polled_burn_rate_cu_hr > 0:
            return self.polled_burn_rate_cu_hr
        return float(self.gpu_rates.get(self.gpu_tier, DEFAULT_GPU_BURN_RATES["L4"]))

    def record_poll(
        self,
        balance_cu: float | None,
        burn_rate_cu_hr: float | None = None,
        active_assignments: int | None = None,
        now: float | None = None,
    ) -> None:
        ts = self._now() if now is None else now
        with self._lock:
            if balance_cu is not None:
                if self.initial_balance_cu is None:
                    self.initial_balance_cu = float(balance_cu)
                self.last_polled_balance_cu = float(balance_cu)
            if burn_rate_cu_hr is not None and burn_rate_cu_hr > 0:
                self.polled_burn_rate_cu_hr = float(burn_rate_cu_hr)
            if active_assignments is not None:
                self.active_assignments = int(active_assignments)
            self.last_poll_ts = ts
            self.last_poll_error = None

    def poll_colab_cli(self) -> None:
        """Run `colab usage` safely without blocking the HTTP server."""
        try:
            proc = subprocess.run(
                [self.colab_bin, "usage"],
                capture_output=True,
                text=True,
                timeout=12,
                check=False,
            )
            combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
            if proc.returncode == 0:
                parsed = parse_colab_usage_output(combined)
                self.record_poll(
                    balance_cu=parsed["balance_cu"],
                    burn_rate_cu_hr=parsed["burn_rate_cu_hr"],
                    active_assignments=parsed["active_assignments"],
                )
            else:
                with self._lock:
                    self.last_poll_error = combined.strip()[:240] or f"exit {proc.returncode}"
        except Exception as exc:
            with self._lock:
                self.last_poll_error = str(exc)

    def snapshot(self, now: float | None = None) -> dict[str, Any]:
        ts = self._now() if now is None else now
        with self._lock:
            elapsed_sec = max(0.0, ts - self.session_start_ts)
            rate = self.effective_burn_rate_cu_hr
            since_poll_sec = max(0.0, ts - self.last_poll_ts)
            interp_since_poll = (since_poll_sec / 3600.0) * rate

            if self.initial_balance_cu is not None and self.last_polled_balance_cu is not None:
                measured_used = max(0.0, self.initial_balance_cu - self.last_polled_balance_cu)
                est_session_cu = measured_used + interp_since_poll
                est_balance_cu = max(0.0, self.last_polled_balance_cu - interp_since_poll)
            else:
                est_session_cu = (elapsed_sec / 3600.0) * rate
                est_balance_cu = None

            est_session_usd = est_session_cu * self.cu_rate_usd
            est_balance_usd = (est_balance_cu * self.cu_rate_usd) if est_balance_cu is not None else None
            usd_per_hr = rate * self.cu_rate_usd

            return {
                "gpu_tier": self.gpu_tier,
                "session_seconds": int(elapsed_sec),
                "cu_rate_usd": self.cu_rate_usd,
                "burn_rate_cu_hr": round(rate, 3),
                "burn_rate_usd_hr": round(usd_per_hr, 4),
                "session_cu_used": round(est_session_cu, 4),
                "session_usd_used": round(est_session_usd, 4),
                "balance_cu": round(est_balance_cu, 3) if est_balance_cu is not None else None,
                "balance_usd": round(est_balance_usd, 2) if est_balance_usd is not None else None,
                "active_assignments": self.active_assignments,
                "last_poll_error": self.last_poll_error,
            }


class IdleWatchdog:
    """Tracks user activity and fires a 5-minute warning + auto-shutdown callback."""

    def __init__(
        self,
        idle_minutes: int = 30,
        warning_minutes: int = 5,
        on_shutdown: Callable[[], None] | None = None,
        now_fn: Callable[[], float] = time.time,
    ) -> None:
        self._lock = threading.Lock()
        self._now = now_fn
        self.idle_minutes = max(0, int(idle_minutes))
        self.warning_minutes = max(1, int(warning_minutes))
        self.last_activity_ts = self._now()
        self.on_shutdown = on_shutdown
        self.shutdown_triggered = False

    def touch(self, now: float | None = None) -> None:
        ts = self._now() if now is None else now
        with self._lock:
            self.last_activity_ts = ts

    def set_idle_minutes(self, minutes: int, now: float | None = None) -> None:
        if minutes not in (0, 15, 30, 60) and minutes < 0:
            raise ValueError("idle_minutes must be >= 0")
        ts = self._now() if now is None else now
        with self._lock:
            self.idle_minutes = int(minutes)
            self.last_activity_ts = ts
            self.shutdown_triggered = False

    def status(self, now: float | None = None) -> dict[str, Any]:
        ts = self._now() if now is None else now
        with self._lock:
            elapsed = max(0.0, ts - self.last_activity_ts)
            if self.idle_minutes <= 0:
                return {
                    "enabled": False,
                    "idle_minutes": 0,
                    "idle_seconds_elapsed": int(elapsed),
                    "seconds_remaining": None,
                    "warning_active": False,
                    "expired": False,
                    "shutdown_triggered": self.shutdown_triggered,
                }
            limit_sec = self.idle_minutes * 60.0
            remaining = max(0.0, limit_sec - elapsed)
            warning_sec = min(limit_sec, self.warning_minutes * 60.0)
            warning_active = 0.0 < remaining <= warning_sec
            expired = remaining <= 0.0
            return {
                "enabled": True,
                "idle_minutes": self.idle_minutes,
                "idle_seconds_elapsed": int(elapsed),
                "seconds_remaining": int(remaining),
                "warning_active": warning_active,
                "expired": expired,
                "shutdown_triggered": self.shutdown_triggered,
            }

    def check_and_trigger(self, now: float | None = None) -> bool:
        """Evaluate idle expiry and invoke `on_shutdown` once if expired. Returns True if triggered."""
        st = self.status(now=now)
        if not st["expired"]:
            return False
        should_fire = False
        with self._lock:
            if not self.shutdown_triggered:
                self.shutdown_triggered = True
                should_fire = True
        if should_fire and self.on_shutdown is not None:
            self.on_shutdown()
        return should_fire


class SplitHostSearchRelay:
    """
    Handles `host_tool_request` events emitted by Colab over SSE.

    Strictly enforces that local-host web search only executes when the user has
    toggled Web Search ON, and relays ONLY clean plain-text results back to Colab.
    """

    def __init__(
        self,
        web_search_enabled: bool = False,
        search_fn: Callable[[str, int, int], dict[str, Any]] = local_web_search,
        read_fn: Callable[[str, int, int], dict[str, Any]] = local_read_webpage_text,
        max_chars: int = 4000,
        timeout_sec: int = 10,
    ) -> None:
        self._lock = threading.Lock()
        self._web_search_enabled = bool(web_search_enabled)
        self._search_fn = search_fn
        self._read_fn = read_fn
        self.max_chars = max_chars
        self.timeout_sec = timeout_sec

    @property
    def web_search_enabled(self) -> bool:
        with self._lock:
            return self._web_search_enabled

    def set_web_search_enabled(self, enabled: bool) -> None:
        with self._lock:
            self._web_search_enabled = bool(enabled)

    def execute_host_tool(
        self,
        tool_name: str,
        args: dict[str, Any],
        request_override_enabled: bool | None = None,
    ) -> dict[str, Any]:
        """Run a local-host search/read tool iff Web Search is enabled."""
        allowed = self.web_search_enabled if request_override_enabled is None else bool(request_override_enabled)
        if not allowed:
            return {
                "ok": False,
                "blocked": True,
                "tool": tool_name,
                "error": "Web Search is turned Off in Omni-AI Studio. Toggle Web Search On to allow local-host search.",
            }

        if tool_name == "web_search":
            query = str(args.get("query", "")).strip()
            max_results = int(args.get("max_results", 5))
            return self._search_fn(query, max_results, self.timeout_sec)

        if tool_name == "read_webpage_text":
            url = str(args.get("url", "")).strip()
            max_chars = min(int(args.get("max_chars", self.max_chars)), self.max_chars)
            return self._read_fn(url, max_chars, self.timeout_sec)

        return {
            "ok": False,
            "tool": tool_name,
            "error": f"Unknown local-host tool: {tool_name}",
        }


class OmniBridgeContext:
    """Shared application state for `bridge_server.py`."""

    def __init__(
        self,
        project_root: str | Path | None = None,
        remote_host: str = "127.0.0.1",
        remote_port: int = 8091,
        gpu_tier: str = "L4",
        idle_minutes: int = 30,
        colab_bin: str = "/home/asus/.local/bin/colab",
        on_shutdown: Callable[[], None] | None = None,
        enable_background_threads: bool = True,
    ) -> None:
        self.config_loader = ConfigLoader(project_root)
        bundle = self.config_loader.load_bundle()
        pricing = bundle["presets"].get("pricing", {})
        idle_cfg = bundle["presets"].get("idle_shutdown", {})
        limits = bundle["agent_tools"].get("agent_limits", {})

        self.project_root = self.config_loader.project_root
        self.ui_dir = self.project_root / "ui"
        self.remote_host = remote_host
        self.remote_port = int(remote_port)
        self.on_shutdown = on_shutdown

        self.telemetry = TelemetryTracker(
            gpu_tier=gpu_tier,
            cu_rate_usd=float(pricing.get("cu_rate_usd", DEFAULT_CU_RATE_USD)),
            gpu_rates=pricing.get("gpu_cu_per_hour", DEFAULT_GPU_BURN_RATES),
            colab_bin=colab_bin,
        )
        self.watchdog = IdleWatchdog(
            idle_minutes=idle_minutes,
            warning_minutes=int(idle_cfg.get("warning_minutes", 5)),
            on_shutdown=on_shutdown,
        )
        self.search_relay = SplitHostSearchRelay(
            web_search_enabled=bool(bundle["presets"].get("default_web_search", False)),
            max_chars=int(limits.get("local_search_max_chars", 4000)),
            timeout_sec=int(limits.get("local_search_timeout_seconds", 10)),
        )

        self._stop_event = threading.Event()
        if enable_background_threads:
            self._start_background_threads()

    @property
    def remote_base_url(self) -> str:
        return f"http://{self.remote_host}:{self.remote_port}"

    def _start_background_threads(self) -> None:
        def poll_loop() -> None:
            while not self._stop_event.is_set():
                self.telemetry.poll_colab_cli()
                self._stop_event.wait(15.0)

        def watchdog_loop() -> None:
            while not self._stop_event.is_set():
                self.watchdog.check_and_trigger()
                self._stop_event.wait(5.0)

        threading.Thread(target=poll_loop, daemon=True, name="omni-cu-poller").start()
        threading.Thread(target=watchdog_loop, daemon=True, name="omni-idle-watchdog").start()

    def stop_background_threads(self) -> None:
        self._stop_event.set()

    def _loopback_opener(self) -> urllib.request.OpenerDirector:
        return urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def fetch_remote_status(self) -> dict[str, Any]:
        """Fetch live GPU VRAM/RAM & engine state from Colab over SSH tunnel."""
        try:
            req = urllib.request.Request(f"{self.remote_base_url}/api/status", method="GET")
            with self._loopback_opener().open(req, timeout=2.5) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            return {"connected": False, "error": str(exc)}

    def post_tool_result_to_remote(self, call_id: str, result: dict[str, Any]) -> None:
        """Relay sanitized local-host search results back to Colab over SSH."""
        payload = json.dumps(result).encode("utf-8")
        req = urllib.request.Request(
            f"{self.remote_base_url}/api/tool_result/{urllib.parse.quote(call_id)}",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with self._loopback_opener().open(req, timeout=10) as resp:
                resp.read()
        except Exception:
            pass

    def push_config_reload_to_remote(self) -> dict[str, Any]:
        """Send refreshed local YAML + workflow bundle to Colab's live `/api/config/reload`."""
        bundle = self.config_loader.load_bundle()
        payload = json.dumps(bundle).encode("utf-8")
        req = urllib.request.Request(
            f"{self.remote_base_url}/api/config/reload",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with self._loopback_opener().open(req, timeout=10) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            return {"ok": False, "remote_synced": False, "error": str(exc)}


def make_bridge_handler(ctx: OmniBridgeContext) -> type[BaseHTTPRequestHandler]:
    """Build a request handler class bound to the provided `OmniBridgeContext`."""

    class OmniBridgeHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            # Silence routine access logs to keep prompts & activity private
            return

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or 0)
            if length <= 0:
                return {}
            raw = self.rfile.read(length)
            return json.loads(raw.decode("utf-8"))

        def _serve_static(self, req_path: str) -> None:
            clean = req_path.split("?", 1)[0]
            if clean in ("/", ""):
                clean = "/index.html"
            rel = clean.lstrip("/")
            candidate = (ctx.ui_dir / rel).resolve()
            if not str(candidate).startswith(str(ctx.ui_dir.resolve())) or not candidate.is_file():
                self._send_json(404, {"error": f"Static asset not found: {clean}"})
                return
            mime, _ = mimetypes.guess_type(str(candidate))
            content = candidate.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", f"{mime or 'application/octet-stream'}; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(content)

        def _proxy_to_remote(self, method: str) -> None:
            length = int(self.headers.get("Content-Length", "0") or 0)
            body = self.rfile.read(length) if length > 0 else None

            # Update activity timestamp on real user mutations/chats
            if method == "POST" and not self.path.startswith("/api/host/"):
                ctx.watchdog.touch()

            req_web_search_enabled = ctx.search_relay.web_search_enabled
            if method == "POST" and self.path.startswith("/api/chat") and body:
                try:
                    chat_payload = json.loads(body.decode("utf-8"))
                    if "web_search" in chat_payload:
                        req_web_search_enabled = bool(chat_payload["web_search"])
                        ctx.search_relay.set_web_search_enabled(req_web_search_enabled)
                except Exception:
                    pass

            conn = http.client.HTTPConnection(ctx.remote_host, ctx.remote_port, timeout=300)
            headers = {}
            for k in ("Content-Type", "Accept"):
                if self.headers.get(k):
                    headers[k] = self.headers[k]
            try:
                conn.request(method, self.path, body=body, headers=headers)
                resp = conn.getresponse()
            except Exception as exc:
                conn.close()
                self._send_json(
                    502,
                    {
                        "error": "Colab remote orchestrator is unreachable over SSH tunnel.",
                        "detail": str(exc),
                        "hint": "Run `.\\omni.ps1 refresh` or check that `.\\omni.ps1 start` is running.",
                    },
                )
                return

            ctype = resp.getheader("Content-Type", "application/json")
            is_sse = "text/event-stream" in ctype.lower()

            if not is_sse:
                data = resp.read()
                conn.close()
                self.send_response(resp.status)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(data)
                return

            # Streaming SSE proxy with split-host `host_tool_request` interception
            self.send_response(resp.status)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

            try:
                while True:
                    line = resp.readline()
                    if not line:
                        break
                    ctx.watchdog.touch()
                    # Intercept split-host tool calls emitted by Colab
                    if line.startswith(b"data:"):
                        raw_json = line[5:].strip()
                        try:
                            evt = json.loads(raw_json.decode("utf-8"))
                            if isinstance(evt, dict) and evt.get("type") == "host_tool_request":
                                call_id = str(evt.get("call_id", ""))
                                tool_name = str(evt.get("tool", ""))
                                tool_args = evt.get("args") or {}
                                threading.Thread(
                                    target=self._handle_host_tool_async,
                                    args=(call_id, tool_name, tool_args, req_web_search_enabled),
                                    daemon=True,
                                ).start()
                        except Exception:
                            pass
                    self.wfile.write(line)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                conn.close()

        def _handle_host_tool_async(
            self,
            call_id: str,
            tool_name: str,
            tool_args: dict[str, Any],
            web_search_enabled: bool,
        ) -> None:
            result = ctx.search_relay.execute_host_tool(
                tool_name,
                tool_args,
                request_override_enabled=web_search_enabled,
            )
            ctx.post_tool_result_to_remote(call_id, result)

        def do_GET(self) -> None:  # noqa: N802
            if self.path.startswith("/api/host/telemetry"):
                remote_st = ctx.fetch_remote_status()
                self._send_json(
                    200,
                    {
                        "host": ctx.telemetry.snapshot(),
                        "idle": ctx.watchdog.status(),
                        "web_search_enabled": ctx.search_relay.web_search_enabled,
                        "remote": remote_st,
                    },
                )
                return

            if self.path.startswith("/api/host/config"):
                try:
                    bundle = ctx.config_loader.load_bundle()
                    self._send_json(
                        200,
                        {
                            "models": bundle["models"]["models"],
                            "loras": bundle["loras"]["loras"],
                            "presets": bundle["presets"],
                            "agent_tools": bundle["agent_tools"],
                            "web_search_enabled": ctx.search_relay.web_search_enabled,
                        },
                    )
                except ConfigError as exc:
                    self._send_json(500, {"error": str(exc)})
                return

            if self.path.startswith("/api/"):
                self._proxy_to_remote("GET")
                return

            self._serve_static(self.path)

        def do_POST(self) -> None:  # noqa: N802
            if self.path == "/api/host/idle":
                try:
                    body = self._read_json_body()
                    minutes = int(body.get("idle_minutes", 30))
                    ctx.watchdog.set_idle_minutes(minutes)
                    self._send_json(200, {"ok": True, "idle": ctx.watchdog.status()})
                except Exception as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                return

            if self.path == "/api/host/keepalive":
                ctx.watchdog.touch()
                self._send_json(200, {"ok": True, "idle": ctx.watchdog.status()})
                return

            if self.path == "/api/host/web-search":
                try:
                    body = self._read_json_body()
                    enabled = bool(body.get("enabled", False))
                    ctx.search_relay.set_web_search_enabled(enabled)
                    self._send_json(200, {"ok": True, "web_search_enabled": enabled})
                except Exception as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                return

            if self.path == "/api/host/local-search":
                try:
                    body = self._read_json_body()
                    tool_name = str(body.get("tool", "web_search"))
                    args = body.get("args") or {}
                    res = ctx.search_relay.execute_host_tool(tool_name, args)
                    status = 200 if res.get("ok") else (403 if res.get("blocked") else 400)
                    self._send_json(status, res)
                except Exception as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                return

            if self.path == "/api/host/config/save-asset":
                try:
                    body = self._read_json_body()
                    asset_type = str(body.get("asset_type", "lora")).lower()
                    if asset_type == "lora":
                        saved, backup = ctx.config_loader.save_lora_entry(body.get("entry") or {})
                    elif asset_type == "model":
                        model_id = str(body.get("model_id", ""))
                        saved, backup = ctx.config_loader.save_model_entry(model_id, body.get("entry") or {})
                    else:
                        raise ConfigError(f"Unsupported asset_type: {asset_type!r}")
                    reload_res = ctx.push_config_reload_to_remote()
                    self._send_json(
                        200,
                        {
                            "ok": True,
                            "asset_type": asset_type,
                            "saved": saved,
                            "backup_path": str(backup),
                            "remote_reload": reload_res,
                        },
                    )
                except ConfigError as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                except Exception as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})
                return

            if self.path == "/api/host/stop":
                self._send_json(200, {"ok": True, "message": "Shutdown initiated."})
                if ctx.on_shutdown is not None:
                    threading.Thread(target=ctx.on_shutdown, daemon=True).start()
                return

            if self.path.startswith("/api/"):
                self._proxy_to_remote("POST")
                return

            self._send_json(404, {"error": f"Unknown POST path: {self.path}"})

    return OmniBridgeHandler


def create_bridge_server(
    ctx: OmniBridgeContext,
    host: str = "127.0.0.1",
    port: int = 8090,
) -> ThreadingHTTPServer:
    """Create a `ThreadingHTTPServer` bound strictly to localhost."""
    handler_cls = make_bridge_handler(ctx)
    return ThreadingHTTPServer((host, int(port)), handler_cls)
