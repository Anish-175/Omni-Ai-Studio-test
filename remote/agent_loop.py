"""
remote/agent_loop.py — Bounded Multi-Step Plan-Act-Observe Agent with Tiered Trust.

Implements Antigravity-style confirmation gates driven by `config/agent_tools.yaml`:
  - **Tier 0 (Auto-Run):** Runs immediately with live status pill (`spatial_prompt_architect`,
    `vision_qa_inspect`, `ffprobe_inspect`, `gpu_telemetry_read`, `search_hf_assets`,
    `diagnose_analyze`, and single-step primary generation).
  - **Tier 1 (Confirm First, Optional "Always Allow" for Session):** Pauses on first
    use per session with an approval card (`approve_once` | `always_allow_session` | `cancel`).
    Covers `run_python`, `ffmpeg_process`, `web_search`, `read_webpage_text`, and
    chained multi-step generations beyond step 1.
  - **Tier 2 (Always Confirm):** Always pauses with an explicit impact card (even if
    the caller tries to pass `always_allow_session`). Covers `install_hf_asset`,
    `diagnose_expensive_rerender`, and `save_config_asset`.

Split-Host Local Search:
  When `web_search` or `read_webpage_text` is invoked, this loop verifies the user's
  Web Search toggle is On, runs Tier-1 confirmation, then emits a `host_tool_request`
  event over SSE and waits for `host/bridge_server.py` to execute it locally and POST
  sanitized text back via `submit_host_tool_result(call_id, result)`.
"""

from __future__ import annotations

import json
import queue
import re
import threading
import uuid
from typing import Any, Callable, Generator


GENERATION_TOOLS = {"generate_image", "edit_image", "generate_video", "add_audio"}


class AgentPolicyManager:
    """Evaluates Tier 0 / Tier 1 / Tier 2 policies and tracks session 'Always Allow' grants."""

    def __init__(self, agent_tools_cfg: dict[str, Any]) -> None:
        self._lock = threading.Lock()
        self.cfg = agent_tools_cfg
        self.limits = dict(agent_tools_cfg.get("agent_limits", {}))
        self.tools = dict(agent_tools_cfg.get("tools", {}))
        self.always_allowed_tier1: set[str] = set()

    @property
    def max_steps(self) -> int:
        return int(self.limits.get("max_steps", 6))

    @property
    def router_max_tokens(self) -> int:
        """Output cap for the fast JSON tool-routing call (`agent_limits.router_max_tokens`)."""
        return max(16, int(self.limits.get("router_max_tokens", 256)))

    def get_tool_spec(self, tool_name: str) -> dict[str, Any]:
        return dict(self.tools.get(tool_name) or {"tier": "tier_2", "execution_target": "colab_no_net"})

    def effective_tier(self, tool_name: str, generation_count_so_far: int = 0) -> str:
        spec = self.get_tool_spec(tool_name)
        tier = str(spec.get("tier", "tier_2"))
        if generation_count_so_far >= 1 and spec.get("tier_if_chained"):
            tier = str(spec["tier_if_chained"])
        return tier

    def requires_approval(self, tool_name: str, generation_count_so_far: int = 0) -> tuple[bool, str]:
        """Return `(needs_user_approval, effective_tier)`."""
        tier = self.effective_tier(tool_name, generation_count_so_far=generation_count_so_far)
        if tier == "tier_0":
            return False, tier
        if tier == "tier_2":
            return True, tier
        # Tier 1: auto-allow only if user granted session permission
        with self._lock:
            if tool_name in self.always_allowed_tier1:
                return False, tier
        return True, tier

    def record_decision(self, tool_name: str, effective_tier: str, decision: str) -> bool:
        """
        Apply user decision (`approve_once` | `always_allow_session` | `cancel`).
        Returns True if execution is permitted; NEVER caches `always_allow_session` for Tier 2.
        """
        if decision == "cancel":
            return False
        if decision == "always_allow_session" and effective_tier == "tier_1":
            with self._lock:
                self.always_allowed_tier1.add(tool_name)
            return True
        if decision in ("approve_once", "always_allow_session"):
            return True
        return False

    def list_always_allowed(self) -> list[str]:
        with self._lock:
            return sorted(self.always_allowed_tier1)

    def reset_permissions(self, tool_name: str | None = None) -> list[str]:
        with self._lock:
            if tool_name:
                self.always_allowed_tier1.discard(tool_name)
            else:
                self.always_allowed_tier1.clear()
            return sorted(self.always_allowed_tier1)


class PendingCallGate:
    """Thread-safe synchronization primitive for pausing SSE turns on approval or host tools."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._events: dict[str, threading.Event] = {}
        self._payloads: dict[str, Any] = {}

    def register(self, call_id: str) -> threading.Event:
        ev = threading.Event()
        with self._lock:
            self._events[call_id] = ev
        return ev

    def resolve(self, call_id: str, payload: Any) -> bool:
        with self._lock:
            ev = self._events.get(call_id)
            if ev is None:
                return False
            self._payloads[call_id] = payload
            ev.set()
            return True

    def wait(self, call_id: str, timeout: float = 300.0) -> tuple[bool, Any]:
        with self._lock:
            ev = self._events.get(call_id)
        if ev is None:
            return False, None
        signaled = ev.wait(timeout=timeout)
        with self._lock:
            self._events.pop(call_id, None)
            payload = self._payloads.pop(call_id, None)
        return signaled, payload


def parse_agent_action(raw_text: str) -> dict[str, Any]:
    """
    Parse Gemma 4 31B's structured JSON planner response.
    Accepts either `{"action": "tool_call", "tool": "...", "args": {...}}` or
    `{"action": "final", "response": "..."}`. Falls back to plain text final reply.
    """
    text = (raw_text or "").strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    candidate = fenced.group(1) if fenced else text
    start = candidate.find("{")
    end = candidate.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(candidate[start : end + 1])
            if isinstance(obj, dict) and obj.get("action") in ("tool_call", "final"):
                return obj
        except json.JSONDecodeError:
            pass
    return {"action": "final", "response": text}


class AgentLoop:
    """
    Bounded multi-step Plan -> Act -> Observe orchestrator.

    Yields structured SSE event dicts:
      - `{"type": "stage", ...}`
      - `{"type": "thinking", ...}`
      - `{"type": "tool_approval_required", "call_id": ..., "tool": ..., "tier": ..., "execution_target": ..., "args": ...}`
      - `{"type": "host_tool_request", "call_id": ..., "tool": ..., "args": ...}`
      - `{"type": "tool_result", "tool": ..., "ok": ..., "summary": ...}`
      - `{"type": "media", ...}`
      - `{"type": "token", "text": ...}`
      - `{"type": "meta", ...}`
      - `{"type": "done", ...}`
    """

    def __init__(
        self,
        policy: AgentPolicyManager,
        planner_fn: Callable[[list[dict[str, Any]], dict[str, Any]], str],
        tool_executors: dict[str, Callable[[dict[str, Any]], dict[str, Any]]],
        approval_gate: PendingCallGate | None = None,
        host_tool_gate: PendingCallGate | None = None,
        approval_timeout: float = 300.0,
        host_tool_timeout: float = 30.0,
    ) -> None:
        self.policy = policy
        self.planner_fn = planner_fn
        self.tool_executors = tool_executors
        self.approval_gate = approval_gate or PendingCallGate()
        self.host_tool_gate = host_tool_gate or PendingCallGate()
        self.approval_timeout = approval_timeout
        self.host_tool_timeout = host_tool_timeout

    def _history_messages(self, ctx: dict[str, Any]) -> list[dict[str, Any]]:
        """
        Conversation memory: the UI sends the prior turns of the open chat as
        `history=[{role, content}, ...]` (text only, no media blobs). Keep the most recent
        ones within `agent_limits.history_max_messages` / `history_max_chars`, drop malformed
        entries, and make sure the sequence starts with a user turn.
        """
        raw = ctx.get("history")
        if not isinstance(raw, list):
            return []
        max_msgs = max(0, int(self.policy.limits.get("history_max_messages", 24)))
        max_chars = max(0, int(self.policy.limits.get("history_max_chars", 24000)))
        cleaned: list[dict[str, Any]] = []
        for item in raw:
            if not isinstance(item, dict):
                continue
            role = str(item.get("role", ""))
            content = str(item.get("content") or "").strip()
            if role not in ("user", "assistant") or not content:
                continue
            cleaned.append({"role": role, "content": content})
        cleaned = cleaned[-max_msgs:] if max_msgs else []
        # Trim oldest turns until the total fits the character budget
        while cleaned and sum(len(m["content"]) for m in cleaned) > max_chars:
            cleaned.pop(0)
        while cleaned and cleaned[0]["role"] != "user":
            cleaned.pop(0)
        return cleaned

    @staticmethod
    def _planning_label(ctx: dict[str, Any], step_idx: int) -> str:
        """Honest stage label: no step counter until a tool actually runs."""
        if str(ctx.get("mode", "Auto")) == "Chat":
            return "Thinking..."
        return "Routing..." if step_idx == 1 else "Reviewing results..."

    def _run_planner(
        self,
        scratchpad: list[dict[str, Any]],
        ctx: dict[str, Any],
    ) -> Generator[dict[str, Any], None, str]:
        """
        Run `planner_fn` on a worker thread and relay any events it pushes through
        `ctx["emit"]` (live `thinking_delta` / `token` / `stage`) while it works.
        Returns the planner's raw reply; re-raises planner exceptions.
        """
        events: queue.Queue[Any] = queue.Queue()
        done = object()
        holder: dict[str, Any] = {}
        planner_ctx = dict(ctx)
        planner_ctx["emit"] = events.put

        def work() -> None:
            try:
                holder["raw"] = self.planner_fn(scratchpad, planner_ctx)
            except BaseException as exc:  # relayed to the SSE generator below
                holder["exc"] = exc
            finally:
                events.put(done)

        threading.Thread(target=work, name="omni-planner", daemon=True).start()
        while True:
            item = events.get()
            if item is done:
                break
            if isinstance(item, dict):
                yield item
        if "exc" in holder:
            raise holder["exc"]
        return str(holder.get("raw") or "")

    def run_turn(
        self,
        user_message: str,
        context: dict[str, Any] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> Generator[dict[str, Any], None, None]:
        """Run a bounded multi-step turn yielding SSE-ready event dictionaries."""
        ctx = dict(context or {})
        web_search_enabled = bool(ctx.get("web_search", False))
        max_steps = int(ctx.get("max_steps", self.policy.max_steps))

        scratchpad: list[dict[str, Any]] = self._history_messages(ctx)
        scratchpad.append({"role": "user", "content": user_message})
        steps_executed = 0
        generation_count = 0
        tool_trace: list[dict[str, Any]] = []

        for step_idx in range(1, max_steps + 1):
            if cancel_event is not None and cancel_event.is_set():
                yield {"type": "stage", "text": "Cancelled by user."}
                yield {"type": "done", "cancelled": True, "steps": steps_executed, "tool_trace": tool_trace}
                return

            yield {"type": "stage", "text": self._planning_label(ctx, step_idx)}
            raw_plan = yield from self._run_planner(scratchpad, ctx)
            action = parse_agent_action(raw_plan)
            streamed = bool(action.get("streamed"))

            if action.get("thought") and not streamed:
                yield {"type": "thinking", "text": str(action["thought"])}

            if action.get("action") == "final":
                final_text = str(action.get("response") or "")
                if not streamed:
                    yield {"type": "token", "text": final_text}
                yield {
                    "type": "meta",
                    "steps": steps_executed,
                    "max_steps": max_steps,
                    "tool_trace": tool_trace,
                }
                yield {"type": "done", "cancelled": False, "steps": steps_executed}
                return

            tool_name = str(action.get("tool") or "").strip()
            tool_args = action.get("args") if isinstance(action.get("args"), dict) else {}
            spec = self.policy.get_tool_spec(tool_name)
            target = str(spec.get("execution_target", "colab_gpu"))

            # Enforce Web Search toggle gate before even prompting
            if spec.get("requires_toggle") == "web_search" and not web_search_enabled:
                obs = {
                    "ok": False,
                    "blocked": True,
                    "error": "Web Search toggle is Off. Ask the user to enable Web Search (Local PC Only) to use this tool.",
                }
                tool_trace.append({"step": step_idx, "tool": tool_name, "status": "blocked_toggle_off"})
                yield {"type": "tool_result", "tool": tool_name, "ok": False, "summary": obs["error"]}
                scratchpad.append({"role": "tool", "tool": tool_name, "content": json.dumps(obs)})
                steps_executed += 1
                continue

            needs_approval, eff_tier = self.policy.requires_approval(
                tool_name, generation_count_so_far=generation_count
            )
            if needs_approval:
                call_id = f"apr_{uuid.uuid4().hex[:10]}"
                self.approval_gate.register(call_id)
                yield {
                    "type": "tool_approval_required",
                    "call_id": call_id,
                    "tool": tool_name,
                    "tier": eff_tier,
                    "execution_target": target,
                    "can_always_allow": eff_tier == "tier_1",
                    "description": spec.get("description", ""),
                    "args": tool_args,
                }
                ok_wait, decision = self.approval_gate.wait(call_id, timeout=self.approval_timeout)
                decision_str = str(decision or "cancel") if ok_wait else "cancel"
                permitted = self.policy.record_decision(tool_name, eff_tier, decision_str)
                if not permitted:
                    obs = {"ok": False, "cancelled": True, "error": f"User declined {tool_name}."}
                    tool_trace.append({"step": step_idx, "tool": tool_name, "tier": eff_tier, "status": "cancelled"})
                    yield {"type": "tool_result", "tool": tool_name, "ok": False, "summary": obs["error"]}
                    scratchpad.append({"role": "tool", "tool": tool_name, "content": json.dumps(obs)})
                    steps_executed += 1
                    continue

            yield {
                "type": "stage",
                "text": f"Step {step_idx}/{max_steps} · Running {tool_name} ({'Local PC Only' if target == 'local_host' else target})...",
            }

            # Split-Host Local Execution (never runs on Colab)
            if target == "local_host" and tool_name not in self.tool_executors:
                host_call_id = f"hst_{uuid.uuid4().hex[:10]}"
                self.host_tool_gate.register(host_call_id)
                yield {
                    "type": "host_tool_request",
                    "call_id": host_call_id,
                    "tool": tool_name,
                    "args": tool_args,
                }
                ok_host, host_result = self.host_tool_gate.wait(host_call_id, timeout=self.host_tool_timeout)
                result = host_result if ok_host and isinstance(host_result, dict) else {
                    "ok": False,
                    "error": f"Local host bridge timed out executing {tool_name}.",
                }
            else:
                executor = self.tool_executors.get(tool_name)
                if executor is None:
                    result = {"ok": False, "error": f"Tool {tool_name!r} is not registered."}
                else:
                    try:
                        result = executor(tool_args)
                    except Exception as exc:
                        result = {"ok": False, "error": str(exc)}

            steps_executed += 1
            if tool_name in GENERATION_TOOLS and result.get("ok"):
                generation_count += 1

            tool_trace.append(
                {
                    "step": step_idx,
                    "tool": tool_name,
                    "tier": eff_tier,
                    "execution_target": target,
                    "ok": bool(result.get("ok")),
                }
            )
            if result.get("media"):
                yield {"type": "media", **result["media"]}
            # Strip large base64 media payloads before appending observation to LLM scratchpad
            obs_for_llm = {k: v for k, v in result.items() if k != "media"}
            if result.get("media"):
                m = result["media"]
                obs_for_llm["media_delivered"] = {
                    "kind": m.get("kind"),
                    "workflow": m.get("workflow"),
                    "filename": m.get("filename"),
                    "bytes": m.get("bytes"),
                }
            yield {
                "type": "tool_result",
                "tool": tool_name,
                "ok": bool(result.get("ok")),
                "summary": result.get("summary") or result.get("error") or "Completed.",
                "result": obs_for_llm,
            }
            scratchpad.append({"role": "tool", "tool": tool_name, "content": json.dumps(obs_for_llm, default=str)[:4000]})

        # Step budget exhausted gracefully
        yield {
            "type": "token",
            "text": f"Reached the configured multi-step limit ({max_steps} steps). Review the outputs above or ask me to continue.",
        }
        yield {
            "type": "meta",
            "steps": steps_executed,
            "max_steps": max_steps,
            "step_limit_reached": True,
            "tool_trace": tool_trace,
        }
        yield {"type": "done", "cancelled": False, "steps": steps_executed, "step_limit_reached": True}
