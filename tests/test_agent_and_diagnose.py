"""Tests for the bounded multi-step AgentLoop, Tiered Approvals, DiagnoseAdvisor, and CharReplace."""

from __future__ import annotations

import json
import tempfile
import threading
import time
import unittest
from pathlib import Path

from host.config_loader import ConfigLoader
from remote.agent_loop import AgentLoop, AgentPolicyManager, PendingCallGate
from remote.char_replace_auto import compute_sam2_coordinates, select_target_person_id
from remote.diagnose_advisor import DiagnoseAdvisor
from remote.model_downloader import ModelDownloader
from remote.server import (
    OmniOrchestrator,
    build_chat_completion_payload,
    build_openai_vision_content,
)
from remote.vram_manager import VRAMManager


PROJECT_ROOT = Path(__file__).resolve().parent.parent


class TestAgentAndDiagnose(unittest.TestCase):
    def setUp(self) -> None:
        bundle = ConfigLoader(PROJECT_ROOT).load_bundle()
        self.agent_tools_cfg = bundle["agent_tools"]

    def test_tier0_auto_runs_without_approval(self) -> None:
        policy = AgentPolicyManager(self.agent_tools_cfg)
        calls = {"n": 0}

        def planner(scratchpad, ctx):
            calls["n"] += 1
            if calls["n"] == 1:
                return json.dumps(
                    {
                        "action": "tool_call",
                        "thought": "Inspect video metadata first.",
                        "tool": "ffprobe_inspect",
                        "args": {"input_path": "/dev/shm/omni_in/test.mp4"},
                    }
                )
            return json.dumps({"action": "final", "response": "Inspected clip successfully."})

        events = list(
            AgentLoop(
                policy=policy,
                planner_fn=planner,
                tool_executors={"ffprobe_inspect": lambda args: {"ok": True, "duration_seconds": 5.0}},
            ).run_turn("Inspect my clip")
        )
        types = [e["type"] for e in events]
        self.assertNotIn("tool_approval_required", types)
        self.assertIn("tool_result", types)
        self.assertIn("done", types)

    def test_tier1_pauses_then_remembers_always_allow_session(self) -> None:
        policy = AgentPolicyManager(self.agent_tools_cfg)
        approval_gate = PendingCallGate()
        step_counter = {"n": 0}

        def planner(scratchpad, ctx):
            step_counter["n"] += 1
            if step_counter["n"] in (1, 2):
                return json.dumps(
                    {
                        "action": "tool_call",
                        "tool": "run_python",
                        "args": {"code": f"print({step_counter['n']})"},
                    }
                )
            return json.dumps({"action": "final", "response": "Ran both python steps."})

        loop = AgentLoop(
            policy=policy,
            planner_fn=planner,
            tool_executors={"run_python": lambda args: {"ok": True, "stdout": "ok"}},
            approval_gate=approval_gate,
            approval_timeout=5.0,
        )

        approval_events = []
        gen = loop.run_turn("Run two python processing steps")
        collected = []
        for evt in gen:
            collected.append(evt)
            if evt["type"] == "tool_approval_required":
                approval_events.append(evt)
                # Approve with always_allow_session on the FIRST call
                self.assertEqual(evt["tier"], "tier_1")
                self.assertTrue(evt["can_always_allow"])
                threading.Thread(
                    target=approval_gate.resolve,
                    args=(evt["call_id"], "always_allow_session"),
                ).start()

        # Should have paused ONLY ONCE even though `run_python` executed twice!
        self.assertEqual(len(approval_events), 1)
        self.assertIn("run_python", policy.list_always_allowed())
        tool_results = [e for e in collected if e["type"] == "tool_result" and e["ok"]]
        self.assertEqual(len(tool_results), 2)

        # Resetting permissions restores Tier-1 confirmation requirement
        policy.reset_permissions("run_python")
        needs, _ = policy.requires_approval("run_python")
        self.assertTrue(needs)

    def test_tier2_always_pauses_even_after_always_allow_attempt(self) -> None:
        policy = AgentPolicyManager(self.agent_tools_cfg)
        # Attempt to record always_allow_session on Tier 2 must NOT cache permission
        self.assertTrue(policy.record_decision("install_hf_asset", "tier_2", "always_allow_session"))
        needs, tier = policy.requires_approval("install_hf_asset")
        self.assertEqual(tier, "tier_2")
        self.assertTrue(needs)
        self.assertNotIn("install_hf_asset", policy.list_always_allowed())

    def test_agent_respects_max_steps_bound(self) -> None:
        policy = AgentPolicyManager(self.agent_tools_cfg)

        def infinite_planner(scratchpad, ctx):
            return json.dumps(
                {
                    "action": "tool_call",
                    "tool": "gpu_telemetry_read",
                    "args": {},
                }
            )

        events = list(
            AgentLoop(
                policy=policy,
                planner_fn=infinite_planner,
                tool_executors={"gpu_telemetry_read": lambda args: {"ok": True}},
            ).run_turn("Keep checking GPU", context={"max_steps": 3})
        )
        done_evt = [e for e in events if e["type"] == "done"][-1]
        self.assertEqual(done_evt["steps"], 3)
        self.assertTrue(done_evt.get("step_limit_reached"))

    def test_diagnose_advisor_parses_structured_report_and_upgrade_brief(self) -> None:
        def fake_vision(prompt, media_b64):
            return json.dumps(
                {
                    "root_cause": "Hands appear slightly merged due to low step count in Fast preset.",
                    "category": "visual_defect",
                    "severity": "medium",
                    "affected_files": ["config/presets.yaml", "workflows/noctq_t2i.json"],
                    "recommended_permanent_fix": "Increase Balanced image steps from 26 to 30 in config/presets.yaml.",
                    "suggested_hf_query": "hand detail lora",
                    "immediate_fixes": [
                        {
                            "id": "redo_max",
                            "label": "Redo in Max Quality",
                            "action_type": "tweak_and_redo",
                            "tier": "tier_0",
                            "description": "Use 36 steps with Vision QA.",
                            "params": {"preset": "Max"},
                        }
                    ],
                }
            )

        def fake_hf_search(query, asset_kind, limit):
            return {
                "ok": True,
                "candidates": [
                    {
                        "repo_id": "safeorg/hand-detail-lora",
                        "files": [{"repo_file": "hand_detail_v2.safetensors", "size_gb": 0.18}],
                    }
                ],
            }

        advisor = DiagnoseAdvisor(vision_llm_fn=fake_vision, hf_search_fn=fake_hf_search)
        report = advisor.analyze(
            user_prompt="two people shaking hands in rain",
            parameters={"workflow": "noctq_t2i", "preset": "Fast", "steps": 18},
            sanitized_logs=["Generated image via noctq_t2i (Fast)", "token=hf_secret1234567890"],
            media_b64="ZmFrZQ==",
        )
        self.assertTrue(report["ok"])
        self.assertIn("merged", report["root_cause"])
        # Includes both Vision-suggested fix AND Tier-2 HF LoRA candidate fix
        action_types = {f["action_type"] for f in report["immediate_fixes"]}
        self.assertIn("tweak_and_redo", action_types)
        self.assertIn("install_hf_lora", action_types)

        brief = report["upgrade_brief_markdown"]
        self.assertIn(r"c:\Users\ASUS\Documents\Omni-Ai-Studio", brief)
        self.assertIn("config/presets.yaml", brief)
        self.assertNotIn("hf_secret1234567890", brief)
        self.assertIn("<redacted-hf-token>", brief)

    def test_automated_char_replace_target_selection_and_sam2_coords(self) -> None:
        people = [
            {"id": 1, "bbox": [100, 50, 260, 440], "keypoints": [{"x": 180, "y": 110}, {"x": 180, "y": 250}]},
            {"id": 2, "bbox": [520, 60, 700, 450], "keypoints": [{"x": 610, "y": 120}, {"x": 610, "y": 260}]},
        ]
        # Single person auto-locks without Vision call
        tid_single, keep_single = select_target_person_id([people[0]], "replace them")
        self.assertEqual(tid_single, 1)
        self.assertEqual(keep_single, [])

        # Multi-person Vision selector chooses target 2
        tid, keep = select_target_person_id(
            people,
            "replace the person on the right",
            annotated_image_b64="ZmFrZQ==",
            vision_selector_fn=lambda prompt, img: '{"target_id": 2, "reason": "person on right"}',
        )
        self.assertEqual(tid, 2)
        self.assertEqual(keep, [1])

        pos, neg = compute_sam2_coordinates(people, target_id=2, frame_width=832, frame_height=480)
        self.assertTrue(any(p["x"] == 610 for p in pos))
        self.assertTrue(any(p["x"] == 180 for p in neg))
        self.assertTrue(any(p["x"] == 16 and p["y"] == 16 for p in neg))

    def test_per_request_thinking_control_and_openai_vision_format(self) -> None:
        fast_payload = build_chat_completion_payload(
            [{"role": "user", "content": "route"}],
            enable_thinking=False,
        )
        self.assertFalse(fast_payload["chat_template_kwargs"]["enable_thinking"])
        self.assertEqual(fast_payload["reasoning_budget"], 0)

        chat_payload = build_chat_completion_payload(
            [{"role": "user", "content": "explain"}],
            enable_thinking=True,
        )
        self.assertTrue(chat_payload["chat_template_kwargs"]["enable_thinking"])
        self.assertEqual(chat_payload["reasoning_budget"], -1)

        vis = build_openai_vision_content("Inspect image", [("image/png", "ZmFrZQ==")])
        self.assertIsInstance(vis, list)
        self.assertEqual(vis[0]["type"], "text")
        self.assertEqual(vis[1]["type"], "image_url")
        self.assertEqual(vis[1]["image_url"]["url"], "data:image/png;base64,ZmFrZQ==")

        captured_payloads: list[dict] = []

        def fake_chat_completion(payload: dict) -> dict:
            captured_payloads.append(payload)
            if not payload["chat_template_kwargs"]["enable_thinking"]:
                # Fast JSON routing step
                if len(captured_payloads) == 1:
                    return {
                        "choices": [
                            {
                                "message": {
                                    "content": json.dumps(
                                        {
                                            "action": "tool_call",
                                            "thought": "Generate requested image",
                                            "tool": "generate_image",
                                            "args": {"prompt": "neon alley"},
                                        }
                                    )
                                }
                            }
                        ]
                    }
                # Second routing call escalates pure chat to full-Thinking Chat
                return {"choices": [{"message": {"content": json.dumps({"action": "chat", "thought": "direct chat"})}}]}
            return {
                "choices": [
                    {
                        "message": {
                            "reasoning_content": "Deep chain-of-thought reasoning.",
                            "content": "Here is the detailed answer.",
                        }
                    }
                ]
            }

        vm = VRAMManager(
            total_vram_gb=24.0,
            gpu_name="NVIDIA L4",
            stop_llama_fn=lambda: None,
            start_llama_fn=lambda kv: True,
            free_comfy_fn=lambda: None,
        )
        orch = OmniOrchestrator(
            remote_root=PROJECT_ROOT,
            vram_manager=vm,
            chat_completion_fn=fake_chat_completion,
            auto_start_background=False,
        )

        # 1. Fast JSON routing in Auto mode MUST disable thinking (enable_thinking=False, reasoning_budget=0)
        route_raw = orch._planner_fn([{"role": "user", "content": "Draw a neon alley"}], {"mode": "Auto"})
        self.assertIn("generate_image", route_raw)
        self.assertFalse(captured_payloads[-1]["chat_template_kwargs"]["enable_thinking"])
        self.assertEqual(captured_payloads[-1]["reasoning_budget"], 0)

        # 2. Auto mode pure chat escalates from fast router (False) -> full Thinking Chat (True)
        auto_chat_raw = orch._planner_fn([{"role": "user", "content": "Explain shaders"}], {"mode": "Auto"})
        auto_chat_obj = json.loads(auto_chat_raw)
        self.assertEqual(auto_chat_obj["thought"], "Deep chain-of-thought reasoning.")
        self.assertEqual(auto_chat_obj["response"], "Here is the detailed answer.")
        self.assertFalse(captured_payloads[-2]["chat_template_kwargs"]["enable_thinking"])
        self.assertTrue(captured_payloads[-1]["chat_template_kwargs"]["enable_thinking"])
        self.assertEqual(captured_payloads[-1]["reasoning_budget"], -1)

        # 3. Explicit Chat mode goes straight to full Thinking enabled
        direct_chat_raw = orch._planner_fn([{"role": "user", "content": "Hello"}], {"mode": "Chat"})
        self.assertEqual(json.loads(direct_chat_raw)["thought"], "Deep chain-of-thought reasoning.")
        self.assertTrue(captured_payloads[-1]["chat_template_kwargs"]["enable_thinking"])

        # 4. Diagnose / Fix Vision call keeps full Thinking enabled + OpenAI Vision image_url format
        vis_reply = orch.call_brain_vision("Check hands", image_b64="ZmFrZQ==")
        self.assertEqual(vis_reply, "Here is the detailed answer.")
        last_vis_payload = captured_payloads[-1]
        self.assertTrue(last_vis_payload["chat_template_kwargs"]["enable_thinking"])
        self.assertEqual(last_vis_payload["reasoning_budget"], -1)
        self.assertEqual(last_vis_payload["messages"][0]["content"][1]["type"], "image_url")

    def test_background_image_boot_readiness_wait_and_deferred_custom_nodes(self) -> None:
        with tempfile.TemporaryDirectory(prefix="omni_bg_boot_") as tmp:
            comfy_dir = Path(tmp) / "ComfyUI"
            comfy_dir.mkdir(parents=True, exist_ok=True)
            installed_nodes: list[str] = []
            lifecycle_events: list[str] = []
            dl_gate = threading.Event()

            def fake_node_install(name: str, repo: str, dest: Path) -> None:
                dest.mkdir(parents=True, exist_ok=True)
                installed_nodes.append(name)

            def fake_download(repo_id: str, filename: str, local_dir: str, token=None) -> str:
                # Hold first boot_image download briefly so we can verify early wait + status progress
                dl_gate.wait(timeout=5.0)
                out = Path(local_dir) / Path(filename).name
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(b"safe-weight")
                return str(out)

            downloader = ModelDownloader(
                config_dir=PROJECT_ROOT / "config",
                comfy_dir=comfy_dir,
                download_fn=fake_download,
                node_install_fn=fake_node_install,
            )
            vm = VRAMManager(
                total_vram_gb=24.0,
                gpu_name="NVIDIA L4",
                stop_llama_fn=lambda: None,
                start_llama_fn=lambda kv: True,
                free_comfy_fn=lambda: None,
            )
            orch = OmniOrchestrator(
                remote_root=PROJECT_ROOT,
                comfy_dir=comfy_dir,
                vram_manager=vm,
                downloader=downloader,
                comfy_launch_fn=lambda: lifecycle_events.append("launch"),
                comfy_restart_fn=lambda: lifecycle_events.append("restart"),
                auto_start_background=False,
                initial_image_ready=False,
            )

            # Before background boot finishes, GET /api/status reports image_ready=False
            orch.start_background_image_boot(trigger_video_prefetch=False)
            time.sleep(0.05)
            st_loading = orch.status()
            self.assertFalse(st_loading["image_ready"])
            self.assertTrue(st_loading["image_boot"]["loading"])

            # Simulate an early image call waiting cleanly for background readiness
            wait_done = {"ok": False}

            def early_caller() -> None:
                orch.wait_for_image_ready(timeout=5.0)
                wait_done["ok"] = True

            t_wait = threading.Thread(target=early_caller)
            t_wait.start()
            time.sleep(0.05)
            self.assertFalse(wait_done["ok"])

            # Release background download gate -> boot completes & unblocks waiter
            dl_gate.set()
            t_wait.join(timeout=5.0)
            self.assertTrue(wait_done["ok"])

            st_ready = orch.status()
            self.assertTrue(st_ready["image_ready"])
            self.assertEqual(st_ready["image_boot"]["progress_pct"], 100)
            self.assertEqual(lifecycle_events, ["launch"])

            # Boot MUST install ONLY `boot` custom nodes; `video` and `audio` nodes MUST be deferred!
            self.assertEqual(
                sorted(installed_nodes),
                ["ComfyUI-KJNodes", "ComfyUI-VideoHelperSuite"],
            )

            # First video use lazily installs `video` nodes and restarts ComfyUI cleanly
            added_vid = orch.ensure_custom_nodes_and_restart(("video",))
            self.assertEqual(
                sorted(added_vid),
                ["ComfyUI-WanAnimatePreprocess", "ComfyUI-segment-anything-2"],
            )
            self.assertEqual(lifecycle_events, ["launch", "restart"])

            # Subsequent video call is a no-op (no duplicate clone or restart)
            self.assertEqual(orch.ensure_custom_nodes_and_restart(("video",)), [])
            self.assertEqual(lifecycle_events, ["launch", "restart"])

            # First audio use lazily installs `ComfyUI-MMAudio` and restarts ComfyUI cleanly
            added_aud = orch.ensure_custom_nodes_and_restart(("audio",))
            self.assertEqual(added_aud, ["ComfyUI-MMAudio"])
            self.assertEqual(lifecycle_events, ["launch", "restart", "restart"])

    def test_chat_turn_cancellation_aborts_llm_and_interrupts_comfyui(self) -> None:
        interrupted = {"count": 0}

        class FakeConn:
            def __init__(self) -> None:
                self.closed = False
                self.sock = None

            def close(self) -> None:
                self.closed = True

        vm = VRAMManager(
            total_vram_gb=24.0,
            gpu_name="NVIDIA L4",
            stop_llama_fn=lambda: None,
            start_llama_fn=lambda kv: True,
            free_comfy_fn=lambda: None,
        )
        orch = OmniOrchestrator(
            remote_root=PROJECT_ROOT,
            vram_manager=vm,
            comfy_interrupt_fn=lambda: (interrupted.__setitem__("count", interrupted["count"] + 1), True)[1],
            auto_start_background=False,
        )

        # Register an active turn with both an in-flight LLM connection and active ComfyUI render
        turn_id = "turn_test_cancel_42"
        cancel_ev = threading.Event()
        fake_conn = FakeConn()
        orch.active_cancel_events[turn_id] = cancel_ev
        orch._active_llm_conns[turn_id] = fake_conn  # type: ignore[assignment]
        orch._active_comfy_turns.add(turn_id)

        res = orch.cancel_turn(turn_id)
        self.assertTrue(res["ok"])
        self.assertTrue(res["cancelled"])
        self.assertTrue(res["llm_aborted"])
        self.assertTrue(res["comfy_interrupted"])
        self.assertTrue(cancel_ev.is_set())
        self.assertTrue(fake_conn.closed)
        self.assertEqual(interrupted["count"], 1)

        # Verify status() also reports active_brain summary for the Gemini model selector
        st = orch.status()
        self.assertIn("active_brain", st)
        self.assertEqual(st["active_brain"]["id"], "brain_gemma4_heretic")
        self.assertIn("IQ4_XS", st["active_brain"]["quant_tag"])

        # Cancelling a turn when ComfyUI is NOT active does not spuriously call /interrupt
        orch._active_comfy_turns.clear()
        res2 = orch.cancel_turn("turn_idle_only")
        self.assertTrue(res2["ok"])
        self.assertFalse(res2["comfy_interrupted"])
        self.assertEqual(interrupted["count"], 1)

    def test_streaming_thinking_honest_stage_labels_and_router_cap(self) -> None:
        from remote.server import InlineThinkingSplitter, OmniOrchestrator, split_inline_thinking
        from remote.vram_manager import VRAMManager

        # 1. Inline thinking fallback parser (both batch and streaming)
        r_batch, c_batch = split_inline_thinking("<|channel>thought\n391 = 17 * 23<channel|>No, 391 is composite.")
        self.assertEqual(r_batch, "391 = 17 * 23")
        self.assertEqual(c_batch, "No, 391 is composite.")

        splitter = InlineThinkingSplitter()
        streamed_pieces: list[tuple[str, str]] = []
        for frag in ("<|chan", "nel>thought\nStep ", "1<chan", "nel|>Final ", "answer."):
            streamed_pieces.extend(splitter.feed(frag))
        streamed_pieces.extend(splitter.flush())
        self.assertEqual("".join(t for k, t in streamed_pieces if k == "reasoning").strip(), "Step 1")
        self.assertEqual("".join(t for k, t in streamed_pieces if k == "content"), "Final answer.")

        # 2. End-to-end Auto mode chat turn:
        #    - Stage starts with "Routing..." (NEVER "Planning step 1/6...")
        #    - Router call caps max_tokens to policy.router_max_tokens and aborts early on {"action":"chat"
        #    - Full-Thinking Chat streams thinking_delta -> stage "Answering..." -> token -> done
        captured: list[dict] = []
        router_closed_early = {"closed": False}

        def fake_stream(payload: dict):
            captured.append(payload)
            if not payload["chat_template_kwargs"]["enable_thinking"]:
                # Fast router stream: emit {"action":"chat" then trailing tokens that should be aborted
                def router_gen():
                    try:
                        yield {"choices": [{"delta": {"content": '{"action":'}}]}
                        yield {"choices": [{"delta": {"content": '"chat"'}}]}
                        yield {"choices": [{"delta": {"content": ',"thought":"should be skipped"}'}}]}
                    finally:
                        router_closed_early["closed"] = True

                return router_gen()

            # Full-Thinking Chat stream: native reasoning_content then content tokens
            return iter(
                [
                    {"choices": [{"delta": {"reasoning_content": "Factoring 391: "}}]},
                    {"choices": [{"delta": {"reasoning_content": "17 * 23."}}]},
                    {"choices": [{"delta": {"content": "No, "}}]},
                    {"choices": [{"delta": {"content": "391 = 17 x 23."}}]},
                ]
            )

        vm = VRAMManager(
            total_vram_gb=24.0,
            gpu_name="NVIDIA L4",
            stop_llama_fn=lambda: None,
            start_llama_fn=lambda kv: True,
            free_comfy_fn=lambda: None,
        )
        orch = OmniOrchestrator(
            remote_root=PROJECT_ROOT,
            vram_manager=vm,
            chat_stream_fn=fake_stream,
            auto_start_background=False,
        )
        loop = AgentLoop(policy=orch.policy, planner_fn=orch._planner_fn, tool_executors={})
        events = list(loop.run_turn("Is 391 prime?", context={"mode": "Auto"}))

        stages = [e["text"] for e in events if e.get("type") == "stage"]
        self.assertEqual(stages, ["Routing...", "Thinking...", "Answering..."])
        self.assertFalse(any("Planning step" in s for s in stages))

        # Router payload was capped & streamed, and generator closed early on {"action":"chat"
        self.assertEqual(len(captured), 2)
        self.assertTrue(captured[0]["stream"])
        self.assertEqual(captured[0]["max_tokens"], orch.policy.router_max_tokens)
        self.assertTrue(router_closed_early["closed"])

        # Thinking and answer streamed live with zero duplicate non-streamed thinking/token events
        think_deltas = [e["text"] for e in events if e.get("type") == "thinking_delta"]
        tokens = [e["text"] for e in events if e.get("type") == "token"]
        self.assertEqual("".join(think_deltas), "Factoring 391: 17 * 23.")
        self.assertEqual("".join(tokens), "No, 391 = 17 x 23.")
        self.assertEqual([e for e in events if e.get("type") == "thinking"], [])

        # 3. Tool call step shows "Step 1/6 · Running ..." only once a tool actually runs
        tool_loop = AgentLoop(
            policy=orch.policy,
            planner_fn=lambda sp, ctx: (
                json.dumps({"action": "tool_call", "tool": "ffprobe_inspect", "args": {"path": "x.mp4"}})
                if len(sp) == 1
                else json.dumps({"action": "final", "response": "Done"})
            ),
            tool_executors={"ffprobe_inspect": lambda args: {"ok": True, "summary": "1080p"}},
        )
        tool_events = list(tool_loop.run_turn("Inspect x.mp4", context={"mode": "Auto"}))
        tool_stages = [e["text"] for e in tool_events if e.get("type") == "stage"]
        self.assertEqual(tool_stages[0], "Routing...")
        self.assertTrue(tool_stages[1].startswith("Step 1/6"))
        self.assertIn("ffprobe_inspect", tool_stages[1])
        self.assertEqual(tool_stages[2], "Reviewing results...")


if __name__ == "__main__":
    unittest.main()
