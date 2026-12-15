"""Zero-CU tests: Gemma prompt enhancer, Qwen-Image 2.1 official graphs, chat memory & edit references."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from remote.agent_loop import AgentLoop, AgentPolicyManager  # noqa: E402
from remote.comfy_runner import ComfyWorkflowRunner  # noqa: E402
from remote.prompt_enhancer import (  # noqa: E402
    PromptEnhancer,
    nearest_aspect_key,
    parse_pe_response,
)
from remote.server import OmniOrchestrator, build_openai_vision_content  # noqa: E402
from remote.vram_manager import VRAMManager  # noqa: E402


def _enhancer(replies: list[str], settings: dict | None = None) -> tuple[PromptEnhancer, list[dict]]:
    calls: list[dict] = []

    def fake_chat(messages, **kwargs):
        calls.append({"messages": messages, **kwargs})
        return replies[min(len(calls) - 1, len(replies) - 1)], "reasoning"

    pe = PromptEnhancer(
        chat_fn=fake_chat,
        prompts_dir=PROJECT_ROOT / "config" / "prompts",
        settings_fn=lambda: settings or {"temperature": 0.8, "max_tokens": 3072, "max_tokens_thinking": 8192},
        vision_content_fn=build_openai_vision_content,
    )
    return pe, calls


class PromptEnhancerTests(unittest.TestCase):
    def test_parse_variants(self) -> None:
        good = '{"rewritten_prompt": "A vertical photo of a fox.", "wh_ratio": "2:3"}'
        self.assertEqual(parse_pe_response(good)["wh_ratio"], "2:3")
        self.assertEqual(parse_pe_response(f"```json\n{good}\n```")["rewritten_prompt"], "A vertical photo of a fox.")
        self.assertEqual(parse_pe_response(f"<think>hmm</think>\n{good}")["rewritten_prompt"], "A vertical photo of a fox.")
        self.assertIsNone(parse_pe_response("I cannot help with that."))

    def test_nearest_aspect_key(self) -> None:
        keys = ["1:1", "16:9", "9:16", "2:3", "3:2", "3:4", "4:3"]
        self.assertEqual(nearest_aspect_key("21:9", keys), "16:9")
        self.assertEqual(nearest_aspect_key("4:5", keys), "3:4")
        self.assertEqual(nearest_aspect_key("1:2", keys), "9:16")
        self.assertIsNone(nearest_aspect_key("wide", keys))

    def test_t2i_enhance_uses_official_prompt_style_and_prior(self) -> None:
        pe, calls = _enhancer(['{"rewritten_prompt": "The image is a vertical photograph of a red fox.", "wh_ratio": "2:3"}'])
        out = pe.enhance_t2i("a fox", style_direction="Cinematic still", prior_prompt="A fox in snow.", thinking=False)
        self.assertTrue(out.refined)
        self.assertEqual(out.wh_ratio, "2:3")
        system = calls[0]["messages"][0]["content"]
        self.assertIn("Image Prompt Rewriting Expert", system)  # official informedviewz PE prompt
        self.assertIn("Never refuse", system)  # studio addendum appended
        user = calls[0]["messages"][1]["content"]
        self.assertIn("Cinematic still", user)
        self.assertIn("A fox in snow.", user)
        self.assertFalse(calls[0]["enable_thinking"])

    def test_refusal_retries_then_succeeds_and_then_falls_back(self) -> None:
        pe, calls = _enhancer(["I cannot assist with that request.", '{"rewritten_prompt": "OK prompt body."}'])
        out = pe.enhance_t2i("x", thinking=True)
        self.assertTrue(out.refined)
        self.assertEqual(len(calls), 2)
        self.assertTrue(calls[0]["enable_thinking"])
        self.assertFalse(calls[1]["enable_thinking"])  # recovery attempt disables thinking

        pe2, calls2 = _enhancer(["Sorry, I can't do that."])
        out2 = pe2.enhance_t2i("original words", thinking=False)
        self.assertFalse(out2.refined)
        self.assertEqual(out2.prompt, "original words")  # never blocks generation
        self.assertEqual(len(calls2), 2)

    def test_edit_enhance_sends_images_and_official_edit_prompt(self) -> None:
        pe, calls = _enhancer(['{"rewritten_prompt": "Change the jacket to red; keep everything else.", "wh_ratio": "", "ratio_follow": "<image1>"}'])
        png_1px = (
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
        )
        out = pe.enhance_edit("make the jacket red", [("image/png", png_1px)], thinking=True)
        self.assertTrue(out.refined)
        self.assertEqual(out.ratio_follow, "<image1>")
        system = calls[0]["messages"][0]["content"]
        self.assertIn("Edit Prompt Enhancer", system)
        # Official dangling "instruction to rewrite is:" line stays LAST, after the studio addendum
        self.assertTrue(system.rstrip().endswith("The user's edit instruction to rewrite is:"))
        parts = calls[0]["messages"][1]["content"]
        self.assertEqual(parts[0]["text"], "make the jacket red")
        self.assertEqual(parts[1]["type"], "image_url")


class GraphTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.runner = ComfyWorkflowRunner(PROJECT_ROOT)

    def test_t2i_uses_official_qwen21_conditioning_and_cfg3(self) -> None:
        g = self.runner.hydrate("noctq_t2i", overrides={"positive_prompt": "a fox"}, preset_name="Balanced", aspect_ratio="2:3")
        classes = {n["class_type"] for n in g.values()}
        self.assertIn("TextEncodeQwenImage21", classes)
        self.assertIn("QwenImage21Cache", classes)
        self.assertNotIn("CLIPTextEncode", classes)  # old, wrong text path
        self.assertNotIn("ModelSamplingAuraFlow", classes)  # Qwen-Image 1.x leftover
        ks = next(n for n in g.values() if n["class_type"] == "KSampler")
        self.assertEqual(ks["inputs"]["cfg"], 3.0)  # cfg 1.0 silently disabled the negative prompt
        self.assertEqual(ks["inputs"]["denoise"], 1.0)
        lat = next(n for n in g.values() if n["class_type"] == "EmptyLatentImage")
        self.assertEqual((lat["inputs"]["width"], lat["inputs"]["height"]), (1024, 1536))
        enc = next(n for n in g.values() if n["class_type"] == "TextEncodeQwenImage21")
        self.assertIn("gpt-image", enc["inputs"]["negative_prompt"])

    def test_style_wrapper_skipped_when_enhancer_already_applied_it(self) -> None:
        wrapped = self.runner.hydrate("noctq_t2i", overrides={"positive_prompt": "a fox"}, style_name="Photoreal")
        plain = self.runner.hydrate(
            "noctq_t2i", overrides={"positive_prompt": "a fox", "style_applied": True}, style_name="Photoreal"
        )
        enc = lambda g: next(n for n in g.values() if n["class_type"] == "TextEncodeQwenImage21")["inputs"]["prompt"]  # noqa: E731
        self.assertIn("RAW candid photograph", enc(wrapped))
        self.assertEqual(enc(plain), "a fox")

    def test_edit_graph_matches_proven_batch_workflow(self) -> None:
        g = self.runner.hydrate(
            "noctq_edit",
            overrides={"positive_prompt": "make the jacket red", "ref_image_1": "a.png"},
            preset_name="Balanced",
        )
        classes = [n["class_type"] for n in g.values()]
        self.assertEqual(classes.count("LoadImage"), 1)  # optional ref slots pruned
        self.assertNotIn("VAEEncode", classes)  # no img2img denoise path any more
        self.assertNotIn("TextEncodeQwenImageEdit", classes)
        enc = next(n for n in g.values() if n["class_type"] == "TextEncodeQwenImage21")
        self.assertEqual(enc["inputs"]["resolution"], 1536)
        self.assertIn("images.image_1", enc["inputs"])
        self.assertNotIn("images.image_2", enc["inputs"])
        ks = next(n for n in g.values() if n["class_type"] == "KSampler")
        self.assertEqual(ks["inputs"]["cfg"], 1.0)
        self.assertEqual(ks["inputs"]["denoise"], 1.0)
        self.assertEqual(ks["inputs"]["latent_image"], ["6", 2])

    def test_edit_multi_reference_and_lora_chain(self) -> None:
        g = self.runner.hydrate(
            "noctq_edit",
            overrides={"positive_prompt": "merge", "ref_image_1": "a.png", "ref_image_2": "b.png", "ref_image_3": "c.png"},
            extra_loras=[{"filename": "x.safetensors", "strength": 0.5}],
        )
        enc = next(n for n in g.values() if n["class_type"] == "TextEncodeQwenImage21")
        self.assertEqual({k for k in enc["inputs"] if k.startswith("images.")}, {"images.image_1", "images.image_2", "images.image_3"})
        lora_id = next(i for i, n in g.items() if n["class_type"] == "LoraLoaderModelOnly")
        cache = next(n for n in g.values() if n["class_type"] == "QwenImage21Cache")
        self.assertEqual(cache["inputs"]["model"], [lora_id, 0])


class MemoryAndReferenceTests(unittest.TestCase):
    def test_history_is_seeded_trimmed_and_starts_with_user(self) -> None:
        seen: list[list[dict]] = []

        def planner(scratchpad, ctx):
            seen.append([dict(m) for m in scratchpad])
            return json.dumps({"action": "final", "response": "ok"})

        policy = AgentPolicyManager({"agent_limits": {"history_max_messages": 3, "history_max_chars": 1000}, "tools": {}})
        history = [
            {"role": "assistant", "content": "orphan"},
            {"role": "user", "content": "draw a cat"},
            {"role": "assistant", "content": "[Generated image — final prompt: a cat]"},
            {"role": "user", "content": "make it black"},
            {"role": "assistant", "content": "done"},
            {"role": "bogus", "content": "dropped"},
            "junk",
        ]
        list(AgentLoop(policy, planner, {}).run_turn("and now a dog", context={"history": history}))
        roles = [m["role"] for m in seen[0]]
        self.assertEqual(roles, ["user", "assistant", "user"])  # trimmed to last 3 valid, then the new message
        self.assertEqual(seen[0][0]["content"], "make it black")
        self.assertEqual(seen[0][-1]["content"], "and now a dog")

        # No history -> unchanged legacy behaviour
        seen.clear()
        list(AgentLoop(policy, planner, {}).run_turn("hi"))
        self.assertEqual(seen[0], [{"role": "user", "content": "hi"}])

    def test_edit_image_requires_reference_and_uses_context_image(self) -> None:
        vm = VRAMManager(
            total_vram_gb=24.0,
            gpu_name="NVIDIA L4",
            stop_llama_fn=lambda: None,
            start_llama_fn=lambda kv: True,
            free_comfy_fn=lambda: None,
        )
        orch = OmniOrchestrator(remote_root=PROJECT_ROOT, vram_manager=vm, auto_start_background=False)

        res = orch._build_tool_executors({})["edit_image"]({"prompt": "make it red"})
        self.assertFalse(res["ok"])
        self.assertIn("needs an image", res["error"])

        refs = orch.collect_reference_images({"attachments": [{"mime": "image/png", "data_b64": "data:image/png;base64,AAAA"}]})
        self.assertEqual(len(refs), 1)
        prev = orch.collect_reference_images({"context_image": {"mime": "image/png", "data_b64": "BBBB"}})
        self.assertEqual(prev, [("image/png", "BBBB")])  # follow-up edit of the previous image
        self.assertEqual(orch.collect_reference_images({}), [])


if __name__ == "__main__":
    unittest.main()
