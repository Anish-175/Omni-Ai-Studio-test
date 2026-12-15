"""Tests for YAML configuration registries, workflow hydration, dynamic LoRA wiring & atomic config saving."""

from __future__ import annotations

import ast
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from host.config_loader import ConfigError, ConfigLoader, is_safe_weight_filename
from host.run_omni_studio import _build_remote_bootstrap_script
from host.vault_backup import build_vault_download_manifest
from remote.comfy_runner import ANY_PLACEHOLDER_RE, ComfyWorkflowRunner
from remote.vram_manager import build_llama_server_command, select_llama_cuda_release_assets


PROJECT_ROOT = Path(__file__).resolve().parent.parent


class TestConfigsAndWorkflows(unittest.TestCase):
    def setUp(self) -> None:
        self.loader = ConfigLoader(PROJECT_ROOT)
        self.runner = ComfyWorkflowRunner(PROJECT_ROOT, quant_tier="l4")

    def test_all_yaml_configs_validate_cleanly(self) -> None:
        bundle = self.loader.load_bundle()
        self.assertIn("brain_gemma4_heretic", bundle["models"]["models"])
        self.assertIn("brain_gemma4_31b_lower_refusal", bundle["models"]["models"])
        self.assertIn("brain_qwen4_35b_a3b_a100", bundle["models"]["models"])
        self.assertIn("image_noctq_v4", bundle["models"]["models"])
        self.assertIn("image_anime_sdxl", bundle["models"]["models"])
        self.assertIn("video_wan22_core", bundle["models"]["models"])
        self.assertIn("video_wan22_i2v", bundle["models"]["models"])
        self.assertIn("video_wan22_t2v", bundle["models"]["models"])
        self.assertIn("video_wan22_animate", bundle["models"]["models"])
        self.assertIn("audio_mmaudio_v2", bundle["models"]["models"])

        # Verify default Gemma 4 imatrix L4 upgrade + sampling defaults + lazy alternate Brains
        brain = bundle["models"]["models"]["brain_gemma4_heretic"]
        self.assertEqual(brain["engine"], "llama_server")
        self.assertEqual(brain["model_alias"], "omni-brain")
        self.assertEqual(brain["l4"][0]["repo_id"], "mradermacher/gemma-4-31B-it-heretic-i1-GGUF")
        self.assertEqual(brain["l4"][0]["repo_file"], "gemma-4-31B-it-heretic.i1-IQ4_XS.gguf")
        self.assertEqual(brain["max"][0]["repo_file"], "gemma-4-31B-it-heretic.Q8_0.gguf")
        self.assertEqual(brain["sampling"]["temperature"], 1.0)
        self.assertEqual(brain["sampling"]["top_p"], 0.95)
        self.assertEqual(brain["sampling"]["top_k"], 64)
        self.assertEqual(bundle["models"]["models"]["brain_gemma4_31b_lower_refusal"]["load_timing"], "lazy")
        self.assertEqual(bundle["models"]["models"]["brain_qwen4_35b_a3b_a100"]["load_timing"], "lazy")

        # Verify llama-server command flags for L4 (16384 ctx, q8_0 KV) and A100 (65536 ctx)
        cmd_l4 = build_llama_server_command(
            "/content/llama_models/ollama/gemma-4-31B-it-heretic.i1-IQ4_XS.gguf",
            "/content/llama_models/ollama/mmproj-gemma-4-31B-it-Q8_0.gguf",
            ctx_size=16384,
            kv_cache_type="q8_0",
            sampling=brain["sampling"],
        )
        cmd_str = " ".join(cmd_l4)
        self.assertIn("--host 127.0.0.1", cmd_str)
        self.assertIn("--port 11434", cmd_str)
        self.assertIn("--no-webui", cmd_l4)
        self.assertIn("--jinja", cmd_l4)
        self.assertIn("--flash-attn on", cmd_str)
        self.assertIn("--ctx-size 16384", cmd_str)
        self.assertIn("-ctk q8_0", cmd_str)
        self.assertIn("-ctv q8_0", cmd_str)
        self.assertIn("--temp 1.0", cmd_str)
        self.assertIn("--top-p 0.95", cmd_str)
        self.assertIn("--top-k 64", cmd_str)
        self.assertIn("--mmproj /content/llama_models/ollama/mmproj-gemma-4-31B-it-Q8_0.gguf", cmd_str)
        self.assertIn("--alias omni-brain", cmd_str)

        cmd_a100 = build_llama_server_command(
            "/content/llama_models/ollama/gemma-4-31B-it-heretic.Q8_0.gguf",
            "/content/llama_models/ollama/mmproj-gemma-4-31B-it-BF16.gguf",
            ctx_size=65536,
            kv_cache_type="q4_0",
            sampling=brain["sampling"],
        )
        self.assertIn("--ctx-size 65536", " ".join(cmd_a100))
        self.assertIn("-ctk q4_0", " ".join(cmd_a100))
        self.assertIn("-ctv q4_0", " ".join(cmd_a100))

        # Verify CUDA release asset selection compares full (major, minor) and matches companion cudart
        assets = [
            {"name": "llama-b13171-bin-win-cuda-12.4-x64.zip", "browser_download_url": "https://ex/win.zip"},
            {"name": "llama-b13171-bin-ubuntu-cuda-12.8-arm64.tar.gz", "browser_download_url": "https://ex/arm.tar.gz"},
            {"name": "llama-b13171-bin-ubuntu-cuda-13.5-x64.tar.gz", "browser_download_url": "https://ex/c135.tar.gz"},
            {"name": "cudart-llama-b13171-bin-ubuntu-cuda-13.5-x64.tar.gz", "browser_download_url": "https://ex/rt135.tar.gz"},
            {"name": "llama-b13171-bin-ubuntu-cuda-12.8-x64.tar.gz", "browser_download_url": "https://ex/c128.tar.gz"},
            {"name": "cudart-llama-b13171-bin-ubuntu-cuda-12.8-x64.tar.gz", "browser_download_url": "https://ex/rt128.tar.gz"},
        ]
        # Colab driver CUDA 13.0 MUST pick compatible cuda-12.8 + matching cudart-12.8 (not incompatible cuda-13.5!)
        picked = select_llama_cuda_release_assets(assets, driver_cuda_major=13, driver_cuda_minor=0)
        self.assertEqual(picked["primary"]["name"], "llama-b13171-bin-ubuntu-cuda-12.8-x64.tar.gz")
        self.assertEqual(picked["cudart"]["name"], "cudart-llama-b13171-bin-ubuntu-cuda-12.8-x64.tar.gz")

        # Verify UI-First bootstrap script is valid Python, removes Ollama & apt-get zstd, and enables async background boot
        boot_py = _build_remote_bootstrap_script(prefetch_video=False, gpu_tier="L4", bundle_b64="e30=")
        ast.parse(boot_py)
        self.assertNotIn("ollama.com/install.sh", boot_py)
        self.assertNotIn("apt-get install", boot_py)
        self.assertNotIn("ollama create", boot_py)
        self.assertIn("OMNI_AUTO_BOOT_BG", boot_py)
        self.assertIn("build_llama_server_command", boot_py)

        # Every model has both l4 and max specs, with safe extensions only
        for mid, entry in bundle["models"]["models"].items():
            for tier in ("l4", "max"):
                self.assertTrue(entry[tier], f"{mid} missing {tier}")
                for spec in entry[tier]:
                    self.assertTrue(
                        is_safe_weight_filename(spec["repo_file"]),
                        f"Unsafe extension in {mid}.{tier}: {spec['repo_file']}",
                    )

        # Aspect ratios all divisible by 16
        for ratio, dims in bundle["presets"]["aspect_ratios"].items():
            for kind in ("image", "video"):
                w, h = dims[kind]
                self.assertEqual(w % 16, 0, f"{ratio} {kind} width {w}")
                self.assertEqual(h % 16, 0, f"{ratio} {kind} height {h}")

    def test_all_8_workflows_hydrate_with_zero_unresolved_placeholders(self) -> None:
        expected_workflows = [
            "noctq_t2i",
            "noctq_edit",
            "anime_sdxl_t2i",
            "wan22_i2v",
            "wan22_t2v",
            "wan22_char_replace",
            "wan22_restyle",
            "mmaudio_mux",
        ]
        self.assertEqual(sorted(self.runner.workflows.keys()), sorted(expected_workflows))

        for wf_name in expected_workflows:
            graph = self.runner.hydrate(
                wf_name,
                overrides={"positive_prompt": "cinematic test prompt"},
                preset_name="Balanced",
                aspect_ratio="16:9",
            )
            self.assertNotIn("_omni_meta", graph)
            serialized = json.dumps(graph)
            self.assertIsNone(ANY_PLACEHOLDER_RE.search(serialized), f"Unresolved token in {wf_name}")

            # Verify dimensions divisible by 16 and save_metadata=false on video outputs
            for node in graph.values():
                inputs = node["inputs"]
                if node["class_type"] == "VHS_VideoCombine":
                    self.assertIs(inputs["save_metadata"], False)
                if "width" in inputs and isinstance(inputs["width"], int):
                    self.assertEqual(inputs["width"] % 16, 0)
                if "height" in inputs and isinstance(inputs["height"], int):
                    self.assertEqual(inputs["height"] % 16, 0)

    def test_dynamic_lora_chain_injection(self) -> None:
        graph = self.runner.hydrate(
            "noctq_t2i",
            overrides={"positive_prompt": "portrait with film grain"},
            extra_loras=[
                {"filename": "film_grain_v1.safetensors", "strength": 0.65},
                {"filename": "cinematic_light.safetensors", "strength": 0.45},
            ],
        )
        lora_nodes = [
            (nid, n)
            for nid, n in graph.items()
            if n["class_type"] == "LoraLoaderModelOnly"
        ]
        self.assertEqual(len(lora_nodes), 2)
        first_id, first_node = lora_nodes[0]
        second_id, second_node = lora_nodes[1]
        self.assertEqual(first_node["inputs"]["model"], ["1", 0])
        self.assertEqual(second_node["inputs"]["model"], [first_id, 0])
        # Consumer node 4 (QwenImage21Cache) must receive the tail of the LoRA chain
        self.assertEqual(graph["4"]["inputs"]["model"], [second_id, 0])

    def test_sam2_dynamic_coordinates_injection(self) -> None:
        pos = [{"x": 220, "y": 140}, {"x": 225, "y": 260}]
        neg = [{"x": 620, "y": 200}, {"x": 16, "y": 16}]
        graph = self.runner.hydrate(
            "wan22_char_replace",
            overrides={
                "source_video": "clip.mp4",
                "ref_character_image": "hero.png",
                "sam2_positive_coords": pos,
                "sam2_negative_coords": neg,
            },
        )
        sam2 = graph["12"]
        self.assertEqual(sam2["class_type"], "Sam2Segmentation")
        self.assertEqual(json.loads(sam2["inputs"]["coordinates_positive"]), pos)
        self.assertEqual(json.loads(sam2["inputs"]["coordinates_negative"]), neg)

    def test_atomic_save_lora_entry_backup_and_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory(prefix="omni_cfg_test_") as tmp:
            tmp_root = Path(tmp)
            shutil.copytree(PROJECT_ROOT / "config", tmp_root / "config")
            shutil.copytree(PROJECT_ROOT / "workflows", tmp_root / "workflows")

            loader = ConfigLoader(tmp_root)
            saved, backup_path = loader.save_lora_entry(
                {
                    "id": "custom_cinematic_grain",
                    "name": "Cinematic Grain v2",
                    "compatible_with": ["noctq_v4"],
                    "repo_id": "example/cinematic-grain-lora",
                    "repo_file": "cinematic_grain_v2.safetensors",
                    "default_strength": 0.7,
                }
            )
            self.assertTrue(backup_path.exists())
            self.assertEqual(backup_path.parent.name, ".backups")
            self.assertEqual(saved["id"], "custom_cinematic_grain")

            reloaded = loader.load_loras()
            ids = [item["id"] for item in reloaded["loras"]]
            self.assertIn("custom_cinematic_grain", ids)

            # Reject unsafe pickle LoRA on save
            with self.assertRaises(ConfigError):
                loader.save_lora_entry(
                    {
                        "id": "bad_pickle",
                        "repo_id": "evil/repo",
                        "repo_file": "bad_weights.ckpt",
                    }
                )

    def test_vault_backup_manifest_covers_both_l4_and_max_plus_loras(self) -> None:
        items = build_vault_download_manifest(self.loader)
        tiers = {i["tier"] for i in items}
        kinds = {i["kind"] for i in items}
        self.assertTrue({"l4", "max", "shared"}.issubset(tiers))
        self.assertEqual(kinds, {"model", "lora"})
        self.assertGreater(len(items), 15)


if __name__ == "__main__":
    unittest.main()
