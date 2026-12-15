"""Tests for VRAMManager (L4 vs A100), No-Network Python Sandbox, HF Weight Allowlist, and FFmpeg Path Guard."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from remote.tools.ffmpeg_tools import MediaPathError, ensure_safe_media_path
from remote.tools.hf_hub_tools import UnsafeWeightError, validate_weight_filename
from remote.tools.python_sandbox import run_sandboxed_python
from remote.vram_manager import VRAMManager, VRAMState


class TestVramAndSecurity(unittest.TestCase):
    def test_vram_manager_l4_mutual_exclusion(self) -> None:
        calls = {"stop_llama": 0, "start_llama": [], "free_comfy": 0}
        vm = VRAMManager(
            total_vram_gb=24.0,
            gpu_name="NVIDIA L4",
            stop_llama_fn=lambda: calls.__setitem__("stop_llama", calls["stop_llama"] + 1),
            start_llama_fn=lambda kv: (calls["start_llama"].append(kv), True)[1],
            free_comfy_fn=lambda: calls.__setitem__("free_comfy", calls["free_comfy"] + 1),
        )
        self.assertFalse(vm.is_studio_high_vram)
        self.assertEqual(vm.quant_tier, "l4")
        self.assertEqual(vm.default_ctx_size, 16384)

        vm.acquire_brain()
        self.assertEqual(vm.state, VRAMState.LLM_HOT)
        self.assertTrue(vm.llama_loaded)
        self.assertEqual(calls["start_llama"], ["q8_0"])

        # Switching to Image on L4 MUST stop llama-server cleanly
        vm.acquire_image()
        self.assertEqual(vm.state, VRAMState.IMAGE_HOT)
        self.assertFalse(vm.llama_loaded)
        self.assertTrue(vm.comfy_image_loaded)
        self.assertEqual(calls["stop_llama"], 1)

        # Switching back to Brain on L4 MUST free ComfyUI AND restart llama-server
        vm.acquire_brain()
        self.assertEqual(vm.state, VRAMState.LLM_HOT)
        self.assertFalse(vm.comfy_image_loaded)
        self.assertTrue(vm.llama_loaded)
        self.assertEqual(calls["free_comfy"], 1)
        self.assertEqual(calls["start_llama"], ["q8_0", "q8_0"])

        # Explicit L4 KV-cache q8_0 -> q4_0 fallback stops and relaunches with q4_0
        self.assertTrue(vm.fallback_to_q4_kv_cache())
        self.assertEqual(vm.kv_cache_type, "q4_0")
        self.assertEqual(calls["start_llama"][-1], "q4_0")

    def test_vram_manager_a100_simultaneous_brain_and_image(self) -> None:
        calls = {"stop_llama": 0, "start_llama": [], "free_comfy": 0}
        vm = VRAMManager(
            total_vram_gb=80.0,
            gpu_name="NVIDIA A100-SXM4-80GB",
            stop_llama_fn=lambda: calls.__setitem__("stop_llama", calls["stop_llama"] + 1),
            start_llama_fn=lambda kv: (calls["start_llama"].append(kv), True)[1],
            free_comfy_fn=lambda: calls.__setitem__("free_comfy", calls["free_comfy"] + 1),
        )
        self.assertTrue(vm.is_studio_high_vram)
        self.assertEqual(vm.quant_tier, "max")
        self.assertEqual(vm.default_ctx_size, 65536)

        vm.acquire_brain()
        vm.acquire_image()
        self.assertEqual(vm.state, VRAMState.BRAIN_AND_IMAGE_HOT)
        self.assertTrue(vm.llama_loaded)
        self.assertTrue(vm.comfy_image_loaded)
        self.assertEqual(calls["stop_llama"], 0)
        self.assertEqual(calls["free_comfy"], 0)
        self.assertEqual(calls["start_llama"], ["q8_0"])

        # Returning to Brain on A100 keeps ComfyUI Image resident with zero swaps
        vm.acquire_brain()
        self.assertEqual(vm.state, VRAMState.BRAIN_AND_IMAGE_HOT)
        self.assertEqual(calls["free_comfy"], 0)
        self.assertEqual(len(calls["start_llama"]), 1)

        # Entering Video mode still stops llama-server + frees Image cleanly
        vm.acquire_video()
        self.assertEqual(vm.state, VRAMState.VIDEO_HOT)
        self.assertEqual(calls["stop_llama"], 1)
        self.assertEqual(calls["free_comfy"], 1)

    def test_python_sandbox_blocks_outbound_network_but_allows_local_compute(self) -> None:
        with tempfile.TemporaryDirectory(prefix="omni_sbx_") as tmp:
            # 1. Local math & file I/O inside sandbox workdir succeeds
            ok_res = run_sandboxed_python(
                code=(
                    "from pathlib import Path\n"
                    "Path('result.txt').write_text(str(6 * 7), encoding='utf-8')\n"
                    "print('COMPUTED=' + Path('result.txt').read_text(encoding='utf-8'))\n"
                ),
                workdir=tmp,
                timeout_seconds=10,
            )
            self.assertTrue(ok_res["ok"], f"Local sandbox script failed: {ok_res['stderr']}")
            self.assertIn("COMPUTED=42", ok_res["stdout"])

            # 2. Outbound socket connection is actively blocked
            net_res = run_sandboxed_python(
                code=(
                    "import socket\n"
                    "s = socket.create_connection(('1.1.1.1', 80), timeout=2)\n"
                ),
                workdir=tmp,
                timeout_seconds=10,
            )
            self.assertFalse(net_res["ok"])
            self.assertIn("PermissionError", net_res["stderr"])

            # 3. Raw socket.socket() instantiation is actively blocked
            raw_sock_res = run_sandboxed_python(
                code="import socket; socket.socket(socket.AF_INET, socket.SOCK_STREAM)\n",
                workdir=tmp,
                timeout_seconds=10,
            )
            self.assertFalse(raw_sock_res["ok"])
            self.assertIn("PermissionError", raw_sock_res["stderr"])

    def test_hf_hub_weight_safety_allowlist(self) -> None:
        # Allowed safe formats
        validate_weight_filename("my_lora_v1.safetensors", asset_kind="lora")
        validate_weight_filename("gemma4.Q4_K_M.gguf", asset_kind="model")
        validate_weight_filename("yolov10m.onnx", asset_kind="detection")

        # Rejected unsafe pickle / binary formats
        for bad in ("evil.ckpt", "model.pt", "weights.pth", "pytorch_model.bin", "payload.pkl"):
            with self.assertRaises(UnsafeWeightError):
                validate_weight_filename(bad, asset_kind="model")

        # LoRAs must specifically be .safetensors
        with self.assertRaises(UnsafeWeightError):
            validate_weight_filename("weird.gguf", asset_kind="lora")

    def test_ffmpeg_path_guard_blocks_outside_workspace(self) -> None:
        with tempfile.TemporaryDirectory(prefix="omni_media_") as tmp:
            root = Path(tmp)
            good = root / "clip.mp4"
            self.assertEqual(ensure_safe_media_path(good, allowed_root=root), good.resolve())
            with self.assertRaises(MediaPathError):
                ensure_safe_media_path(root.parent / "escape.mp4", allowed_root=root)

    def test_build_llama_library_path_includes_companion_cudart_subdir(self) -> None:
        from remote.vram_manager import build_llama_library_path

        with tempfile.TemporaryDirectory(prefix="omni_llama_bin_") as tmp:
            base = Path(tmp)
            bin_dir = base / "llama-b13171"
            cudart_dir = base / "cudart-llama-b13171-bin-ubuntu-cuda-12.8-x64"
            bin_dir.mkdir()
            cudart_dir.mkdir()
            fake_bin = bin_dir / "llama-server"
            fake_bin.write_text("", encoding="utf-8")

            ld_path = build_llama_library_path(fake_bin, existing="/custom/lib")
            self.assertIn(str(bin_dir.resolve()), ld_path)
            self.assertIn(str(cudart_dir.resolve()), ld_path)
            self.assertTrue(ld_path.endswith(":/custom/lib"))


if __name__ == "__main__":
    unittest.main()
