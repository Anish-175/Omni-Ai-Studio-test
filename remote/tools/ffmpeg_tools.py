"""
remote/tools/ffmpeg_tools.py — Safe Parameterized FFmpeg & FFprobe Media Helpers.

Security & Zero-Persistence Guarantees:
  - Strictly validates that every input and output path resolves inside the
    volatile `/dev/shm/omni_*` root (never touches arbitrary host paths or Drive).
  - Never uses `shell=True`; passes exact argument lists to `ffmpeg` / `ffprobe`.
  - Strips container metadata (`-map_metadata -1`) on every output file.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any


DEFAULT_SHM_ROOT = Path("/dev/shm")
ALLOWED_SHM_PREFIXES = ("omni_in", "omni_out", "omni_tmp")


class MediaPathError(ValueError):
    """Raised when a media tool attempts to access a path outside `/dev/shm/omni_*`."""


def ensure_safe_media_path(path: str | Path, allowed_root: Path | None = None) -> Path:
    """Resolve and verify that `path` lives inside the permitted volatile RAM workspace."""
    resolved = Path(path).resolve()
    if allowed_root is not None:
        root_res = Path(allowed_root).resolve()
        try:
            resolved.relative_to(root_res)
        except ValueError as exc:
            raise MediaPathError(f"Path {resolved} is outside allowed workspace {root_res}.") from exc
        return resolved

    shm_res = DEFAULT_SHM_ROOT.resolve()
    try:
        rel = resolved.relative_to(shm_res)
    except ValueError as exc:
        raise MediaPathError(f"Path {resolved} must reside under /dev/shm/omni_*.") from exc
    if not rel.parts or rel.parts[0] not in ALLOWED_SHM_PREFIXES:
        raise MediaPathError(f"Path {resolved} must be inside one of {ALLOWED_SHM_PREFIXES}.")
    return resolved


def _run_cmd(args: list[str], timeout: int = 180) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(args, capture_output=True, text=True, timeout=timeout, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"{args[0]} failed (exit {proc.returncode}): {proc.stderr[-800:]}")
    return proc


def ffprobe_inspect(media_path: str | Path, allowed_root: Path | None = None) -> dict[str, Any]:
    """Read resolution, duration, FPS, codec, and audio stream presence via ffprobe (Tier 0)."""
    safe_path = ensure_safe_media_path(media_path, allowed_root=allowed_root)
    proc = _run_cmd(
        [
            "ffprobe",
            "-v", "error",
            "-print_format", "json",
            "-show_format",
            "-show_streams",
            str(safe_path),
        ],
        timeout=30,
    )
    info = json.loads(proc.stdout or "{}")
    streams = info.get("streams", [])
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    fmt = info.get("format", {})

    fps = None
    if v_stream and v_stream.get("r_frame_rate"):
        num, _, den = str(v_stream["r_frame_rate"]).partition("/")
        try:
            fps = round(float(num) / float(den or 1), 3)
        except Exception:
            fps = None

    return {
        "ok": True,
        "path": str(safe_path),
        "duration_seconds": float(fmt.get("duration") or 0.0),
        "width": int(v_stream["width"]) if v_stream and v_stream.get("width") else None,
        "height": int(v_stream["height"]) if v_stream and v_stream.get("height") else None,
        "fps": fps,
        "has_audio": a_stream is not None,
        "video_codec": v_stream.get("codec_name") if v_stream else None,
        "audio_codec": a_stream.get("codec_name") if a_stream else None,
    }


def ffmpeg_trim(
    input_path: str | Path,
    output_path: str | Path,
    start_sec: float = 0.0,
    duration_sec: float | None = None,
    allowed_root: Path | None = None,
) -> dict[str, Any]:
    """Trim a video/audio clip with zero container metadata."""
    inp = ensure_safe_media_path(input_path, allowed_root)
    out = ensure_safe_media_path(output_path, allowed_root)
    cmd = ["ffmpeg", "-y", "-ss", str(max(0.0, float(start_sec))), "-i", str(inp)]
    if duration_sec is not None and float(duration_sec) > 0:
        cmd += ["-t", str(float(duration_sec))]
    cmd += ["-map_metadata", "-1", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "aac", str(out)]
    _run_cmd(cmd)
    return {"ok": True, "operation": "trim", "output_path": str(out)}


def ffmpeg_concat(
    input_paths: list[str | Path],
    output_path: str | Path,
    allowed_root: Path | None = None,
) -> dict[str, Any]:
    """Stitch multiple video clips sequentially into one zero-metadata MP4."""
    if len(input_paths) < 2:
        raise ValueError("ffmpeg_concat requires at least 2 input clips.")
    safe_inputs = [ensure_safe_media_path(p, allowed_root) for p in input_paths]
    out = ensure_safe_media_path(output_path, allowed_root)
    list_file = out.parent / f".concat_{out.stem}.txt"
    try:
        lines = [f"file '{str(p)}'" for p in safe_inputs]
        list_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
        _run_cmd(
            [
                "ffmpeg", "-y",
                "-f", "concat", "-safe", "0",
                "-i", str(list_file),
                "-map_metadata", "-1",
                "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
                "-c:a", "aac",
                str(out),
            ]
        )
    finally:
        if list_file.exists():
            list_file.unlink()
    return {"ok": True, "operation": "concat", "output_path": str(out), "clip_count": len(safe_inputs)}


def ffmpeg_resize(
    input_path: str | Path,
    output_path: str | Path,
    width: int,
    height: int,
    allowed_root: Path | None = None,
) -> dict[str, Any]:
    """Resize/upscale a video or image to exact 16-pixel-aligned dimensions."""
    inp = ensure_safe_media_path(input_path, allowed_root)
    out = ensure_safe_media_path(output_path, allowed_root)
    w = max(16, int(width) - (int(width) % 16))
    h = max(16, int(height) - (int(height) % 16))
    _run_cmd(
        [
            "ffmpeg", "-y",
            "-i", str(inp),
            "-vf", f"scale={w}:{h}:flags=lanczos",
            "-map_metadata", "-1",
            "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
            "-c:a", "copy",
            str(out),
        ]
    )
    return {"ok": True, "operation": "resize", "width": w, "height": h, "output_path": str(out)}


def ffmpeg_speed(
    input_path: str | Path,
    output_path: str | Path,
    speed_factor: float = 1.0,
    allowed_root: Path | None = None,
) -> dict[str, Any]:
    """Adjust video playback speed (e.g., 0.5x slow-mo or 2.0x timelapse)."""
    inp = ensure_safe_media_path(input_path, allowed_root)
    out = ensure_safe_media_path(output_path, allowed_root)
    factor = max(0.25, min(4.0, float(speed_factor)))
    pts_expr = f"{1.0 / factor:.4f}*PTS"
    _run_cmd(
        [
            "ffmpeg", "-y",
            "-i", str(inp),
            "-filter:v", f"setpts={pts_expr}",
            "-an",
            "-map_metadata", "-1",
            "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
            str(out),
        ]
    )
    return {"ok": True, "operation": "speed", "speed_factor": factor, "output_path": str(out)}


def ffmpeg_mux_audio(
    video_path: str | Path,
    audio_source_path: str | Path,
    output_path: str | Path,
    allowed_root: Path | None = None,
) -> dict[str, Any]:
    """Mux audio track from `audio_source_path` onto `video_path` with zero metadata."""
    vid = ensure_safe_media_path(video_path, allowed_root)
    aud = ensure_safe_media_path(audio_source_path, allowed_root)
    out = ensure_safe_media_path(output_path, allowed_root)
    _run_cmd(
        [
            "ffmpeg", "-y",
            "-i", str(vid),
            "-i", str(aud),
            "-map", "0:v:0",
            "-map", "1:a:0?",
            "-shortest",
            "-map_metadata", "-1",
            "-c:v", "copy",
            "-c:a", "aac",
            str(out),
        ]
    )
    return {"ok": True, "operation": "mux_audio", "output_path": str(out)}


def ffmpeg_extract_frame(
    video_path: str | Path,
    output_image_path: str | Path,
    frame_index: int = 0,
    allowed_root: Path | None = None,
) -> dict[str, Any]:
    """Extract a single frame (default Frame 0) for character detection or Vision QA."""
    vid = ensure_safe_media_path(video_path, allowed_root)
    out = ensure_safe_media_path(output_image_path, allowed_root)
    _run_cmd(
        [
            "ffmpeg", "-y",
            "-i", str(vid),
            "-vf", f"select=eq(n\\,{max(0, int(frame_index))})",
            "-vframes", "1",
            "-map_metadata", "-1",
            str(out),
        ]
    )
    return {"ok": True, "operation": "extract_frame", "frame_index": frame_index, "output_path": str(out)}


def ffmpeg_contact_sheet(
    video_path: str | Path,
    output_image_path: str | Path,
    allowed_root: Path | None = None,
) -> dict[str, Any]:
    """Extract a 2x2 (4-frame) contact sheet for Gemma 4 31B Vision diagnosis of videos."""
    vid = ensure_safe_media_path(video_path, allowed_root)
    out = ensure_safe_media_path(output_image_path, allowed_root)
    _run_cmd(
        [
            "ffmpeg", "-y",
            "-i", str(vid),
            "-vf", "select='not(mod(n,12))',scale=480:-1,tile=2x2",
            "-frames:v", "1",
            "-map_metadata", "-1",
            str(out),
        ]
    )
    return {"ok": True, "operation": "contact_sheet", "output_path": str(out)}


def run_ffmpeg_action(action: str, params: dict[str, Any], allowed_root: Path | None = None) -> dict[str, Any]:
    """Unified dispatcher for agent `ffmpeg_process` tool calls."""
    act = (action or "").strip().lower()
    if act == "inspect":
        return ffprobe_inspect(params["input_path"], allowed_root=allowed_root)
    if act == "trim":
        return ffmpeg_trim(
            params["input_path"],
            params["output_path"],
            start_sec=float(params.get("start_sec", 0.0)),
            duration_sec=params.get("duration_sec"),
            allowed_root=allowed_root,
        )
    if act == "concat":
        return ffmpeg_concat(params["input_paths"], params["output_path"], allowed_root=allowed_root)
    if act == "resize":
        return ffmpeg_resize(
            params["input_path"],
            params["output_path"],
            width=int(params["width"]),
            height=int(params["height"]),
            allowed_root=allowed_root,
        )
    if act == "speed":
        return ffmpeg_speed(
            params["input_path"],
            params["output_path"],
            speed_factor=float(params.get("speed_factor", 1.0)),
            allowed_root=allowed_root,
        )
    if act == "mux_audio":
        return ffmpeg_mux_audio(
            params["video_path"],
            params["audio_source_path"],
            params["output_path"],
            allowed_root=allowed_root,
        )
    if act == "contact_sheet":
        return ffmpeg_contact_sheet(params["video_path"], params["output_path"], allowed_root=allowed_root)
    raise ValueError(f"Unsupported ffmpeg action: {action!r}")
