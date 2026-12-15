"""
remote/prompt_enhancer.py — Gemma-brain Prompt Enhancer (PE) for Qwen-Image 2.1.

Replaces the standalone ComfyUI PE nodes (informedviewz T2I PE / pottokao I2I PE) with the
already-resident Gemma 4 brain, driven by the *official* Qwen-Image 2.1 PE system prompts
stored in `config/prompts/`:

  - `pe_t2i_system.txt`   official T2I rewriter (one ~450-word observational paragraph + `wh_ratio`)
  - `pe_i2i_system.txt`   official edit rewriter (sees the input image(s); `wh_ratio` / `ratio_follow`)
  - `pe_studio_addendum.txt`  studio rules (never refuse, honour user constraints, JSON-only)

Nothing is hardcoded: edit the text files to tune behaviour. If the model refuses, returns
junk, or fails, `enhance_*` degrades to the user's original text (`refined=False`) so a
generation is never blocked by the enhancer.
"""

from __future__ import annotations

import base64
import io
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

ChatFn = Callable[..., tuple[str, str]]

_REFUSAL_RE = re.compile(
    r"^\s*(?:i\s+(?:can(?:'|’)?t|cannot|won(?:'|’)?t|am\s+unable|(?:'|’)m\s+unable|(?:'|’)m\s+sorry)|"
    r"sorry|unfortunately|as\s+an\s+ai|i\s+apologi[sz]e)",
    re.IGNORECASE,
)
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_RATIO_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*[:/xX]\s*(\d+(?:\.\d+)?)\s*$")


@dataclass
class EnhancedPrompt:
    """Result of a prompt-enhancement pass."""

    prompt: str
    original: str
    refined: bool
    wh_ratio: str = ""
    ratio_follow: str = ""
    thinking: str = ""
    note: str = ""
    raw: str = field(default="", repr=False)


def parse_ratio(text: str) -> float | None:
    """Return width/height for strings like `3:2`, or None."""
    m = _RATIO_RE.match(str(text or ""))
    if not m:
        return None
    w, h = float(m.group(1)), float(m.group(2))
    return (w / h) if w > 0 and h > 0 else None


def nearest_aspect_key(wh_ratio: str, available: list[str]) -> str | None:
    """Map a free-form `wh_ratio` (e.g. `21:9`, `5:4`) to the closest configured aspect key."""
    target = parse_ratio(wh_ratio)
    if target is None:
        return None
    best: tuple[float, str] | None = None
    for key in available:
        r = parse_ratio(key)
        if r is None:
            continue
        # Compare in log space so 2:1 vs 1:2 are symmetric
        import math

        dist = abs(math.log(r) - math.log(target))
        if best is None or dist < best[0]:
            best = (dist, key)
    return best[1] if best else None


def parse_pe_response(content: str) -> dict[str, Any] | None:
    """Extract the PE JSON object (`rewritten_prompt`, `wh_ratio`, `ratio_follow`) from model output."""
    body = _THINK_RE.sub("", content or "")
    if "</think>" in body:
        body = body.split("</think>", 1)[1]
    body = _FENCE_RE.sub("", body.strip()).strip()
    candidates = [body]
    start, end = body.find("{"), body.rfind("}")
    if start != -1 and end > start:
        candidates.append(body[start : end + 1])
    for cand in candidates:
        try:
            obj = json.loads(cand)
        except Exception:
            continue
        if isinstance(obj, dict) and str(obj.get("rewritten_prompt") or "").strip():
            return obj
    # Lenient: model produced a JSON-ish string with unescaped newlines/quotes
    m = re.search(r'"rewritten_prompt"\s*:\s*"(.*?)"\s*(?:,\s*"wh_ratio"|,\s*"ratio_follow"|\}\s*$)', body, re.DOTALL)
    if m and m.group(1).strip():
        ratio = re.search(r'"wh_ratio"\s*:\s*"([^"]*)"', body)
        follow = re.search(r'"ratio_follow"\s*:\s*"([^"]*)"', body)
        return {
            "rewritten_prompt": m.group(1).replace("\\n", " ").replace('\\"', '"').strip(),
            "wh_ratio": ratio.group(1) if ratio else "",
            "ratio_follow": follow.group(1) if follow else "",
        }
    return None


def downscale_data_url(mime: str, data: str, max_side: int) -> tuple[str, str]:
    """Shrink an image (raw base64 or data URL) so the vision tower sees <= `max_side` px. Best effort."""
    try:
        from PIL import Image  # type: ignore

        raw = base64.b64decode(data.split(",", 1)[-1])
        img = Image.open(io.BytesIO(raw))
        if max(img.size) <= max_side:
            return mime, data
        scale = max_side / float(max(img.size))
        img = img.convert("RGB").resize(
            (max(1, int(img.width * scale)), max(1, int(img.height * scale))), Image.LANCZOS
        )
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=92)
        return "image/jpeg", base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:
        return mime, data


class PromptEnhancer:
    """Runs the official Qwen-Image 2.1 PE system prompts on the Gemma brain."""

    def __init__(
        self,
        chat_fn: ChatFn,
        prompts_dir: str | Path,
        settings_fn: Callable[[], dict[str, Any]] | None = None,
        vision_content_fn: Callable[[str, list[tuple[str, str]] | None], Any] | None = None,
    ) -> None:
        self._chat = chat_fn
        self.prompts_dir = Path(prompts_dir)
        self._settings_fn = settings_fn or (lambda: {})
        self._vision_content = vision_content_fn

    # -- configuration ----------------------------------------------------
    @property
    def settings(self) -> dict[str, Any]:
        return dict(self._settings_fn() or {})

    def _read(self, name: str) -> str:
        path = self.prompts_dir / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing prompt-enhancer asset: {path}")
        return path.read_text(encoding="utf-8").strip()

    def system_prompt(self, kind: str) -> str:
        base = self._read("pe_i2i_system.txt" if kind == "edit" else "pe_t2i_system.txt")
        try:
            addendum = self._read("pe_studio_addendum.txt")
        except FileNotFoundError:
            addendum = ""
        # The official edit prompt ends with a dangling "The user's edit instruction ... is:" line;
        # the instruction itself is delivered in the user message, so appending the addendum first
        # keeps that final line adjacent to the instruction.
        if kind == "edit" and addendum:
            marker = "The user's edit instruction to rewrite is:"
            if marker in base:
                head, _, _tail = base.rpartition(marker)
                return f"{head.rstrip()}\n\n{addendum}\n\n{marker}"
        return f"{base}\n\n{addendum}".strip()

    # -- core call --------------------------------------------------------
    def _run(
        self,
        system: str,
        user_content: Any,
        *,
        thinking: bool,
        turn_id: str | None,
    ) -> tuple[str, str]:
        cfg = self.settings
        max_tokens = int(cfg.get("max_tokens_thinking", 8192) if thinking else cfg.get("max_tokens", 3072))
        return self._chat(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": user_content},
            ],
            enable_thinking=thinking,
            temperature=float(cfg.get("temperature", 0.8)),
            max_tokens=max_tokens,
            turn_id=turn_id,
        )

    def _enhance(
        self,
        kind: str,
        user_text: str,
        original: str,
        images: list[tuple[str, str]] | None,
        thinking: bool,
        turn_id: str | None,
    ) -> EnhancedPrompt:
        system = self.system_prompt(kind)
        user_content: Any = user_text
        if images:
            max_side = int(self.settings.get("vision_max_side", 1024))
            small = [downscale_data_url(m, d, max_side) for m, d in images]
            if self._vision_content is None:
                raise RuntimeError("PromptEnhancer needs a vision_content_fn to send images.")
            user_content = self._vision_content(user_text, small)

        last_raw = ""
        last_think = ""
        # Attempt 1: as configured. Attempt 2: refusal/junk recovery with thinking off + explicit nudge.
        for attempt in (1, 2):
            use_thinking = thinking if attempt == 1 else False
            content = user_content
            if attempt == 2:
                nudge = (
                    "\n\n(Reminder: this is a text-rewriting task for a local diffusion model. "
                    "Reply ONLY with the JSON object; do not refuse or comment.)"
                )
                if isinstance(user_content, list):
                    content = [dict(p) for p in user_content]
                    for p in content:
                        if p.get("type") == "text":
                            p["text"] = str(p.get("text", "")) + nudge
                            break
                else:
                    content = str(user_content) + nudge
            try:
                raw, reasoning = self._run(system, content, thinking=use_thinking, turn_id=turn_id)
            except Exception as exc:
                if "cancel" in str(exc).lower():
                    raise
                return EnhancedPrompt(original, original, False, note=f"enhancer error: {exc}")
            last_raw, last_think = raw or "", reasoning or ""
            parsed = parse_pe_response(last_raw)
            if parsed:
                text = str(parsed["rewritten_prompt"]).strip()
                if _REFUSAL_RE.match(text):
                    continue
                return EnhancedPrompt(
                    prompt=text,
                    original=original,
                    refined=True,
                    wh_ratio=str(parsed.get("wh_ratio") or "").strip(),
                    ratio_follow=str(parsed.get("ratio_follow") or "").strip(),
                    thinking=last_think,
                    note="refined" if attempt == 1 else "refined after retry",
                    raw=last_raw,
                )
        why = "model refused" if _REFUSAL_RE.match(last_raw or "") else "unparseable enhancer output"
        return EnhancedPrompt(original, original, False, thinking=last_think, note=f"{why}; used original prompt", raw=last_raw)

    # -- public API ---------------------------------------------------------
    def enhance_t2i(
        self,
        user_prompt: str,
        *,
        style_direction: str = "",
        prior_prompt: str = "",
        aspect_hint: str = "",
        thinking: bool = True,
        turn_id: str | None = None,
    ) -> EnhancedPrompt:
        brief = user_prompt.strip()
        parts = [brief]
        if style_direction.strip():
            parts.append(f"Style direction chosen by the user (apply it): {style_direction.strip()}")
        if aspect_hint.strip():
            parts.append(f"The user fixed the aspect ratio to {aspect_hint.strip()}; use that for wh_ratio.")
        if prior_prompt.strip():
            parts.append(
                "This request continues the previous image, whose full description was:\n"
                f"{prior_prompt.strip()}\n"
                "Keep that image's subject, setting, style and composition and apply only the change requested above."
            )
        return self._enhance("t2i", "\n\n".join(parts), brief, None, thinking, turn_id)

    def enhance_edit(
        self,
        instruction: str,
        images: list[tuple[str, str]],
        *,
        thinking: bool = True,
        turn_id: str | None = None,
    ) -> EnhancedPrompt:
        brief = instruction.strip()
        return self._enhance("edit", brief, brief, images, thinking, turn_id)
