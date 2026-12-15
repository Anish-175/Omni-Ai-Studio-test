"""
host/config_loader.py — Declarative YAML & Workflow Config Loader for Omni-AI Studio.

Loads, validates, and bundles:
  - config/models.yaml
  - config/loras.yaml
  - config/presets.yaml
  - config/agent_tools.yaml
  - workflows/*.json

Features:
  - Uses PyYAML when available, with a clean pure-Python fallback YAML parser/dumper
    so local tooling and unit tests work with zero extra pip installs.
  - Provides friendly line-numbered syntax error messages if a user makes a typo.
  - Enforces strict weight safety allowlist (.safetensors, .gguf, .onnx only).
  - Atomic backup-first helpers (`save_lora_entry`, `save_model_entry`) writing
    timestamped backups to `config/.backups/` before modifying YAML files.
"""

from __future__ import annotations

import copy
import datetime as _dt
import json
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any

try:
    import yaml as _pyyaml  # type: ignore
except ImportError:  # pragma: no cover - exercised on stock Windows Python
    _pyyaml = None


ALLOWED_WEIGHT_EXTENSIONS = (".safetensors", ".gguf", ".onnx")
BLOCKED_WEIGHT_EXTENSIONS = (".ckpt", ".pt", ".pth", ".bin", ".pkl", ".pickle")


class ConfigError(ValueError):
    """Raised when a YAML config or workflow template fails validation."""


# ---------------------------------------------------------------------------
# Pure-Python YAML fallback (supports the clean YAML subset used by Omni-AI)
# ---------------------------------------------------------------------------

def _strip_inline_comment(text: str) -> str:
    """Remove trailing `# comment` outside quoted strings."""
    in_single = False
    in_double = False
    escaped = False
    for idx, ch in enumerate(text):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_double:
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            if idx == 0 or text[idx - 1].isspace():
                return text[:idx].rstrip()
    return text.rstrip()


def _parse_scalar(raw: str, line_no: int) -> Any:
    """Parse a YAML scalar, inline list `[...]`, or inline dict `{...}`."""
    s = raw.strip()
    if s == "" or s in ("null", "Null", "NULL", "~"):
        return None
    if s in ("true", "True", "TRUE"):
        return True
    if s in ("false", "False", "FALSE"):
        return False
    if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
        if s.startswith('"'):
            try:
                return json.loads(s)
            except json.JSONDecodeError as exc:
                raise ConfigError(f"Line {line_no}: invalid double-quoted string: {exc}") from exc
        return s[1:-1].replace("''", "'")
    if s.startswith("[") and s.endswith("]"):
        inner = s[1:-1].strip()
        if not inner:
            return []
        parts = _split_flow_items(inner)
        return [_parse_scalar(p, line_no) for p in parts]
    if s.startswith("{") and s.endswith("}"):
        inner = s[1:-1].strip()
        if not inner:
            return {}
        out: dict[str, Any] = {}
        for part in _split_flow_items(inner):
            if ":" not in part:
                raise ConfigError(f"Line {line_no}: invalid inline mapping entry: {part!r}")
            k, v = part.split(":", 1)
            out[str(_parse_scalar(k, line_no))] = _parse_scalar(v, line_no)
        return out
    if re.fullmatch(r"-?\d+", s):
        return int(s)
    if re.fullmatch(r"-?\d+\.\d+", s):
        return float(s)
    return s


def _split_flow_items(inner: str) -> list[str]:
    items: list[str] = []
    cur: list[str] = []
    depth = 0
    in_single = False
    in_double = False
    escaped = False
    for ch in inner:
        if escaped:
            cur.append(ch)
            escaped = False
            continue
        if ch == "\\" and in_double:
            cur.append(ch)
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif not in_single and not in_double:
            if ch in "[{":
                depth += 1
            elif ch in "]}":
                depth -= 1
            elif ch == "," and depth == 0:
                items.append("".join(cur).strip())
                cur = []
                continue
        cur.append(ch)
    tail = "".join(cur).strip()
    if tail:
        items.append(tail)
    return items


def _split_key_value(content: str) -> tuple[str, str] | None:
    """Split `key: value` outside quotes."""
    in_single = False
    in_double = False
    for idx, ch in enumerate(content):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == ":" and not in_single and not in_double:
            if idx + 1 == len(content) or content[idx + 1].isspace():
                return content[:idx].strip(), content[idx + 1 :].strip()
    return None


def _fallback_yaml_load(text: str, source_name: str = "<string>") -> Any:
    """Minimal indentation-based YAML parser for Omni-AI config files."""
    raw_lines = text.splitlines()
    tokens: list[tuple[int, int, str]] = []
    for line_no, raw_line in enumerate(raw_lines, start=1):
        if "\t" in raw_line[: len(raw_line) - len(raw_line.lstrip(" \t"))]:
            raise ConfigError(f"{source_name}:{line_no}: tabs are not allowed in YAML indentation")
        cleaned = _strip_inline_comment(raw_line)
        if not cleaned.strip():
            continue
        indent = len(cleaned) - len(cleaned.lstrip(" "))
        tokens.append((line_no, indent, cleaned.strip()))

    if not tokens:
        return {}

    def parse_block(idx: int, min_indent: int) -> tuple[Any, int]:
        line_no, indent, content = tokens[idx]
        if content.startswith("- ") or content == "-":
            result_list: list[Any] = []
            while idx < len(tokens):
                ln, ind, text_item = tokens[idx]
                if ind < min_indent:
                    break
                if ind != indent or not (text_item.startswith("- ") or text_item == "-"):
                    break
                rest = text_item[2:].strip() if text_item.startswith("- ") else ""
                idx += 1
                if not rest:
                    if idx < len(tokens) and tokens[idx][1] > ind:
                        val, idx = parse_block(idx, tokens[idx][1])
                        result_list.append(val)
                    else:
                        result_list.append(None)
                else:
                    kv = _split_key_value(rest)
                    if kv is not None:
                        item_dict: dict[str, Any] = {}
                        k_raw, v_raw = kv
                        key = str(_parse_scalar(k_raw, ln))
                        if v_raw:
                            item_dict[key] = _parse_scalar(v_raw, ln)
                        elif idx < len(tokens) and tokens[idx][1] > ind + 2:
                            val, idx = parse_block(idx, tokens[idx][1])
                            item_dict[key] = val
                        else:
                            item_dict[key] = None
                        # Consume remaining keys of this dict item at indent > ind
                        if idx < len(tokens) and tokens[idx][1] > ind:
                            sub_indent = tokens[idx][1]
                            while idx < len(tokens) and tokens[idx][1] == sub_indent:
                                sub_ln, _, sub_text = tokens[idx]
                                sub_kv = _split_key_value(sub_text)
                                if sub_kv is None:
                                    break
                                sk_raw, sv_raw = sub_kv
                                sk = str(_parse_scalar(sk_raw, sub_ln))
                                idx += 1
                                if sv_raw:
                                    item_dict[sk] = _parse_scalar(sv_raw, sub_ln)
                                elif idx < len(tokens) and tokens[idx][1] > sub_indent:
                                    sval, idx = parse_block(idx, tokens[idx][1])
                                    item_dict[sk] = sval
                                else:
                                    item_dict[sk] = None
                        result_list.append(item_dict)
                    else:
                        result_list.append(_parse_scalar(rest, ln))
            return result_list, idx

        result_dict: dict[str, Any] = {}
        while idx < len(tokens):
            ln, ind, text_item = tokens[idx]
            if ind < min_indent:
                break
            if ind != indent:
                raise ConfigError(
                    f"{source_name}:{ln}: unexpected indentation (got {ind}, expected {indent})"
                )
            kv = _split_key_value(text_item)
            if kv is None:
                raise ConfigError(f"{source_name}:{ln}: expected `key: value`, got {text_item!r}")
            k_raw, v_raw = kv
            key = str(_parse_scalar(k_raw, ln))
            idx += 1
            if v_raw:
                result_dict[key] = _parse_scalar(v_raw, ln)
            elif idx < len(tokens) and tokens[idx][1] > ind:
                val, idx = parse_block(idx, tokens[idx][1])
                result_dict[key] = val
            else:
                result_dict[key] = None
        return result_dict, idx

    parsed, _ = parse_block(0, tokens[0][1])
    return parsed


def _format_scalar(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    return json.dumps(str(value), ensure_ascii=False)


def _fallback_yaml_dump(data: Any, indent: int = 0) -> str:
    """Serialize Python dicts/lists into clean human-readable YAML."""
    pad = " " * indent
    if isinstance(data, dict):
        if not data:
            return f"{pad}{{}}\n"
        lines: list[str] = []
        for k, v in data.items():
            key_str = str(k)
            if re.search(r"[:\s#\[\]{}]", key_str) or key_str in ("true", "false", "null"):
                key_str = json.dumps(key_str)
            if isinstance(v, dict):
                if not v:
                    lines.append(f"{pad}{key_str}: {{}}\n")
                else:
                    lines.append(f"{pad}{key_str}:\n")
                    lines.append(_fallback_yaml_dump(v, indent + 2))
            elif isinstance(v, list):
                if not v:
                    lines.append(f"{pad}{key_str}: []\n")
                elif all(not isinstance(item, (dict, list)) for item in v) and len(v) <= 4 and all(
                    isinstance(item, (int, float)) for item in v
                ):
                    inner = ", ".join(_format_scalar(i) for i in v)
                    lines.append(f"{pad}{key_str}: [{inner}]\n")
                else:
                    lines.append(f"{pad}{key_str}:\n")
                    lines.append(_fallback_yaml_dump(v, indent + 2))
            else:
                lines.append(f"{pad}{key_str}: {_format_scalar(v)}\n")
        return "".join(lines)
    if isinstance(data, list):
        if not data:
            return f"{pad}[]\n"
        lines = []
        for item in data:
            if isinstance(item, dict) and item:
                items_iter = list(item.items())
                first_k, first_v = items_iter[0]
                if isinstance(first_v, (dict, list)) and first_v:
                    lines.append(f"{pad}- {first_k}:\n")
                    lines.append(_fallback_yaml_dump(first_v, indent + 4))
                else:
                    val_str = "[]" if first_v == [] else "{}" if first_v == {} else _format_scalar(first_v)
                    lines.append(f"{pad}- {first_k}: {val_str}\n")
                for sub_k, sub_v in items_iter[1:]:
                    if isinstance(sub_v, (dict, list)) and sub_v:
                        lines.append(f"{pad}  {sub_k}:\n")
                        lines.append(_fallback_yaml_dump(sub_v, indent + 4))
                    else:
                        val_str = "[]" if sub_v == [] else "{}" if sub_v == {} else _format_scalar(sub_v)
                        lines.append(f"{pad}  {sub_k}: {val_str}\n")
            else:
                lines.append(f"{pad}- {_format_scalar(item)}\n")
        return "".join(lines)
    return f"{pad}{_format_scalar(data)}\n"


def load_yaml_file(path: Path) -> Any:
    """Read and parse a YAML file with friendly line-numbered error messages."""
    text = path.read_text(encoding="utf-8")
    if _pyyaml is not None:
        try:
            data = _pyyaml.safe_load(text)
            return {} if data is None else data
        except _pyyaml.YAMLError as exc:
            mark = getattr(exc, "problem_mark", None)
            if mark is not None:
                raise ConfigError(
                    f"YAML syntax error in {path.name} at line {mark.line + 1}, column {mark.column + 1}: {exc}"
                ) from exc
            raise ConfigError(f"YAML syntax error in {path.name}: {exc}") from exc
    return _fallback_yaml_load(text, source_name=path.name)


def dump_yaml_text(data: Any, header_comment: str = "") -> str:
    """Serialize data to clean YAML text, preserving an optional top-of-file comment banner."""
    if _pyyaml is not None:
        body = _pyyaml.safe_dump(
            data,
            sort_keys=False,
            allow_unicode=True,
            default_flow_style=False,
            width=110,
        )
    else:
        body = _fallback_yaml_dump(data)
    if header_comment:
        return header_comment.rstrip() + "\n\n" + body
    return body


# ---------------------------------------------------------------------------
# Safety & Schema Validation
# ---------------------------------------------------------------------------

def is_safe_weight_filename(filename: str) -> bool:
    """Return True iff the filename ends with an allowed weight extension (.safetensors/.gguf/.onnx)."""
    low = filename.strip().lower()
    if any(low.endswith(ext) for ext in BLOCKED_WEIGHT_EXTENSIONS):
        return False
    return any(low.endswith(ext) for ext in ALLOWED_WEIGHT_EXTENSIONS)


def assert_safe_weight_filename(filename: str, context: str = "") -> None:
    if not is_safe_weight_filename(filename):
        ctx = f" ({context})" if context else ""
        raise ConfigError(
            f"Blocked unsafe model/LoRA filename {filename!r}{ctx}. "
            f"Only {', '.join(ALLOWED_WEIGHT_EXTENSIONS)} files are allowed."
        )


def validate_models_config(data: dict[str, Any]) -> None:
    models = data.get("models")
    if not isinstance(models, dict) or not models:
        raise ConfigError("config/models.yaml must define a non-empty `models` mapping.")

    for tier in ("l4", "max"):
        seen_targets: dict[str, tuple[str, str, str]] = {}
        for model_id, entry in models.items():
            if not isinstance(entry, dict):
                raise ConfigError(f"Model {model_id!r} must be a mapping.")
            specs = entry.get(tier)
            if not isinstance(specs, list) or not specs:
                raise ConfigError(f"Model {model_id!r} is missing required `{tier}` file specs.")
            for spec in specs:
                for req in ("role", "repo_id", "repo_file", "target_path", "size_gb"):
                    if req not in spec or spec[req] in (None, ""):
                        raise ConfigError(f"Model {model_id!r} ({tier}) spec missing `{req}`.")
                assert_safe_weight_filename(str(spec["repo_file"]), f"{model_id}.{tier}.repo_file")
                assert_safe_weight_filename(str(spec["target_path"]), f"{model_id}.{tier}.target_path")
                target = str(spec["target_path"]).replace("\\", "/")
                source_sig = (str(spec["repo_id"]), str(spec["repo_file"]))
                if target in seen_targets:
                    prev_model, prev_repo, prev_file = seen_targets[target]
                    if (prev_repo, prev_file) != source_sig:
                        raise ConfigError(
                            f"Duplicate target_path {target!r} in tier `{tier}` between "
                            f"{prev_model!r} and {model_id!r}."
                        )
                else:
                    seen_targets[target] = (model_id, source_sig[0], source_sig[1])


def validate_loras_config(data: dict[str, Any]) -> None:
    loras = data.get("loras")
    if not isinstance(loras, list):
        raise ConfigError("config/loras.yaml must define a `loras` list.")
    seen_ids: set[str] = set()
    seen_targets: set[str] = set()
    for entry in loras:
        for req in ("id", "name", "compatible_with", "repo_id", "repo_file", "target_path"):
            if req not in entry or entry[req] in (None, ""):
                raise ConfigError(f"LoRA entry missing `{req}`: {entry!r}")
        lid = str(entry["id"])
        if lid in seen_ids:
            raise ConfigError(f"Duplicate LoRA id {lid!r} in config/loras.yaml.")
        seen_ids.add(lid)
        if not str(entry["repo_file"]).lower().endswith(".safetensors"):
            raise ConfigError(f"LoRA {lid!r} must use .safetensors: {entry['repo_file']!r}")
        if not str(entry["target_path"]).lower().endswith(".safetensors"):
            raise ConfigError(f"LoRA {lid!r} target_path must use .safetensors: {entry['target_path']!r}")
        target = str(entry["target_path"]).replace("\\", "/")
        if target in seen_targets:
            raise ConfigError(f"Duplicate LoRA target_path {target!r}.")
        seen_targets.add(target)


def validate_presets_config(data: dict[str, Any]) -> None:
    presets = data.get("presets")
    if not isinstance(presets, dict):
        raise ConfigError("config/presets.yaml must define `presets`.")
    for required_preset in ("Fast", "Balanced", "Max"):
        if required_preset not in presets:
            raise ConfigError(f"config/presets.yaml missing preset {required_preset!r}.")
    aspects = data.get("aspect_ratios", {})
    if not isinstance(aspects, dict) or not aspects:
        raise ConfigError("config/presets.yaml must define `aspect_ratios`.")
    for ratio, dims in aspects.items():
        for kind in ("image", "video"):
            pair = dims.get(kind)
            if not isinstance(pair, list) or len(pair) != 2:
                raise ConfigError(f"Aspect ratio {ratio!r} missing `{kind}` [w, h].")
            w, h = int(pair[0]), int(pair[1])
            if w % 16 != 0 or h % 16 != 0:
                raise ConfigError(
                    f"Aspect ratio {ratio!r} {kind} dimensions {w}x{h} must be divisible by 16."
                )


def validate_agent_tools_config(data: dict[str, Any]) -> None:
    tools = data.get("tools")
    if not isinstance(tools, dict) or not tools:
        raise ConfigError("config/agent_tools.yaml must define `tools`.")
    valid_tiers = {"tier_0", "tier_1", "tier_2"}
    valid_targets = {"colab_gpu", "colab_no_net", "local_host"}
    for name, spec in tools.items():
        if spec.get("tier") not in valid_tiers:
            raise ConfigError(f"Tool {name!r} has invalid tier {spec.get('tier')!r}.")
        if spec.get("execution_target") not in valid_targets:
            raise ConfigError(f"Tool {name!r} has invalid execution_target {spec.get('execution_target')!r}.")


# ---------------------------------------------------------------------------
# Config Bundle & Atomic Backup-First Writers
# ---------------------------------------------------------------------------

class ConfigLoader:
    """Loads, validates, and atomically updates Omni-AI Studio configs & workflows."""

    def __init__(self, project_root: str | Path | None = None) -> None:
        if project_root is None:
            project_root = Path(__file__).resolve().parent.parent
        self.project_root = Path(project_root)
        self.config_dir = self.project_root / "config"
        self.workflows_dir = self.project_root / "workflows"
        self.backups_dir = self.config_dir / ".backups"

    def load_models(self) -> dict[str, Any]:
        data = load_yaml_file(self.config_dir / "models.yaml")
        validate_models_config(data)
        return data

    def load_loras(self) -> dict[str, Any]:
        data = load_yaml_file(self.config_dir / "loras.yaml")
        validate_loras_config(data)
        return data

    def load_presets(self) -> dict[str, Any]:
        data = load_yaml_file(self.config_dir / "presets.yaml")
        validate_presets_config(data)
        return data

    def load_agent_tools(self) -> dict[str, Any]:
        data = load_yaml_file(self.config_dir / "agent_tools.yaml")
        validate_agent_tools_config(data)
        return data

    def load_workflows(self) -> dict[str, dict[str, Any]]:
        workflows: dict[str, dict[str, Any]] = {}
        if not self.workflows_dir.exists():
            raise ConfigError(f"Workflows directory not found: {self.workflows_dir}")
        for wf_path in sorted(self.workflows_dir.glob("*.json")):
            try:
                workflows[wf_path.stem] = json.loads(wf_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                raise ConfigError(f"Invalid JSON in workflow {wf_path.name}: {exc}") from exc
        return workflows

    def load_bundle(self) -> dict[str, Any]:
        """Load and validate all YAML configs + JSON workflows into a single bundle dict."""
        return {
            "models": self.load_models(),
            "loras": self.load_loras(),
            "presets": self.load_presets(),
            "agent_tools": self.load_agent_tools(),
            "workflows": self.load_workflows(),
        }

    def _backup_file(self, path: Path) -> Path:
        self.backups_dir.mkdir(parents=True, exist_ok=True)
        stamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        backup_path = self.backups_dir / f"{path.stem}_{stamp}{path.suffix}"
        shutil.copy2(path, backup_path)
        return backup_path

    def _atomic_write(self, path: Path, content: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(content)
            os.replace(tmp_name, path)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    def save_lora_entry(self, entry: dict[str, Any]) -> tuple[dict[str, Any], Path]:
        """
        Validate and atomically append/update a LoRA entry in config/loras.yaml.
        Creates a timestamped backup in config/.backups/ before editing.
        """
        loras_path = self.config_dir / "loras.yaml"
        data = self.load_loras()
        new_entry = copy.deepcopy(entry)

        repo_file = str(new_entry.get("repo_file", "")).strip()
        assert_safe_weight_filename(repo_file, "save_lora_entry.repo_file")
        if not repo_file.lower().endswith(".safetensors"):
            raise ConfigError(f"LoRA must be a .safetensors file, got {repo_file!r}")

        if not new_entry.get("target_path"):
            new_entry["target_path"] = f"models/loras/{Path(repo_file).name}"
        if not new_entry.get("id"):
            stem = re.sub(r"[^a-zA-Z0-9_]+", "_", Path(repo_file).stem).strip("_").lower()
            new_entry["id"] = stem or "custom_lora"
        new_entry.setdefault("name", new_entry["id"])
        new_entry.setdefault("compatible_with", ["noctq_v4"])
        new_entry.setdefault("role", "style")
        new_entry.setdefault("size_gb", 0.25)
        new_entry.setdefault("default_strength", 0.8)
        new_entry.setdefault("trigger_words", [])
        new_entry.setdefault("auto_apply", False)
        new_entry.setdefault("notes", "Saved from Omni-AI Studio UI.")

        updated_loras = [item for item in data["loras"] if item.get("id") != new_entry["id"]]
        updated_loras.append(new_entry)
        candidate = copy.deepcopy(data)
        candidate["loras"] = updated_loras
        validate_loras_config(candidate)

        backup_path = self._backup_file(loras_path)
        header = (
            "# =============================================================================\n"
            "# Omni-AI Studio — Declarative LoRA Registry (config/loras.yaml)\n"
            "# Updated atomically by Omni-AI Studio (backup stored in config/.backups/)\n"
            "# ============================================================================="
        )
        self._atomic_write(loras_path, dump_yaml_text(candidate, header_comment=header))
        return new_entry, backup_path

    def save_model_entry(self, model_id: str, entry: dict[str, Any]) -> tuple[dict[str, Any], Path]:
        """
        Validate and atomically add/update a base model entry in config/models.yaml.
        Creates a timestamped backup in config/.backups/ before editing.
        """
        models_path = self.config_dir / "models.yaml"
        data = self.load_models()
        clean_id = re.sub(r"[^a-zA-Z0-9_]+", "_", model_id).strip("_").lower()
        if not clean_id:
            raise ConfigError("Model id cannot be empty.")

        candidate = copy.deepcopy(data)
        candidate["models"][clean_id] = copy.deepcopy(entry)
        validate_models_config(candidate)

        backup_path = self._backup_file(models_path)
        header = (
            "# =============================================================================\n"
            "# Omni-AI Studio — Declarative Model Registry (config/models.yaml)\n"
            "# Updated atomically by Omni-AI Studio (backup stored in config/.backups/)\n"
            "# ============================================================================="
        )
        self._atomic_write(models_path, dump_yaml_text(candidate, header_comment=header))
        return candidate["models"][clean_id], backup_path
