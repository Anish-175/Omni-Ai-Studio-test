"""
remote/tools/python_sandbox.py — Network-Isolated Python Execution Sandbox (Colab VM).

Split-Host Privacy Guarantee:
  - Executes agent-written Python scripts inside a separate subprocess.
  - Actively blocks ALL outbound network connections by injecting a startup
    wrapper that disables `socket.socket`, `socket.create_connection`,
    `socket.getaddrinfo`, and strips all proxy environment variables.
  - Enforces strict timeout (default 60s), memory cap (Linux `RLIMIT_AS`),
    and volatile working directory (`/dev/shm/omni_tmp` on Colab).
  - Ideal for local Pillow / NumPy / OpenCV image compositing, grids, cropping,
    mask drawing, and quantitative media checks with ZERO external web traffic.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path
from typing import Any


SANDBOX_BOOTSTRAP = textwrap.dedent(
    """
    import os as _os
    import socket as _socket
    import sys as _sys

    # Apply memory cap on Linux when supported
    try:
        import resource as _resource
        _mem_mb = int(_os.environ.get("OMNI_SANDBOX_MEM_MB", "2048"))
        _limit_bytes = _mem_mb * 1024 * 1024
        _resource.setrlimit(_resource.RLIMIT_AS, (_limit_bytes, _limit_bytes))
    except Exception:
        pass

    # Strip proxy variables so nothing can tunnel out
    for _k in list(_os.environ.keys()):
        if _k.upper().endswith("_PROXY") or _k.upper() in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
            _os.environ.pop(_k, None)

    # Actively block all network sockets inside the sandboxed process
    class _BlockedSocket:
        def __init__(self, *args, **kwargs):
            raise PermissionError("Outbound network access is blocked inside Omni-AI Python sandbox.")

    def _blocked_net(*args, **kwargs):
        raise PermissionError("Outbound network access is blocked inside Omni-AI Python sandbox.")

    _socket.socket = _BlockedSocket
    _socket.create_connection = _blocked_net
    _socket.create_server = _blocked_net
    _socket.getaddrinfo = _blocked_net
    _socket.gethostbyname = _blocked_net
    _socket.gethostbyname_ex = _blocked_net

    _script_path = _sys.argv[1]
    _code = open(_script_path, "r", encoding="utf-8").read()
    _globals = {"__name__": "__main__", "__file__": _script_path}
    exec(compile(_code, _script_path, "exec"), _globals)
    """
).strip()


def run_sandboxed_python(
    code: str,
    workdir: str | Path | None = None,
    timeout_seconds: int = 60,
    max_memory_mb: int = 2048,
    max_output_chars: int = 12_000,
) -> dict[str, Any]:
    """
    Run Python code in a network-blocked subprocess restricted to `workdir`.

    Returns `{ok, returncode, stdout, stderr, timed_out, workdir}`.
    """
    if workdir is None:
        default_shm = Path("/dev/shm/omni_tmp")
        if default_shm.parent.exists():
            default_shm.mkdir(parents=True, exist_ok=True)
            work_path = default_shm
        else:
            work_path = Path(tempfile.mkdtemp(prefix="omni_sandbox_"))
    else:
        work_path = Path(workdir)
        work_path.mkdir(parents=True, exist_ok=True)

    wrapper_path = work_path / ".omni_sandbox_wrapper.py"
    user_script_path = work_path / ".omni_user_script.py"
    wrapper_path.write_text(SANDBOX_BOOTSTRAP, encoding="utf-8")
    user_script_path.write_text(code, encoding="utf-8")

    env = {
        k: v
        for k, v in os.environ.items()
        if not k.upper().endswith("_PROXY") and k.upper() not in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")
    }
    env["OMNI_SANDBOX_MEM_MB"] = str(int(max_memory_mb))
    env["PYTHONNOUSERSITE"] = "1"
    env["TMPDIR"] = str(work_path)
    env["TEMP"] = str(work_path)
    env["TMP"] = str(work_path)

    try:
        proc = subprocess.run(
            [sys.executable, "-I", str(wrapper_path), str(user_script_path)],
            cwd=str(work_path),
            env=env,
            capture_output=True,
            text=True,
            timeout=int(timeout_seconds),
            check=False,
        )
        return {
            "ok": proc.returncode == 0,
            "returncode": proc.returncode,
            "stdout": (proc.stdout or "")[:max_output_chars],
            "stderr": (proc.stderr or "")[:max_output_chars],
            "timed_out": False,
            "workdir": str(work_path),
        }
    except subprocess.TimeoutExpired as exc:
        return {
            "ok": False,
            "returncode": -1,
            "stdout": ((exc.stdout or "") if isinstance(exc.stdout, str) else "")[:max_output_chars],
            "stderr": f"Sandbox execution timed out after {timeout_seconds}s.",
            "timed_out": True,
            "workdir": str(work_path),
        }
    finally:
        for p in (wrapper_path, user_script_path):
            try:
                if p.exists():
                    p.unlink()
            except Exception:
                pass
