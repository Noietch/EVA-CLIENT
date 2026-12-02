"""Launch external harness CLIs in a minimal Bubblewrap environment on Linux."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

_READ_ONLY = (
    "/usr",
    "/bin",
    "/lib",
    "/lib64",
    "/etc/ssl",
    "/etc/pki",
    "/etc/hosts",
    "/etc/resolv.conf",
    "/etc/nsswitch.conf",
    "/etc/ld.so.cache",
)
_ENV = {
    "LANG",
    "LC_ALL",
    "TZ",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "NO_PROXY",
    "http_proxy",
    "https_proxy",
    "no_proxy",
    "CODEX_HOME",
    "EVA_AGENT_API_KEY",
    "CLAUDE_CONFIG_DIR",
    "ANTHROPIC_BASE_URL",
    "ANTHROPIC_API_KEY",
    "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC",
}


def wrap(
    command: list[str],
    env: dict[str, str],
    workspace: Path,
    settings: dict,
    config_dir: Path,
) -> tuple[list[str], dict[str, str]]:
    if not settings.get("enabled"):
        return command, env
    if sys.platform != "linux":
        raise RuntimeError("agent.sandbox requires Linux and Bubblewrap (bwrap)")
    executable = shutil.which(str(settings.get("binary") or "bwrap"))
    if executable is None:
        raise RuntimeError("install Bubblewrap (bwrap) to use agent.sandbox")

    invocation = Path(command[0]).absolute()
    binary = invocation.resolve(strict=True)
    prefix = str(settings.get("runtime_dir") or "")
    runtime = (config_dir / Path(prefix).expanduser()).resolve() if prefix else None
    if runtime is not None and (not runtime.is_dir() or not binary.is_relative_to(runtime)):
        raise ValueError("agent.sandbox.runtime_dir must be the installed CLI's runtime directory")
    if runtime is not None and (
        runtime in {Path("/"), Path("/home"), Path("/etc"), Path("/usr")}
        or config_dir.is_relative_to(runtime)
    ):
        raise ValueError("agent.sandbox.runtime_dir must be a dedicated CLI installation")

    wrapper = [
        executable,
        "--unshare-user",
        "--unshare-pid",
        "--unshare-ipc",
        "--unshare-uts",
        "--die-with-parent",
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--tmpfs",
        "/tmp",
    ]
    for item in _READ_ONLY:
        wrapper.extend(("--ro-bind-try", item, item))
    install = runtime or binary
    if not any(install.is_relative_to(path) for path in ("/usr", "/bin")):
        wrapper.extend(("--ro-bind", str(install), str(install)))
    if invocation != binary and not any(
        invocation.is_relative_to(path) for path in ("/usr", "/bin", install)
    ):
        wrapper.extend(("--symlink", str(binary), str(invocation)))
    wrapper.extend(("--bind", str(workspace), str(workspace), "--chdir", str(workspace)))

    isolated_env = {name: value for name, value in env.items() if name in _ENV}
    isolated_env["HOME"] = str(workspace)
    isolated_env["PATH"] = f"{invocation.parent}:/usr/local/bin:/usr/bin:/bin"
    for name in ("NO_PROXY", "no_proxy"):
        isolated_env[name] = ",".join(
            filter(None, (isolated_env.get(name), "127.0.0.1", "localhost"))
        )
    return [*wrapper, "--", str(invocation), *command[1:]], isolated_env
