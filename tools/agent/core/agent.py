"""Launch the configured agent harness against EVA's local robot MCP server."""

from __future__ import annotations

import argparse
import asyncio
import os
import shutil
import subprocess
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

from core.cfg import Config
from tools.agent.core.launcher import launch
from tools.agent.core.sandbox import wrap
from tools.agent.core.settings import DEFAULT_MCP_PORT, mcp_port
from tools.agent.core.trajectory import RunLog

_HARNESSES = ("codex", "claudecode", "pear")


def _error_message(error: BaseException) -> str:
    while isinstance(error, BaseExceptionGroup) and len(error.exceptions) == 1:
        error = error.exceptions[0]
    return str(error) or type(error).__name__


async def _check_mcp(url: str) -> list[str]:
    from mcp import ClientSession
    from mcp.client.streamable_http import streamable_http_client

    async with asyncio.timeout(5):
        async with streamable_http_client(url) as (read, write, _):
            async with ClientSession(read, write) as session:
                await session.initialize()
                names = [tool.name for tool in (await session.list_tools()).tools]
    if not {"get_info", "get_observation", "move"} <= set(names):
        raise ValueError("MCP endpoint does not expose EVA robot tools")
    return names


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, prog="eva agent")
    parser.add_argument("--config", required=True, type=Path, help="Path to an EVA agent config")
    parser.add_argument("--check", action="store_true", help="Check the harness and MCP connection")
    parser.add_argument("prompt", nargs="?", help="Task instruction")
    args = parser.parse_args(argv)
    if not args.check and not (args.prompt or "").strip():
        parser.error("provide a task instruction or use --check")

    config = Config.fromfile(str(args.config.expanduser())).to_dict()
    section = config.get("agent", {})
    if not isinstance(section, dict):
        parser.error("agent must be a dict")
    selection = section.get("harness")
    if isinstance(selection, dict):
        provider = selection
        harness = provider.get("type")
        prefix = "agent.harness"
    else:
        # Existing local presets use a string selector and an optional per-harness block.
        harness = selection
        legacy = section.get(harness, {}) if isinstance(harness, str) else {}
        if not isinstance(legacy, dict):
            parser.error(f"agent.{harness} must be a dict")
        provider = {**section, **legacy}
        prefix = f"agent.{harness}"
    if harness not in _HARNESSES:
        parser.error("agent.harness.type must be codex, claudecode, or pear")
    try:
        adapter = import_module(f"tools.agent.harness.{harness}")
    except ImportError as error:
        parser.error(
            f"cannot load {harness} ({error}). Install the agent extra from docs/en/agent.md"
        )
    sandbox = section.get("sandbox", {})
    if not isinstance(sandbox, dict):
        parser.error("agent.sandbox must be a dict")
    sandbox_enabled = sandbox.get("enabled", False)
    if type(sandbox_enabled) is not bool:
        parser.error("agent.sandbox.enabled must be a boolean")
    if harness == "pear" and sandbox_enabled:
        parser.error("agent.sandbox applies to external harness binaries")
    config_dir = args.config.expanduser().resolve().parent
    key = str(provider.get("api_key") or "").strip()
    base_url = str(provider.get("base_url") or "").strip()
    auth_file = provider.get("auth_file")
    auth = None
    secrets = (key,)
    if auth_file is not None and auth_file != "":
        if harness != "codex":
            parser.error(f"{prefix}.auth_file is only supported by Codex")
        if key or base_url:
            parser.error(f"leave {prefix}.api_key and {prefix}.base_url empty when using auth_file")
        if not isinstance(auth_file, str):
            parser.error(f"{prefix}.auth_file must be a path")
        try:
            auth, secrets = adapter.read_auth_file(config_dir / Path(auth_file).expanduser())
        except (ValueError, RuntimeError) as error:
            parser.error(str(error))
    binary = None
    if harness != "pear":
        requested = str(provider.get("binary") or "").strip()
        if not requested:
            parser.error(f"set {prefix}.binary to the installed CLI name or path")
        executable = Path(requested).expanduser()
        if "/" in requested:
            executable = config_dir / executable
        binary = shutil.which(str(executable))
        if binary is None:
            parser.error(f"cannot find {requested!r}; install it or set {prefix}.binary")
    try:
        port = mcp_port(config.get("agent_mcp", {}).get("port", DEFAULT_MCP_PORT))
    except ValueError as error:
        parser.error(str(error))
    try:
        mcp_url = f"http://127.0.0.1:{port}/mcp"
        names = asyncio.run(_check_mcp(mcp_url))
    except ImportError:
        parser.error("install the Python agent extra following docs/en/agent.md")
    except Exception as error:
        parser.error(f"cannot connect to EVA robot MCP on port {port}: {_error_message(error)}")
    if args.check:
        if binary is not None:
            try:
                with TemporaryDirectory(prefix="eva-agent-") as temporary:
                    workspace = Path(temporary).resolve()
                    command, env = wrap(
                        [binary, "--version"], dict(os.environ), workspace, sandbox, config_dir
                    )
                    subprocess.run(
                        command,
                        cwd=workspace,
                        env=env,
                        stdin=subprocess.DEVNULL,
                        check=True,
                        timeout=15,
                    )
            except (RuntimeError, ValueError, OSError, subprocess.SubprocessError) as error:
                parser.exit(1, f"eva agent: {_error_message(error)}\n")
        print(f"EVA MCP tools: {', '.join(names)}")
        return

    model = str(provider.get("model") or "").strip()
    if not model:
        parser.error(f"set {prefix}.model")
    if auth is None:
        if not key:
            parser.error(f"set {prefix}.api_key")
        base_url = base_url.rstrip("/")
        try:
            address = urlsplit(base_url)
        except ValueError:
            parser.error(f"invalid {prefix}.base_url")
        if (
            address.scheme not in {"http", "https"}
            or not address.hostname
            or address.username is not None
            or address.query
            or address.fragment
        ):
            parser.error(f"{prefix}.base_url must be an HTTP(S) URL without embedded credentials")

    try:
        log_dir = Path(section.get("log_dir") or "work_dirs/agent").expanduser().resolve()
        journal = RunLog(log_dir, harness, model, args.prompt, *secrets)
    except (OSError, ValueError, TypeError) as error:
        parser.exit(1, f"eva agent: cannot create the run log ({_error_message(error)})\n")
    print(f"Agent run: {journal.directory}", flush=True)
    exit_code = 1
    try:
        journal.event("mcp_connected", tools=names)
        if binary is None:
            asyncio.run(adapter.run(mcp_url, base_url, key, model, args.prompt, provider, journal))
            exit_code = 0
        else:
            prompt = "Use the EVA robot MCP tools for the following task. Read get_info first.\n\n"
            prompt += journal.redact(args.prompt) if auth is not None else args.prompt
            with TemporaryDirectory(prefix="eva-agent-") as temporary:
                workspace = Path(temporary).resolve()
                options = {"auth": auth} if auth is not None else {}
                command, env = adapter.command(
                    binary, model, base_url, mcp_url, workspace, prompt, key, **options
                )
                journal.event("harness_launch", sandbox=sandbox_enabled)
                command, env = wrap(command, env, workspace, sandbox, config_dir)
                exit_code = launch(command, env, workspace, journal, adapter.record)
    except KeyboardInterrupt:
        exit_code = 130
    except (ValueError, RuntimeError, ExceptionGroup, OSError) as error:
        message = _error_message(error)
        journal.event("error", message=message)
        parser.exit(1, f"eva agent: {journal.redact(message)}\n")
    finally:
        journal.finish(exit_code)
    if exit_code:
        raise SystemExit(exit_code)
