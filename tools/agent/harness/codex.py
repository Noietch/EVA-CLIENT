"""Launch Codex with the selected Responses provider and EVA robot tools."""

import json
import os
from pathlib import Path

from tools.agent.core.trajectory import RunLog

_KEY_ENV = "EVA_AGENT_API_KEY"


def command(
    binary: str,
    model: str,
    base_url: str,
    mcp_url: str,
    workspace: Path,
    prompt: str,
    api_key: str,
) -> tuple[list[str], dict[str, str]]:
    settings_dir = workspace / "codex"
    settings_dir.mkdir()
    return [
        binary,
        "exec",
        "--json",
        "--ignore-user-config",
        "--ephemeral",
        "--skip-git-repo-check",
        "--sandbox",
        "read-only",
        "--disable",
        "shell_tool",
        "-m",
        model,
        "-c",
        'approval_policy="never"',
        "-c",
        'model_provider="eva"',
        "-c",
        'model_providers.eva.name="EVA"',
        "-c",
        f"model_providers.eva.base_url={json.dumps(base_url, ensure_ascii=False)}",
        "-c",
        f'model_providers.eva.env_key="{_KEY_ENV}"',
        "-c",
        'model_providers.eva.wire_api="responses"',
        "-c",
        f"mcp_servers.robot.url={json.dumps(mcp_url)}",
        "-c",
        "mcp_servers.robot.required=true",
        "--",
        prompt,
    ], {**os.environ, "CODEX_HOME": str(settings_dir), _KEY_ENV: api_key}


def record(event: dict, journal: RunLog) -> None:
    kind = event.get("type")
    if kind == "turn.completed" and isinstance(event.get("usage"), dict):
        journal.usage(event["usage"])
    if kind in {"item.started", "item.completed"}:
        item = event.get("item", {})
        if item.get("type") == "mcp_tool_call":
            journal.event(kind, step=True, item=item)
        if kind == "item.completed" and item.get("type") == "agent_message":
            message = item.get("text", "")
            journal.event("assistant", step=True, text=message)
            print(journal.redact(message), flush=True)
    if kind in {"error", "turn.failed"}:
        message = event.get("message") or event.get("error", {}).get("message")
        if message:
            print(journal.redact(message), flush=True)
