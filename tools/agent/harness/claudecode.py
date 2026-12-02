"""Launch Claude Code with the selected Messages provider and EVA robot tools."""

import json
import os
from pathlib import Path

from tools.agent.core.trajectory import RunLog


def command(
    binary: str,
    model: str,
    base_url: str,
    mcp_url: str,
    workspace: Path,
    prompt: str,
    api_key: str,
) -> tuple[list[str], dict[str, str]]:
    settings_dir = workspace / "claude"
    settings_dir.mkdir()
    env = dict(os.environ)
    for name in (
        "ANTHROPIC_AUTH_TOKEN",
        "ANTHROPIC_CUSTOM_HEADERS",
        "CLAUDE_CODE_OAUTH_TOKEN",
        "CLAUDE_CODE_USE_BEDROCK",
        "CLAUDE_CODE_USE_VERTEX",
        "CLAUDE_CODE_USE_FOUNDRY",
    ):
        env.pop(name, None)
    env.update(
        CLAUDE_CONFIG_DIR=str(settings_dir),
        ANTHROPIC_BASE_URL=base_url,
        ANTHROPIC_API_KEY=api_key,
        CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1",
    )
    mcp_config = {"mcpServers": {"robot": {"type": "http", "url": mcp_url}}}
    return [
        binary,
        "-p",
        "--output-format",
        "stream-json",
        "--verbose",
        "--model",
        model,
        "--no-session-persistence",
        "--strict-mcp-config",
        "--mcp-config",
        json.dumps(mcp_config),
        "--tools",
        "",
        "--allowedTools",
        "mcp__robot__*",
        "--",
        prompt,
    ], env


def record(event: dict, journal: RunLog) -> None:
    kind = event.get("type")
    if kind in {"assistant", "user"}:
        journal.event(kind, step=True, message=event.get("message"))
    if kind == "result":
        usage = event.get("usage")
        if isinstance(usage, dict):
            journal.usage(usage)
        message = event.get("result") or "\n".join(event.get("errors") or [])
        if message:
            print(journal.redact(message), flush=True)
