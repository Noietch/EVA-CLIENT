"""Launch Codex with the selected Responses provider and EVA robot tools."""

import json
import os
from datetime import UTC, datetime
from pathlib import Path

from tools.agent.core.trajectory import RunLog

_KEY_ENV = "EVA_AGENT_API_KEY"


def read_auth_file(path: Path) -> tuple[dict, tuple[str, ...]]:
    """Prepare one Codex login without giving the child the source refresh token."""
    try:
        if not path.is_file():
            raise ValueError
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise ValueError("auth_file must be a readable Codex login JSON file") from None
    if not isinstance(data, dict):
        raise ValueError("auth_file must contain a Codex login object")
    key = data.get("OPENAI_API_KEY")
    tokens = data.get("tokens")
    tokens = tokens if isinstance(tokens, dict) else {}
    credentials = (
        key,
        tokens.get("access_token"),
        tokens.get("id_token"),
        tokens.get("refresh_token"),
        tokens.get("account_id"),
    )
    secrets = tuple(value for value in credentials if isinstance(value, str) and value)
    mode = data.get("auth_mode") or ("apikey" if key else "chatgpt")
    if mode == "apikey" and isinstance(key, str) and key.strip():
        return {"auth_mode": "apikey", "OPENAI_API_KEY": key}, secrets
    if mode in ("chatgpt", "chatgptAuthTokens") and all(
        isinstance(tokens.get(k), str) and tokens[k].strip() for k in ("id_token", "access_token")
    ):
        session = {
            "id_token": tokens["id_token"],
            "access_token": tokens["access_token"],
            "refresh_token": "",
        }
        if isinstance(tokens.get("account_id"), str):
            session["account_id"] = tokens["account_id"]
        return {
            "auth_mode": "chatgptAuthTokens",
            "tokens": session,
            "last_refresh": datetime.now(UTC).isoformat(),
        }, secrets
    raise ValueError("auth_file must contain a ChatGPT or API key login created by Codex")


def command(
    binary: str,
    model: str,
    base_url: str,
    mcp_url: str,
    workspace: Path,
    prompt: str,
    api_key: str,
    *,
    auth: dict | None = None,
) -> tuple[list[str], dict[str, str]]:
    settings_dir = workspace / "codex"
    settings_dir.mkdir(mode=0o700)
    args = [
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
    ]
    if auth is None:
        provider = [
            'model_provider="eva"',
            'model_providers.eva.name="EVA"',
            f"model_providers.eva.base_url={json.dumps(base_url, ensure_ascii=False)}",
            f'model_providers.eva.env_key="{_KEY_ENV}"',
            'model_providers.eva.wire_api="responses"',
        ]
        env = {**os.environ, _KEY_ENV: api_key}
    else:
        fd = os.open(settings_dir / "auth.json", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as file:
            json.dump(auth, file)
        task_dir = workspace / "task"
        task_dir.mkdir(mode=0o700)
        args.extend(("-C", str(task_dir)))
        provider = ['model_provider="openai"', 'cli_auth_credentials_store="file"']
        # Keep the file login on the built-in provider, even if the parent shell
        # configures a different endpoint, login, telemetry exporter or CLI home.
        env = {
            k: os.environ[k]
            for k in (
                "PATH",
                "LANG",
                "LC_ALL",
                "TZ",
                "TMPDIR",
                "HTTP_PROXY",
                "HTTPS_PROXY",
                "NO_PROXY",
                "http_proxy",
                "https_proxy",
                "no_proxy",
                "SSL_CERT_FILE",
                "SSL_CERT_DIR",
            )
            if k in os.environ
        }
        env["HOME"] = str(workspace)
    env["CODEX_HOME"] = str(settings_dir)
    for setting in (
        'approval_policy="never"',
        *provider,
        f"mcp_servers.robot.url={json.dumps(mcp_url)}",
        "mcp_servers.robot.required=true",
    ):
        args.extend(("-c", setting))
    return [*args, "--", prompt], env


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
