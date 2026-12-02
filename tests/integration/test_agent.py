"""Drive real harness entry points over loopback and inspect their persisted runs."""

import asyncio
import json
import stat
import subprocess
import sys
from pathlib import Path

import pytest
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from PIL import Image

from tests.integration._agent_station import ROOT, eva, model_server, serve_station
from tools.agent.core import agent

pytestmark = pytest.mark.integration


def _run(config, prompt):
    result = eva("agent", "--config", config, prompt)
    assert result.returncode == 0, result.stderr + result.stdout
    directory = Path(
        next(
            line.removeprefix("Agent run: ")
            for line in result.stdout.splitlines()
            if line.startswith("Agent run: ")
        )
    )
    assert (directory / "events.jsonl").is_file()
    for path in directory.glob("*.json*"):
        assert "local-test-only" not in path.read_text(), path
    assert json.loads((directory / "run.json").read_text())["status"] == "completed"
    return directory


async def _exercise_mcp(station):
    async with streamable_http_client(f"http://127.0.0.1:{station.mcp_port}/mcp") as (
        read,
        write,
        _,
    ):
        async with ClientSession(read, write) as client:
            await client.initialize()
            info = (await client.call_tool("get_info")).structuredContent
            assert info is not None
            assert info["robot"] == station.robot
            assert info["allow_motion"] is True
            assert info["pear_error"] is None
            qdim = info["action_dim"]
            # A session outside MANUAL must reject even a correctly shaped target.
            rejected = await client.call_tool("move", {"actions": [[0.0] * qdim]})
            assert rejected.isError and "MANUAL" in rejected.content[0].text
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "examples/control_channel/eva_ctl.py"),
                    "--port",
                    str(station.control_port),
                    "cmd",
                    "web:select_mode:manual",
                ],
                capture_output=True,
                check=True,
                timeout=10,
            )
            async with asyncio.timeout(10):
                while True:
                    state = (await client.call_tool("info")).structuredContent
                    assert state is not None
                    if state["mode"] == "manual":
                        break
                    await asyncio.sleep(0.05)
            observation = await client.call_tool(
                "get_observation", {"cameras": [info["cameras"][0]]}
            )
            assert observation.content[1].mimeType == "image/jpeg"
            assert observation.structuredContent is not None
            assert len(observation.structuredContent["qpos"]) == qdim
            rejected = await client.call_tool("move", {"actions": [[999.0] * qdim]})
            assert rejected.isError and "limits" in rejected.content[0].text
            # Cancel a multi-waypoint hold, then let the following PEAR run prove
            # that the same MANUAL publisher accepts a new motion after cancellation.
            hold = [observation.structuredContent["qpos"]] * 12
            async with asyncio.timeout(8), asyncio.TaskGroup() as group:
                moving = group.create_task(client.call_tool("move", {"actions": hold}))
                while not moving.done():
                    stopped = await client.call_tool("stop")
                    if stopped.structuredContent == {"stop_requested": True}:
                        break
                    await asyncio.sleep(0.01)
            assert moving.result().isError and "stopped" in moving.result().content[0].text
            assert (await client.call_tool("stop")).structuredContent == {"stop_requested": False}


@pytest.mark.parametrize(
    "robot,arm,cameras",
    [("dual_yam", "left_arm", 3), ("ur5e", "arm", 1)],
    ids=["bimanual", "single-arm"],
)
def test_pear_observes_moves_and_checks_measured_pose(tmp_path, robot, arm, cameras):
    measured_z = []

    def respond(path, headers, request, turn):
        assert path == "/v1/chat/completions"
        assert headers["Authorization"] == "Bearer local-test-only"
        assert request["model"] == "pear-under-test"
        assert request["max_tokens"] == 256
        content = request["messages"][-1]["content"]
        assert sum(p["type"] == "image_url" for p in content) == cameras
        state = json.loads(content[0]["text"].split("\n\n")[0])
        measured_z.append(state[arm]["z"])
        action = {part: dict.fromkeys(fields, 0) for part, fields in state.items()}
        if turn == 1:
            action[arm]["z"] = 1.0
        else:
            assert request["messages"][-2]["reasoning"] == "test-reasoning"
        msg = dict(
            content="\u0060\u0060\u0060json\n" + json.dumps(action) + "\n\u0060\u0060\u0060",
            reasoning="test-reasoning",
        )
        return "application/json", json.dumps(
            dict(
                choices=[dict(finish_reason="stop", message=msg)],
                usage=dict(prompt_tokens=30, completion_tokens=10),
            )
        ).encode()

    with serve_station(tmp_path, robot, motion=True) as station, model_server(respond) as (url, _):
        asyncio.run(_exercise_mcp(station))
        config = station.agent_config("pear", "pear-under-test", url + "/v1")
        directory = _run(config, "Move the gripper up one centimeter.")
    assert len(measured_z) == 2
    assert measured_z[1] - measured_z[0] == pytest.approx(1.0, abs=0.45)
    steps = json.loads((directory / "trajectory.json").read_text())["steps"]
    assert [s["event"] for s in steps].count("move_result") == 1
    assert len(json.loads((directory / "usage.json").read_text())["reports"]) == 2
    paths = [
        directory / image
        for s in steps
        if s["event"] == "observation"
        for image in s["cameras"].values()
    ]
    assert len(set(paths)) == cameras * 2
    for path in paths:
        with Image.open(path) as image:
            assert image.format == "JPEG" and min(image.size) > 0
            image.verify()


def _codex_events(request, turn):
    if turn == 1:
        namespace = next(
            t
            for t in request["tools"]
            if any(item["name"] == "get_info" for item in t.get("tools", []))
        )
        item = dict(
            type="function_call",
            id="fc_test",
            name="get_info",
            namespace=namespace["name"],
            call_id="call_test",
            arguments="{}",
        )
        empty = dict(item, arguments="")
        delta = ("response.function_call_arguments.delta", {"delta": "{}"})
    else:
        assert "dual_yam" in json.dumps(request["input"])
        item = dict(
            type="message",
            role="assistant",
            id="msg_test",
            content=[dict(type="output_text", text="Robot identified.")],
        )
        empty = dict(item, content=[])
        delta = ("response.output_text.delta", {"delta": "Robot identified."})
    return [
        ("response.created", {"response": {"id": f"resp_{turn}"}}),
        ("response.output_item.added", {"item": empty}),
        delta,
        ("response.output_item.done", {"item": item}),
        (
            "response.completed",
            {
                "response": dict(
                    id=f"resp_{turn}",
                    status="completed",
                    output=[item],
                    usage=dict(input_tokens=4, output_tokens=3, total_tokens=7),
                )
            },
        ),
    ]


def _claude_events(request, turn):
    if turn == 1:
        name = "mcp__robot__get_info"
        assert any(t["name"] == name for t in request["tools"])
        block = dict(type="tool_use", id="toolu_test", name=name, input={})
        delta = dict(type="input_json_delta", partial_json="{}")
        stop = "tool_use"
    else:
        assert "dual_yam" in json.dumps(request["messages"][-1])
        block = dict(type="text", text="")
        delta = dict(type="text_delta", text="Robot identified.")
        stop = "end_turn"
    return [
        (
            "message_start",
            {
                "message": dict(
                    id=f"msg_{turn}",
                    type="message",
                    role="assistant",
                    model=request["model"],
                    content=[],
                    stop_reason=None,
                    stop_sequence=None,
                    usage=dict(input_tokens=4, output_tokens=0),
                )
            },
        ),
        ("content_block_start", dict(index=0, content_block=block)),
        ("content_block_delta", dict(index=0, delta=delta)),
        ("content_block_stop", {"index": 0}),
        (
            "message_delta",
            dict(delta=dict(stop_reason=stop, stop_sequence=None), usage=dict(output_tokens=3)),
        ),
        ("message_stop", {}),
    ]


def _exercise_codex_file_login(station, monkeypatch, capsys):
    directory = station.config.parent
    source = directory / "auth.json"
    config = directory / "file_login.py"
    log_dir = directory / "file-login-runs"
    model = "fixture-model"
    oauth = dict(
        id_token="fixture-id-token",
        access_token="fixture-access-token",
        refresh_token="fixture-refresh-token",
        account_id="fixture-account-id",
    )
    key = "fixture-api-key"
    secrets = [*oauth.values(), key]

    def configure(**overrides):
        harness = dict(
            _delete_=True, type="codex", binary="codex", model=model, auth_file=source.name
        )
        harness.update(overrides)
        settings = dict(harness=harness, log_dir=str(log_dir))
        config.write_text(f"_base_ = [{str(station.config)!r}]\nagent = {settings!r}\n")

    launch = agent.launch
    private_files = []

    def inspect_launch(command, env, workspace, journal, record):
        path = Path(env["CODEX_HOME"]) / "auth.json"
        private_files.append(path)
        assert stat.S_IMODE(path.stat().st_mode) == 0o600 and path.is_relative_to(workspace)
        task_dir = Path(command[command.index("-C") + 1])
        assert task_dir.is_dir() and not path.is_relative_to(task_dir)
        assert 'model_provider="openai"' in command and not any(
            "model_providers.eva" in s for s in command
        )
        assert not {"OPENAI_BASE_URL", "CODEX_API_KEY", "EVA_AGENT_API_KEY"} & env.keys()
        assert all(s not in repr(command) + repr(env) for s in secrets)
        auth = json.loads(path.read_text())
        if "tokens" in auth:
            assert auth["auth_mode"] == "chatgptAuthTokens"
            assert auth["tokens"] == {**oauth, "refresh_token": ""}
            reported = oauth["access_token"]
        else:
            assert auth == {"auth_mode": "apikey", "OPENAI_API_KEY": key}
            reported = key
        # Exercise the real JSONL recorder and console redaction on success and CLI failure.
        event = {"type": "item.completed", "item": {"type": "agent_message", "text": reported}}
        program = (
            f"import sys; print({json.dumps(event)!r}); print({reported!r}, file=sys.stderr); "
            f"sys.exit({0 if 'tokens' in auth else 7})"
        )
        return launch([sys.executable, "-c", program], env, workspace, journal, record)

    monkeypatch.setattr(agent, "launch", inspect_launch)
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:1")
    monkeypatch.setenv("CODEX_API_KEY", "unused-environment-key")
    configure()
    for login in ({"auth_mode": "chatgpt", "tokens": oauth}, {"OPENAI_API_KEY": key}):
        original = json.dumps(login)
        source.write_text(original)
        if "tokens" in login:
            agent.main(["--config", str(config), "Read state " + oauth["refresh_token"]])
        else:
            with pytest.raises(SystemExit) as failed:
                agent.main(["--config", str(config), "Read state " + key])
            assert failed.value.code == 7
        assert source.read_text() == original and not private_files[-1].exists()
    output = capsys.readouterr()
    logs = "".join(p.read_text() for p in log_dir.rglob("*.json*"))
    assert "[redacted]" in output.out and "[redacted]" in output.err and "[redacted]" in logs
    assert all(s not in output.out + output.err + logs for s in secrets)
    assert len(private_files) == 2

    for overrides, reason in (
        ({"api_key": key}, "leave"),
        ({"base_url": "http://127.0.0.1:1"}, "leave"),
        ({"type": "claudecode"}, "only supported by Codex"),
        ({"auth_file": "missing.json"}, "readable Codex login"),
        ({}, "readable Codex login"),
    ):
        source.write_text("malformed " + key)
        configure(**overrides)
        with pytest.raises(SystemExit) as rejected:
            agent.main(["--config", str(config), "--check"])
        error = capsys.readouterr().err
        assert rejected.value.code == 2 and reason in error and key not in error


@pytest.mark.parametrize(
    "harness,model", [("codex", "gpt-5.4"), ("claudecode", "claude-sonnet-4-6")]
)
def test_external_cli_reads_robot_via_mcp_and_records_usage(
    tmp_path, harness, model, monkeypatch, capsys
):
    def respond(path, headers, request, turn):
        assert request["model"] == model
        if harness == "codex":
            assert path == "/v1/responses" and headers["Authorization"] == "Bearer local-test-only"
            events = _codex_events(request, turn)
        else:
            assert path == "/v1/messages" and headers["x-api-key"] == "local-test-only"
            events = _claude_events(request, turn)
        return "text/event-stream", "".join(
            f"event: {kind}\ndata: {json.dumps({'type': kind, **data})}\n\n"
            for kind, data in events
        ).encode()

    with (
        serve_station(
            tmp_path,
            "dual_yam",
            motion=False,
            example=(
                "03_evaluation/dual_yam_agent_eval.example.py"
                if harness == "claudecode"
                else "01_deploy/dual_yam/agent.example.py"
            ),
        ) as station,
        model_server(respond) as (url, requests),
    ):
        config = station.agent_config(
            harness,
            model,
            url + ("/v1" if harness == "codex" else ""),
            use_preset_selection=harness == "claudecode",
        )
        check = eva("agent", "--config", config, "--check")
        assert check.returncode == 0, check.stderr
        assert all(name in check.stdout for name in ("get_info", "get_observation", "move", "stop"))
        assert not requests
        directory = _run(config, "Identify the robot. The local-test-only key must be redacted.")
        if harness == "codex":
            _exercise_codex_file_login(station, monkeypatch, capsys)
    assert len(requests) == 2
    assert "dual_yam" in (directory / "trajectory.json").read_text()
    assert json.loads((directory / "usage.json").read_text())["reports"]
