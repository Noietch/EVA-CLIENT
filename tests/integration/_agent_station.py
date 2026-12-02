"""Run the installed EVA application, a fake robot, and a loopback model endpoint."""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def eva(*args, timeout=90):
    return subprocess.run(
        [sys.executable, str(ROOT / "src/main.py"), *map(str, args)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


@contextmanager
def model_server(respond):
    requests = []
    errors = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            try:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                requests.append(body)
                mime, data = respond(self.path.split("?")[0], self.headers, body, len(requests))
                self.send_response(200)
                self.send_header("Content-Type", mime)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            except Exception as error:
                errors.append(error)
                self.send_error(400)

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", requests
        finally:
            server.shutdown()
            thread.join(5)
            if errors:
                raise errors[0]


@contextmanager
def _child(args, log_path, port, env):
    with log_path.open("w") as log:
        child = subprocess.Popen(
            [sys.executable, *map(str, args)],
            cwd=ROOT,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
        )
        try:
            deadline = time.monotonic() + 30
            while child.poll() is None and time.monotonic() < deadline:
                try:
                    with socket.create_connection(("127.0.0.1", port), timeout=0.1):
                        break
                except OSError:
                    time.sleep(0.05)
            else:
                pytest.fail(f"Service failed to start on {port}: {log_path.read_text()[-4000:]}")
            yield
        finally:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=6)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait(timeout=5)


@dataclass
class Station:
    robot: str
    config: Path
    mcp_port: int
    control_port: int

    def agent_config(self, harness, model, base_url, *, use_preset_selection=False):
        path = self.config.with_name(f"{harness}.py")
        provider = dict(model=model, base_url=base_url, api_key="local-test-only")
        if harness == "pear":
            provider.update(max_steps=2, max_tokens=256)
        else:
            executable = "claude" if harness == "claudecode" else "codex"
            binary = shutil.which(executable)
            assert binary, f"Install {executable} following docs/en/agent.md"
            provider["binary"] = binary
        if not use_preset_selection:
            provider["type"] = harness
        settings = {"log_dir": str(path.parent / "runs"), "harness": provider}
        path.write_text(f"_base_ = [{str(self.config)!r}]\nagent = {settings!r}\n")
        return path


@contextmanager
def serve_station(directory, robot, motion, *, example="01_deploy/dual_yam/agent.example.py"):
    with ExitStack() as sockets:
        ports = []
        for _ in range(5):
            sock = sockets.enter_context(socket.socket())
            sock.bind(("127.0.0.1", 0))
            ports.append(sock.getsockname()[1])
    obs, action, control, mcp, web = ports
    sub_endpoint = f"tcp://127.0.0.1:{obs}"
    pub_endpoint = f"tcp://127.0.0.1:{action}"
    if robot == "dual_yam":
        base = ROOT / "configs" / example
        calibration = {}
    else:
        base = ROOT / "configs/01_deploy/ur5e/_base.py"
        calibration = dict(
            enabled=True,
            pear=dict(
                robot="ur5e",
                format="single_arm_pose",
                arms=dict(arm=dict(group="arm", gripper_width=[0, 9.5])),
                cameras=dict(wrist="cam_wrist"),
            ),
        )
    config = directory / "station.py"
    mcp_settings = dict(port=mcp, **calibration)
    if motion:
        mcp_settings["allow_motion"] = True
    config.write_text(
        f"_base_ = [{str(base)!r}]\nwork_dir = {str(directory / 'work')!r}\n"
        f"transport = dict(sub_endpoint={sub_endpoint!r}, pub_endpoint={pub_endpoint!r})\n"
        f"control_channel = dict(enabled=True, port={control})\nagent_mcp = {mcp_settings!r}\n"
        "inference_cfg = dict(manual_settle_duration=0.06)\n"
    )
    env = {**os.environ, "EVA_WORKSTATION_PATH": str(directory / "workstation.yaml")}
    with (
        _child(
            [
                "-m",
                "examples.hardware.fake_common",
                robot,
                "--obs-endpoint",
                sub_endpoint,
                "--action-endpoint",
                pub_endpoint,
                "--dynamics-mode",
                "direct",
                "--image-height",
                "24",
                "--image-width",
                "32",
            ],
            directory / "fake.log",
            obs,
            env,
        ),
        _child(
            ["src/main.py", "--config", config, "--headless", "--web-port", web],
            directory / "eva.log",
            mcp,
            env,
        ),
    ):
        yield Station(robot, config, mcp, control)
