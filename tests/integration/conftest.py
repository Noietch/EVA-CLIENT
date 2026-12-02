"""Serve the console over a loopback TCP connection for browser API tests."""

from __future__ import annotations

import subprocess
import sys
import time
from collections.abc import Generator

import pytest

from core.devices import REPOSITORY_ROOT
from core.devices.service import DeviceService
from tests.integration._harness import WebHarness, console_config, serve_console


@pytest.fixture
def console() -> Generator[WebHarness]:
    with serve_console(console_config()) as harness:
        yield harness


@pytest.fixture
def device_daemon(tmp_path):
    workspace_path = tmp_path / ("nested-workstation-" * 6) / "workstation.yaml"
    service = DeviceService(workspace_path)
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "core.devices.service",
            "--workspace",
            str(workspace_path),
        ],
        cwd=REPOSITORY_ROOT,
    )
    try:
        deadline = time.monotonic() + 10
        while not service.socket_path.exists():
            assert process.poll() is None and time.monotonic() < deadline
            time.sleep(0.05)
        yield workspace_path
    finally:
        process.terminate()
        process.wait(timeout=10)
        service.socket_path.unlink(missing_ok=True)
        service.socket_path.with_suffix(".lock").unlink(missing_ok=True)
