"""Console UI: the happy-path operation sequence a user actually performs.

Order mirrors the real workflow: connect → pick mode → pick prompt → setup →
run → (robot publishes) → halt → reset. Each step asserts both the HTTP contract
(status code + ``{"ok": true}``) and the resulting session/runtime state, so a
regression in either the route wiring or the state machine is caught.
"""

from __future__ import annotations

import numpy as np
import pytest

from core.app import handlers
from core.config import load_config
from core.devices import REPOSITORY_ROOT, DeviceWorkspace
from core.devices.service import DeviceService

pytestmark = pytest.mark.integration


def test_full_operation_sequence_connect_to_reset(console, device_daemon, monkeypatch):
    # 1. Connect the (mock) policy.
    assert console.do("/api/connect").json == {"ok": True}
    assert console.status()["policy_connected"] is True

    # 2. Pick the SIM mode (no real arm).
    console.do("/api/select_mode", {"mode": "sim"})
    assert console.status()["cli_mode"] == "sim"

    # 3. Pick a prompt.
    console.do("/api/select_task", {"task": "pick up the cup"})
    assert console.status()["selected_task"] == "pick up the cup"

    # 4. Setup: validates policy + resets to home + primes a chunk -> READY.
    console.do("/api/setup")
    st = console.status()
    assert st["is_setup_done"] is True
    assert st["session_status"] == "ready"
    assert st["last_error"] == ""

    # 5. Run -> RUNNING.
    console.do("/api/run")
    assert console.status()["session_status"] == "running"

    # 6. The main loop publishes actions while RUNNING; drive a few cycles.
    for _ in range(5):
        handlers.publish_next_action(console.config, console.runtime, console.session)
    assert console.status()["step_index"] == 5

    # 7. Halt -> back to READY (an episode boundary, not a full teardown).
    console.do("/api/halt")
    assert console.status()["session_status"] == "ready"

    # 8. Reset comes AFTER operation: clears progress back to UNSET / not-setup.
    console.do("/api/reset")
    st = console.status()
    assert st["session_status"] == "unset"
    assert st["is_setup_done"] is False

    # Teach HOME in MANUAL and verify both preview and workstation restart.
    robot = console.runtime.robot
    settings = console.runtime.console_ctx.device_settings
    settings.workspace = DeviceWorkspace(device_daemon)
    settings.service = DeviceService(device_daemon)
    published = []
    monkeypatch.setattr(
        console.runtime.transport,
        "publish_action",
        lambda action, target: published.append((target, action.tolist())),
    )
    original = robot.initial_qpos.copy()
    target = original.copy()
    target[0] += 0.05
    request = {"source": "target", "robot": robot.name, "qpos": target.tolist()}

    def save(body):
        assert console.do("/api/manual_save_home", body).json["ok"]
        return console.status()["manual_home_save"]

    assert not save(request)["ok"]  # SIM does not own MANUAL controls.
    console.do("/api/select_mode", {"mode": "manual"})
    assert save(request)["ok"]
    assert published == []
    console.do("/api/manual_home")
    np.testing.assert_allclose(console.status()["manual_qpos"], target)
    assert [kind for kind, _ in published] == ["sim"]
    for bad in ([0.0], [float("nan")] * len(target), [999.0] * len(target)):
        assert not save({**request, "qpos": bad})["ok"]
    assert not save({**request, "robot": "other"})["ok"]

    measured = {"source": "measured", "robot": robot.name}
    assert not save(measured)["ok"]  # Offline transports cannot teach a measured pose.
    transport = console.runtime.transport
    monkeypatch.setattr(transport, "is_offline", lambda: False)
    monkeypatch.setattr(transport, "get_latest_qpos", lambda: original.copy())
    monkeypatch.setattr(transport, "seconds_since_last_recv", lambda: 10)
    assert not save(measured)["ok"]
    restored = DeviceWorkspace(device_daemon)
    preset = REPOSITORY_ROOT / "configs/00_base/defaults.py"
    np.testing.assert_allclose(load_config(preset, workspace=restored).robot.initial_qpos, target)
    assert "selected" not in restored.saved
    assert set(restored.saved["overrides"]["robot"]) == {robot.name}
    monkeypatch.setattr(transport, "seconds_since_last_recv", lambda: 0.1)
    assert save(measured)["ok"]
    np.testing.assert_allclose(console.status()["manual_qpos"], target)
    np.testing.assert_allclose(robot.initial_qpos, original)
    assert [kind for kind, _ in published] == ["sim"]
    console.do("/api/manual_home")
    np.testing.assert_allclose(console.status()["manual_qpos"], original)
    # Switching real/fake mode in the DEVICE panel must retain the taught pose,
    # even if the panel first loaded before the operator saved it.
    selected = settings.workspace.initial_selection(console.config)
    settings.service.request("save", {"selected": selected, "robot_mode": "fake"})
    restored = DeviceWorkspace(device_daemon)
    assert restored.resolve(selected)["robot"]["mode"] == "fake"
    restarted = load_config(preset, workspace=restored)
    np.testing.assert_allclose(restarted.robot.initial_qpos, original)

    def fail_write(*args):
        raise OSError("workstation is read-only")

    monkeypatch.setattr(settings.service, "request", fail_write)
    assert "read-only" in save(request)["error"]
    np.testing.assert_allclose(robot.initial_qpos, original)
