"""Workstation composition, persisted overrides and local node lifecycle."""

import importlib
import json
import socket
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener

import pytest

import robots  # noqa: F401
from core.config import load_config
from core.devices import REPOSITORY_ROOT, DeviceWorkspace
from core.devices.service import DeviceService
from core.registry import ROBOT_REGISTRY

pytestmark = pytest.mark.integration


def test_device_catalog_composes_and_restores_each_robot(tmp_path, monkeypatch):
    workspace = DeviceWorkspace(tmp_path / "workstation.yaml")
    for name in workspace.catalog["robot"]:
        robot = ROBOT_REGISTRY.build(name)
        selected = dict(robot=name, teleop="vr_webxr", camera="none")
        values = workspace.resolve(selected)
        values["teleop"]["client"]["position_scale"] = 0.7
        workspace.save(selected, values)
        restored = DeviceWorkspace(workspace.path)
        assert restored.saved["selected"] == selected
        assert restored.saved["overrides"]["robot"][name] == {}
        config = load_config(REPOSITORY_ROOT / "configs/00_base/defaults.py", workspace=restored)
        assert config.robot.type == name
        robot_defaults = workspace.catalog["robot"][name]["config"]
        assert set(robot_defaults["collection"]["schema"]["cameras"]) == {
            camera.observation_key for camera in robot.observation_schema.cameras
        }
        for key, value in robot_defaults.get("collection", {}).get("transport", {}).items():
            assert config.collection.transport[key] == value
        assert config.collection.teleop.client.position_scale == 0.7
        assert set(config.collection.teleop.client.arms) == {
            group.name for group in robot.arm_groups
        }
        assert config.transport.disabled_cameras == [
            camera.observation_key for camera in robot.observation_schema.cameras
        ]
        assert "collection_teleop_armed" not in restored.saved
        for kind, command in restored.commands().items():
            spec = restored.hardware.options(name)[kind][selected[kind]]["launch"]
            if "script" in spec:
                assert command[0] == str(REPOSITORY_ROOT / spec["script"])
                assert command[1:] == [
                    *spec.get("fixed", []),
                    "--camera-endpoint",
                    values["robot"]["settings"]["camera_endpoint"],
                ]
                continue
            module = importlib.import_module(spec["module"])
            parser = getattr(module, spec.get("parser", "build_arg_parser"))()
            parsed = parser.parse_args(command[3:])
            if kind == "robot":
                assert parsed.obs_endpoint == config.transport.sub_endpoint

        mode_workspace = DeviceWorkspace(tmp_path / f"{name}-modes.yaml")
        mode_values = mode_workspace.resolve(selected, saved=False)
        assert mode_values["robot"]["mode"] == "real"
        real = mode_workspace.commands(selected, mode_values).get("robot")
        mode_values["robot"]["mode"] = "fake"
        mode_workspace.save(selected, mode_values)
        mode_restored = DeviceWorkspace(mode_workspace.path)
        assert mode_restored.saved["selected"]["robot"] == name
        assert mode_restored.resolve(selected)["robot"]["mode"] == "fake"
        fake = mode_restored.commands()["robot"]
        assert fake[:4] == [sys.executable, "-m", "examples.hardware.fake_common", name]
        assert fake[fake.index("--dynamics-mode") + 1] == "direct"
        assert fake != real
        mode_values["robot"]["mode"] = "invalid"
        with pytest.raises(ValueError, match="Robot mode"):
            mode_workspace.save(selected, mode_values)

    selected = dict(robot="dual_yam", teleop="yam_leader", camera="yam_d405_orbbec")
    values = workspace.resolve(selected)
    assert all("index:" not in value for value in values["camera"]["settings"]["camera"])
    values["robot"]["settings"]["gripper_limits_override"] = [0.0, 1.0]
    values["robot"]["settings"]["gripper_close_torque_limit"] = 0.2
    values["robot"]["settings"]["gripper_open_torque_limit"] = 0.3
    values["robot"]["settings"]["gripper_damping"] = 0.4
    values["robot"]["settings"]["gripper_kp"] = 5.0
    values["robot"]["settings"]["gripper_max_speed"] = 1.5
    values["teleop"]["settings"]["leader_cans"] = ["can2", "can3"]
    workspace.save(selected, values)
    from examples.hardware.yam.node import build_arg_parser, build_config

    node_config = build_config(build_arg_parser().parse_args(workspace.commands()["robot"][3:]))
    assert node_config.publish_rate_hz == 60
    assert node_config.control_rate_hz == 200
    assert node_config.startup_position == "zero"
    assert node_config.gripper_close_torque_limit == 0.2
    assert node_config.gripper_open_torque_limit == 0.3
    assert node_config.gripper_damping == 0.4
    assert node_config.gripper_kp == 5.0
    assert node_config.gripper_max_speed == 1.5
    assert not node_config.direct_leader_control
    assert node_config.leader_can_channels
    camera_config = build_config(build_arg_parser().parse_args(workspace.commands()["camera"][3:]))
    assert len(camera_config.cameras) == 1
    assert len(camera_config.orbbec_cameras) == 2
    assert camera_config.cameras[0].auto_exposure_limit_us == 16000
    assert camera_config.orbbec_cameras[0].image_key == "cam_left_wrist"
    assert camera_config.orbbec_cameras[0].startup_timeout_s == 3.0
    assert camera_config.orbbec_cameras[1].startup_timeout_s == 8.0
    selected["camera"] = "x5_d405_day"
    with pytest.raises(ValueError, match="not supported"):
        workspace.resolve(selected)

    from main import parse_args

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("EVA_WORKSTATION_PATH", str(workspace.path))
    monkeypatch.setattr(sys, "argv", ["eva"])
    config, _, _, _ = parse_args()
    assert config.robot.type == "dual_yam" and config.console.initial_tab == "manual"


def test_cli_and_eva_restart_preserve_real_vr_service(tmp_path, monkeypatch, device_daemon):
    monkeypatch.setenv("EVA_WORKSTATION_PATH", str(device_daemon))
    workspace = DeviceWorkspace(device_daemon)
    selected = dict(robot="agibot_g2", teleop="vr_webxr", camera="none")
    values = workspace.resolve(selected)
    ports = []
    for _ in range(6):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            ports.append(sock.getsockname()[1])
    values["teleop"]["settings"]["port"] = ports[0]
    values["teleop"]["client"]["endpoint"] = f"tcp://127.0.0.1:{ports[1]}"
    values["teleop"]["client"]["ack_endpoint"] = f"tcp://127.0.0.1:{ports[2]}"
    values["robot"]["settings"].update(
        obs_endpoint=f"tcp://127.0.0.1:{ports[3]}",
        action_endpoint=f"tcp://127.0.0.1:{ports[4]}",
    )
    workspace.save(selected, values)
    service = DeviceService(workspace.path)
    http = build_opener(ProxyHandler({}))
    cli = [sys.executable, "src/main.py", "device", "--workspace", str(workspace.path)]
    eva = None
    try:
        started = subprocess.run(
            cli + ["start", "teleop"], capture_output=True, text=True, check=True
        )
        assert "token=" not in started.stdout + started.stderr
        pid = service.request("status")["pids"]["teleop"]
        subprocess.run(cli + ["start", "teleop"], capture_output=True, check=True)
        assert service.request("status")["pids"]["teleop"] == pid
        for attempt in range(2):
            with (tmp_path / f"eva-{attempt}.log").open("wb") as log:
                eva = subprocess.Popen(
                    [sys.executable, "src/main.py", "--web-port", str(ports[5])],
                    stdout=log,
                    stderr=log,
                    cwd=REPOSITORY_ROOT,
                )
            deadline = time.monotonic() + 45
            while True:
                try:
                    with http.open(
                        f"http://127.0.0.1:{ports[5]}/api/status", timeout=1
                    ) as response:
                        status = json.load(response)
                    break
                except URLError:
                    assert eva.poll() is None, (tmp_path / f"eva-{attempt}.log").read_text()
                    assert time.monotonic() < deadline
                    time.sleep(0.1)
            assert not status["collection_teleop_armed"]
            assert not status["manual_publish_active"]
            with http.open(f"http://127.0.0.1:{ports[5]}/api/devices", timeout=2) as response:
                assert json.load(response)["selected"] == selected
            subprocess.run(
                cli + ["--url", f"http://127.0.0.1:{ports[5]}", "start", "teleop"],
                capture_output=True,
                text=True,
                check=True,
                timeout=30,
            )
            assert service.request("status")["pids"]["teleop"] == pid
            if attempt == 0:
                subprocess.run(
                    cli
                    + [
                        "--url",
                        f"http://127.0.0.1:{ports[5]}",
                        "set",
                        "teleop.position_scale",
                        "0.85",
                    ],
                    capture_output=True,
                    text=True,
                    check=True,
                    timeout=60,
                )
                assert (
                    DeviceWorkspace(workspace.path).resolve(selected)["teleop"]["client"][
                        "position_scale"
                    ]
                    == 0.85
                )
            eva.kill()
            eva.wait(timeout=10)
            eva = None
            status = service.request("status")
            assert status["pids"]["teleop"] == pid and status["processes"]["teleop"] is None
            with http.open(status["browser_url"], timeout=2) as response:
                assert response.status == 200
            assert "token=" not in status["log"]
    finally:
        if eva is not None:
            eva.kill()
            eva.wait(timeout=10)
        service.request("stop")
    assert service.request("status")["processes"] == {}
