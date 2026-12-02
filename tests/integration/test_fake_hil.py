from __future__ import annotations

import socket
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from core.config import load_config
from core.registry import ROBOT_REGISTRY
from examples.hardware.fake_common import FakeRobotNode
from transport.zmq import ZmqTransport

pytestmark = pytest.mark.integration


def _free_port() -> int:
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


def test_zmq_transport_confirms_fake_hil_and_receives_user_action():
    robot_name = "dual_yam"
    config_path = Path("configs/01_deploy/dual_yam/openpi_qpos.py")
    obs_port = _free_port()
    action_port = _free_port()
    obs_endpoint = f"tcp://127.0.0.1:{obs_port}"
    action_endpoint = f"tcp://127.0.0.1:{action_port}"
    node = FakeRobotNode(robot_name, obs_endpoint, action_endpoint, 60.0, 8, 8)
    thread = threading.Thread(target=node.serve_forever, daemon=True)
    thread.start()
    config = load_config(config_path)
    config.transport.type = "zmq"
    config.transport.sub_endpoint = obs_endpoint
    config.transport.pub_endpoint = action_endpoint
    robot = ROBOT_REGISTRY.build(config.robot.type)
    transport = ZmqTransport(config, robot)
    try:
        deadline = time.monotonic() + 2.0
        status = transport.hil_status()
        while not status.supported and time.monotonic() < deadline:
            time.sleep(0.02)
            status = transport.hil_status()
        assert status.supported is True

        started = transport.start_hil_control("relative")
        assert started.active is True
        group = robot.actuator_groups[0]
        expected = node.adjust_hil_joint(group.name, 0, 0.2)

        frame = None
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            frame = transport.get_hil_frame()
            if (
                frame is not None
                and frame.action_qpos is not None
                and np.allclose(frame.action_qpos[: group.dof], expected)
            ):
                break
            time.sleep(0.02)
        assert frame is not None
        assert frame.action_qpos is not None
        assert frame.action_qpos.shape == (robot.total_action_dim,)

        np.testing.assert_allclose(frame.action_qpos[: group.dof], expected)

        stopped = transport.stop_hil_control()
        assert stopped.active is False
    finally:
        transport.close()
        node.close()
        thread.join(timeout=2.0)
