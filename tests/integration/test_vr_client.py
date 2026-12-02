from __future__ import annotations

import socket
import time

import numpy as np
import pytest

from examples.input_sources.vr_webxr.node import ZmqBridge
from teleop_client.base import (
    CanonicalEefCommand,
    TeleopClientError,
    TeleopContext,
    TeleopResultKind,
)
from teleop_client.vr.client import (
    VrTeleopClient,
)

pytestmark = pytest.mark.integration


def _frame(seq: int = 0, *, session: str = "s", squeeze: float = 1.0) -> dict:
    return {
        "protocol": "eva.teleop.vr",
        "version": 3,
        "type": "frame",
        "session_id": session,
        "seq": seq,
        "client_time_ms": 10.0,
        "reference_space": "local-floor",
        "controllers": {
            "left": {
                "valid": True,
                "grip_engaged": True,
                "position": [seq * 0.1, 0.0, 0.0],
                "orientation_xyzw": [0.0, 0.0, 0.0, 1.0],
                "trigger": 0.0,
                "profiles": ["pico-4-ultra"],
            },
            "right": {"valid": False, "grip_engaged": False, "trigger": 0.0, "profiles": []},
        },
    }


def _event(event_id: int, *, session: str = "s", intent: str = "record_toggle") -> dict:
    return {
        "protocol": "eva.teleop.vr",
        "version": 3,
        "type": "event",
        "session_id": session,
        "event_id": event_id,
        "client_time_ms": 10.0,
        "intent": intent,
    }


def _context(now: float | None = None) -> TeleopContext:
    return TeleopContext(
        measured_qpos=np.zeros(7, dtype=np.float32),
        measured_eef=np.asarray([0.4, 0.1, 0.3, 1.0, 0.0, 0.0, 0.0, 1.0]),
        now=time.monotonic() if now is None else now,
    )


def _tcp_endpoint() -> str:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return f"tcp://127.0.0.1:{listener.getsockname()[1]}"


def test_external_zmq_bridge_reaches_vr_client() -> None:
    endpoint = _tcp_endpoint()
    ack_endpoint = _tcp_endpoint()
    while ack_endpoint == endpoint:
        ack_endpoint = _tcp_endpoint()
    bridge = ZmqBridge(endpoint, ack_endpoint)
    client = VrTeleopClient(
        endpoint=endpoint,
        ack_endpoint=ack_endpoint,
        input_timeout_s=0.5,
        arms=[
            {
                "group_name": "left_arm",
                "controller": "left",
                "base_from_xr_rotation": np.eye(3),
                "position_scale": 0.5,
                "gripper": {"mode": "binary", "threshold": 0.5},
            }
        ],
    )
    bridge.start()
    client.start()
    try:
        bridge.set_browser(True, "wire-session")
        neutral = _frame(session="wire-session", squeeze=0.0)
        neutral["controllers"]["left"]["grip_engaged"] = False
        neutral["controllers"]["left"]["trigger"] = 0.0
        neutral["input_feedback"] = {"pressed": [], "hold_progress": {}}
        bridge.submit_frame(neutral)
        deadline = time.monotonic() + 3.0
        while not client.status().connected and time.monotonic() < deadline:
            time.sleep(0.01)
        assert client.status().connected

        bridge.submit_frame(neutral)
        result = None
        while time.monotonic() < deadline:
            try:
                result = client.poll(_context())
            except TeleopClientError:
                time.sleep(0.01)
                continue
            break
        assert result is not None and result.kind is TeleopResultKind.IDLE

        bridge.submit_frame(_frame(1, session="wire-session", squeeze=0.0))
        command = None
        while command is None and time.monotonic() < deadline:
            command = client.poll(_context()).command
            if command is None:
                time.sleep(0.01)
        assert isinstance(command, CanonicalEefCommand)

        bridge.submit_frame(_frame(2, session="wire-session", squeeze=1.0))
        command = None
        while command is None and time.monotonic() < deadline:
            command = client.poll(_context()).command
            if command is None:
                time.sleep(0.01)
        assert isinstance(command, CanonicalEefCommand)

        bridge.submit_event(_event(99, session="stale-session"))
        time.sleep(0.3)
        assert client.drain_events() == ()

        bridge.submit_event(_event(0, session="wire-session"))
        deadline = time.monotonic() + 3.0
        events = ()
        while not events and time.monotonic() < deadline:
            events = client.drain_events()
            if not events:
                time.sleep(0.01)
        assert len(events) == 1
        client.acknowledge_event(events[0], accepted=True, message="started")
        ack = bridge.acknowledgements.get(timeout=3.0)
        assert ack["session_id"] == "wire-session"
        assert ack["event_id"] == 0
        assert ack["accepted"] is True
        client.send_haptic(hand="right", intensity=0.35, duration_ms=70.0)
        haptic = bridge.acknowledgements.get(timeout=3.0)
        assert haptic["type"] == "haptic"
        assert haptic["session_id"] == "wire-session"
        assert haptic["hand"] == "right"
        assert haptic["intensity"] == pytest.approx(0.35)
        assert haptic["duration_ms"] == pytest.approx(70.0)
    finally:
        client.close()
        bridge.close()
