from __future__ import annotations

import types

import numpy as np
import pytest

import transport.ros1 as ros1
from core.config import ConfigDict
from robots.base import ActuatorGroup, ObservationSchema, Robot

pytestmark = pytest.mark.unit


class _FakeJointState:
    def __init__(self) -> None:
        self.header = types.SimpleNamespace(stamp=None)
        self.name = []
        self.position = []


class _FakeRospy:
    def __init__(self) -> None:
        self.subscribers = []
        self.publishers = {}
        self.Time = types.SimpleNamespace(now=lambda: 1.0)

    def Subscriber(self, topic, msg_type, callback, queue_size, tcp_nodelay):
        self.subscribers.append((topic, msg_type, callback, queue_size, tcp_nodelay))
        return object()

    def Publisher(self, topic, msg_type, queue_size):
        publisher = types.SimpleNamespace(messages=[])
        publisher.publish = publisher.messages.append
        self.publishers[topic] = publisher
        return publisher

    def Rate(self, hz):
        return types.SimpleNamespace(hz=hz)

    def is_shutdown(self):
        return False


def _build_ros1_transport(
    monkeypatch,
    config: ConfigDict,
    robot: Robot,
):
    fake_rospy = _FakeRospy()
    runtime = types.SimpleNamespace(
        rospy=fake_rospy,
        cv_bridge=object(),
        image_type=object,
        joint_state_type=_FakeJointState,
        pose_stamped_type=object,
    )
    monkeypatch.setattr(ros1, "get_ros_runtime", lambda node_name: runtime)
    return fake_rospy, ros1.Ros1Transport(config, robot)


def _subscription_callback(rospy: _FakeRospy, topic: str):
    for sub_topic, _msg_type, callback, _queue_size, _tcp_nodelay in rospy.subscribers:
        if sub_topic == topic:
            return callback
    raise AssertionError(f"missing subscription for {topic}")


def test_ros1_transport_collection_relay_forwards_absolute_leader_input(monkeypatch):
    config = ConfigDict(
        transport=ConfigDict(
            node_name="test_ros1_leader",
            topics=ConfigDict(
                camera_topics={},
                group_topics={
                    "arm": {
                        "state_topic": "/puppet/joint",
                        "command_topic": "/puppet/master_joint",
                        "hil_input_topic": "/master/joint",
                    }
                },
            ),
        ),
        inference_cfg=ConfigDict(obs_space=types.SimpleNamespace(is_eef=lambda: False)),
        collection=ConfigDict(
            schema=ConfigDict(columns={}),
            transport=ConfigDict(ros1=ConfigDict(groups={})),
        ),
        rollout=ConfigDict(intervention=ConfigDict(control_mode="absolute")),
    )
    robot = Robot(
        name="fake",
        actuator_groups=(ActuatorGroup("arm", 2, ("j0", "j1")),),
        initial_qpos=np.zeros(2, dtype=np.float32),
        observation_schema=ObservationSchema(cameras=(), state_composition=("arm",)),
    )
    fake_rospy, transport = _build_ros1_transport(monkeypatch, config, robot)
    transport._group_state_deques["arm"].append(types.SimpleNamespace(position=[10.0, 20.0]))
    callback = _subscription_callback(fake_rospy, "/master/joint")

    transport.set_hil_relay_enabled(True)
    callback(types.SimpleNamespace(name=["j0", "j1"], position=[1.0, 2.0]))

    messages = fake_rospy.publishers["/puppet/master_joint"].messages
    np.testing.assert_allclose(messages[0].position, [1.0, 2.0])
    assert transport.hil_control_mode == "absolute"
    assert transport.hil_status().active is True

    transport.set_hil_relay_enabled(False)
    callback(types.SimpleNamespace(name=["j0", "j1"], position=[3.0, 4.0]))
    assert len(messages) == 1
