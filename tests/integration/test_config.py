"""Tests for config loading and helpers (core.config)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import robots  # noqa: F401  (registers robots)
import transport  # noqa: F401  (registers transport backends)
from core.app.handlers.io import ensure_ik_solver, normalize_policy_action_chunk
from core.app.handlers.recording import (
    _fill_record_eef,
    build_policy_observation,
    record_rollout_intervention_step,
)
from core.app.state import RuntimeState, SessionState
from core.config import load_config
from core.registry import ROBOT_REGISTRY
from core.types import Observation, RolloutInterventionSegment

pytestmark = pytest.mark.integration

ROOT = Path(__file__).resolve().parents[2]


def test_yam_tcp_inference_replaces_wire_gripper_pose_and_solves_tcp_action():
    config = load_config(ROOT / "configs/01_deploy/dual_yam/openpi_tcp.py")
    robot = ROBOT_REGISTRY.build(config.robot.type)
    qpos = robot.initial_qpos.copy()
    runtime = RuntimeState(
        robot=robot,
        transport=SimpleNamespace(get_latest_qpos=lambda: qpos.copy()),
    )
    solver = ensure_ik_solver(config, runtime)
    tcp_pose = solver.fk_chunk(qpos)[0]
    gripper_solver = robot.build_kinematics(initial_qpos_groups=robot.initial_qpos_by_group())
    gripper_pose = gripper_solver.fk_chunk(qpos)[0]
    frame = Observation(images={}, state_qpos=qpos, state_eef=gripper_pose)
    observation = build_policy_observation(frame, "pick the cup", config, runtime)

    np.testing.assert_allclose(observation["state"], tcp_pose, atol=1e-6)
    assert np.linalg.norm(observation["state"][:3] - gripper_pose[:3]) > 0.14
    solved = normalize_policy_action_chunk(config, runtime, tcp_pose[np.newaxis])
    np.testing.assert_allclose(solved, qpos[np.newaxis], atol=1e-4)
    np.testing.assert_array_equal(solved[:, [6, 13]], qpos[np.newaxis, [6, 13]])

    frame.action_qpos = qpos.copy()
    frame.action_eef = gripper_pose.copy()
    _fill_record_eef(config, runtime, frame, qpos)
    np.testing.assert_allclose(frame.state_eef, tcp_pose, atol=1e-6)
    np.testing.assert_allclose(frame.action_eef, tcp_pose, atol=1e-6)

    frame.state_eef = gripper_pose.copy()
    frame.action_eef = gripper_pose.copy()
    runtime.transport.get_hil_frame = lambda: frame
    runtime.rollout_intervention_active = True
    segment = RolloutInterventionSegment(0, 0, qpos.copy())
    runtime.rollout_intervention_active_segment = segment
    assert record_rollout_intervention_step(config, runtime, SessionState())
    np.testing.assert_allclose(segment.frames[0].state_eef, tcp_pose, atol=1e-6)
    np.testing.assert_allclose(segment.frames[0].action_eef, tcp_pose, atol=1e-6)
    np.testing.assert_array_equal(frame.state_eef, gripper_pose)
    np.testing.assert_array_equal(frame.action_eef, gripper_pose)
