"""Native PEAR inference and robot pose conversion for single and dual arms."""

from __future__ import annotations

import json
import math
import re
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import httpx
import numpy as np
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from mcp.types import CallToolResult, ImageContent, TextContent
from scipy.spatial.transform import Rotation

from core.app.handlers.io import ensure_ik_solver
from core.app.state import RuntimeState
from core.config import ConfigDict
from robots.base import Robot
from tools.agent.core.trajectory import RunLog

_ACTION_BLOCK = re.compile(r"```json[ \t]*\r?\n(.*?)```", re.DOTALL)
_SINGLE = ("x", "y", "z", "pitch", "roll")
_DUAL = ("x", "y", "z", "roll", "pitch", "yaw")
_POINT_FORWARD = Rotation.from_euler("y", np.pi / 2)
_IDENTITY_QUAT = (1.0, 0.0, 0.0, 0.0)
_ZERO_XYZ = (0.0, 0.0, 0.0)
_SYSTEM = """You control a robot from its measured state and camera images.
The observation groups the tool poses and gripper readings by part.
Lengths are in centimeters and angles are in radians.

Respond with the next action as changes relative to the measured state.
Always include every part and quantity. Zero holds a quantity. Positive width opens
the gripper and negative width closes it. When done, send all zeros.
End your response with one fenced json block containing the action and nothing after it.
"""


def _no_duplicates(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError(f"duplicate PEAR action field: {name}")
        result[name] = value
    return result


def parse_action(answer: str, schema: dict[str, Sequence[str]]) -> dict[str, dict[str, float]]:
    blocks = list(_ACTION_BLOCK.finditer(answer))
    if not blocks or answer[blocks[-1].end() :].strip() or "<think>" in answer:
        raise ValueError("PEAR response must end in a fenced JSON action")
    return validate_delta(json.loads(blocks[-1][1], object_pairs_hook=_no_duplicates), schema)


def _tool_data(result: CallToolResult) -> dict:
    if result.isError:
        message = next((item.text for item in result.content if isinstance(item, TextContent)), "")
        raise RuntimeError(message or "EVA robot tool failed")
    if result.structuredContent is None:
        raise RuntimeError("EVA robot tool returned no structured content")
    return result.structuredContent


async def run(
    mcp_url: str,
    base_url: str,
    api_key: str,
    model: str,
    prompt: str,
    options: dict,
    journal: RunLog,
) -> None:
    max_steps = options.get("max_steps", 8)
    if type(max_steps) is not int or max_steps < 1:
        raise ValueError("agent.harness.max_steps must be a positive integer")
    max_tokens = options.get("max_tokens", 4096)
    if type(max_tokens) is not int or max_tokens < 1:
        raise ValueError("agent.harness.max_tokens must be a positive integer")
    headers = {"Authorization": f"Bearer {api_key}"}
    async with (
        httpx.AsyncClient(timeout=180, headers=headers) as model_client,
        streamable_http_client(mcp_url) as (read, write, _),
        ClientSession(read, write) as robot,
    ):
        await robot.initialize()
        info = _tool_data(await robot.call_tool("get_info"))
        journal.event("robot_info", info=info)
        calibration = info.get("pear")
        if calibration is None:
            raise ValueError(info.get("pear_error") or "configure agent_mcp.pear for this robot")
        if not info.get("allow_motion") or info.get("mode") != "manual":
            raise ValueError("enable MCP motion and select MANUAL mode before starting PEAR")
        cameras = list(calibration["cameras"].items())
        if not cameras:
            raise ValueError("PEAR requires at least one enabled camera in agent_mcp.pear.cameras")
        schema = calibration["schema"]
        action_example = {part: dict.fromkeys(fields, 0) for part, fields in schema.items()}
        angles = (
            "Pitch is below horizontal and roll is about the tool axis."
            if calibration["format"] == "single_arm_pose"
            else "Roll, pitch and yaw use fixed XYZ axes."
        )
        system = (
            f"{_SYSTEM}\n{angles}\n{calibration['environment']}\n"
            f"Action shape: {json.dumps(action_example)}\n\nTask:\n{prompt}"
        )
        messages: list[dict] = [{"role": "system", "content": system}]
        feedback = ""
        for step in range(max_steps):
            turn = step + 1
            observation = await robot.call_tool(
                "get_observation",
                {
                    "state_format": "pear",
                    "cameras": [key for _, key in cameras],
                },
            )
            state = _tool_data(observation)["pear_state"]
            parts: list[dict] = [
                {
                    "type": "text",
                    "text": json.dumps(state) + "\n\nThe current camera frames follow. "
                    "End your response with one json block containing the next action." + feedback,
                }
            ]
            images = [item for item in observation.content if isinstance(item, ImageContent)]
            saved_cameras = {}
            for index, ((name, _), image) in enumerate(zip(cameras, images, strict=True)):
                saved_cameras[name] = journal.observation_image(turn, index, image.data)
                parts.extend(
                    [
                        {"type": "text", "text": f"[{name}]"},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:{image.mimeType};base64,{image.data}"},
                        },
                    ]
                )
            journal.event("observation", step=True, turn=turn, state=state, cameras=saved_cameras)
            messages.append({"role": "user", "content": parts})
            journal.event("model_request", turn=turn, model=model)
            try:
                response = await model_client.post(
                    f"{base_url}/chat/completions",
                    json={
                        "model": model,
                        "messages": messages,
                        "max_tokens": max_tokens,
                        "chat_template_kwargs": {
                            "enable_thinking": True,
                            "preserve_thinking": True,
                        },
                        "stream": False,
                    },
                )
                response.raise_for_status()
                payload = response.json()
                choice = payload["choices"][0]
                message = choice["message"]
                answer = message["content"]
            except httpx.HTTPStatusError as error:
                raise RuntimeError(
                    f"PEAR model endpoint returned HTTP {error.response.status_code}"
                ) from error
            except httpx.RequestError as error:
                raise RuntimeError("unable to reach the PEAR model endpoint") from error
            except (ValueError, KeyError, IndexError, TypeError) as error:
                raise RuntimeError(
                    "invalid Chat Completions response from the PEAR endpoint"
                ) from error
            if isinstance(payload.get("usage"), dict):
                journal.usage(payload["usage"])
            journal.event(
                "model_response",
                step=True,
                turn=turn,
                message=message,
                finish_reason=choice.get("finish_reason"),
            )
            if choice.get("finish_reason") != "stop" or not isinstance(answer, str):
                raise RuntimeError("PEAR did not return a complete action")
            action = parse_action(answer, schema)
            assistant_message = {"role": "assistant", "content": answer}
            reasoning = message.get("reasoning") or message.get("reasoning_content")
            if isinstance(reasoning, str):
                assistant_message["reasoning"] = reasoning
            messages.append(assistant_message)
            if all(value == 0 for part in action.values() for value in part.values()):
                journal.event("pear_done", reason="zero_action", moves=step)
                print(f"PEAR ended after {step} move(s).")
                return
            journal.event("move", step=True, turn=turn, action=action)
            result = _tool_data(await robot.call_tool("move", {"pear_delta": action}))
            journal.event("move_result", step=True, turn=turn, result=result)
            print(f"PEAR move {turn}/{max_steps}: {result['status']}", flush=True)
            feedback = "\n\nPrevious action was published. Use the new measured observation."
        journal.event("pear_done", reason="move_limit", moves=max_steps)
        print(f"PEAR reached the configured limit of {max_steps} moves.")


def validate_delta(value: object, schema: dict[str, Sequence[str]]) -> dict[str, dict[str, float]]:
    if not isinstance(value, dict) or set(value) != set(schema):
        raise ValueError(f"expected PEAR action parts: {', '.join(schema)}")
    for part, fields in schema.items():
        quantities = value[part]
        if not isinstance(quantities, dict) or set(quantities) != set(fields):
            raise ValueError(f"{part} must contain exactly {', '.join(fields)}")
        if any(
            type(number) not in (int, float) or not math.isfinite(number)
            for number in quantities.values()
        ):
            raise ValueError(f"{part} quantities must be finite numbers")
    return value


def _vector(value: object, size: int, field: str) -> np.ndarray:
    vector = np.asarray(value, dtype=float)
    if vector.shape != (size,) or not np.isfinite(vector).all():
        raise ValueError(f"PEAR {field} must contain {size} finite values")
    return vector


@dataclass(frozen=True)
class _Arm:
    part: str
    jaw: str
    eef_index: int
    joints: slice
    gripper: int
    base_xyz: np.ndarray
    base_rotation: Rotation
    tool_xyz: np.ndarray
    tool_rotation: Rotation
    width: np.ndarray

    def to_model(self, row: np.ndarray) -> tuple[np.ndarray, Rotation]:
        eef_rotation = Rotation.from_quat(row[3:7], scalar_first=True)
        position = self.base_xyz + self.base_rotation.apply(
            row[:3] + eef_rotation.apply(self.tool_xyz)
        )
        return position, self.base_rotation * eef_rotation * self.tool_rotation

    def to_eva(self, position: np.ndarray, rotation: Rotation) -> np.ndarray:
        base_inverse = self.base_rotation.inv()
        eef_rotation = base_inverse * rotation * self.tool_rotation.inv()
        eef_position = base_inverse.apply(position - self.base_xyz) - eef_rotation.apply(
            self.tool_xyz
        )
        return np.r_[eef_position, eef_rotation.as_quat(scalar_first=True)]


@dataclass(frozen=True)
class _Layout:
    format: str
    arms: list[_Arm]
    cameras: dict[str, str]
    environment: str

    @property
    def schema(self) -> dict[str, Sequence[str]]:
        fields = _SINGLE if self.format == "single_arm_pose" else _DUAL
        return {
            **{arm.part: fields for arm in self.arms},
            **{arm.jaw: ("width",) for arm in self.arms},
        }


def _layout(config: ConfigDict, robot: Robot) -> _Layout:
    settings = config.get("agent_mcp", {}).get("pear") or {}
    if settings.get("robot") != robot.name:
        raise ValueError(f"configure agent_mcp.pear for the active robot {robot.name!r}")
    if type(robot).build_kinematics is Robot.build_kinematics:
        raise ValueError(f"robot {robot.name!r} has no EVA kinematics")
    action_format = settings.get("format")
    if action_format not in ("single_arm_pose", "bimanual_pose"):
        raise ValueError("agent_mcp.pear.format must be single_arm_pose or bimanual_pose")
    single = action_format == "single_arm_pose"
    parts = (
        {"arm": "gripper"}
        if single
        else {
            "left_arm": "left_gripper",
            "right_arm": "right_gripper",
        }
    )
    arm_settings = settings.get("arms") or {}
    if set(arm_settings) != set(parts):
        raise ValueError(f"agent_mcp.pear.arms must map {', '.join(parts)}")

    joint_slices = {}
    offset = 0
    for group in robot.actuator_groups:
        joint_slices[group.name] = slice(offset, offset + group.dof)
        offset += group.dof
    eef_indices = {group.name: index for index, group in enumerate(robot.arm_groups)}
    group_by_name = {group.name: group for group in robot.arm_groups}
    disabled = set(config.transport.get("disabled_groups") or [])
    selected = set()
    arms = []
    for part, jaw in parts.items():
        spec = arm_settings[part]
        name = spec.get("group")
        if name not in eef_indices or name in disabled or name in selected:
            raise ValueError(f"PEAR {part} must map to a distinct, enabled arm group")
        selected.add(name)
        joints = joint_slices[name]
        gripper = group_by_name[name].gripper_index
        assert gripper is not None
        width = _vector(spec.get("gripper_width", (-1.0, 1.0)), 2, "gripper_width")
        if width[0] >= width[1]:
            raise ValueError("PEAR gripper_width must contain [closed, open] in increasing order")
        arms.append(
            _Arm(
                part,
                jaw,
                eef_indices[name],
                joints,
                joints.start + gripper,
                _vector(spec.get("base_xyz_m", _ZERO_XYZ), 3, "base_xyz_m"),
                Rotation.from_quat(
                    _vector(spec.get("base_wxyz", _IDENTITY_QUAT), 4, "base_wxyz"),
                    scalar_first=True,
                ),
                _vector(spec.get("tool_xyz_m", _ZERO_XYZ), 3, "tool_xyz_m"),
                Rotation.from_quat(
                    _vector(spec.get("tool_wxyz", _IDENTITY_QUAT), 4, "tool_wxyz"),
                    scalar_first=True,
                ),
                width,
            )
        )
    cameras = dict(settings.get("cameras") or {})
    keys = {camera.observation_key for camera in robot.observation_schema.cameras}
    if not set(cameras.values()) <= keys or len(cameras) != len(set(cameras.values())):
        raise ValueError("agent_mcp.pear.cameras must map names to distinct robot camera keys")
    return _Layout(action_format, arms, cameras, str(settings.get("environment") or ""))


def pear_info(config: ConfigDict, robot: Robot, cameras: list[str]) -> dict:
    layout = _layout(config, robot)
    return {
        "format": layout.format,
        "schema": layout.schema,
        "cameras": {label: key for label, key in layout.cameras.items() if key in cameras},
        "environment": layout.environment,
    }


def _fk(solver: Any, qpos: np.ndarray, arm_count: int) -> np.ndarray:
    eef = np.asarray(solver.fk_chunk(qpos)[0], dtype=float)
    if eef.ndim != 1 or eef.size < arm_count * 8 or not np.isfinite(eef).all():
        raise RuntimeError("EVA kinematics returned invalid PEAR pose feedback")
    return eef


def _rpy(orientation: Rotation, single: bool) -> np.ndarray:
    if single:
        orientation = orientation * _POINT_FORWARD.inv()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Gimbal lock detected")
        angles = orientation.as_euler("xyz")
    if single:
        angles[0] *= -1
    return angles


def _gripper_endpoints(config: ConfigDict) -> tuple[float, float]:
    opened, closed = float(config.robot.gripper_open), float(config.robot.gripper_close)
    if not math.isfinite(opened) or not math.isfinite(closed) or opened == closed:
        raise ValueError(
            "PEAR requires distinct finite robot.gripper_open and gripper_close values"
        )
    return opened, closed


def pear_state(
    config: ConfigDict, runtime: RuntimeState, qpos: np.ndarray | None
) -> dict[str, dict[str, float]]:
    layout = _layout(config, runtime.robot)
    if qpos is None:
        raise RuntimeError("PEAR requires live joint feedback")
    solver = ensure_ik_solver(config, runtime)
    eef = _fk(solver, qpos, len(runtime.robot.arm_groups))
    opened, closed = _gripper_endpoints(config)
    single = layout.format == "single_arm_pose"
    state = {}
    for arm in layout.arms:
        start = arm.eef_index * 8
        position, rotation = arm.to_model(eef[start : start + 8])
        roll, pitch, yaw = _rpy(rotation, single)
        axes: dict[str, float] = dict(
            zip(_DUAL, np.r_[position * 100, roll, pitch, yaw], strict=True)
        )
        state[arm.part] = {
            field: round(float(axes[field]), 1 if field in ("x", "y", "z") else 2) + 0.0
            for field in layout.schema[arm.part]
        }
        opening = np.clip((qpos[arm.gripper] - closed) / (opened - closed), 0, 1)
        width = arm.width[0] + opening * (arm.width[1] - arm.width[0])
        state[arm.jaw] = {"width": round(float(width), 1)}
    return state


def pear_target(
    config: ConfigDict,
    runtime: RuntimeState,
    qpos: np.ndarray,
    raw_delta: dict[str, dict[str, float]],
) -> np.ndarray:
    """Translate a calibrated PEAR delta into one validated EVA joint target."""
    layout = _layout(config, runtime.robot)
    delta = validate_delta(raw_delta, layout.schema)
    opened, closed = _gripper_endpoints(config)
    solver = ensure_ik_solver(config, runtime)
    arm_count = len(runtime.robot.arm_groups)
    eef = _fk(solver, qpos, arm_count)
    goals = eef.copy()
    target_qpos = qpos.copy()
    single = layout.format == "single_arm_pose"
    moving = []
    for arm in layout.arms:
        change = delta[arm.part]
        translation = np.array([change[axis] for axis in ("x", "y", "z")])
        rotation = np.array([change["roll"], change["pitch"], change.get("yaw", 0.0)])
        if np.max(np.abs(rotation)) > np.pi:
            raise ValueError(f"{arm.part} rotation delta must be at most pi radians per axis")
        if translation.any() or rotation.any():
            start = arm.eef_index * 8
            position, orientation = arm.to_model(eef[start : start + 8])
            angles = _rpy(orientation, single) + rotation
            if single:
                angles[0] *= -1
            desired = Rotation.from_euler("xyz", angles)
            if single:
                desired *= _POINT_FORWARD
            goals[start : start + 7] = arm.to_eva(position + translation / 100, desired)
            moving.append(arm)
        width = delta[arm.jaw]["width"]
        if width:
            target_qpos[arm.gripper] = opened if width > 0 else closed

    if not moving:
        return target_qpos
    solved = np.asarray(solver.solve_chunk(np.stack([eef, goals]), seed_qpos=qpos)[-1], dtype=float)
    if solved.shape != qpos.shape or not np.isfinite(solved).all():
        raise RuntimeError("PEAR IK returned invalid joint targets")
    for arm in moving:
        gripper_target = target_qpos[arm.gripper]
        target_qpos[arm.joints] = solved[arm.joints]
        target_qpos[arm.gripper] = gripper_target

    reached = _fk(solver, target_qpos, arm_count)
    for arm in moving:
        start = arm.eef_index * 8
        actual, actual_rotation = arm.to_model(reached[start : start + 8])
        desired, desired_rotation = arm.to_model(goals[start : start + 8])
        if (
            np.linalg.norm(actual - desired) > 0.005
            or (actual_rotation.inv() * desired_rotation).magnitude() > 0.05
        ):
            raise RuntimeError(f"{arm.part} PEAR pose is outside the IK tolerance")
    return target_qpos
