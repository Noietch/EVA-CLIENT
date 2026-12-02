"""Loopback robot MCP service backed by EVA's running console and transport."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import socket
import threading
import time
from concurrent.futures import Future
from dataclasses import dataclass, field
from typing import Annotated, Any, Literal

import numpy as np
import uvicorn
from mcp.server.fastmcp import FastMCP, Image
from mcp.types import CallToolResult, ContentBlock, TextContent, ToolAnnotations
from pydantic import Field

from core.app.console.server import _camera_jpeg_payload, _serialize_manual_qpos_limits
from core.app.handlers.control import MANUAL_MAX_QPOS_STEP, _publish_manual_real_qpos
from core.app.state import RuntimeState, SessionMode, SessionState, SessionStatus
from core.config import ConfigDict
from core.devices.startup import qpos_feedback_age
from tools.agent.core.settings import DEFAULT_MCP_PORT, mcp_port

logger = logging.getLogger(__name__)

_MAX_MOTION_S = 15.0
_FEEDBACK_MAX_AGE_S = 1.0
_Number = Annotated[float, Field(strict=True, allow_inf_nan=False)]
_ActionRows = Annotated[list[list[_Number]], Field(min_length=1, max_length=32)]
_PearDelta = dict[str, dict[str, _Number]]


@dataclass
class _Request:
    actions: list[list[float]] | None = None
    pear_delta: dict[str, dict[str, float]] | None = None
    pear_observation: bool = False
    expires: float = field(default_factory=lambda: time.monotonic() + _MAX_MOTION_S)
    cancelled: threading.Event = field(default_factory=threading.Event)
    result: Future[dict] = field(default_factory=Future)


class AgentMCP:
    def __init__(self, settings: ConfigDict, runtime: RuntimeState, session: SessionState):
        self.runtime = runtime
        self.session = session
        self.port = mcp_port(settings.get("port", DEFAULT_MCP_PORT))
        self.allow_motion = settings.get("allow_motion") is True
        self._request: _Request | None = None
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._closing = False
        self._reader = runtime.transport.create_observation_reader()
        self._server = uvicorn.Server(
            uvicorn.Config(
                self._build_server().streamable_http_app(),
                host="127.0.0.1",
                port=self.port,
                log_config=None,
                access_log=False,
                proxy_headers=False,
                ws="none",
                timeout_graceful_shutdown=2,
            )
        )

    def start(self) -> None:
        # Bind synchronously so a port conflict fails EVA startup visibly.
        with socket.create_server(("127.0.0.1", self.port)) as listener:
            server_socket = listener.dup()
        try:

            def serve() -> None:
                with server_socket:
                    self._server.run(sockets=[server_socket])

            self._thread = threading.Thread(target=serve, name="eva-agent-mcp", daemon=True)
            self._thread.start()
        except BaseException:
            server_socket.close()
            raise
        logger.info("Robot MCP: http://127.0.0.1:%d/mcp", self.port)

    def close(self) -> None:
        with self._lock:
            self._closing = True
            if self._request is not None:
                self._request.cancelled.set()
                self._request.result.set_exception(RuntimeError("EVA is shutting down"))
                self._request = None
        self._server.should_exit = True
        if self._thread is not None:
            self._thread.join(timeout=3)

    def _context(self):
        ctx = self.runtime.console_ctx
        if ctx is None:
            raise RuntimeError("EVA console context is unavailable")
        return ctx

    def _camera_keys(self) -> list[str]:
        config = self.runtime.active_config or self._context().config
        disabled = set(config.transport.get("disabled_cameras", []))
        return [
            camera.observation_key
            for camera in self.runtime.robot.observation_schema.cameras
            if camera.observation_key not in disabled
        ]

    def _action_limits(self) -> list[dict[str, float]]:
        return _serialize_manual_qpos_limits(self._context())

    def _qpos(self, *, fresh: bool = False) -> np.ndarray | None:
        if fresh and (self.runtime.transport.is_offline() or self.runtime.transport.is_shutdown()):
            raise RuntimeError("robot transport is offline")
        reader = self.runtime.transport if fresh else self._reader
        value = reader.get_latest_qpos()
        if value is not None:
            value = np.asarray(value, dtype=np.float64)
        if fresh:
            age = qpos_feedback_age(self.runtime.transport)
            if age is None or not 0 <= age <= _FEEDBACK_MAX_AGE_S:
                raise RuntimeError("robot feedback is unavailable or stale")
        if (
            value is None
            or value.shape != (self.runtime.robot.total_action_dim,)
            or not np.isfinite(value).all()
        ):
            if fresh:
                raise RuntimeError("robot joint feedback is unavailable")
            return None
        return value

    async def _submit(self, request: _Request) -> dict:
        with self._lock:
            if self._closing:
                raise RuntimeError("EVA is shutting down")
            if self._request is not None:
                raise RuntimeError("another robot request is active")
            self._request = request
        # Keep the underlying result alive if the HTTP caller disconnects.
        future = asyncio.wrap_future(request.result)
        try:
            return await asyncio.wait_for(asyncio.shield(future), _MAX_MOTION_S)
        except (TimeoutError, asyncio.CancelledError):
            request.cancelled.set()
            # Retrieve any eventual error after the caller has stopped awaiting it.
            future.add_done_callback(lambda completed: completed.exception())
            raise

    def dispatch(self, config: ConfigDict) -> None:
        """Process one request on the same thread as console and policy motion."""
        with self._lock:
            request = self._request
        if request is None:
            return
        error = None
        result = None
        try:
            self._check_request(request)
            if request.pear_observation:
                from tools.agent.harness.pear import pear_state

                result = pear_state(config, self.runtime, self._qpos(fresh=True))
            else:
                result = self._move(config, request)
        except Exception as exc:
            error = exc
        finally:
            with self._lock:
                self._request = None
        if error is not None:
            request.result.set_exception(error)
        else:
            assert result is not None
            request.result.set_result(result)

    @staticmethod
    def _check_request(request: _Request) -> None:
        if request.cancelled.is_set():
            raise RuntimeError("agent motion stopped")
        if time.monotonic() >= request.expires:
            raise RuntimeError("agent request timed out")

    def _move(self, config: ConfigDict, request: _Request) -> dict:
        if not self.allow_motion:
            raise RuntimeError("enable agent_mcp.allow_motion to use move")
        session, runtime = self.session, self.runtime
        if (
            session.mode is not SessionMode.MANUAL
            or session.status not in {SessionStatus.UNSET, SessionStatus.READY}
            or session.manual_publish_active
            or runtime.collection_teleop_armed
            or runtime.collection_teleop_active
            or runtime.rollout_intervention_active
            or runtime.replay_source is not None
        ):
            raise RuntimeError("move requires idle MANUAL mode with teleoperation disabled")

        start = self._qpos(fresh=True)
        assert start is not None
        if request.pear_delta is not None:
            from tools.agent.harness.pear import pear_target

            targets = pear_target(config, runtime, start, request.pear_delta)[None, :]
        else:
            targets = np.asarray(request.actions, dtype=np.float64)
        if targets.ndim != 2 or targets.shape[1] != len(start) or not np.isfinite(targets).all():
            raise ValueError(f"actions must contain rows of {len(start)} finite numbers")
        limits = self._action_limits()
        lower = np.asarray([entry["min"] for entry in limits])
        upper = np.asarray([entry["max"] for entry in limits])
        if np.any(targets < lower - 1e-6) or np.any(targets > upper + 1e-6):
            raise ValueError("target exceeds MANUAL joint or gripper limits")
        targets = np.clip(targets, lower, upper).astype(np.float32)

        # Bound interpolation work before publishing any part of the request.
        step = float(config.inference_cfg.get("manual_max_qpos_step", MANUAL_MAX_QPOS_STEP))
        rate = float(config.inference_cfg.publish_rate)
        settle = float(config.inference_cfg.get("manual_settle_duration", 0.0))
        if not (
            math.isfinite(step)
            and step > 0
            and math.isfinite(rate)
            and rate > 0
            and math.isfinite(settle)
            and settle >= 0
        ):
            raise ValueError("invalid MANUAL interpolation settings")
        movement = np.abs(np.diff(np.vstack([start, targets]), axis=0))
        movement[:, runtime.robot.gripper_mask] = 0
        frames = np.maximum(1, np.ceil(movement.max(axis=1) / step))
        if frames.sum() / rate + len(targets) * math.ceil(settle * rate) / rate >= _MAX_MOTION_S:
            raise ValueError("trajectory exceeds the agent motion time limit")

        def guard() -> None:
            self._check_request(request)
            self._qpos(fresh=True)

        session.manual_publish_active = True
        session.manual_real_qpos = start.astype(np.float32)
        try:
            for target in targets:
                if not _publish_manual_real_qpos(
                    config, runtime, session, target, feedback_guard=guard
                ):
                    raise RuntimeError("agent motion was interrupted by the operator")
                session.manual_qpos = target.copy()
        finally:
            session.manual_publish_active = False
        measured = self._qpos()
        return {
            "status": "published",
            "target_qpos": targets[-1].tolist(),
            "qpos": None if measured is None else measured.tolist(),
        }

    def _build_server(self) -> FastMCP:
        server = FastMCP(
            "robot",
            instructions="EVA-CLIENT robot observation and manual control. Read get_info first.",
            port=self.port,
            stateless_http=True,
            json_response=True,
        )
        read_only = ToolAnnotations(readOnlyHint=True)

        @server.tool(annotations=read_only, structured_output=True)
        def get_info() -> dict[str, Any]:
            """Describe the robot, actuator order, target limits and enabled cameras."""
            ctx = self._context()
            robot = self.runtime.robot
            config = self.runtime.active_config or ctx.config
            cameras = self._camera_keys()
            pear = None
            pear_error = None
            if (config.get("agent_mcp") or {}).get("pear"):
                from tools.agent.harness.pear import pear_info

                try:
                    pear = pear_info(config, robot, cameras)
                except (ValueError, TypeError) as error:
                    pear_error = str(error)
            return {
                "robot": robot.name,
                "mode": self.session.mode.value,
                "status": self.session.status.value,
                "allow_motion": self.allow_motion,
                "action_dim": robot.total_action_dim,
                "action_layout": [
                    {
                        "group": group.name,
                        "joints": list(group.joint_names),
                        "gripper_index": group.gripper_index,
                    }
                    for group in robot.actuator_groups
                ],
                "action_limits": self._action_limits(),
                "cameras": cameras,
                "pear": pear,
                "pear_error": pear_error,
            }

        server.tool(name="info", annotations=read_only, structured_output=True)(get_info)

        @server.tool(annotations=read_only)
        async def get_observation(
            cameras: list[str] | None = None,
            state_format: Literal["joint", "pear"] = "joint",
        ) -> CallToolResult:
            """Read joints or configured PEAR poses, plus requested camera JPEGs."""
            keys = cameras or []
            if len(set(keys)) != len(keys) or not set(keys) <= set(self._camera_keys()):
                raise ValueError("specify distinct camera keys reported by get_info")
            data: dict = {"cameras": keys}
            if state_format == "pear":
                data["pear_state"] = await self._submit(_Request(pear_observation=True))
            else:
                qpos = self._qpos()
                data["qpos"] = None if qpos is None else qpos.tolist()
            content: list[ContentBlock] = [TextContent(type="text", text=json.dumps(data))]
            ctx = self._context()
            reader = ctx.camera_preview or self._reader
            config = self.runtime.active_config or ctx.config
            for key in keys:
                jpeg, _ = await asyncio.to_thread(
                    _camera_jpeg_payload, reader, key, config.transport.convert_bgr_to_rgb
                )
                if jpeg is None and reader is not self._reader:
                    jpeg, _ = await asyncio.to_thread(
                        _camera_jpeg_payload, self._reader, key, config.transport.convert_bgr_to_rgb
                    )
                if jpeg is None:
                    raise RuntimeError(f"no frame available for {key}")
                content.append(Image(data=jpeg, format="jpeg").to_image_content())
            return CallToolResult(content=content, structuredContent=data)

        @server.tool(structured_output=True)
        async def move(
            actions: _ActionRows | None = None, pear_delta: _PearDelta | None = None
        ) -> dict[str, Any]:
            """Publish absolute joint targets in native EVA order, or a calibrated PEAR delta.

            Pass exactly one of actions (1–32 complete qpos rows) or pear_delta (parts from
            get_info().pear.schema, with translation in centimeters and angles in radians).
            Joint and gripper targets use the limits from get_info. Motion requires an idle
            MANUAL session. The result reports publishing and the latest measured feedback.
            """
            if (actions is None) == (pear_delta is None):
                raise ValueError("pass exactly one of actions or pear_delta")
            if not self.allow_motion:
                raise RuntimeError("enable agent_mcp.allow_motion to use move")
            return await self._submit(_Request(actions=actions, pear_delta=pear_delta))

        @server.tool(structured_output=True)
        def stop() -> dict[str, bool]:
            """Cancel EVA MCP motion and leave the last published setpoint in place."""
            with self._lock:
                active = self._request is not None and not self._request.pear_observation
                if active and self._request is not None:
                    self._request.cancelled.set()
            return {"stop_requested": active}

        return server
