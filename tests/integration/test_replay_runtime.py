from __future__ import annotations

from typing import cast

import numpy as np
import pytest

import robots  # noqa: F401
from core.app import run as app
from core.app.state import RuntimeState, SessionMode, SessionState, SessionStatus
from core.config import ConfigDict
from core.registry import ROBOT_REGISTRY
from core.types import Observation
from transport.base import TransportBridge
from transport.dataset import DatasetTransport

pytestmark = pytest.mark.integration


class _NoopRate:
    def sleep(self) -> None:
        return None


class _FakeTransport(TransportBridge):
    def __init__(self) -> None:
        self.published: list[tuple[str, np.ndarray]] = []
        self.latest_qpos: np.ndarray | None = None

    def get_frame(self) -> Observation | None:
        return None

    def publish_action(self, action: np.ndarray, target: str = "real") -> None:
        self.published.append((target, np.asarray(action, dtype=np.float32).copy()))

    def get_latest_qpos(self) -> np.ndarray | None:
        return None if self.latest_qpos is None else self.latest_qpos.copy()

    def create_rate(self, hz: float) -> _NoopRate:
        _ = hz
        return _NoopRate()

    def close(self) -> None:
        return None


class _ReplaySource:
    episode_id = 0

    def __init__(self, qpos: np.ndarray) -> None:
        self._qpos = qpos
        self.frame_index = 0
        self.n_steps = len(qpos)

    def advance(self) -> bool:
        if self.frame_index >= self.n_steps - 1:
            return False
        self.frame_index += 1
        return True

    def seek(self, index: int) -> None:
        self.frame_index = max(0, min(index, self.n_steps - 1))

    def get_scene_qpos(self, index: int | None = None) -> np.ndarray:
        idx = self.frame_index if index is None else index
        return self._qpos[idx]

    def close(self) -> None:
        return None


def test_replay_run_after_halt_continues_from_current_frame():
    qpos = np.asarray(
        [
            [0.0] * 14,
            [0.1] * 14,
            [0.2] * 14,
            [0.3] * 14,
        ],
        dtype=np.float32,
    )
    runtime = RuntimeState(
        robot=ROBOT_REGISTRY.build("agilex_piper"),
        transport=_FakeTransport(),
    )
    runtime.replay_source = cast(DatasetTransport, _ReplaySource(qpos))
    runtime.replay_trajectory = qpos.copy()
    runtime.replay_source.seek(2)
    session = SessionState(
        mode=SessionMode.SIM,
        status=SessionStatus.RUNNING,
        is_setup_done=True,
        selected_task="replay task",
        step_index=2,
    )

    app.handle_command("web:halt", ConfigDict(), runtime, session)
    assert session.status is SessionStatus.READY

    app.handle_command("web:run", ConfigDict(), runtime, session)

    assert session.status is SessionStatus.RUNNING
    assert session.step_index == 2
    assert runtime.replay_source.frame_index == 2
