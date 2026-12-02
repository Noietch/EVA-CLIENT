"""Named deploy policy choices: config loading and idle model switching."""

from __future__ import annotations

import copy

import numpy as np
import pytest

from core.app.handlers.io import connect_policy
from core.app.state import SessionStatus
from core.config import ConfigDict
from tests.integration._harness import console_config, serve_console

pytestmark = pytest.mark.integration


def _config():
    cfg = console_config()
    cfg.policy_models = [
        ConfigDict(
            name="Alpha", type="mock", host="alpha", port=5555, backend_options=dict(chunk_size=5)
        ),
        ConfigDict(
            name="Beta", type="mock", host="beta", port=5556, backend_options=dict(chunk_size=9)
        ),
    ]
    cfg.policy = ConfigDict(
        {k: copy.deepcopy(v) for k, v in cfg.policy_models[0].items() if k != "name"}
    )
    return cfg


def test_http_switch_clears_old_client_and_preview_then_uses_selected_backend():
    cfg = _config()
    with serve_console(cfg) as h:
        assert h.get("/api/config").json["models"] == [
            dict(index=0, name="Alpha"),
            dict(index=1, name="Beta"),
        ]
        assert h.get("/api/status").json["model_index"] == 0
        h.session.selected_task = "pick up the cup"
        h.session.is_setup_done = True
        h.session.status = SessionStatus.READY
        h.session.pending_real_chunk = np.ones((2, h.runtime.robot.total_action_dim))
        h.runtime.policy = object()
        h.runtime.policy_metadata = {"old": True}
        h.runtime.last_policy_error = "old endpoint failed"
        h.runtime.web_phase = "ready"
        assert h.do("/api/select_model", dict(index=1)).status == 200
        status = h.get("/api/status").json
        assert status["model_index"] == 1
        assert status["is_setup_done"] is False
        assert status["pending_chunk"] is None
        assert status["policy_connected"] is False
        assert h.session.selected_task == "pick up the cup"
        assert h.runtime.active_config.policy.host == "beta"
        assert h.runtime.active_config.policy.port == 5556
        assert cfg.policy.host == "alpha"
        assert connect_policy(h.runtime.active_config, h.runtime, h.session)
        actions = h.runtime.policy.infer({})["actions"]
        assert actions.shape[0] == 9
        h.runtime.active_config.policy.backend_options.chunk_size = 99
        assert cfg.policy_models[1].backend_options.chunk_size == 9
        assert h.do("/api/select_model", dict(index=0)).status == 200
        assert h.runtime.active_config.policy.host == "alpha"
