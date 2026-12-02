"""Console EVAL/RESULT tabs: config serialization + result persistence contract.

The eval state machine (start/stop) needs a live policy + the main loop, which is
out of scope offline. What this test pins down is the part that survives a reload:
the clip_id-keyed result store the EVAL tab writes and the RESULT tab reads back
(with the episode-index join).
"""

from __future__ import annotations

import csv
import json

import numpy as np
import pytest

from core.app import run as app
from core.app.handlers.recording import eval_episode_dir
from core.app.state import SessionStatus
from core.config import ConfigDict
from core.recorder.episode import EpisodeLogger
from core.types import Observation
from tests.integration._harness import console_config, serve_console

pytestmark = pytest.mark.integration


def _eval_config():
    eval_cfg = ConfigDict(
        trials_per_prompt=3,
        cli_mode="real",
        checkpoints=(),
        tasks=(
            ConfigDict(
                prompt_en="pick up the block",
                prompt_zh="pick up the block",
                milestones=(("grasp", "grasp"), ("place", "place")),
            ),
            ConfigDict(
                prompt_en="pick up the cup",
                prompt_zh="pick up the cup",
                milestones=(("grasp", "grasp"), ("place", "place")),
            ),
        ),
    )
    cfg = console_config()
    cfg.eval = eval_cfg
    return cfg


def _scene_plan(root, task_id, prompt, photo):
    root.mkdir(parents=True)
    (root / "tasks.csv").write_text(
        "task_id,prompt_en,scene_ids,scene_epsiodes_count,total_epsiodes_count\n"
        f"{task_id},{prompt},SC-1,1,1\n"
    )
    placements = json.dumps([{"object_id": "CUP", "position_ids": ["P1"]}])
    with (root / "scene.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["scene_id", "placements"])
        writer.writerow(["SC-1", placements])
    (root / "layout.yaml").write_text("sampling_points:\n- {position_id: P1, x: 0, y: 0}\n")
    (root / "objects.csv").write_text("object_id,name_en,photo_dir\nCUP,cup,cup\n")
    photos = root / "object_photos/cup"
    photos.mkdir(parents=True)
    (photos / "cup.png").write_bytes(photo)


def test_eval_scene_start_records_identity_and_score_binds_to_the_saved_attempt(
    tmp_path, monkeypatch
):
    plan_root = tmp_path / "plans/eval-cups"
    _scene_plan(plan_root, "CUP", "pick up the cup", b"cup")
    cfg = _eval_config()
    cfg.eval.task_set_dir = str(plan_root)
    cfg.eval.reset_after_each_trial = False
    with serve_console(cfg, tmp_path / "run") as h:
        recorder = EpisodeLogger(
            eval_episode_dir(h.runtime.console_ctx.output_dir, "model"),
            h.runtime.robot,
            fps=10,
            dataset_keys=cfg.transport.dataset_keys,
            eval_mode=True,
        )
        h.runtime.episode_logger = recorder

        def dispatch(_config, runtime, session):
            recorder.start_episode(session.selected_task)
            state = np.zeros(runtime.robot.total_action_dim, dtype=np.float32)
            for frame in range(3):
                recorder.record_step(
                    Observation(state_qpos=state, images={}), state, timestamp=10.0 + frame / 10
                )
            session.status = SessionStatus.RUNNING

        monkeypatch.setattr(app, "_dispatch_run", dispatch)
        monkeypatch.setattr(app, "run_setup", lambda *_args: True)
        h.runtime.web_phase = "ready"
        body = dict(
            clip_id="scene-attempt",
            prompt="pick up the cup",
            trial=1,
            task_set="eval-cups",
            task_id="CUP",
            scene_id="SC-1",
            model_name="model",
        )
        assert h.do("/api/eval_start", body).status == 200
        assert recorder._episode_meta["scene_id"] == "SC-1"
        assert h.status()["cell"]["task_set"] == "eval-cups"
        assert h.post("/api/eval_start", {**body, "clip_id": "wrong"}).status == 409
        assert h.runtime.current_clip_id == "scene-attempt"
        assert h.do("/api/eval_stop").status == 200
        recorder.wait_for_saves(fail_on_error=True)
        record = h.get("/api/results").json["records"][0]
        assert record["task_id"] == "CUP"
        assert record["scene_map"]["scenes"][0]["scene_id"] == "SC-1"
        score = {**body, "score": 1, "max_score": 1}
        assert h.post("/api/score", {**score, "scene_id": "SC-2"}).status == 409
        assert h.post("/api/score", {**score, "model_name": "other"}).status == 409
        assert h.post("/api/score", score).status == 200
        assert h.get("/api/results").json["records"][0]["score"] == 1
        for invalid in (
            {"scene_id": "SC-2"},
            {"sim_metadata": {"scene": {"scene_id": "SC-2"}}},
            {"prompt": "unrelated task"},
        ):
            assert h.post("/api/eval_start", {**body, **invalid}).status == 400
            assert h.runtime.current_clip_id is None
        assert h.runtime.command_queue.empty()
