"""Tests for EpisodeLogger (core.recorder.episode) — synchronous parquet/meta
writing, multi-episode lifecycle continuation, and input-copy / empty-episode
data integrity.
"""

from __future__ import annotations

import gc
import json
import threading
import weakref
from pathlib import Path

import numpy as np
import pytest

from core.config import ConfigDict
from core.recorder.episode import EpisodeLogger, sanitize_path_component
from core.types import (
    CollectionRawBatch,
    CollectionRawSample,
    RawCollectionSnapshot,
)
from core.utils.lerobot import LeRobotDatasetIO
from robots.base import (
    ActuatorGroup,
    CameraSpec,
    ObservationSchema,
    Robot,
)

pytestmark = pytest.mark.integration

_DIM = 6


def _robot() -> Robot:
    joints = tuple(f"j{i}" for i in range(_DIM))
    return Robot(
        name="fake_arm",
        actuator_groups=(ActuatorGroup("arm", _DIM, joints),),
        initial_qpos=np.zeros(_DIM, dtype=np.float32),
        observation_schema=ObservationSchema(
            cameras=(CameraSpec("front", "cam_high"),),
            state_composition=("arm",),
        ),
    )


def _collection_logger(log_dir, *, async_save: bool = False) -> EpisodeLogger:
    return EpisodeLogger(
        log_dir,
        _robot(),
        fps=10,
        dataset_keys=ConfigDict(
            state_key="observations.state.qpos",
            eef_key="observations.state.eef",
            action_key="action",
            video_keys={},
        ),
        collection=ConfigDict(
            enabled=True,
            storage=ConfigDict(data_root=str(_collection_data_root(log_dir))),
            tasks={},
            schema=ConfigDict(
                robot_type="fake_arm",
                min_episode_frames=1,
                arms={"left_arm": "L"},
                cameras={
                    "cam_high": "observation.images.cam_high",
                },
                columns={
                    "qpos": "observation.qpos",
                    "action_qpos": "action",
                },
            ),
        ),
        async_save=async_save,
    )


def _collection_data_root(root):
    return root / "data"


def _collection_task_dir(root, task: str = "t"):
    """The dataset's one directory: <data_root>/datasets/real_robot/<robot>/<task>."""
    return (
        _collection_data_root(root)
        / "datasets"
        / "real_robot"
        / "fake_arm"
        / sanitize_path_component(task)
    )


def _read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _collection_raw_snapshot(
    timestamp: float,
    *,
    image: np.ndarray | None = None,
    state: np.ndarray | None = None,
) -> RawCollectionSnapshot:
    image_value = np.zeros((8, 8, 3), dtype=np.uint8) if image is None else np.asarray(image)
    state_value = (
        np.zeros(_DIM, dtype=np.float32) if state is None else np.asarray(state, dtype=np.float32)
    )
    batch = CollectionRawBatch(
        images={"cam_high": [CollectionRawSample(timestamp, image_value)]},
        vectors={
            "state_qpos": [CollectionRawSample(timestamp, state_value)],
            "action_qpos": [CollectionRawSample(timestamp, state_value)],
        },
    )
    return RawCollectionSnapshot(timestamp=timestamp, decode_raw=lambda: batch)


def test_failed_capture_releases_journal_and_saves_the_next_episode(tmp_path):
    from transport.zmq import _WireCaptureJournal

    logger = _collection_logger(tmp_path, async_save=True)

    journal = _WireCaptureJournal(tmp_path)
    entry = journal.append(b"wire payload")
    journal.finish()
    journal._writer.join(timeout=1)
    assert not journal._writer.is_alive()
    journal_ref = weakref.ref(journal)
    file_ref = weakref.ref(journal._file)
    journal_path = Path(journal._file.name)

    def decode_raw(entry=entry) -> CollectionRawBatch:
        entry.read()
        try:
            raise ValueError("invalid msgpack")
        except ValueError as cause:
            raise OSError("wire decode failed") from cause

    snapshot = RawCollectionSnapshot(timestamp=0.1, decode_raw=decode_raw)
    logger.start_episode("t")
    logger.ingest_collection_snapshot(snapshot)
    assert logger.end_episode()

    del decode_raw, entry, journal, snapshot
    assert logger.wait_for_saves(timeout=5)
    gc.collect()

    job = logger._save_jobs[0]
    assert job.status == "failed"
    assert job.error == "wire decode failed"
    assert journal_ref() is None
    assert file_ref() is None
    assert not journal_path.exists()
    assert not logger.is_queue_full()
    logger.start_episode("retry")
    logger.ingest_collection_snapshot(_collection_raw_snapshot(1.0))
    assert logger.end_episode()
    assert logger.wait_for_saves(timeout=10)
    logger.finalize()
    rows = _read_jsonl(_collection_task_dir(tmp_path, "retry") / "meta/episodes.jsonl")
    assert [row["length"] for row in rows] == [1]


def test_older_qc_cannot_write_its_finding_into_a_new_retake(tmp_path, monkeypatch):
    from tools.datasets.auto_qc import EpisodeAutoQc

    logger = _collection_logger(tmp_path)
    dataset_dir = _collection_task_dir(tmp_path)
    slot = "TASK-1:SC-1:0"
    checked = threading.Event()
    release = threading.Event()
    check = EpisodeAutoQc.check
    first = True

    def delayed_result(self, row, fence=None):
        nonlocal first
        issues = check(self, row, fence)
        if first:
            first = False
            assert issues  # The first take has a genuinely frozen camera.
            checked.set()
            assert release.wait(10)
        return issues

    monkeypatch.setattr(EpisodeAutoQc, "check", delayed_result)
    try:
        logger.start_episode("t")
        logger.set_episode_meta(slot_id=slot)
        for timestamp in (0.0, 0.1, 0.2):
            logger.ingest_collection_snapshot(_collection_raw_snapshot(timestamp))
        assert logger.end_episode()
        assert checked.wait(10)
        logger.start_episode("t")
        logger.set_episode_meta(slot_id=slot)
        for index, timestamp in enumerate((0.3, 0.4, 0.5)):
            logger.ingest_collection_snapshot(
                _collection_raw_snapshot(timestamp, image=np.full((8, 8, 3), index * 60, np.uint8))
            )
        assert logger.end_episode()
    finally:
        release.set()
        logger._collection_qc.wait(timeout=10)
    ledger = _read_jsonl(dataset_dir / "meta/qc.jsonl")[0]
    assert ledger["qc_verdict"] == "unreviewed"
    assert ledger["qc_note"] == ledger["qc_reason"] == ""
    assert _read_jsonl(dataset_dir / "meta/episodes.jsonl")[0]["quality"] == "green"
    logger.finalize()


def test_collection_save_rolls_back_when_qc_write_fails(tmp_path, monkeypatch):
    logger = _collection_logger(tmp_path)
    qpos = np.zeros(_DIM, dtype=np.float32)
    slot = "TASK-1:SC-1:0"
    logger.start_episode("t")
    logger.set_episode_meta(slot_id=slot)
    logger.ingest_collection_snapshot(_collection_raw_snapshot(0.0, state=qpos))
    assert logger.end_episode()
    dataset_dir = _collection_task_dir(tmp_path)
    old_parquet = (dataset_dir / "data/chunk-000/episode_000000.parquet").read_bytes()
    logger._collection_qc.wait(timeout=10)
    report_paths = (
        dataset_dir / "meta/render_reports/episode_000000.json",
        dataset_dir / "render/reports/episode_000000.json",
    )
    old_reports = {}
    for report_path in report_paths:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        old_reports[report_path] = json.dumps({"task_evaluation": {"success": True, "error": None}})
        report_path.write_text(old_reports[report_path], encoding="utf-8")

    original = LeRobotDatasetIO.reset_qc

    def fail_qc(self, *args, **kwargs):
        if args and int(args[0]) == 0:
            raise OSError("qc disk full")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(LeRobotDatasetIO, "reset_qc", fail_qc)
    logger.start_episode("t")
    logger.set_episode_meta(slot_id=slot)
    for timestamp in (0.1, 0.2):
        logger.ingest_collection_snapshot(_collection_raw_snapshot(timestamp, state=qpos))
    with pytest.raises(OSError, match="qc disk full"):
        logger.end_episode()

    episodes = _read_jsonl(dataset_dir / "meta/episodes.jsonl")
    assert [(row["episode_index"], row["length"]) for row in episodes] == [(0, 1)]
    assert (dataset_dir / "data/chunk-000/episode_000000.parquet").read_bytes() == old_parquet
    assert {path: path.read_text(encoding="utf-8") for path in report_paths} == old_reports
    logger.finalize()
