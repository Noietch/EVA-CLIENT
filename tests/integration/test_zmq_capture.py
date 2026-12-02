import pytest
import zmq

import robots  # noqa: F401
from core.config import ConfigDict
from core.registry import ROBOT_REGISTRY
from transport.zmq import WireObservation, _ObservationReader, pack_observation

pytestmark = pytest.mark.integration


def _queued_raw_reader(tmp_path):
    import collections
    import threading
    from types import SimpleNamespace

    class EmptySocket:
        def recv(self, _flags):
            raise zmq.Again()

    reader = _ObservationReader.__new__(_ObservationReader)
    reader._lock = threading.Lock()
    reader._preserve_collection_backlog = True
    reader._capture_latest_only = False
    reader._raw_collection_queue = collections.deque()
    reader._sub = EmptySocket()
    reader._zmq = zmq
    reader._freshness = SimpleNamespace(mark=lambda: None)
    reader._image_mode = "stream"
    reader._collection_journal = None
    reader._collection_journal_dir = tmp_path
    return reader


def test_latest_policy_samples_encode_a_continuous_video_after_capture_finishes(tmp_path):
    import json

    import cv2
    import numpy as np

    from core.recorder.episode import EpisodeLogger

    robot = ROBOT_REGISTRY.build("agilex_piper")
    directory = tmp_path / "recording"
    logger = EpisodeLogger(
        directory,
        robot,
        fps=30,
        dataset_keys=ConfigDict(
            state_key="observations.state.qpos",
            eef_key="observations.state.eef",
            action_key="action",
            video_keys={},
        ),
        async_save=False,
    )
    reader = _queued_raw_reader(tmp_path)
    reader.set_collection_capture_latest_only(True)
    logger.start_episode("synthetic video continuity check")
    for tick in range(60):
        for index in (2 * tick, 2 * tick + 1):
            images = {
                camera.observation_key: np.full((16, 16, 3), index, dtype=np.uint8)
                for camera in robot.observation_schema.cameras
            }
            reader._raw_collection_queue.append(
                pack_observation(
                    WireObservation(
                        t=1000 + index / 60,
                        images=images,
                        state={
                            group.name: qpos
                            for group, qpos in zip(
                                robot.actuator_groups, robot.initial_qpos_by_group(), strict=True
                            )
                        },
                    )
                )
            )
        snapshot = reader.acquire_collection_raw()
        logger.ingest_raw_episode_snapshot(snapshot)
        logger.ingest_policy_action(robot.initial_qpos, robot.initial_qpos, snapshot.timestamp)
    reader.finish_collection_capture()
    assert logger.end_episode()
    logger.finalize()
    metadata = json.loads((directory / "meta/episodes.jsonl").read_text().splitlines()[0])
    assert metadata["length"] == 60
    assert not any(
        issue["code"] == "image_skew_exceeded" for issue in metadata.get("quality_issues", [])
    )
    videos = list(directory.rglob("*.mp4"))
    assert len(videos) == len(robot.observation_schema.cameras)
    for path in videos:
        cap = cv2.VideoCapture(str(path))
        assert cap.get(cv2.CAP_PROP_FRAME_COUNT) == 60
        assert cap.get(cv2.CAP_PROP_FPS) == 30
        means = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            means.append(float(frame.mean()))
        cap.release()
        assert len(means) == 60
        assert means[-1] - means[0] > 110
        assert np.max(np.abs(np.diff(means))) < 6
