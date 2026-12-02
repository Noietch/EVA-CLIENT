"""Teleop collection episode writer — the EpisodeLogger sub-component that turns a
stream of raw teleop snapshots into one LeRobot v2.1 collection episode.

Recording only stores raw snapshots; the save worker later extracts raw samples,
aligns the full episode, validates each frame, and packs the per-frame columns
into a SaveJob the parent EpisodeLogger flushes to disk.
"""

from __future__ import annotations

import bisect
import dataclasses
import json
import logging
import threading
import time
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow.parquet as pq

from core.recorder.camera_quality import frozen_camera_issues
from core.recorder.collection_alignment import (
    CollectionAlignmentReport,
    align_collection_samples,
    image_skew_tolerance_sec,
)
from core.recorder.episode import (
    _COLLECTION_VECTOR_FIELDS,
    QualityIssue,
    SaveJob,
    _read_jsonl,
    _StatAccumulator,
    _to_rgb_uint8,
)
from core.recorder.lerobot_meta import build_info
from core.recorder.sim_collection import (
    SimExecutionRecord,
    SimRecordingClient,
    SimRecordingHandle,
    create_sim_recording_handle,
    read_sim_execution,
)
from core.types import CollectionRawBatch, Observation
from core.utils.dataset_lock import dataset_lock
from core.utils.images import resize_direct
from core.utils.lerobot import LeRobotDatasetIO, _write_json_atomic

if TYPE_CHECKING:
    from core.config import ConfigDict
    from core.recorder.episode import EpisodeLogger
    from core.types import RawCollectionSnapshot

logger = logging.getLogger(__name__)

# Collection vector fields fall into two taxonomy groups, each fixing both the
# expected dimension and the per-element feature names. Single source of truth for
# expected_dim() and _feature_names().
_JOINT_FIELDS = ("state_qpos", "action_qpos")
_EEF_FIELDS = ("state_eef", "action_eef")

# Schema column name (config / parquet key) -> Observation attribute name.
_COLUMN_TO_FIELD = {
    "qpos": "state_qpos",
    "eef": "state_eef",
    "action_qpos": "action_qpos",
    "action_eef": "action_eef",
}

_SOURCE_CLOCK_JUMP_MIN_SEC = 1.0
_SOURCE_CLOCK_SPAN_GRACE_SEC = 1.0
_FK_BATCH_SIZE = 128


@dataclasses.dataclass
class CollectionSavePayload:
    """Frozen collection episode input prepared by the save worker."""

    raw_snapshots: list[RawCollectionSnapshot]
    quality_issues: list[QualityIssue]
    min_capture_time: float | None
    max_capture_time: float | None
    sim_execution: SimExecutionRecord | None = None


def _is_hwc3(arr: np.ndarray) -> bool:
    """True when arr is a HWC image with 3 channels (the only shape we record)."""
    return arr.ndim == 3 and arr.shape[2] == 3


class CollectionEpisodeWriter:
    """Builds one teleop collection episode for its parent EpisodeLogger.

    The capture path only stores RawCollectionSnapshot references. Raw extraction,
    alignment, validation, image decode, and video packing all run on the save
    worker so recording competes as little as possible with live robot/UI updates.
    """

    def __init__(self, episode_logger: EpisodeLogger, collection: ConfigDict) -> None:
        self._logger = episode_logger
        self._collection = collection
        self._schema = collection.schema
        self._records: list[Observation] = []
        self._quality_issues: list[QualityIssue] = []
        self._raw_batch = CollectionRawBatch()
        self._raw_snapshots: list[RawCollectionSnapshot] = []
        self._alignment_report: CollectionAlignmentReport | None = None
        self._image_shapes: dict[str, tuple[int, int]] = {}
        self._active_camera_keys: tuple[str, ...] = ()
        self._state_lock = threading.Lock()
        self._received_snapshots = 0
        self._skipped_before_start = 0
        self._min_capture_time: float | None = None
        self._max_capture_time: float | None = None
        self._source_clock_repairs = 0
        self._source_clock_removed_sec = 0.0
        sim_url = str(collection.get("sim_recording_url") or "").strip()
        self._sim_client = SimRecordingClient(sim_url) if sim_url else None
        self._sim_handle: SimRecordingHandle | None = None
        self._sim_execution: SimExecutionRecord | None = None
        self._sim_status_steps = 0
        self._sim_status_checked_at = 0.0
        self._sim_status_error = ""

    def start_episode(self, min_capture_time: float | None = None) -> None:
        """Reset buffers for a new collection episode.

        Args:
            min_capture_time: Source timestamp cutoff; frames at or before it are
                treated as pre-start cache and skipped.
        """
        if self._sim_handle is not None or self._sim_execution is not None:
            raise RuntimeError("cannot reset an active SIM episode")
        self._records = []
        self._quality_issues = []
        self._raw_batch = CollectionRawBatch(start_time=min_capture_time)
        self._raw_snapshots = []
        self._alignment_report = None
        self._active_camera_keys = ()
        self._received_snapshots = 0
        self._skipped_before_start = 0
        self._min_capture_time = min_capture_time
        self._max_capture_time = None
        self._source_clock_repairs = 0
        self._source_clock_removed_sec = 0.0
        self._sim_execution = None
        self._sim_status_steps = 0
        self._sim_status_checked_at = 0.0
        self._sim_status_error = ""

    @property
    def sim_recording_enabled(self) -> bool:
        return self._sim_client is not None

    def start_sim_recording(
        self,
        dataset_dir: Path,
        expected_metadata: dict[str, Any] | None = None,
    ) -> None:
        """Pin the current SIM scene and start its file-backed trace."""
        if self._sim_client is None:
            return
        if self._sim_handle is not None:
            raise RuntimeError("SIM recording is already active")
        scene_revision = self._sim_client.resolve_scene_revision(expected_metadata)
        handle = create_sim_recording_handle(dataset_dir, scene_revision)
        self._sim_handle = handle
        self._sim_status_steps = 0
        self._sim_status_checked_at = 0.0
        self._sim_status_error = ""
        try:
            self._sim_client.start(handle, expected_metadata)
        except BaseException as start_error:
            try:
                self._sim_client.cancel(handle)
                self._sim_handle = None
            except Exception as cancel_error:
                raise RuntimeError(
                    f"SIM start failed and cancel failed: {cancel_error}"
                ) from start_error
            raise

    def stop_sim_recording(self) -> None:
        """Stop SIM synchronously and validate the complete JSONL footer."""
        if self._sim_client is None or self._sim_handle is None:
            return
        handle = self._sim_handle
        reply = self._sim_client.stop(handle)
        self._sim_execution = read_sim_execution(
            handle.path,
            expected_episode_id=handle.episode_id,
            expected_steps=reply.steps,
        )
        self._sim_handle = None

    def cancel_sim_recording(self) -> None:
        """Cancel SIM recording while retaining its incomplete raw file."""
        if self._sim_client is None or self._sim_handle is None:
            return
        handle = self._sim_handle
        try:
            self._sim_client.cancel(handle)
        finally:
            # Cancellation releases local ownership even if the SIM has exited.
            self._sim_handle = None

    def ingest(self, snapshot: RawCollectionSnapshot, *, count_frame: bool = True) -> None:
        """Store one pre-decode snapshot. O(1), never decodes raw messages.

        The capture loop calls this while recording. Raw extraction is intentionally
        deferred to the save worker so start-record does not add image/vector decode
        work to the live UI/control path. Independent high-rate action samples pass
        ``count_frame=False`` so UI frame counters continue to represent observations.
        """
        if self._is_before_episode_start(snapshot.timestamp):
            if count_frame:
                with self._state_lock:
                    self._skipped_before_start += 1
            return
        with self._state_lock:
            if count_frame:
                self._received_snapshots += 1
            if snapshot.timestamp > 0.0:
                self._max_capture_time = (
                    snapshot.timestamp
                    if self._max_capture_time is None
                    else max(self._max_capture_time, snapshot.timestamp)
                )
            self._raw_snapshots.append(snapshot)

    def _append_aligned_frame(self, frame: Observation) -> None:
        """Append one fixed-clock aligned frame and run per-frame QC checks.

        Args:
            frame: Aligned collection frame with HWC camera images and vector fields.
        """
        if frame.timestamp is None or frame.state_qpos is None:
            raise ValueError("collection frame missing timestamp or state_qpos")
        with self._state_lock:
            frame_index = len(self._records)
            images = {key: np.asarray(value) for key, value in frame.images.items()}
            vectors = {
                field: (
                    None
                    if getattr(frame, field) is None
                    else np.asarray(getattr(frame, field), dtype=np.float32).copy()
                )
                for field in _COLLECTION_VECTOR_FIELDS
                if field != "state_qpos"
            }
            record = Observation(
                timestamp=float(frame.timestamp),
                images=images,
                state_qpos=np.asarray(frame.state_qpos, dtype=np.float32).copy(),
                **vectors,
            )
            self._records.append(record)
            self._check_timestamp(float(frame.timestamp), frame_index)
            self._check_images(record, frame_index)
            assert record.timestamp is not None
            self._max_capture_time = (
                record.timestamp
                if self._max_capture_time is None
                else max(self._max_capture_time, record.timestamp)
            )

    def frame_counts(self) -> dict[str, Any]:
        """Return live collection counters for UI status.

        received counts raw snapshots accepted by the main loop. recorded counts
        aligned rows that will be saved. pending bridges the ingest lag between
        those two so the UI does not show zero while frames are queued.
        """
        sim_active = self._sim_handle is not None
        if sim_active:
            self._refresh_sim_status()
        with self._state_lock:
            recorded = len(self._records)
            received = max(self._received_snapshots, recorded)
            pending = max(0, received - recorded)
            if sim_active:
                received = max(received, self._sim_status_steps)
                recorded = self._sim_status_steps
                pending = 0
            return {
                "received": received,
                "recorded": recorded,
                "pending": pending,
                "skipped_before_start": self._skipped_before_start,
                "sim_recording_error": self._sim_status_error,
            }

    def _refresh_sim_status(self) -> None:
        if self._sim_client is None or self._sim_handle is None:
            return
        now = time.monotonic()
        if now - self._sim_status_checked_at < 0.5:
            return
        self._sim_status_checked_at = now
        try:
            self._sim_status_steps = self._sim_client.recording_steps(self._sim_handle.episode_id)
        except Exception as error:
            message = str(error)
            if message != self._sim_status_error:
                logger.warning("SIM recording progress RPC failed: %s", error)
            self._sim_status_error = message
        else:
            self._sim_status_error = ""

    def _is_before_episode_start(self, timestamp: float | None) -> bool:
        if self._min_capture_time is None or timestamp is None or timestamp <= 0.0:
            return False
        return timestamp <= self._min_capture_time

    def _merge_raw_batch(self, batch: CollectionRawBatch) -> None:
        with self._state_lock:
            if batch.start_time is not None:
                self._raw_batch.start_time = (
                    batch.start_time
                    if self._raw_batch.start_time is None
                    else max(self._raw_batch.start_time, batch.start_time)
                )
            if batch.end_time is not None:
                self._raw_batch.end_time = (
                    batch.end_time
                    if self._raw_batch.end_time is None
                    else max(self._raw_batch.end_time, batch.end_time)
                )
            for key, samples in batch.images.items():
                self._raw_batch.images.setdefault(key, []).extend(samples)
                self._track_raw_sample_times(samples)
            for key, samples in batch.vectors.items():
                self._raw_batch.vectors.setdefault(key, []).extend(samples)
                self._track_raw_sample_times(samples)
            self._raw_batch.sim_states.extend(batch.sim_states)
            self._track_raw_sample_times(batch.sim_states)

    def _track_raw_sample_times(self, samples: list[Any]) -> None:
        for sample in samples:
            self._max_capture_time = (
                sample.timestamp
                if self._max_capture_time is None
                else max(self._max_capture_time, sample.timestamp)
            )

    def _decode_raw_snapshots(self, snapshots: Iterable[RawCollectionSnapshot]) -> None:
        for snapshot in snapshots:
            self._merge_raw_batch(snapshot.decode_raw())

    def _repair_source_clock_discontinuities(self, expected_duration_sec: Any) -> None:
        """Collapse impossible source-clock jumps while preserving sample order."""
        try:
            expected_duration = float(expected_duration_sec)
        except (TypeError, ValueError):
            return
        if not np.isfinite(expected_duration) or expected_duration <= 0.0:
            return

        streams = [
            samples
            for family in (
                self._raw_batch.images,
                self._raw_batch.vectors,
                {"sim_state": self._raw_batch.sim_states},
            )
            for samples in family.values()
            if samples
        ]
        timestamps = sorted(
            {
                float(sample.timestamp)
                for samples in streams
                for sample in samples
                if np.isfinite(sample.timestamp)
            }
        )
        if len(timestamps) < 2:
            return
        source_span = timestamps[-1] - timestamps[0]
        allowed_span = expected_duration + max(
            _SOURCE_CLOCK_SPAN_GRACE_SEC,
            expected_duration * 0.2,
        )
        if source_span <= allowed_span:
            return

        positive_deltas = [
            right - left
            for left, right in zip(timestamps, timestamps[1:], strict=False)
            if right > left
        ]
        if not positive_deltas:
            return
        fps = max(float(self._logger._fps), 1.0)
        ordinary_deltas = [delta for delta in positive_deltas if delta <= 10.0 / fps]
        nominal_delta = float(np.median(ordinary_deltas)) if ordinary_deltas else 1.0 / fps
        jump_threshold = max(
            _SOURCE_CLOCK_JUMP_MIN_SEC,
            10.0 * nominal_delta,
            10.0 / fps,
        )

        corrected: dict[float, float] = {timestamps[0]: timestamps[0]}
        removed = 0.0
        repairs = 0
        for previous, current in zip(timestamps, timestamps[1:], strict=False):
            delta = current - previous
            if delta > jump_threshold:
                removed += delta - nominal_delta
                repairs += 1
            corrected[current] = current - removed
        if repairs == 0:
            return

        for samples in streams:
            for sample in samples:
                timestamp = float(sample.timestamp)
                if timestamp in corrected:
                    sample.timestamp = corrected[timestamp]
        corrected_values = list(corrected.values())
        self._raw_batch.start_time = min(corrected_values)
        self._raw_batch.end_time = max(corrected_values)
        self._min_capture_time = self._raw_batch.start_time
        self._max_capture_time = self._raw_batch.end_time
        self._source_clock_repairs = repairs
        self._source_clock_removed_sec = removed
        self._add_issue(
            "source_clock_discontinuity",
            f"source span {source_span:.6f}s exceeds recording duration "
            f"{expected_duration:.6f}s; compressed {repairs} gaps totaling {removed:.6f}s",
        )
        logger.warning(
            "[COLLECTION_CLOCK_REPAIR] jumps=%d removed_sec=%.3f source_span=%.3f "
            "wall_duration=%.3f corrected_span=%.3f",
            repairs,
            removed,
            source_span,
            expected_duration,
            self._raw_batch.end_time - self._raw_batch.start_time,
        )

    def _image_skew_tolerance_sec(self) -> float:
        storage = self._collection.get("storage") or {}
        configured = storage.get("image_skew_tolerance_sec")
        if configured is None:
            return image_skew_tolerance_sec(float(self._logger._fps))
        tolerance = float(configured)
        if not np.isfinite(tolerance) or tolerance <= 0.0:
            raise ValueError(
                "collection.storage.image_skew_tolerance_sec must be a positive number"
            )
        return tolerance

    def _align_raw_records(self) -> None:
        self._records = []
        configured_camera_keys = tuple(self._schema.cameras.keys())
        raw_image_keys = {key for key, samples in self._raw_batch.images.items() if samples}
        self._active_camera_keys = tuple(
            key for key in configured_camera_keys if key in raw_image_keys
        )
        for camera_key in configured_camera_keys:
            if camera_key not in raw_image_keys:
                self._add_issue(
                    "missing_camera_stream",
                    f"configured camera {camera_key} has no raw image samples",
                )
        for camera_key in sorted(raw_image_keys - set(configured_camera_keys)):
            self._add_issue(
                "unexpected_image_stream",
                f"raw image stream {camera_key} is not configured",
            )

        # qpos is the common source of truth for both transport- and client-driven
        # collection. EEF streams from the execution endpoint are optional and are
        # deliberately excluded from the coverage window; the save worker derives
        # both EEF columns from the aligned qpos streams below.
        fields = _JOINT_FIELDS
        frames, report = align_collection_samples(
            self._raw_batch,
            robot=self._logger._robot,
            camera_keys=self._active_camera_keys,
            vector_fields=fields,
            fps=float(self._logger._fps),
            image_skew_sec=self._image_skew_tolerance_sec(),
        )
        self._alignment_report = report
        for issue in report.issues:
            self._add_issue(issue.code, issue.detail)
        if "eef" in self._schema.columns or "action_eef" in self._schema.columns:
            self._derive_eef(frames)
        for frame in frames:
            self._append_aligned_frame(frame)
        for code, detail in frozen_camera_issues(
            frames, self._logger._robot, self._active_camera_keys
        ):
            self._add_issue(code, detail)

    def _derive_eef(self, frames: list[Observation]) -> None:
        """Derive both EEF columns from aligned qpos in save-worker batches."""
        if not frames:
            return
        if any(frame.state_qpos is None or frame.action_qpos is None for frame in frames):
            raise ValueError("collection aligned frame is missing qpos")
        expected = 8 * len(self._schema.arms)
        robot_expected = 8 * len(self._logger._robot.arm_groups)
        if expected != robot_expected:
            raise ValueError(
                "collection schema/robot arm count mismatch: "
                f"schema={len(self._schema.arms)} robot={len(self._logger._robot.arm_groups)}"
            )
        solver = getattr(self, "_client_fk_solver", None)
        if solver is None:
            kwargs: dict[str, object] = {
                "dt": 1.0 / max(float(self._logger._fps), 1.0),
                "initial_qpos_groups": self._logger._robot.initial_qpos_by_group(),
            }
            reference_frame = getattr(self._logger, "_eef_reference_frame", None)
            supported_frames = getattr(self._logger._robot, "supported_reference_frames", ())
            if reference_frame and reference_frame in supported_frames:
                kwargs["reference_frame"] = reference_frame
            try:
                solver = self._logger._robot.build_kinematics(**kwargs)
            except TypeError:
                # Small test/dummy robots may expose only the required seed hook.
                solver = self._logger._robot.build_kinematics(
                    initial_qpos_groups=self._logger._robot.initial_qpos_by_group()
                )
            if solver is None:
                raise ValueError("collection requires a robot FK solver for EEF columns")
            self._client_fk_solver = solver
        state_qpos = np.asarray(
            [np.asarray(frame.state_qpos, dtype=np.float32) for frame in frames]
        )
        action_qpos = np.asarray(
            [np.asarray(frame.action_qpos, dtype=np.float32) for frame in frames]
        )

        def solve(qpos: np.ndarray) -> np.ndarray:
            # A fixed shape avoids a JAX compilation for every episode length.
            results = []
            for start in range(0, len(qpos), _FK_BATCH_SIZE):
                batch = qpos[start : start + _FK_BATCH_SIZE]
                count = len(batch)
                padded = np.pad(batch, ((0, _FK_BATCH_SIZE - count), (0, 0)), mode="edge")
                result = np.asarray(solver.fk_chunk(padded), dtype=np.float32)
                results.append(result.reshape(_FK_BATCH_SIZE, -1)[:count])
            return np.concatenate(results, axis=0)

        eef = solve(np.concatenate((state_qpos, action_qpos), axis=0))
        state_eef, action_eef = np.split(eef, [len(state_qpos)], axis=0)
        if state_eef.shape[1] < expected or action_eef.shape[1] < expected:
            raise ValueError(
                f"FK returned too few EEF values: expected at least {expected}, "
                f"got state={state_eef.shape}, action={action_eef.shape}"
            )
        if not np.all(np.isfinite(state_eef)):
            raise ValueError("collection FK produced non-finite state_eef")
        if not np.all(np.isfinite(action_eef)):
            raise ValueError("collection FK produced non-finite action_eef")
        for frame, state_value, action_value in zip(frames, state_eef, action_eef, strict=True):
            frame.state_eef = state_value[:expected].copy()
            frame.action_eef = action_value[:expected].copy()

    def expected_dim(self, field: str) -> int:
        """Expected vector length for a collection field (joints / eef).

        Raises ValueError for an unknown field name.
        """
        if field in _JOINT_FIELDS:
            return self._logger._robot.total_action_dim
        if field in _EEF_FIELDS:
            return 8 * len(self._schema.arms)
        raise ValueError(f"unknown collection field: {field}")

    def end_episode(self) -> SaveJob | None:
        """Pack raw episode snapshots into a background SaveJob.

        Returns:
            A SaveJob carrying frozen raw snapshots for the parent logger's
            save worker, or None when no samples were recorded.
        """
        started = time.perf_counter()
        with self._state_lock:
            raw_snapshots = list(self._raw_snapshots)
            max_capture_time = self._max_capture_time
        if self._sim_handle is not None:
            raise RuntimeError("SIM recording must be stopped or cancelled before save")
        sim_execution = self._sim_execution
        has_raw = bool(raw_snapshots) or sim_execution is not None
        if not has_raw:
            logger.warning(
                "collection episode produced 0 frames; nothing saved "
                "(no raw collection snapshots arrived)"
            )
            return None

        task = self._logger._task or ""
        dataset_dir = self._logger._collection_dataset_dir(
            task, self._logger._active_collection_dataset
        )
        episode_index = self._logger._next_collection_episode_index(
            dataset_dir, self._logger._episode_meta
        )
        task_index, task_to_index = self._logger._resolve_collection_task(dataset_dir, task)
        package_done = time.perf_counter()

        job = SaveJob(
            episode_index=episode_index,
            task=task,
            task_index=task_index,
            global_index=-1,
            steps=[],
            episode_meta=dict(self._logger._episode_meta),
            task_to_index=task_to_index,
            collection_payload=CollectionSavePayload(
                raw_snapshots=raw_snapshots,
                quality_issues=list(self._quality_issues),
                min_capture_time=self._min_capture_time,
                max_capture_time=max_capture_time,
                sim_execution=sim_execution,
            ),
            video_fps=float(self._logger._fps),
            dataset_dir=dataset_dir,
        )
        self._records = []
        self._quality_issues = []
        self._raw_batch = CollectionRawBatch()
        self._raw_snapshots = []
        self._alignment_report = None
        self._active_camera_keys = ()
        self._max_capture_time = None
        self._sim_execution = None
        logger.info(
            "collection end_episode queued raw=%s raw_snapshots=%d: package=%.1fms total=%.1fms",
            has_raw,
            len(raw_snapshots),
            (package_done - started) * 1000.0,
            (package_done - started) * 1000.0,
        )
        return job

    def prepare_save_job(self, job: SaveJob) -> None:
        """Prepare a queued collection SaveJob on the save worker thread."""
        if job.collection_payload is None:
            return
        payload = job.collection_payload
        preparer = CollectionEpisodeWriter(self._logger, self._collection)
        preparer._client_fk_solver = getattr(self, "_client_fk_solver", None)
        preparer._quality_issues = list(payload.quality_issues)
        preparer._raw_batch = CollectionRawBatch(start_time=payload.min_capture_time)
        preparer._min_capture_time = payload.min_capture_time
        preparer._max_capture_time = payload.max_capture_time
        preparer._image_shapes = dict(self._image_shapes)
        if payload.sim_execution is not None:
            preparer._sim_execution = payload.sim_execution
            try:
                preparer._build_sim_prepared_save_job(job)
            finally:
                self._client_fk_solver = getattr(preparer, "_client_fk_solver", None)
            self._image_shapes.update(preparer._image_shapes)
            return
        preparer._decode_raw_snapshots(payload.raw_snapshots)
        preparer._repair_source_clock_discontinuities(job.episode_meta.get("duration_seconds"))
        if preparer._raw_batch.end_time is None:
            preparer._raw_batch.end_time = payload.max_capture_time
        try:
            preparer._build_prepared_save_job(job)
        finally:
            self._client_fk_solver = getattr(preparer, "_client_fk_solver", None)
        self._image_shapes.update(preparer._image_shapes)

    def _build_prepared_save_job(self, job: SaveJob) -> None:
        started = time.perf_counter()
        self._align_raw_records()
        aligned = time.perf_counter()
        if not self._records:
            raise ValueError(self._alignment_failure_detail())
        if len(self._records) < self._schema.min_episode_frames:
            self._add_issue(
                "episode_too_short",
                f"episode has {len(self._records)} frames, expected at least "
                f"{self._schema.min_episode_frames}",
            )

        collection_fps = self._episode_average_fps()
        sim_state_rows, sim_state_raw_rows = self._sim_state_sidecars()
        videos = self._snapshot_videos()
        video_prepared = time.perf_counter()
        n_frames = len(self._records)

        if self._logger._save_video:
            for camera_key in self._active_camera_keys:
                video_key = self._schema.cameras[camera_key]
                got = len(videos.get(video_key, [])) if videos else 0
                if got != n_frames:
                    self._add_issue(
                        "frame_count_mismatch",
                        f"video {video_key} has {got} frames but data table has {n_frames} rows",
                    )

        columns: dict[str, Any] = {}
        for column, output_key in self._schema.columns.items():
            field = _COLUMN_TO_FIELD[column]
            columns[output_key] = [
                self._clean_vector(field, getattr(record, field), frame_index).tolist()
                for frame_index, record in enumerate(self._records)
            ]
        fps = float(self._logger._fps)
        dataset_dir = job.dataset_dir or self._logger._collection_dataset_dir(job.task)
        global_index = job.global_index
        columns.update(
            {
                "timestamp": [i / fps for i in range(n_frames)],
                "capture_time": [
                    float(record.timestamp if record.timestamp is not None else 0.0)
                    for record in self._records
                ],
                "frame_index": list(range(n_frames)),
                "episode_index": [job.episode_index] * n_frames,
                "index": list(range(global_index, global_index + n_frames)),
                "task_index": [job.task_index] * n_frames,
            }
        )

        row: dict[str, Any] = {
            "episode_index": job.episode_index,
            "tasks": [job.task],
            "length": n_frames,
            "global_index_start": global_index,
            "quality": "red" if self._quality_issues else "green",
            "quality_issues": [dataclasses.asdict(issue) for issue in self._quality_issues],
            "video_keys": sorted(videos or {}),
            "total_videos": len(videos or {}),
        }
        if collection_fps is not None:
            row["collection_fps"] = collection_fps
        if self._alignment_report is not None:
            row.update(
                {
                    "alignment_fps": fps,
                    "alignment_grid_start": self._alignment_report.grid_start,
                    "alignment_grid_end": self._alignment_report.grid_end,
                    "alignment_image_skew_tolerance_sec": self._image_skew_tolerance_sec(),
                    "alignment_image_max_skew_sec": self._alignment_report.image_max_skew,
                    "alignment_image_stream_stats": (self._alignment_report.image_stream_stats),
                }
            )
        if self._source_clock_repairs:
            row.update(
                {
                    "alignment_source_clock_repairs": self._source_clock_repairs,
                    "alignment_source_clock_removed_sec": round(self._source_clock_removed_sec, 6),
                }
            )
        if job.episode_meta:
            row.update(job.episode_meta)
        columns_packed = time.perf_counter()

        job.global_index = global_index
        job.collection_columns = columns
        job.collection_episode_row = row
        job.videos = videos
        job.video_fps = fps
        job.sim_state_rows = sim_state_rows
        job.sim_state_raw_rows = sim_state_raw_rows
        job.dataset_dir = dataset_dir
        job.collection_payload = None
        logger.info(
            "collection save worker prepared %d frames: align=%.1fms video=%.1fms "
            "columns=%.1fms total=%.1fms",
            n_frames,
            (aligned - started) * 1000.0,
            (video_prepared - aligned) * 1000.0,
            (columns_packed - video_prepared) * 1000.0,
            (columns_packed - started) * 1000.0,
        )

    def _build_sim_prepared_save_job(self, job: SaveJob) -> None:
        """Build direct rows from SIM control steps without alignment or sidecars."""
        if self._sim_execution is None:
            raise ValueError("SIM save job is missing execution data")
        started = time.perf_counter()
        self._records = [
            Observation(
                timestamp=frame.sim_time,
                images={},
                state_qpos=frame.state_qpos,
                action_qpos=frame.action_qpos,
            )
            for frame in self._sim_execution.iter_frames(self.expected_dim("state_qpos"))
        ]
        if not self._records:
            raise ValueError("SIM execution contains no control steps")
        for camera_key in self._schema.cameras:
            self._add_issue(
                "missing_camera_stream",
                f"SIM execution has no camera stream for configured camera {camera_key}",
            )
        if "eef" in self._schema.columns or "action_eef" in self._schema.columns:
            self._derive_eef(self._records)
        if len(self._records) < self._schema.min_episode_frames:
            self._add_issue(
                "episode_too_short",
                f"episode has {len(self._records)} frames, expected at least "
                f"{self._schema.min_episode_frames}",
            )

        n_frames = len(self._records)
        columns: dict[str, Any] = {}
        for column, output_key in self._schema.columns.items():
            field = _COLUMN_TO_FIELD[column]
            columns[output_key] = [
                self._clean_vector(field, getattr(record, field), frame_index).tolist()
                for frame_index, record in enumerate(self._records)
            ]
        fps = 1.0 / self._sim_execution.control_dt
        dataset_dir = (job.dataset_dir or self._logger._collection_dataset_dir(job.task)).resolve()
        try:
            execution_path = self._sim_execution.path.resolve().relative_to(dataset_dir)
        except ValueError as error:
            raise ValueError("SIM execution path is outside its collection dataset") from error
        global_index = job.global_index
        columns.update(
            {
                "timestamp": [i / fps for i in range(n_frames)],
                "capture_time": [float(record.timestamp or 0.0) for record in self._records],
                "frame_index": list(range(n_frames)),
                "episode_index": [job.episode_index] * n_frames,
                "index": list(range(global_index, global_index + n_frames)),
                "task_index": [job.task_index] * n_frames,
            }
        )
        row: dict[str, Any] = {
            "episode_index": job.episode_index,
            "tasks": [job.task],
            "length": n_frames,
            "global_index_start": global_index,
            "quality": "red" if self._quality_issues else "green",
            "quality_issues": [dataclasses.asdict(issue) for issue in self._quality_issues],
            "video_keys": [],
            "total_videos": 0,
            "collection_fps": fps,
            "sim_execution_path": execution_path.as_posix(),
            "sim_execution_schema_version": self._sim_execution.schema_version,
            "sim_metadata": dict(self._sim_execution.sim_metadata),
        }
        if job.episode_meta:
            row.update(job.episode_meta)
            row["sim_execution_path"] = execution_path.as_posix()
            row["sim_execution_schema_version"] = self._sim_execution.schema_version
            row["sim_metadata"] = dict(self._sim_execution.sim_metadata)

        job.global_index = global_index
        job.collection_columns = columns
        job.collection_episode_row = row
        job.videos = {}
        job.video_fps = fps
        job.sim_state_rows = None
        job.sim_state_raw_rows = None
        job.dataset_dir = dataset_dir
        job.collection_payload = None
        logger.info(
            "SIM collection save worker prepared %d direct frames in %.1fms",
            n_frames,
            (time.perf_counter() - started) * 1000.0,
        )

    def _alignment_failure_detail(self) -> str:
        issues = []
        if self._alignment_report is not None:
            issues = [f"{issue.code}: {issue.detail}" for issue in self._alignment_report.issues]
        issue_text = "; ".join(issues) if issues else "none"
        return (
            "collection episode produced 0 frames; "
            f"alignment_issues={issue_text}; raw_streams={self._raw_stream_summary()}"
        )

    def _raw_stream_summary(self) -> str:
        parts = []
        for family, streams in (
            ("images", self._raw_batch.images),
            ("vectors", self._raw_batch.vectors),
        ):
            stream_parts = []
            for key in sorted(streams):
                samples = streams[key]
                if samples:
                    stream_parts.append(
                        f"{key}:{len(samples)}[{samples[0].timestamp:.6f},"
                        f"{samples[-1].timestamp:.6f}]"
                    )
                else:
                    stream_parts.append(f"{key}:0")
            parts.append(f"{family}=" + (",".join(stream_parts) if stream_parts else "none"))
        if self._raw_batch.sim_states:
            parts.append(
                "sim_states="
                f"{len(self._raw_batch.sim_states)}["
                f"{self._raw_batch.sim_states[0].timestamp:.6f},"
                f"{self._raw_batch.sim_states[-1].timestamp:.6f}]"
            )
        return " ".join(parts)

    def _sim_state_sidecars(
        self,
    ) -> tuple[list[dict[str, Any]] | None, list[dict[str, Any]] | None]:
        """Build raw and fixed-grid simulator trace rows for one saved episode."""
        samples = sorted(self._raw_batch.sim_states, key=lambda sample: sample.timestamp)
        if not samples:
            return None, None
        raw_rows = []
        for sample in samples:
            row = {"source_timestamp": float(sample.timestamp)}
            row.update(sample.value)
            raw_rows.append(row)

        sample_times = [float(sample.timestamp) for sample in samples]
        aligned_rows = []
        for frame_index, frame in enumerate(self._records):
            if frame.timestamp is None:
                raise ValueError("Cannot align a SIM state to a frame without a timestamp")
            timestamp = float(frame.timestamp)
            index = bisect.bisect_left(sample_times, timestamp)
            if index == 0:
                selected = 0
            elif index == len(samples):
                selected = len(samples) - 1
            elif timestamp - sample_times[index - 1] <= sample_times[index] - timestamp:
                selected = index - 1
            else:
                selected = index
            row = {
                "frame_index": frame_index,
                "timestamp": frame_index / float(self._logger._fps),
                "frame_timestamp": timestamp,
                "source_timestamp": sample_times[selected],
                "alignment_offset_s": sample_times[selected] - timestamp,
            }
            row.update(
                {
                    key: value
                    for key, value in samples[selected].value.items()
                    if key != "wire_timestamp"
                }
            )
            aligned_rows.append(row)
        return aligned_rows, raw_rows

    def cancel_episode(self) -> None:
        """Discard the in-flight episode and drop all raw snapshot buffers."""
        try:
            self.cancel_sim_recording()
        finally:
            self._records = []
            self._quality_issues = []
            self._raw_batch = CollectionRawBatch()
            self._raw_snapshots = []
            self._alignment_report = None
            self._active_camera_keys = ()
            self._max_capture_time = None
            self._sim_execution = None

    def finalize(self, dataset_dir: Path | None = None) -> None:
        if dataset_dir is None:
            return
        with dataset_lock(dataset_dir).acquire():
            self._write_info_json(dataset_dir)
            self._write_stats_json(dataset_dir)

    def _check_timestamp(self, timestamp: float, frame_index: int) -> None:
        if frame_index == 0:
            return
        previous = self._records[frame_index - 1].timestamp
        assert previous is not None
        dt = timestamp - previous
        if dt <= 0.0:
            self._add_issue(
                "non_monotonic_timestamp",
                f"frame {frame_index} timestamp {timestamp} follows {previous}",
            )
            return

    def _episode_average_fps(self) -> float | None:
        if len(self._records) < 2:
            return None
        last = self._records[-1].timestamp
        first = self._records[0].timestamp
        assert last is not None and first is not None
        duration = last - first
        if duration <= 0.0:
            return None
        return (len(self._records) - 1) / duration

    def _save_size(self) -> tuple[int, int] | None:
        """Configured (height, width) for saved frames, or None to keep native size."""
        h = self._logger._save_image_height
        w = self._logger._save_image_width
        if h is None or w is None:
            return None
        return int(h), int(w)

    def _snapshot_videos(self) -> dict[str, list[np.ndarray]] | None:
        if not self._logger._save_video:
            return None
        size = self._save_size()
        videos: dict[str, list[np.ndarray]] = {}
        for camera_key, video_key in self._schema.cameras.items():
            frames = []
            for record in self._records:
                image = record.images.get(camera_key)
                if image is None:
                    continue
                arr = np.asarray(image)
                if not _is_hwc3(arr):
                    continue
                rgb = _to_rgb_uint8(arr, self._logger._convert_bgr_to_rgb)
                if size is not None and rgb.shape[:2] != size:
                    rgb = resize_direct(rgb, size[0], size[1])
                frames.append(rgb)
            if frames:
                videos[video_key] = frames
        # Keep an image-enabled episode with no valid images distinguishable from
        # save_video=False while still preventing empty video files or columns.
        return videos

    def _check_images(self, record: Observation, frame_index: int) -> None:
        size = self._save_size()
        for camera_key in self._active_camera_keys:
            video_key = self._schema.cameras[camera_key]
            image = record.images.get(camera_key)
            if image is None:
                self._add_issue(
                    "missing_camera",
                    f"frame {frame_index} missing configured camera {camera_key}",
                )
                continue
            arr = np.asarray(image)
            if not _is_hwc3(arr):
                self._add_issue(
                    "invalid_image_shape",
                    f"frame {frame_index} camera {camera_key} has shape {list(arr.shape)}",
                )
                continue
            if video_key not in self._image_shapes:
                self._image_shapes[video_key] = (
                    size if size is not None else (arr.shape[0], arr.shape[1])
                )

    def _clean_vector(self, field: str, value: np.ndarray | None, frame_index: int) -> np.ndarray:
        dim = self.expected_dim(field)
        if value is None:
            self._add_issue(
                "missing_configured_column",
                f"frame {frame_index} missing configured field {field}",
            )
            return np.zeros(dim, dtype=np.float32)

        arr = np.asarray(value, dtype=np.float32)
        original_shape = tuple(arr.shape)
        if arr.shape != (dim,):
            self._add_issue(
                "invalid_vector_dim",
                f"frame {frame_index} field {field} has shape {list(original_shape)}, "
                f"expected [{dim}]",
            )
            return np.zeros(dim, dtype=np.float32)
        if not np.all(np.isfinite(arr)):
            self._add_issue(
                "non_finite_value",
                f"frame {frame_index} field {field} contains non-finite values",
            )
            arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        return arr.astype(np.float32, copy=True)

    def _episode_video_keys(self, row: dict[str, Any], dataset_dir: Path) -> tuple[str, ...]:
        """Return actual video files represented by one episode metadata row."""
        keys = row.get("video_keys")
        if keys is not None:
            return tuple(sorted(str(key) for key in keys))
        episode_index = row.get("episode_index")
        if episode_index is None or not self._logger._save_video:
            return ()
        return tuple(
            video_key
            for video_key in self._schema.cameras.values()
            if LeRobotDatasetIO(dataset_dir)
            .episode_path(int(episode_index), "video_path", video_key)
            .exists()
        )

    def ensure_collection_started_at(self, dataset_dir: Path, started_at: str) -> None:
        info_path = self._logger._meta_path("info.json", dataset_dir)
        if self._existing_collection_started_at(info_path):
            return
        # First recording into the dataset: write it once, exclusive of the other
        # stations, so a concurrent episode save cannot revert it with its rollback.
        with dataset_lock(dataset_dir).acquire():
            if self._existing_collection_started_at(info_path):
                return
            episodes = _read_jsonl(self._logger._meta_path("episodes.jsonl", dataset_dir))
            if episodes:
                logger.warning(
                    "Collection dataset %s predates collection_started_at metadata; "
                    "leaving it unset until explicitly backfilled",
                    dataset_dir,
                )
                return
            info_path.parent.mkdir(parents=True, exist_ok=True)
            self._write_info_json(dataset_dir, collection_started_at=started_at)

    def _write_info_json(
        self,
        dataset_dir: Path,
        *,
        collection_started_at: str = "",
    ) -> None:
        episodes = _read_jsonl(self._logger._meta_path("episodes.jsonl", dataset_dir))
        total_frames = sum(int(e.get("length", 0)) for e in episodes)
        video_keys: set[str] = set()
        total_videos = 0
        for episode in episodes:
            episode_keys = self._episode_video_keys(episode, dataset_dir)
            video_keys.update(episode_keys)
            total_videos += len(episode_keys)
        # SIM timestamps use the recorded control clock; real capture uses the
        # configured alignment clock, not its measured jittery average.
        fps = float(self._logger._fps)
        sim_rates = {
            float(episode["collection_fps"])
            for episode in episodes
            if "sim_execution_path" in episode
        }
        if len(sim_rates) > 1:
            raise ValueError("SIM episodes in one dataset must share the same control FPS")
        if sim_rates:
            fps = sim_rates.pop()
        total_tasks = len(self._logger._load_existing_tasks(dataset_dir))
        info = build_info(
            robot_type=self._schema.robot_type or self._logger._robot.name,
            episode_indices=[int(episode["episode_index"]) for episode in episodes],
            total_frames=total_frames,
            total_tasks=total_tasks,
            total_videos=total_videos,
            fps=fps,
            features=self._build_features(fps, video_keys),
            layout=LeRobotDatasetIO(dataset_dir).storage_layout(),
        )
        info_path = self._logger._meta_path("info.json", dataset_dir)
        started_at = (
            self._existing_collection_started_at(info_path) or collection_started_at.strip()
        )
        if started_at:
            info["collection_started_at"] = started_at
        _write_json_atomic(info_path, info)

    @staticmethod
    def _existing_collection_started_at(info_path: Path) -> str:
        try:
            existing_info = json.loads(info_path.read_text())
        except (OSError, ValueError):
            existing_info = {}
        existing_value = existing_info.get("collection_started_at")
        if isinstance(existing_value, str) and existing_value.strip():
            return existing_value.strip()
        return ""

    def _build_features(self, fps: float, video_keys: Iterable[str] = ()) -> dict[str, Any]:
        features: dict[str, Any] = {}
        if self._logger._save_video:
            for video_key in sorted(set(video_keys)):
                h, w = self._image_shapes.get(video_key, (480, 640))
                features[video_key] = {
                    "dtype": "video",
                    "shape": [h, w, 3],
                    "names": ["height", "width", "channels"],
                    "info": {
                        "video.height": h,
                        "video.width": w,
                        "video.codec": "h264",
                        "video.pix_fmt": "yuv420p",
                        "video.is_depth_map": False,
                        "video.fps": fps,
                        "video.channels": 3,
                        "has_audio": False,
                    },
                }
        for column, output_key in self._schema.columns.items():
            field = _COLUMN_TO_FIELD[column]
            features[output_key] = {
                "dtype": "float32",
                "shape": [self.expected_dim(field)],
                "names": self._feature_names(field),
            }
        for col in ("timestamp", "capture_time"):
            features[col] = {"dtype": "float32", "shape": [1], "names": None}
        for col in ("frame_index", "episode_index", "index", "task_index"):
            features[col] = {"dtype": "int64", "shape": [1], "names": None}
        return features

    def _write_stats_json(self, dataset_dir: Path) -> None:
        cached_stats = self._stats_from_episode_stats(dataset_dir)
        if cached_stats is not None:
            with self._logger._meta_path("stats.json", dataset_dir).open("w") as f:
                json.dump(cached_stats, f, indent=2)
            return

        accumulators = {
            output_key: _StatAccumulator() for output_key in self._schema.columns.values()
        }
        for episode in _read_jsonl(self._logger._meta_path("episodes.jsonl", dataset_dir)):
            ep_path = self._logger._parquet_path(int(episode["episode_index"]), dataset_dir)
            if not ep_path.is_file():
                continue
            table = pq.read_table(str(ep_path))
            for output_key, accumulator in accumulators.items():
                if output_key in table.column_names:
                    accumulator.update(
                        np.array(table.column(output_key).to_pylist(), dtype=np.float64)
                    )

        stats: dict[str, Any] = {}
        for output_key, accumulator in accumulators.items():
            if accumulator.count:
                stats[output_key] = accumulator.result()
        with self._logger._meta_path("stats.json", dataset_dir).open("w") as f:
            json.dump(stats, f, indent=2)

    def _stats_from_episode_stats(self, dataset_dir: Path) -> dict[str, Any] | None:
        episodes = _read_jsonl(self._logger._meta_path("episodes.jsonl", dataset_dir))
        stats_rows = _read_jsonl(self._logger._meta_path("episodes_stats.jsonl", dataset_dir))
        if not episodes or not stats_rows:
            return None

        stats_by_episode = {int(row["episode_index"]): row.get("stats", {}) for row in stats_rows}
        episode_indices = {int(row["episode_index"]) for row in episodes}
        if set(stats_by_episode) != episode_indices:
            return None

        stats: dict[str, Any] = {}
        for output_key in self._schema.columns.values():
            combined = self._combine_episode_stats(
                stats_by_episode[int(row["episode_index"])].get(output_key) for row in episodes
            )
            if combined is None:
                return None
            stats[output_key] = combined
        return stats

    def _combine_episode_stats(
        self, rows: Iterable[dict[str, Any] | None]
    ) -> dict[str, list[float]] | None:
        count = 0
        min_value: np.ndarray | None = None
        max_value: np.ndarray | None = None
        total: np.ndarray | None = None
        total_squares: np.ndarray | None = None
        for row in rows:
            if row is None:
                return None
            n = int(row["count"][0])
            mean = np.asarray(row["mean"], dtype=np.float64)
            std = np.asarray(row["std"], dtype=np.float64)
            row_min = np.asarray(row["min"], dtype=np.float64)
            row_max = np.asarray(row["max"], dtype=np.float64)
            row_total = mean * n
            row_total_squares = (std * std + mean * mean) * n
            if min_value is None:
                min_value = row_min
                max_value = row_max
                total = row_total
                total_squares = row_total_squares
            else:
                min_value = np.minimum(min_value, row_min)
                assert max_value is not None and total is not None and total_squares is not None
                max_value = np.maximum(max_value, row_max)
                total = total + row_total
                total_squares = total_squares + row_total_squares
            count += n

        if count == 0 or min_value is None:
            return None
        assert max_value is not None and total is not None and total_squares is not None
        mean = total / count
        std = np.sqrt(np.maximum(total_squares / count - mean * mean, 0.0))
        return {
            "min": min_value.tolist(),
            "max": max_value.tolist(),
            "mean": mean.tolist(),
            "std": std.tolist(),
        }

    def _feature_names(self, field: str) -> list[str] | None:
        if field in _JOINT_FIELDS:
            return self._joint_names()
        if field in _EEF_FIELDS:
            return self._eef_names()
        return None

    def _joint_names(self) -> list[str]:
        names: list[str] = []
        for group in self._logger._robot.actuator_groups:
            prefix = (
                self._schema.arms[group.name] if group.name in self._schema.arms else group.name
            )
            joint_index = 0
            for i in range(group.dof):
                if group.gripper_index == i:
                    names.append(f"{prefix}.gripper")
                else:
                    names.append(f"{prefix}.j{joint_index}")
                    joint_index += 1
        return names

    def _eef_names(self) -> list[str]:
        suffixes = ("x", "y", "z", "qw", "qx", "qy", "qz", "gripper")
        names: list[str] = []
        for group in self._logger._robot.actuator_groups:
            if group.name in self._schema.arms:
                prefix = self._schema.arms[group.name]
                names.extend(f"{prefix}.{suffix}" for suffix in suffixes)
        return names

    def _add_issue(self, code: str, detail: str) -> None:
        self._quality_issues.append(QualityIssue(severity="red", code=code, detail=detail))
