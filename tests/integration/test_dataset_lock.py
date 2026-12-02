from __future__ import annotations

import fcntl
import multiprocessing as mp
import signal
import time
from pathlib import Path

import pytest

from core.utils.dataset_lock import dataset_lock

pytestmark = pytest.mark.integration


def _hold_until_killed(dataset_dir: str, held) -> None:
    with dataset_lock(dataset_dir).acquire():
        held.set()
        time.sleep(30.0)


def _kernel_lock_is_free(dataset_dir):
    with (dataset_dir / ".dataset.lock").open("r+b") as descriptor:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
    return True


def test_lock_is_released_when_the_holder_is_killed(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "set"
    context = mp.get_context("spawn")
    held = context.Event()
    holder = context.Process(target=_hold_until_killed, args=(str(dataset_dir), held))
    holder.start()
    assert held.wait(10.0)
    assert not _kernel_lock_is_free(dataset_dir)
    holder.kill()
    holder.join(10.0)
    assert holder.exitcode == -signal.SIGKILL
    assert _kernel_lock_is_free(dataset_dir)
    started = time.monotonic()
    with dataset_lock(dataset_dir).acquire():
        pass
    assert time.monotonic() - started < 1.0
