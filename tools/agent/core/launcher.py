"""Run and record a JSON-lines external harness."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

from tools.agent.core.trajectory import RunLog


def launch(
    command: list[str],
    env: dict[str, str],
    workspace: Path,
    journal: RunLog,
    consume: Callable[[dict, RunLog], None],
) -> int:
    with subprocess.Popen(
        command,
        cwd=workspace,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        start_new_session=True,
    ) as process:
        assert process.stdout is not None
        try:
            for line in process.stdout:
                try:
                    event = json.loads(line)
                except ValueError:
                    event = None
                if isinstance(event, dict):
                    journal.event("harness", payload=event)
                    consume(event, journal)
                else:
                    journal.event("console", text=line.rstrip())
                    print(journal.redact(line.rstrip()), file=sys.stderr, flush=True)
        except BaseException:
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                    process.wait(timeout=3)
                except ProcessLookupError:
                    pass
                except subprocess.TimeoutExpired:
                    process.kill()
            raise
        return process.wait()
