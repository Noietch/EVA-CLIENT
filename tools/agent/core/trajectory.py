"""Persist one agent run with provider-native events and a robot trajectory."""

from __future__ import annotations

import base64
import json
from datetime import UTC, datetime
from pathlib import Path
from tempfile import mkdtemp
from typing import Any


class RunLog:
    def __init__(self, root: Path, harness: str, model: str, prompt: str, *secrets: str):
        folder = root / harness
        folder.mkdir(parents=True, exist_ok=True)
        self.directory = Path(mkdtemp(prefix=f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}-", dir=folder))
        self._secrets = sorted({secret for secret in secrets if secret}, key=len, reverse=True)
        self._stream = (self.directory / "events.jsonl").open("w", encoding="utf-8", buffering=1)
        self._run: dict[str, Any] = {
            "harness": harness,
            "model": model,
            "task": prompt,
            "started_at": datetime.now(UTC).isoformat(),
            "status": "running",
        }
        self._steps: list[dict] = []
        self._usage: list[dict] = []
        self._write("run.json", self._run)

    def redact(self, text: str) -> str:
        for secret in self._secrets:
            text = text.replace(secret, "[redacted]")
        return text

    def _clean(self, value: Any) -> Any:
        if isinstance(value, str):
            return self.redact(value)
        if isinstance(value, dict):
            return {self.redact(key): self._clean(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [self._clean(item) for item in value]
        return value

    def _json(self, value: Any, *, indent: int | None = None) -> str:
        return json.dumps(self._clean(value), ensure_ascii=False, indent=indent)

    def _write(self, filename: str, data: dict) -> None:
        (self.directory / filename).write_text(self._json(data, indent=2) + "\n", encoding="utf-8")

    def event(self, event: str, *, step: bool = False, **data: Any) -> None:
        row = {"time": datetime.now(UTC).isoformat(), "event": event, **data}
        self._stream.write(self._json(row) + "\n")
        if step:
            self._steps.append(row)

    def usage(self, report: dict) -> None:
        self._usage.append(report)
        self.event("usage", report=report)

    def observation_image(self, turn: int, index: int, encoded: str) -> str:
        relative = Path("observations") / f"{turn:03d}-{index:02d}.jpg"
        destination = self.directory / relative
        destination.parent.mkdir(exist_ok=True)
        destination.write_bytes(base64.b64decode(encoded, validate=True))
        return relative.as_posix()

    def finish(self, exit_code: int) -> None:
        self._run.update(
            finished_at=datetime.now(UTC).isoformat(),
            exit_code=exit_code,
            status={0: "completed", 130: "interrupted"}.get(exit_code, "failed"),
        )
        self.event("run_finished", status=self._run["status"], exit_code=exit_code)
        self._stream.close()
        self._write("run.json", self._run)
        self._write("trajectory.json", {"run": self._run, "steps": self._steps})
        self._write("usage.json", {"reports": self._usage})
