"""A tiny JSON file the guide process writes and the hub reads (state, step, what it just said)."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

ACTIVE = frozenset({"starting", "looking", "pointing"})


class StatusFile:
    def __init__(self, path: Path | str, task: str = "") -> None:
        self.path = Path(path)
        self.task = task
        self.started = time.time()

    def __call__(self, state: str, step: int = 0, say: str = "", message: str = "") -> None:
        self.write(state, step, say, message)

    def write(self, state: str, step: int = 0, say: str = "", message: str = "") -> None:
        data = {"state": state, "step": step, "say": say, "message": message, "task": self.task,
                "pid": os.getpid(), "started": self.started, "updated": time.time()}
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data), encoding="utf-8")
            os.replace(tmp, self.path)
        except OSError:
            pass   # status is a convenience; the guide must keep going


def read(path: Path | str) -> dict | None:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
