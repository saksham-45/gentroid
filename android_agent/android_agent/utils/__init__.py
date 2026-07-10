"""Shared utilities: trace logging for later distillation/BC training."""

from __future__ import annotations

import os
from pathlib import Path

from android_agent.models import ActionTrace


class TraceLogger:
    """Append-only JSONL log of execution traces.

    Every agent run — success or failure — is a (command, goal, actions,
    outcome) tuple. These are exactly the state-action pairs the BC trainer
    consumes later, so logging is the bridge from LLM-in-the-loop to a
    distilled small model.
    """

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, trace: ActionTrace) -> None:
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(trace.model_dump_json() + "\n")
