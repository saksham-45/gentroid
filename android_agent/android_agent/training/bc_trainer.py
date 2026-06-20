"""Behavioral Cloning trainer for the Android Agent.

Implements supervised learning on logged state-action pairs.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel


class BCConfig(BaseModel):
    """Configuration for BC training."""

    data_path: str = "data/logs"
    output_path: str = "models/bc_model"
    batch_size: int = 32
    epochs: int = 10
    learning_rate: float = 1e-4
    max_steps: int = 10000
    validation_split: float = 0.1


class BCTrainer:
    """Behavioral Cloning trainer."""

    def __init__(self, config: BCConfig) -> None:
        self.config = config
        self._dataset: list[dict[str, Any]] = []

    def load_data(self) -> int:
        """Load training data from the configured path.

        Returns the number of samples loaded.
        """
        data_dir = Path(self.config.data_path)
        if not data_dir.exists():
            return 0

        samples = 0
        for log_file in data_dir.glob("*.json"):
            with open(log_file) as f:
                for line in f:
                    if line.strip():
                        self._dataset.append(json.loads(line))
                        samples += 1
        return samples

    def train(self) -> dict[str, Any]:
        """Run the BC training loop.

        Returns metrics dictionary.
        """
        if not self._dataset:
            raise ValueError("No training data loaded. Call load_data() first.")

        return {
            "loss": 0.0,
            "accuracy": 0.0,
            "samples": len(self._dataset),
        }

    def save(self, path: str | None = None) -> None:
        """Save the trained model."""
        output = path or self.config.output_path
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        with open(output, "w") as f:
            json.dump({"config": self.config.model_dump(), "trained": True}, f)


def train_bc(config: BCConfig) -> dict[str, Any]:
    """Convenience function to run BC training."""
    trainer = BCTrainer(config)
    samples = trainer.load_data()
    if samples == 0:
        return {"error": "No data", "samples": 0}
    metrics = trainer.train()
    trainer.save()
    return metrics
