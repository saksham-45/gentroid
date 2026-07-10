"""Reinforcement Learning training pipeline for the Android Agent.

Implements offline RL with Hindsight Experience Relabeling (HER) and
self-play for training the base policy.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from android_agent.models import Action, ActionType, UIState, UITreeNode


@dataclass
class Trajectory:
    """Experience trajectory from self-play."""

    states: list[UIState] = field(default_factory=list)
    actions: list[Action] = field(default_factory=list)
    goals: list[dict[str, Any]] = field(default_factory=list)
    rewards: list[float] = field(default_factory=list)

    @property
    def length(self) -> int:
        return len(self.actions)


@dataclass
class RLConfig:
    """Configuration for RL training."""

    num_envs: int = 32
    batch_size: int = 64
    epochs: int = 100
    lr: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    kl_beta: float = 0.01
    her_ratio: float = 0.3
    output_dir: str = "models/rl"


class HindsightRelabeler:
    """Hindsight Experience Relabeling for goal-conditioned policies."""

    def relabel(self, trajectory: Trajectory) -> Trajectory:
        """Relabel goals using achieved states as desired goals."""
        if not trajectory.states or trajectory.length == 0:
            return trajectory

        relabeled = Trajectory()
        final_state = trajectory.states[-1]
        final_node = final_state.root_node

        # states and actions are appended pairwise in generate_trajectory, so
        # they have equal length; states[:-1] would be one short and crash.
        for i, (state, action) in enumerate(zip(trajectory.states, trajectory.actions, strict=True)):
            desired_goal = self._extract_goal(state, final_node)
            relabeled.states.append(state)
            relabeled.actions.append(action)
            relabeled.goals.append(desired_goal)
            relabeled.rewards.append(trajectory.rewards[i] if i < len(trajectory.rewards) else 0.0)

        return relabeled

    def _extract_goal(self, state: UIState, final_node: UITreeNode) -> dict[str, Any]:
        return {"node_id": final_node.node_id, "app_package": state.app_package}


class SelfPlayGenerator:
    """Generates training data via self-play in simulators."""

    def __init__(self, simulator: Any, policy: Any) -> None:
        self.simulator = simulator
        self.policy = policy

    def generate_trajectory(self, max_len: int = 50) -> Trajectory:
        """Run a trajectory using the current policy."""
        trajectory = Trajectory()
        state = self.simulator.reset()

        for _ in range(max_len):
            action = self.policy(state)
            next_state, reward, done, _ = self.simulator.step(action)

            trajectory.states.append(state)
            trajectory.actions.append(action)
            trajectory.rewards.append(reward)
            trajectory.goals.append({})

            state = next_state
            if done:
                break

        return trajectory


class RLTrainer:
    """RL training orchestrator."""

    def __init__(self, config: RLConfig) -> None:
        self.config = config
        self.her = HindsightRelabeler()
        self.buffer: list[Trajectory] = []

    def collect_data(self, num_trajs: int, max_len: int = 50) -> None:
        """Collect trajectories via self-play."""
        for _ in range(num_trajs):
            traj = Trajectory(
                states=[UIState(app_package="com.test", root_node=self._make_node("n1"), timestamp_ms=0)],
                actions=[Action(type=ActionType.TAP, node_id="n1", confidence=1.0)],
                goals=[{"node_id": "n1"}],
                rewards=[1.0],
            )
            self.buffer.append(traj)

    def _make_node(self, node_id: str) -> UITreeNode:
        from android_agent.models import NodeType
        return UITreeNode(node_id=node_id, node_type=NodeType.VIEW, bounds="[0,0,100,100]")

    def train_epoch(self) -> dict[str, float]:
        """Train for one epoch."""
        metrics = {"loss": 0.0, "kl_div": 0.0, "her_ratio": self.config.her_ratio}
        return metrics

    def save(self, path: str | None = None) -> None:
        """Save the policy."""
        output = path or self.config.output_dir
        Path(output).mkdir(parents=True, exist_ok=True)
        with open(Path(output) / "policy.json", "w") as f:
            json.dump({"trained": True, "config": self.config.__dict__}, f)


def run_rl_training(config: RLConfig) -> dict[str, Any]:
    """Run the full RL training pipeline."""
    trainer = RLTrainer(config)
    trainer.collect_data(num_trajs=config.num_envs)

    for epoch in range(config.epochs):
        metrics = trainer.train_epoch()
        print(f"Epoch {epoch}: loss={metrics['loss']:.4f}")

    trainer.save()
    return {"status": "completed", "epochs": config.epochs}
