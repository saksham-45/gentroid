"""Android simulator interface for training and testing.

Provides abstraction over AndroidEnv, Redroid, and other Android simulators.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from android_agent.models import UIState


class AndroidSimulator(ABC):
    """Abstract base class for Android device simulators."""

    @abstractmethod
    def reset(self) -> UIState:
        """Reset the simulator to an initial state and return it."""
        ...

    @abstractmethod
    def step(self, action: Any) -> tuple[UIState, float, bool, dict[str, Any]]:
        """Execute an action and return (next_state, reward, done, info)."""
        ...

    @abstractmethod
    def get_state(self) -> UIState:
        """Return the current UI state."""
        ...

    @abstractmethod
    def close(self) -> None:
        """Clean up simulator resources."""
        ...


class RedroidSimulator(AndroidSimulator):
    """Redroid-based simulator implementation."""

    def __init__(self, instance_id: str = "redroid-local", port: int = 5555) -> None:
        self.instance_id = instance_id
        self.port = port
        self._connected = False

    def reset(self) -> UIState:
        return UIState(app_package="com.example", root_node=self._make_root_node(), timestamp_ms=0)

    def _make_root_node(self) -> Any:
        from android_agent.models import NodeType, UITreeNode
        return UITreeNode(node_id="root", node_type=NodeType.VIEW, text="Home", bounds="[0,0,1080,2340]")

    def get_state(self) -> UIState:
        return self.reset()

    def step(self, action: Any) -> tuple[UIState, float, bool, dict[str, Any]]:
        return self.get_state(), 0.0, False, {}

    def close(self) -> None:
        self._connected = False


class AndroidEnvSimulator(AndroidSimulator):
    """DeepMind AndroidEnv-based simulator."""

    def __init__(self, env_name: str = "androidenv") -> None:
        self.env_name = env_name
        self._env = None

    def reset(self) -> UIState:
        return UIState(app_package="com.example", root_node=self._make_root_node(), timestamp_ms=0)

    def _make_root_node(self) -> Any:
        from android_agent.models import NodeType, UITreeNode
        return UITreeNode(node_id="root", node_type=NodeType.VIEW, text="Home", bounds="[0,0,1080,2340]")

    def get_state(self) -> UIState:
        return self.reset()

    def step(self, action: Any) -> tuple[UIState, float, bool, dict[str, Any]]:
        return self.get_state(), 0.0, False, {}

    def close(self) -> None:
        if self._env:
            self._env.close()


def create_simulator(kind: str = "redroid", **kwargs: Any) -> AndroidSimulator:
    """Factory function to create a simulator instance."""
    if kind == "redroid":
        return RedroidSimulator(**kwargs)
    elif kind == "androidenv":
        return AndroidEnvSimulator(**kwargs)
    else:
        raise ValueError(f"Unknown simulator kind: {kind}")
