"""Abstract device driver interface."""

from __future__ import annotations

from abc import ABC, abstractmethod

from android_agent.models import Action, UIState


class DeviceDriver(ABC):
    """Observe/act interface over an Android device or a stand-in."""

    @abstractmethod
    def get_state(self) -> UIState:
        """Capture the current UI state (accessibility tree + foreground app)."""
        ...

    @abstractmethod
    def execute(self, action: Action, state: UIState) -> None:
        """Perform one action. ``state`` is the observation the action was
        chosen against — used to resolve node ids to screen coordinates."""
        ...

    def close(self) -> None:  # pragma: no cover - optional cleanup
        """Release any resources."""
