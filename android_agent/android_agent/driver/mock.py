"""Scripted in-memory driver for tests and offline development."""

from __future__ import annotations

from android_agent.driver.base import DeviceDriver
from android_agent.models import Action, NodeType, UIState, UITreeNode


def _home_state() -> UIState:
    return UIState(
        app_package="com.android.launcher",
        activity="Launcher",
        root_node=UITreeNode(
            node_id="root", node_type=NodeType.VIEW, text="Home", bounds="[0,0,1080,2340]"
        ),
        timestamp_ms=0,
    )


class MockDriver(DeviceDriver):
    """Replays a scripted sequence of states; records every executed action.

    Each ``execute`` call advances to the next state in ``states`` (sticking
    on the last one), which lets tests script an exact observe→act→observe
    trajectory without a device.
    """

    def __init__(self, states: list[UIState] | None = None) -> None:
        self.states = states or [_home_state()]
        self.executed: list[Action] = []
        self._cursor = 0

    def get_state(self) -> UIState:
        return self.states[self._cursor]

    def execute(self, action: Action, state: UIState) -> None:
        self.executed.append(action)
        if self._cursor < len(self.states) - 1:
            self._cursor += 1

    def close(self) -> None:
        pass
