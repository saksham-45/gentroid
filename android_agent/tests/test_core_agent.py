"""Tests for core agent functionality."""

from __future__ import annotations

from pathlib import Path

import pytest

from android_agent.compiler.alias_resolver import AliasStore
from android_agent.compiler.compiler import UIState
from android_agent.core import AndroidAgent
from android_agent.models import NodeType, UITreeNode


def make_node(
    node_id: str,
    text: str = "",
    resource_id: str = "",
    clickable: bool = True,
    bounds: str = "[0,0,100,100]",
    app_package: str | None = None,
) -> UITreeNode:
    return UITreeNode(
        node_id=node_id,
        node_type=NodeType.BUTTON,
        text=text,
        resource_id=resource_id,
        clickable=clickable,
        bounds=bounds,
        children=[],
    )


def make_state(root: UITreeNode, app: str = "com.test.app") -> UIState:
    return UIState(app_package=app, root_node=root, timestamp_ms=0)


class TestAndroidAgent:
    @pytest.fixture()
    def agent(self, tmp_path: Path) -> AndroidAgent:
        db = tmp_path / "aliases.db"
        store = AliasStore(db)
        store.bootstrap_seed([{"alias": "ammi", "identifier": "contact.123"}])
        return AndroidAgent(
            alias_store=store,
            llm_provider=None,
        )

    def test_execute_simple_command(self, agent: AndroidAgent) -> None:
        root = make_node("n1", text="Gmail", resource_id="com.google.android.gmail:id/action_bar")
        state = make_state(root, app="com.google.android.gmail")
        result = agent.execute_command("open gmail", current_state=state)
        assert result["success"] is True
        assert result["error"] is None

    def test_execute_command_with_alias(self, agent: AndroidAgent) -> None:
        root = make_node("ammi", text="Ammi", resource_id="com.whatsapp:id/ammi")
        state = make_state(root, app="com.whatsapp")
        result = agent.execute_command("open whatsapp and text ammi", current_state=state)
        assert result["success"] is True

    def test_execute_command_handles_error(self, agent: AndroidAgent) -> None:
        root = make_node("n1", text="Something")
        state = make_state(root, app="com.test")
        result = agent.execute_command("open whatsapp and text nonexistent_alias", current_state=state)
        assert result["success"] is False
        assert result["error"] is not None
