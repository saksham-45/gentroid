"""Tests for the core agent loop (observe → decide → act → verify)."""

from __future__ import annotations

from pathlib import Path

import pytest

from android_agent.compiler.alias_resolver import AliasStore
from android_agent.core import AndroidAgent
from android_agent.driver.mock import MockDriver
from android_agent.models import Action, ActionType, NodeType, UIState, UITreeNode
from android_agent.policy.llm_policy import PolicyDecision, ScriptedPolicy


def make_node(
    node_id: str,
    text: str = "",
    resource_id: str = "",
    clickable: bool = True,
    bounds: str = "[0,0,100,100]",
    children: list | None = None,
) -> UITreeNode:
    return UITreeNode(
        node_id=node_id,
        node_type=NodeType.BUTTON,
        text=text,
        resource_id=resource_id,
        clickable=clickable,
        bounds=bounds,
        children=children or [],
    )


def make_state(root: UITreeNode, app: str = "com.test.app") -> UIState:
    return UIState(app_package=app, root_node=root, timestamp_ms=0)


HOME = make_state(make_node("home", text="Home", clickable=False), app="com.android.launcher")
GMAIL = make_state(make_node("inbox", text="Inbox"), app="com.google.android.gm")
WHATSAPP_CHAT = make_state(
    make_node("root", clickable=False, children=[make_node("title", text="Ammi")]),
    app="com.whatsapp",
)


def build_agent(tmp_path: Path, policy=None, driver=None) -> AndroidAgent:
    store = AliasStore(tmp_path / "aliases.db")
    store.bootstrap_seed([{"alias": "ammi", "identifier": "contact.123"}])
    return AndroidAgent(alias_store=store, policy=policy, driver=driver, max_steps=5)


class TestAndroidAgent:
    def test_already_satisfied_goal_returns_in_zero_steps(self, tmp_path: Path) -> None:
        agent = build_agent(tmp_path)
        result = agent.execute_command("open gmail", current_state=GMAIL)
        assert result["success"] is True
        assert result["steps"] == 0
        assert result["error"] is None

    def test_unmet_goal_without_driver_fails_with_reason(self, tmp_path: Path) -> None:
        agent = build_agent(tmp_path)
        result = agent.execute_command("open gmail", current_state=HOME)
        assert result["success"] is False
        assert result["error"] is not None

    def test_unresolved_alias_fails(self, tmp_path: Path) -> None:
        agent = build_agent(tmp_path)
        result = agent.execute_command(
            "open whatsapp and text nonexistent_alias", current_state=HOME
        )
        assert result["success"] is False
        assert "Alias" in result["error"]

    def test_loop_executes_until_goal_verified(self, tmp_path: Path) -> None:
        driver = MockDriver(states=[HOME, GMAIL])
        policy = ScriptedPolicy([
            PolicyDecision(
                action=Action(type=ActionType.LAUNCH_APP, text="com.google.android.gm"),
                reasoning="goal names gmail",
            ),
        ])
        agent = build_agent(tmp_path, policy=policy, driver=driver)
        result = agent.execute_command("open gmail")
        assert result["success"] is True
        assert result["steps"] == 1
        assert driver.executed[0].type == ActionType.LAUNCH_APP

    def test_multi_step_chat_goal(self, tmp_path: Path) -> None:
        # chat list shows the saved display name ("Amina"), which does NOT
        # contain the alias — only the opened chat (titled "Ammi") satisfies
        # the goal, forcing a genuine two-step trajectory.
        wa_home = make_state(
            make_node("root", clickable=False, children=[make_node("chat_amina", text="Amina")]),
            app="com.whatsapp",
        )
        driver = MockDriver(states=[HOME, wa_home, WHATSAPP_CHAT])
        policy = ScriptedPolicy([
            PolicyDecision(
                action=Action(type=ActionType.LAUNCH_APP, text="com.whatsapp"),
                reasoning="open whatsapp",
            ),
            PolicyDecision(
                action=Action(type=ActionType.TAP, node_id="chat_amina"),
                reasoning="tap the chat",
            ),
        ])
        agent = build_agent(tmp_path, policy=policy, driver=driver)
        result = agent.execute_command("open whatsapp and text ammi")
        assert result["success"] is True
        assert result["steps"] == 2

    def test_policy_fail_signal_stops_loop(self, tmp_path: Path) -> None:
        driver = MockDriver(states=[HOME])
        policy = ScriptedPolicy([PolicyDecision(failed=True, reasoning="cannot find app")])
        agent = build_agent(tmp_path, policy=policy, driver=driver)
        result = agent.execute_command("open gmail")
        assert result["success"] is False
        assert "cannot find app" in result["error"]
        assert driver.executed == []

    def test_dangerous_tap_hard_stops(self, tmp_path: Path) -> None:
        # foreground is still the launcher, so "open settings" is unmet and
        # the policy's tap on the dangerous node is what gets intercepted
        danger = make_state(
            make_node("root", clickable=False,
                      children=[make_node("nuke", text="Factory reset")]),
            app="com.android.launcher",
        )
        driver = MockDriver(states=[danger])
        policy = ScriptedPolicy([
            PolicyDecision(
                action=Action(type=ActionType.TAP, node_id="nuke"),
                reasoning="tapping reset",
            ),
        ])
        agent = build_agent(tmp_path, policy=policy, driver=driver)
        result = agent.execute_command("open settings")
        assert result["success"] is False
        assert result["aborted"] is True
        assert driver.executed == []  # the tap never reached the device

    def test_step_budget_exhaustion_fails_verification(self, tmp_path: Path) -> None:
        driver = MockDriver(states=[HOME])
        wait = PolicyDecision(action=Action(type=ActionType.WAIT), reasoning="hmm")
        policy = ScriptedPolicy([wait] * 10)
        agent = build_agent(tmp_path, policy=policy, driver=driver)
        result = agent.execute_command("open gmail")
        assert result["success"] is False
        assert result["steps"] == 5  # max_steps

    def test_trace_logged(self, tmp_path: Path) -> None:
        from android_agent.utils import TraceLogger

        store = AliasStore(tmp_path / "aliases.db")
        trace_path = tmp_path / "traces.jsonl"
        agent = AndroidAgent(
            alias_store=store, trace_logger=TraceLogger(trace_path), max_steps=3
        )
        agent.execute_command("open gmail", current_state=GMAIL)
        lines = trace_path.read_text().strip().splitlines()
        assert len(lines) == 1
        assert '"success":true' in lines[0].replace(" ", "")


class TestPolicyParsing:
    def test_parse_plain_json(self) -> None:
        from android_agent.policy.llm_policy import parse_decision

        decision = parse_decision('{"action": "tap", "node_id": "0.2", "reasoning": "r"}')
        assert decision.action is not None
        assert decision.action.type == ActionType.TAP
        assert decision.action.node_id == "0.2"

    def test_parse_done_and_fail(self) -> None:
        from android_agent.policy.llm_policy import parse_decision

        assert parse_decision('{"action": "done", "reasoning": "on screen"}').done
        assert parse_decision('{"action": "fail", "reasoning": "no"}').failed

    def test_parse_tolerates_markdown_fence(self) -> None:
        from android_agent.policy.llm_policy import parse_decision

        raw = 'Sure!\n```json\n{"action": "back", "reasoning": "wrong screen"}\n```'
        decision = parse_decision(raw)
        assert decision.action is not None
        assert decision.action.type == ActionType.BACK

    def test_parse_tolerates_leading_prose(self) -> None:
        from android_agent.policy.llm_policy import parse_decision

        raw = 'I will tap it. {"action": "tap", "node_id": "1", "reasoning": "x"}'
        assert parse_decision(raw).action is not None

    def test_parse_garbage_raises(self) -> None:
        from android_agent.exceptions import GoalCompilationError
        from android_agent.policy.llm_policy import parse_decision

        with pytest.raises(GoalCompilationError):
            parse_decision("no json here at all")
