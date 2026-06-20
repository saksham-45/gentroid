"""Tests for safety guardrails."""

from __future__ import annotations

import pytest

from android_agent.models import NodeType, UITreeNode
from android_agent.safety import SafetyGuard, SafetyGuardrailError, create_safety_guard


def make_node(
    node_id: str,
    text: str = "",
    resource_id: str = "",
    class_name: str = "android.widget.Button",
    content_description: str = "",
) -> UITreeNode:
    return UITreeNode(
        node_id=node_id,
        node_type=NodeType.BUTTON,
        text=text,
        resource_id=resource_id,
        class_name=class_name,
        content_description=content_description,
        clickable=True,
        bounds="[0,0,100,100]",
    )


class TestSafetyGuard:
    def test_safe_node_passes(self) -> None:
        guard = SafetyGuard()
        node = make_node("btn", text="Click me")
        assert guard.is_safe_to_execute(node) is True

    def test_delete_text_triggers(self) -> None:
        guard = SafetyGuard()
        node = make_node("btn", text="Delete account")
        assert guard.is_safe_to_execute(node) is False

    def test_factory_reset_text_triggers(self) -> None:
        guard = SafetyGuard()
        node = make_node("btn", text="Factory Reset")
        assert guard.is_safe_to_execute(node) is False

    def test_dangerous_resource_id_triggers(self) -> None:
        guard = SafetyGuard()
        node = make_node("btn", resource_id="android:id/delete_button")
        assert guard.is_safe_to_execute(node) is False

    def test_check_node_raises_on_dangerous(self) -> None:
        guard = SafetyGuard()
        node = make_node("btn", text="Delete")
        with pytest.raises(SafetyGuardrailError):
            guard.check_node(node)

    def test_custom_patterns(self) -> None:
        guard = SafetyGuard(dangerous_patterns=frozenset({"custom"}))
        node = make_node("btn", text="custom action")
        assert guard.is_safe_to_execute(node) is False

    def test_factory_function(self) -> None:
        guard = create_safety_guard()
        assert isinstance(guard, SafetyGuard)

    def test_none_node_safe(self) -> None:
        guard = SafetyGuard()
        assert guard.is_safe_to_execute(None) is True

    def test_payment_confirm_triggers(self) -> None:
        guard = SafetyGuard()
        node = make_node("btn", text="Confirm payment")
        assert guard.is_safe_to_execute(node) is False
