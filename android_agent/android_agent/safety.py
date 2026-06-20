"""Safety guardrails for the Android Agent.

Implements hard-stop denylist for dangerous action classes that should never
be auto-confirmed by the agent.
"""

from __future__ import annotations

import re
from typing import Any

from android_agent.exceptions import SafetyGuardrailError
from android_agent.models import UITreeNode

DANGEROUS_PATTERNS: frozenset[str] = frozenset({
    r"delete",
    r"factory.?reset",
    r"erase",
    r"remove.*account",
    r"deactivate",
    r"terminate",
    r"confirm.*payment",
    r"confirm.*purchase",
    r"authorize.*transaction",
    r"grant.*permission",
    r"allow.*access",
    r"enable.*admin",
    r"disable.*security",
})

DANGEROUS_RESOURCE_IDS: frozenset[str] = frozenset({
    "android:id/delete_button",
    "android:id/reset_button",
    "android:id/factory_reset",
    "com.android.settings:id/delete_button",
    "com.android.settings:id/factory_reset",
    "com.google.android.gms:id/payment_confirm",
    "com.google.android.play:id/confirm_purchase",
})


class SafetyGuard:
    """Hard-stop guard for dangerous UI elements.

    Any UI element matching a dangerous pattern will trigger a hard stop,
    requiring explicit user confirmation before proceeding.
    """

    def __init__(
        self,
        dangerous_patterns: frozenset[str] | None = None,
        dangerous_resource_ids: frozenset[str] | None = None,
    ) -> None:
        self.patterns = dangerous_patterns or DANGEROUS_PATTERNS
        self.resource_ids = dangerous_resource_ids or DANGEROUS_RESOURCE_IDS
        self._compiled_patterns = [re.compile(p, re.IGNORECASE) for p in self.patterns]

    def check_node(self, node: UITreeNode) -> None:
        """Check a node for dangerous patterns.

        Raises SafetyGuardrailError if the node matches any dangerous pattern.
        """
        self._check_text(node)
        self._check_resource_id(node)
        self._check_class_name(node)

    def _check_text(self, node: UITreeNode) -> None:
        combined_text = f"{node.text} {node.content_description}".lower()
        for pattern in self._compiled_patterns:
            if pattern.search(combined_text):
                raise SafetyGuardrailError(
                    f"Dangerous pattern detected in text: '{combined_text}'. "
                    f"Match: {pattern.pattern}"
                )

    def _check_resource_id(self, node: UITreeNode) -> None:
        if node.resource_id in self.resource_ids:
            raise SafetyGuardrailError(
                f"Dangerous resource_id detected: {node.resource_id}"
            )

    def _check_class_name(self, node: UITreeNode) -> None:
        dangerous_classes = frozenset({
            "android.widget.Button",
            "android.widget.ImageButton",
        })
        if node.class_name in dangerous_classes:
            text = node.text.lower()
            if any(d in text for d in ["delete", "reset", "erase", "remove"]):
                raise SafetyGuardrailError(
                    f"Dangerous action button detected: class={node.class_name}, text={node.text}"
                )

    def is_safe_to_execute(self, node: UITreeNode | None) -> bool:
        """Return True if the node is safe to execute without confirmation."""
        if node is None:
            return True
        try:
            self.check_node(node)
            return True
        except SafetyGuardrailError:
            return False

    def check_goal_safe(self, goal_spec: dict[str, Any]) -> None:
        """Check if a goal spec contains dangerous actions."""
        intent = goal_spec.get("intent", "")
        if intent in ("open_chat", "compose_message"):
            return
        if "delete" in str(goal_spec).lower():
            raise SafetyGuardrailError("Goal contains delete operation")
        if "reset" in str(goal_spec).lower():
            raise SafetyGuardrailError("Goal contains reset operation")


def create_safety_guard() -> SafetyGuard:
    """Factory function to create a configured SafetyGuard instance."""
    return SafetyGuard()
