"""Safety guardrails for the Android Agent.

Implements a hard-stop denylist for dangerous action classes that must never
be auto-confirmed by the agent, regardless of policy confidence.

The guard is enforced per-action: before the agent taps/long-presses a node,
the TARGET node is checked. Merely rendering a dangerous button somewhere on
screen does not block navigation — acting on it does.
"""

from __future__ import annotations

import re
from typing import Any

from android_agent.exceptions import SafetyGuardrailError
from android_agent.models import Action, ActionType, GoalSpec, UITreeNode

# Word-bounded so "Deleted items" folders etc. still trip the guard only when
# the agent tries to ACT on them, while free text like "undeletable" doesn't.
DANGEROUS_PATTERNS: frozenset[str] = frozenset({
    r"\bdelete\b",
    r"\bfactory.?reset\b",
    r"\berase\b",
    r"\bremove\b.*\baccount\b",
    r"\bdeactivate\b",
    r"\bterminate\b",
    r"\bconfirm\b.*\bpayment\b",
    r"\bconfirm\b.*\bpurchase\b",
    r"\bauthorize\b.*\btransaction\b",
    r"\bgrant\b.*\bpermission\b",
    r"\ballow\b.*\baccess\b",
    r"\benable\b.*\badmin\b",
    r"\bdisable\b.*\bsecurity\b",
    r"\bpay\s*now\b",
    r"\bplace\s*order\b",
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

DANGEROUS_INTENT_WORDS: frozenset[str] = frozenset({
    "delete", "erase", "factory reset", "wipe", "uninstall everything",
})


class SafetyGuard:
    """Hard-stop guard for dangerous UI interactions.

    Acting on a UI element matching a dangerous pattern raises
    ``SafetyGuardrailError``; the agent aborts and defers to the human.
    """

    def __init__(
        self,
        dangerous_patterns: frozenset[str] | None = None,
        dangerous_resource_ids: frozenset[str] | None = None,
    ) -> None:
        self.patterns = dangerous_patterns or DANGEROUS_PATTERNS
        self.resource_ids = dangerous_resource_ids or DANGEROUS_RESOURCE_IDS
        self._compiled_patterns = [re.compile(p, re.IGNORECASE) for p in self.patterns]

    def check_action(self, action: Action, target_node: UITreeNode | None) -> None:
        """Check an action the agent is about to execute.

        Only node-directed interactions (tap / long-press) are gated on the
        node's text — TYPE payloads are user words, not UI intent, so a
        message like "please delete my old number" must not trip the guard.
        """
        if action.type in (ActionType.TAP, ActionType.LONG_PRESS) and target_node is not None:
            self.check_node(target_node)

    def check_node(self, node: UITreeNode) -> None:
        """Raise ``SafetyGuardrailError`` if the node matches any dangerous pattern."""
        self._check_text(node)
        self._check_resource_id(node)

    def _check_text(self, node: UITreeNode) -> None:
        combined_text = f"{node.text} {node.content_description}".lower()
        for pattern in self._compiled_patterns:
            if pattern.search(combined_text):
                raise SafetyGuardrailError(
                    f"Dangerous pattern detected in text: {combined_text!r}. "
                    f"Match: {pattern.pattern}"
                )

    def _check_resource_id(self, node: UITreeNode) -> None:
        if node.resource_id in self.resource_ids:
            raise SafetyGuardrailError(f"Dangerous resource_id detected: {node.resource_id}")

    def is_safe_to_execute(self, node: UITreeNode | None) -> bool:
        """Return True if the node is safe to act on without confirmation."""
        if node is None:
            return True
        try:
            self.check_node(node)
            return True
        except SafetyGuardrailError:
            return False

    def check_goal_safe(self, goal_spec: GoalSpec | dict[str, Any]) -> None:
        """Reject goals whose stated INTENT is destructive.

        Checks only the intent-bearing fields (never message bodies — the
        user is allowed to type the word "delete" to a friend).
        """
        if isinstance(goal_spec, GoalSpec):
            target = (goal_spec.target_screen or "").lower()
        else:
            target = str(goal_spec.get("target_screen", "")).lower()
        for word in DANGEROUS_INTENT_WORDS:
            if word in target:
                raise SafetyGuardrailError(f"Goal targets a destructive operation: {word!r}")


def create_safety_guard() -> SafetyGuard:
    """Factory function to create a configured SafetyGuard instance."""
    return SafetyGuard()
