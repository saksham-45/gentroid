"""Strict goal verifier.

Confirms that an action chain has reached its declared goal using an exact,
fungible accessibility-tree node signature — not fuzzy text or visual
similarity. This is the primary defense against reward hacking.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from android_agent.exceptions import GoalVerificationError
from android_agent.models import GoalSpec, UIState


class GoalVerifier:
    """Verifies state against a compiled ``GoalSpec``.

    Verification contract
    ---------------------
    If ``target_node_json`` is non-empty the verifier performs an *exact*
    structural compare: node type, text, resource_id, clickable flag, and
    bounds must all match between the expected spec and the live ``UIState``.
    Bounds matching uses a coarse equality check — exact pixel equality is
    impossible across devices and surfaceflinger layouts, but structural
    equality of the node identity is enforced.
    """

    EXACT_FIELDS = ("node_type", "text", "resource_id", "clickable", "bounds")
    HASH_FIELDS = ("node_type", "text", "resource_id", "clickable")

    def __init__(self, bounds_tolerance_px: int = 4) -> None:
        self.bounds_tolerance_px = bounds_tolerance_px

    def verify(self, goal: GoalSpec, state: UIState) -> None:
        """Raise ``GoalVerificationError`` if ``state`` does not satisfy ``goal``.

        On success returns silently.
        """
        if not goal.target_node_json:
            if goal.app_package and state.app_package != goal.app_package:
                raise GoalVerificationError(
                    f"App mismatch: expected {goal.app_package}, got {state.app_package}"
                )
            return

        expected: dict[str, Any] = json.loads(goal.target_node_json)
        node = state.root_node
        node_id = expected.get("node_id") or ""
        found = self._find_node(node, node_id)
        if found is None:
            raise GoalVerificationError(
                f"Target node_id '{node_id}' not found in current state. "
                f"Current root node_id={node.node_id!r}."
            )

        for field in self.EXACT_FIELDS:
            if field in expected:
                actual = getattr(found, field)
                exp = expected[field]
                if field == "bounds":
                    if not self._bounds_ok(actual, exp):
                        raise GoalVerificationError(
                            f"Bounds mismatch: expected {exp!r}, got {actual!r}"
                        )
                elif actual != exp:
                    raise GoalVerificationError(
                        f"Field '{field}' mismatch: expected {exp!r}, got {actual!r}"
                    )

        expected_hash = self._hash_fields(expected, self.HASH_FIELDS)
        actual_hash = self._hash_fields(
            {
                "node_type": found.node_type.value,
                "text": found.text,
                "resource_id": found.resource_id,
                "clickable": found.clickable,
            },
            self.HASH_FIELDS,
        )
        if expected_hash != actual_hash:
            raise GoalVerificationError(
                f"Node identity hash mismatch: expected {expected_hash}, got {actual_hash}. "
                "A structurally different node matched the selector."
            )

    def compute_expected_signature(self, goal: GoalSpec, state: UIState) -> str:
        """Compute the exact node signature string for a given state.

        Used by the compiler to pre-populate ``goal.target_node_json``
        ahead of action execution.
        """
        if not goal.target_node_json:
            return ""
        try:
            expected: dict[str, Any] = json.loads(goal.target_node_json)
            node_id = expected.get("node_id")
            if node_id:
                node = self._find_node(state.root_node, node_id)
                if node:
                    return self._node_signature(node)
        except (json.JSONDecodeError, KeyError):
            pass
        return goal.target_node_json

    def _find_node(self, root: Any, node_id: str) -> Any | None:
        if getattr(root, "node_id", None) == node_id:
            return root
        for child in getattr(root, "children", []):
            found = self._find_node(child, node_id)
            if found is not None:
                return found
        return None

    def _bounds_ok(self, actual: str, expected: str) -> bool:
        if not actual or not expected:
            return actual == expected
        a_parts = tuple(int(x) for x in actual.strip("[]").split(",") if x.strip())
        e_parts = tuple(int(x) for x in expected.strip("[]").split(",") if x.strip())
        if len(a_parts) != 4 or len(e_parts) != 4:
            return actual == expected
        return all(abs(a - e) <= self.bounds_tolerance_px for a, e in zip(a_parts, e_parts, strict=True))

    @staticmethod
    def _hash_fields(data: dict[str, Any], fields: tuple[str, ...]) -> str:
        payload = json.dumps({k: data[k] for k in fields if k in data}, sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()[:16]

    @staticmethod
    def _node_signature(node: Any) -> str:
        data = {
            "node_id": node.node_id,
            "node_type": node.node_type.value,
            "text": node.text,
            "resource_id": node.resource_id,
            "clickable": node.clickable,
            "bounds": node.bounds,
        }
        return json.dumps(data, sort_keys=True)
