"""Strict goal verifier.

Confirms that an action chain has reached its declared goal by checking the
live ``UIState`` against the goal's declarative ``SuccessCriteria`` — exact
substring/equality predicates, not fuzzy text or visual similarity. Predicates
are computable before the target screen has ever been seen, so verification
never depends on a pre-action snapshot of the tree.
"""

from __future__ import annotations

from android_agent.exceptions import GoalVerificationError
from android_agent.models import GoalSpec, NodePredicate, SuccessCriteria, UIState, UITreeNode


class GoalVerifier:
    """Verifies a ``UIState`` against a compiled ``GoalSpec``.

    Verification contract
    ---------------------
    - ``success.app_package`` must equal the foreground package exactly.
    - ``success.activity_contains`` must be a case-insensitive substring of
      the foreground activity.
    - every ``NodePredicate`` in ``success.required_nodes`` must be satisfied
      by at least one node in the tree, with all fields of a given predicate
      matching the SAME node.
    - a goal with empty criteria never verifies (an unverifiable goal must
      fail loudly, not pass silently).
    """

    def verify(self, goal: GoalSpec, state: UIState) -> None:
        """Raise ``GoalVerificationError`` if ``state`` does not satisfy ``goal``."""
        failure = self.explain_failure(goal, state)
        if failure is not None:
            raise GoalVerificationError(failure)

    def is_satisfied(self, goal: GoalSpec, state: UIState) -> bool:
        return self.explain_failure(goal, state) is None

    def explain_failure(self, goal: GoalSpec, state: UIState) -> str | None:
        """Return a human-readable reason the goal is unmet, or None if met."""
        criteria = goal.success
        if criteria.is_empty():
            return "Goal has no success criteria; refusing to verify an unverifiable goal."

        if criteria.app_package and state.app_package != criteria.app_package:
            return (
                f"App mismatch: expected foreground {criteria.app_package!r}, "
                f"got {state.app_package!r}"
            )

        if criteria.activity_contains and (
            criteria.activity_contains.lower() not in state.activity.lower()
        ):
            return (
                f"Activity mismatch: expected substring {criteria.activity_contains!r} "
                f"in {state.activity!r}"
            )

        for predicate in criteria.required_nodes:
            if self._find_matching_node(state.root_node, predicate) is None:
                return f"No node satisfies predicate {predicate.model_dump(exclude_none=True)}"

        return None

    @staticmethod
    def matches(node: UITreeNode, predicate: NodePredicate) -> bool:
        """True if this single node satisfies every set field of the predicate."""
        if predicate.text_contains is not None and (
            predicate.text_contains.lower() not in node.text.lower()
        ):
            return False
        if predicate.content_desc_contains is not None and (
            predicate.content_desc_contains.lower() not in node.content_description.lower()
        ):
            return False
        if predicate.resource_id_contains is not None and (
            predicate.resource_id_contains.lower() not in node.resource_id.lower()
        ):
            return False
        if predicate.node_type is not None and node.node_type != predicate.node_type:
            return False
        if predicate.clickable is not None and node.clickable != predicate.clickable:
            return False
        return True

    def _find_matching_node(self, root: UITreeNode, predicate: NodePredicate) -> UITreeNode | None:
        if self.matches(root, predicate):
            return root
        for child in root.children:
            found = self._find_matching_node(child, predicate)
            if found is not None:
                return found
        return None


def criteria_for_goal(goal: GoalSpec) -> SuccessCriteria:
    """Derive default success criteria from a goal's structured fields.

    Used by the compiler when the LLM (or heuristic) did not emit explicit
    criteria. Kept deliberately conservative: app-level for open_app,
    app + contact-name node for chat goals.
    """
    required: list[NodePredicate] = []
    if goal.intent in ("open_chat", "compose_message") and goal.contact_alias:
        required.append(NodePredicate(text_contains=goal.contact_alias))
    return SuccessCriteria(app_package=goal.app_package, required_nodes=required)
