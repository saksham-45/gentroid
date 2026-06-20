"""Core agent functionality for executing commands and managing state.

This module coordinates the command → goal → state → action pipeline.
"""

from __future__ import annotations

import json
import time
from typing import Any

from android_agent.compiler.compiler import CommandGoalCompiler, CommandInput, GoalSpec
from android_agent.compiler.state_encoder import StateEncoder
from android_agent.exceptions import (
    AliasResolutionError,
    GoalCompilationError,
    GoalVerificationError,
)
from android_agent.models import ActionType, UIState
from android_agent.verifier.verifier import GoalVerifier


class AndroidAgent:
    """Core agent implementation for executing natural language commands."""

    def __init__(
        self,
        alias_store: Any,  # AliasStore or mock
        llm_provider: Any,  # LLM provider or None for heuristic mode
        state_encoder: StateEncoder | None = None,
        goal_verifier: GoalVerifier | None = None,
        max_nodes: int = 256,
    ) -> None:
        self.alias_store = alias_store
        self.llm_provider = llm_provider
        self.state_encoder = state_encoder or StateEncoder(max_nodes=max_nodes)
        self.goal_verifier = goal_verifier or GoalVerifier()
        self.compiler = CommandGoalCompiler(
            alias_store=alias_store,
            llm_provider=llm_provider,
            allow_unresolved=False,
        )

    def execute_command(
        self,
        raw_command: str,
        current_state: UIState,
        *,
        device_timestamp_ms: int = 0,
    ) -> dict[str, Any]:
        """Execute a natural language command and return the execution result.

        Args:
            raw_command: Raw user command (typed or spoken)
            current_state: Current device state from accessibility service
            device_timestamp_ms: Monotonic device timestamp

        Returns:
            Dictionary with execution results including:
            - success: bool indicating if goal was achieved
            - steps: number of actions taken
            - goal_verified: bool indicating if goal verification passed
            - terminal_state: Final UI state after execution
            - error: Error message if any occurred
        """
        try:
            # Create command input with timestamp
            command = CommandInput(
                raw_text=raw_command,
                source="text",
                device_timestamp_ms=device_timestamp_ms,
            )

            # Compile command to goal specification
            goal = self.compiler.compile(command, current_state)

            # Verify goal is achievable with current state
            self.goal_verifier.verify(goal, current_state)

            # Check if we're already at the goal state
            if self._is_goal_achieved(goal, current_state):
                return {
                    "success": True,
                    "steps": 0,
                    "goal_verified": True,
                    "terminal_state": current_state,
                    "error": None,
                }

            # Generate action sequence (stub for now)
            action_sequence = self._generate_action_sequence(goal, current_state)

            # Execute actions (stub for now)
            terminal_state = self._execute_actions(action_sequence, current_state)

            # Final verification
            try:
                self.goal_verifier.verify(goal, terminal_state)
                goal_verified = True
            except GoalVerificationError:
                goal_verified = False

            return {
                "success": goal_verified,
                "steps": len(action_sequence),
                "goal_verified": goal_verified,
                "terminal_state": terminal_state,
                "error": None,
            }

        except AliasResolutionError as exc:
            return {"success": False, "steps": 0, "goal_verified": False, "error": f"Alias error: {exc}"}
        except GoalCompilationError as exc:
            return {"success": False, "steps": 0, "goal_verified": False, "error": f"Compilation error: {exc}"}
        except GoalVerificationError as exc:
            return {"success": False, "steps": 0, "goal_verified": False, "error": f"Verification error: {exc}"}
        except Exception as exc:
            return {"success": False, "steps": 0, "goal_verified": False, "error": f"Unexpected error: {exc}"}

    def _is_goal_achieved(self, goal: GoalSpec, state: UIState) -> bool:
        """Check if the current state satisfies the goal without executing actions."""
        if not goal.target_node_json:
            # Simple app-level goal
            return state.app_package == goal.app_package
        return self._matches_node_signature(goal.target_node_json, state)

    def _matches_node_signature(self, expected_sig: str, state: UIState) -> bool:
        """Check if current state matches the expected node signature."""
        try:
            expected = json.loads(expected_sig)
            node = self._find_node(state.root_node, expected.get("node_id", ""))
            if not node:
                return False
            # Check key fields
            return (
                node.node_type.value == expected.get("node_type", "")
                and node.text == expected.get("text", "")
                and node.resource_id == expected.get("resource_id", "")
                and node.clickable == expected.get("clickable", False)
            )
        except (json.JSONDecodeError, KeyError):
            return False

    def _find_node(self, root: Any, node_id: str) -> Any:
        """Recursively find a node by its ID."""
        if getattr(root, "node_id", None) == node_id:
            return root
        for child in getattr(root, "children", []):
            found = self._find_node(child, node_id)
            if found is not None:
                return found
        return None

    def _generate_action_sequence(self, goal: GoalSpec, state: UIState) -> list[ActionType]:
        """Generate a sequence of actions to achieve the goal.

        This is a stub implementation that returns a placeholder sequence.
        In a real implementation, this would:
        1. Use the LLM to generate action plans
        2. Use heuristics for common patterns
        3. Fall back to simple strategies
        """
        # Placeholder: return a simple sequence for demonstration
        return [
            ActionType.TAP,
            ActionType.WAIT,
            ActionType.TAP,
        ]

    def _execute_actions(
        self, actions: list[ActionType], state: UIState
    ) -> UIState:
        """Execute a sequence of actions and return the resulting state.

        This is a stub implementation that returns a modified copy of the state.
        In a real implementation, this would:
        1. Interface with Android's AccessibilityService
        2. Apply each action to the state
        3. Handle any intermediate states
        4. Return the final state
        """
        # Create a copy of the state to modify
        new_state = UIState(
            app_package=state.app_package,
            root_node=state.root_node,  # Simplified - in reality we'd modify the tree
            timestamp_ms=time.time_ns() // 1000000,
        )
        return new_state
