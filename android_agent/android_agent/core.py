"""Core agent: the observe → decide → act → verify loop.

Coordinates the command → goal → policy → driver pipeline:

1. compile the command into a ``GoalSpec`` with declarative success criteria
2. observe the device, short-circuit if the goal is already satisfied
3. ask the policy for one action, hard-stop via ``SafetyGuard`` if the action
   targets a dangerous element, execute it through the ``DeviceDriver``
4. re-observe; loop until verified, failed, or out of steps
5. log the full trace for later distillation / BC training
"""

from __future__ import annotations

import uuid
from typing import Any

from android_agent.compiler.compiler import CommandGoalCompiler
from android_agent.compiler.state_encoder import StateEncoder
from android_agent.driver.adb import find_node
from android_agent.driver.base import DeviceDriver
from android_agent.exceptions import (
    AliasResolutionError,
    GoalCompilationError,
    GoalVerificationError,
    SafetyGuardrailError,
    SimulatorConnectionError,
)
from android_agent.models import ActionTrace, CommandInput, GoalSpec, StepRecord, UIState
from android_agent.policy.llm_policy import Policy
from android_agent.safety import SafetyGuard
from android_agent.utils import TraceLogger
from android_agent.verifier.verifier import GoalVerifier


class AndroidAgent:
    """Executes natural-language commands against a device driver."""

    def __init__(
        self,
        alias_store: Any,  # AliasStore or mock
        llm_provider: Any | None = None,  # command→goal compiler provider, or None for heuristics
        policy: Policy | None = None,
        driver: DeviceDriver | None = None,
        state_encoder: StateEncoder | None = None,
        goal_verifier: GoalVerifier | None = None,
        safety_guard: SafetyGuard | None = None,
        trace_logger: TraceLogger | None = None,
        max_steps: int = 12,
        max_nodes: int = 256,
    ) -> None:
        self.alias_store = alias_store
        self.policy = policy
        self.driver = driver
        self.state_encoder = state_encoder or StateEncoder(max_nodes=max_nodes)
        self.goal_verifier = goal_verifier or GoalVerifier()
        self.safety_guard = safety_guard or SafetyGuard()
        self.trace_logger = trace_logger
        self.max_steps = max_steps
        self.compiler = CommandGoalCompiler(
            alias_store=alias_store,
            llm_provider=llm_provider,
            allow_unresolved=False,
        )

    def execute_command(
        self,
        raw_command: str,
        current_state: UIState | None = None,
        *,
        device_timestamp_ms: int = 0,
    ) -> dict[str, Any]:
        """Execute a natural language command and return the execution result.

        Args:
            raw_command: Raw user command (typed or spoken)
            current_state: Optional pre-captured state; observed from the
                driver when omitted.
            device_timestamp_ms: Monotonic device timestamp

        Returns:
            Dict with: success, steps, goal_verified, error, aborted,
            terminal_state, actions.
        """
        command = CommandInput(
            raw_text=raw_command, source="text", device_timestamp_ms=device_timestamp_ms
        )
        try:
            goal = self.compiler.compile(command, current_state)
        except (AliasResolutionError, GoalCompilationError, SafetyGuardrailError) as exc:
            return self._result(False, 0, False, f"{type(exc).__name__}: {exc}")

        try:
            self.safety_guard.check_goal_safe(goal)
        except SafetyGuardrailError as exc:
            return self._result(False, 0, False, f"Safety stop: {exc}", aborted=True)

        history: list[StepRecord] = []
        trace = ActionTrace(trace_id=str(uuid.uuid4()), command=command, goal=goal)
        try:
            result = self._run_loop(goal, current_state, history)
        except SimulatorConnectionError as exc:
            result = self._result(False, len(history), False, f"Device error: {exc}")
        except SafetyGuardrailError as exc:
            result = self._result(
                False, len(history), False, f"Safety stop: {exc}", aborted=True
            )
        except Exception as exc:  # keep the CLI alive; the trace records what happened
            result = self._result(False, len(history), False, f"Unexpected error: {exc}")

        trace.steps = history
        trace.num_steps = len(history)
        trace.success = result["success"]
        trace.goal_verified = result["goal_verified"]
        trace.aborted = result["aborted"]
        trace.verification_error = result["error"]
        if self.trace_logger is not None:
            self.trace_logger.log(trace)
        result["actions"] = [s.action for s in history]
        return result

    def _run_loop(
        self,
        goal: GoalSpec,
        initial_state: UIState | None,
        history: list[StepRecord],
    ) -> dict[str, Any]:
        state = initial_state
        if state is None:
            if self.driver is None:
                return self._result(
                    False, 0, False,
                    "No device driver configured and no state supplied.",
                )
            state = self.driver.get_state()

        if self.goal_verifier.is_satisfied(goal, state):
            return self._result(True, 0, True, None, terminal_state=state)

        if self.policy is None or self.driver is None:
            return self._result(
                False, 0, False,
                self.goal_verifier.explain_failure(goal, state)
                or "Goal unmet and no policy/driver configured to act.",
                terminal_state=state,
            )

        for _ in range(self.max_steps):
            encoded = self.state_encoder.encode(state)
            decision = self.policy.next_action(goal, encoded, history)

            if decision.failed:
                return self._result(
                    False, len(history), False,
                    f"Policy gave up: {decision.reasoning}", terminal_state=state,
                )
            if decision.done:
                break

            action = decision.action
            if action is None:
                return self._result(
                    False, len(history), False,
                    "Policy returned neither an action nor done/fail.",
                    terminal_state=state,
                )

            target = find_node(state.root_node, action.node_id) if action.node_id else None
            self.safety_guard.check_action(action, target)  # raises → hard abort

            self.driver.execute(action, state)
            history.append(
                StepRecord(action=action, reasoning=decision.reasoning,
                           app_package=state.app_package)
            )
            state = self.driver.get_state()

            if self.goal_verifier.is_satisfied(goal, state):
                return self._result(True, len(history), True, None, terminal_state=state)

        # Out of steps, or policy said done — final verification decides.
        try:
            self.goal_verifier.verify(goal, state)
            return self._result(True, len(history), True, None, terminal_state=state)
        except GoalVerificationError as exc:
            return self._result(False, len(history), False, str(exc), terminal_state=state)

    @staticmethod
    def _result(
        success: bool,
        steps: int,
        goal_verified: bool,
        error: str | None,
        *,
        aborted: bool = False,
        terminal_state: UIState | None = None,
    ) -> dict[str, Any]:
        return {
            "success": success,
            "steps": steps,
            "goal_verified": goal_verified,
            "error": error,
            "aborted": aborted,
            "terminal_state": terminal_state,
        }
