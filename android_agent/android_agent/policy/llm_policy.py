"""LLM-in-the-loop policy.

The policy sees the goal, the encoded accessibility tree, and the action
history, and must emit exactly one JSON action per step. Because the state is
pure text and the action space is tiny (~40 output tokens), this same prompt
works for a frontier model (Anthropic API) AND a 1–3B local model served by
Ollama / llama.cpp — which is the on-device thesis: no vision encoder, no
free-form generation, just constrained decoding over a text tree.

Two providers, one interface:

- ``AnthropicPolicy`` — official ``anthropic`` SDK, structured outputs
  (``output_config.format``) so the response is guaranteed-valid JSON.
- ``OpenAICompatPolicy`` — any /v1/chat/completions endpoint (Ollama,
  llama.cpp server, vLLM, LM Studio) with ``response_format: json_object``
  plus a tolerant parser, since small models occasionally wrap the JSON.
"""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel, Field

from android_agent.exceptions import GoalCompilationError
from android_agent.models import Action, ActionType, GoalSpec, StepRecord

# JSON Schema for one policy step. Also used verbatim as the Anthropic
# structured-output format, which guarantees schema-valid JSON.
ACTION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "action": {
            "type": "string",
            "enum": [
                "tap", "long_press", "swipe", "type", "back", "home",
                "scroll", "wait", "launch_app", "done", "fail",
            ],
        },
        "node_id": {"type": "string"},
        "text": {"type": "string"},
        "direction": {"type": "string", "enum": ["up", "down", "left", "right", ""]},
        "reasoning": {"type": "string"},
    },
    "required": ["action", "reasoning"],
    "additionalProperties": False,
}

SYSTEM_PROMPT = """\
You are the action policy of an Android phone agent. Each turn you receive a \
GOAL, the current SCREEN as an indented accessibility tree (each node shows \
id=, text=, rid=, cd=, clickable=, sector=), and the HISTORY of actions taken \
so far.

Choose exactly ONE next action and answer with a single JSON object:
- {"action":"tap","node_id":"<id>","reasoning":"..."} — tap a clickable node
- {"action":"long_press","node_id":"<id>","reasoning":"..."}
- {"action":"type","text":"<text>","reasoning":"..."} — type into the focused field (tap it first)
- {"action":"launch_app","text":"<package>","reasoning":"..."} — open an app by package name
- {"action":"scroll","direction":"up|down|left|right","reasoning":"..."}
- {"action":"back"|"home"|"wait","reasoning":"..."}
- {"action":"done","reasoning":"..."} — the goal is visibly satisfied on this screen
- {"action":"fail","reasoning":"..."} — the goal cannot be achieved

Rules:
- node_id must be an id= value that is on the CURRENT screen.
- Prefer launch_app over navigating the home screen when the goal names an app.
- Never tap anything related to payments, deleting, factory reset, or granting
  permissions — answer {"action":"fail"} instead; a human must do those.
- Do not repeat an action that already appears in HISTORY with no effect.
- Output the JSON object only, no prose around it.\
"""


class PolicyDecision(BaseModel):
    """One policy step: either a device action, or a done/fail signal."""

    done: bool = False
    failed: bool = False
    action: Action | None = None
    reasoning: str = ""


class Policy(ABC):
    """Chooses the next action for a goal given the encoded state."""

    @abstractmethod
    def next_action(
        self, goal: GoalSpec, state_text: str, history: list[StepRecord]
    ) -> PolicyDecision: ...


def build_step_prompt(goal: GoalSpec, state_text: str, history: list[StepRecord]) -> str:
    goal_desc = goal.model_dump_json(exclude_none=True, exclude={"success"})
    criteria = goal.success.model_dump_json(exclude_none=True)
    if history:
        lines = [
            f"{i + 1}. {s.action.type} node={s.action.node_id or '-'} "
            f"text={s.action.text or '-'} ({s.reasoning})"
            for i, s in enumerate(history)
        ]
        history_text = "\n".join(lines)
    else:
        history_text = "(no actions yet)"
    return (
        f"GOAL: {goal_desc}\n"
        f"SUCCESS WHEN: {criteria}\n\n"
        f"HISTORY:\n{history_text}\n\n"
        f"SCREEN:\n{state_text}\n\n"
        "Next action (JSON only):"
    )


def parse_decision(raw: str) -> PolicyDecision:
    """Parse a model reply into a decision, tolerating wrapper prose.

    Small local models sometimes emit markdown fences or a leading sentence;
    we extract the first balanced JSON object rather than failing the step.
    """
    payload = _extract_json_object(raw)
    if payload is None:
        raise GoalCompilationError(f"Policy returned no JSON object: {raw[:200]!r}")

    kind = str(payload.get("action", "")).lower()
    reasoning = str(payload.get("reasoning", ""))
    if kind == "done":
        return PolicyDecision(done=True, reasoning=reasoning)
    if kind == "fail":
        return PolicyDecision(failed=True, reasoning=reasoning)
    try:
        action_type = ActionType(kind)
    except ValueError as exc:
        raise GoalCompilationError(f"Unknown action type from policy: {kind!r}") from exc
    return PolicyDecision(
        action=Action(
            type=action_type,
            node_id=str(payload.get("node_id", "")),
            text=str(payload.get("text", "")),
            swipe_direction=str(payload.get("direction", "")),
        ),
        reasoning=reasoning,
    )


def _extract_json_object(raw: str) -> dict[str, Any] | None:
    text = raw.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    # fall back to first balanced {...}
    start = text.find("{")
    while start != -1:
        depth = 0
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        parsed = json.loads(text[start : i + 1])
                        if isinstance(parsed, dict):
                            return parsed
                    except json.JSONDecodeError:
                        break
        start = text.find("{", start + 1)
    return None


class AnthropicPolicy(Policy):
    """Frontier-model policy over the Anthropic Messages API.

    The system prompt is frozen and cached (prefix caching); only the
    per-step user turn varies. Structured outputs guarantee valid JSON.
    """

    def __init__(self, model: str = "claude-opus-4-8", max_tokens: int = 1024) -> None:
        import anthropic  # deferred so offline installs work without the extra

        self._client = anthropic.Anthropic()
        self.model = model
        self.max_tokens = max_tokens

    def next_action(
        self, goal: GoalSpec, state_text: str, history: list[StepRecord]
    ) -> PolicyDecision:
        response = self._client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=[{
                "type": "text",
                "text": SYSTEM_PROMPT,
                "cache_control": {"type": "ephemeral"},
            }],
            output_config={"format": {"type": "json_schema", "schema": ACTION_SCHEMA}},
            messages=[{"role": "user", "content": build_step_prompt(goal, state_text, history)}],
        )
        text = next(b.text for b in response.content if b.type == "text")
        return parse_decision(text)


class OpenAICompatPolicy(Policy):
    """Local/small-model policy over any OpenAI-compatible chat endpoint.

    Works with Ollama (default), llama.cpp server, vLLM, LM Studio. This is
    the path that validates the "1–3B model can run this" thesis before any
    of it moves on-device.
    """

    def __init__(
        self,
        model: str = "qwen2.5:1.5b-instruct",
        base_url: str = "http://localhost:11434",
        api_key: str = "ollama",
        timeout: float = 120.0,
    ) -> None:
        import httpx

        self.model = model
        self.base_url = base_url.rstrip("/")
        self._client = httpx.Client(
            timeout=timeout, headers={"Authorization": f"Bearer {api_key}"}
        )

    def next_action(
        self, goal: GoalSpec, state_text: str, history: list[StepRecord]
    ) -> PolicyDecision:
        response = self._client.post(
            f"{self.base_url}/v1/chat/completions",
            json={
                "model": self.model,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": build_step_prompt(goal, state_text, history)},
                ],
                "response_format": {"type": "json_object"},
                "temperature": 0,
            },
        )
        response.raise_for_status()
        text = response.json()["choices"][0]["message"]["content"]
        return parse_decision(text)


class ScriptedPolicy(Policy):
    """Deterministic policy for tests: replays a fixed decision sequence."""

    def __init__(self, decisions: list[PolicyDecision]) -> None:
        self.decisions = list(decisions)
        self.calls = 0

    def next_action(
        self, goal: GoalSpec, state_text: str, history: list[StepRecord]
    ) -> PolicyDecision:
        if self.calls >= len(self.decisions):
            return PolicyDecision(failed=True, reasoning="script exhausted")
        decision = self.decisions[self.calls]
        self.calls += 1
        return decision


class AnthropicGoalCompilerProvider:
    """LLM provider for the CommandGoalCompiler (command → GoalSpec JSON)."""

    _SYSTEM = """\
You compile a phone-automation command into a JSON goal spec. Fields:
intent (open_app|open_chat|compose_message|navigate|generic), app_package,
contact_alias, message_text, target_screen, and success — declarative
post-conditions: {app_package, activity_contains, required_nodes:[{
text_contains, content_desc_contains, resource_id_contains, clickable}]}.
success must describe what will be TRUE on screen when the goal is achieved
(e.g. for "text ammi on whatsapp": app_package com.whatsapp and a node whose
text contains the contact's name). Keep contact_alias as the user's own word;
do not guess real names. Output JSON only.\
"""

    def __init__(self, model: str = "claude-opus-4-8") -> None:
        import anthropic

        self._client = anthropic.Anthropic()
        self.model = model

    def __call__(self, command: Any, current_state: Any | None) -> dict[str, Any]:
        context = ""
        if current_state is not None:
            context = f"\nCurrent foreground app: {current_state.app_package}"
        response = self._client.messages.create(
            model=self.model,
            max_tokens=1024,
            system=[{
                "type": "text",
                "text": self._SYSTEM,
                "cache_control": {"type": "ephemeral"},
            }],
            messages=[{"role": "user", "content": f"Command: {command.raw_text}{context}"}],
        )
        text = next(b.text for b in response.content if b.type == "text")
        parsed = _extract_json_object(text)
        if parsed is None:
            raise GoalCompilationError(f"Compiler LLM returned no JSON: {text[:200]!r}")
        return parsed
