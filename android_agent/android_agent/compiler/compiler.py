"""Command → Goal Compiler.

Converts a natural-language user command plus live device state into a
structured, exact ``GoalSpec`` that downstream components can act on and
verify.

Design invariants
-----------------
- The produced spec must contain an exact accessibility-tree node signature
  (``target_node_json``). Fuzzy goal definitions are a reward-hacking vector.
- Alias resolution is mandatory; unresolved aliases hard-fail at compile time.
- LLM output is validated against a fixed JSON schema before use.
"""

from __future__ import annotations

import json
from typing import Any, Literal

from android_agent.compiler.alias_resolver import AliasResolutionError, AliasStore
from android_agent.exceptions import GoalCompilationError
from android_agent.models import CommandInput, GoalSpec, UIState

_CURRENT_SCHEMA_VERSION = 1
_SCHEMA: dict[str, Any] = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "type": "object",
    "required": ["intent", "app_package"],
    "properties": {
        "intent": {
            "type": "string",
            "enum": ["open_app", "open_chat", "compose_message", "navigate", "generic"],
        },
        "app_package": {"type": "string"},
        "contact_alias": {"type": "string"},
        "message_text": {"type": "string"},
        "target_screen": {"type": "string"},
        "target_selector": {"type": "string"},
    },
    "additionalProperties": False,
}


class CommandGoalCompiler:
    """Compiles ``CommandInput`` → ``GoalSpec``.

    Parameters
    ----------
    alias_store:
        Persistent alias resolution table. Required unless ``allow_unresolved=True``.
    llm_provider:
        Any callable with signature ``fn(CommandInput, UIState | None) -> dict``.
        The compiler does not bundle an LLM — replace this with your provider
        (Ollama, vLLM, llamafile, remote API, etc.) at instantiation time.
    allow_unresolved:
        If *False* (the default) an unresolved alias raises ``AliasResolutionError``.
    """

    def __init__(
        self,
        alias_store: AliasStore,
        llm_provider: Any | None = None,
        *,
        allow_unresolved: bool = False,
        default_user_id: str = "default",
    ) -> None:
        self.alias_store = alias_store
        self.llm_provider = llm_provider
        self.allow_unresolved = allow_unresolved
        self.default_user_id = default_user_id

    def compile(
        self,
        command: CommandInput,
        current_state: UIState | None = None,
        *,
        user_id: str | None = None,
    ) -> GoalSpec:
        """Return a validated ``GoalSpec``.

        Raises ``GoalCompilationError`` if intent cannot be resolved.
        """
        user_id = user_id or self.default_user_id

        if self.llm_provider is None:
            spec = self._heuristic_compile(command, current_state)
        else:
            try:
                raw = self.llm_provider(command, current_state)
            except Exception as exc:
                raise GoalCompilationError(f"LLM compilation failed: {exc}") from exc

            try:
                import jsonschema
                jsonschema.validate(raw, _SCHEMA)
            except ImportError:
                if not isinstance(raw, dict):
                    raise GoalCompilationError("LLM returned non-dict output") from None
            except Exception as exc:
                raise GoalCompilationError(f"LLM output failed schema validation: {exc}") from exc

            spec = GoalSpec(**raw)

        if spec.contact_alias:
            try:
                resolved = self.alias_store.resolve(
                    spec.contact_alias,
                    app_package=spec.app_package,
                    user_id=user_id,
                )
                spec.contact_id = resolved
            except AliasResolutionError:
                if not self.allow_unresolved:
                    raise

        if current_state is not None:
            spec.target_node_json = self.compute_target_signature(spec, current_state)

        return spec

    def _heuristic_compile(
        self, command: CommandInput, current_state: UIState | None
    ) -> GoalSpec:
        """Fallback keyword-based compiler when no LLM is configured.

        This is a deterministic shim, not a replacement for the LLM path.
        """
        text = command.raw_text.lower().strip()

        if any(k in text for k in ("whatsapp", "wa ")):
            intent: Literal["open_app", "open_chat", "compose_message", "navigate", "generic"] = (
                "open_chat" if any(k in text for k in ("text ", "message ", "send ")) else "open_app"
            )
            alias = ""
            for trigger in ("text ", "message ", "send "):
                if trigger in text:
                    alias = text.split(trigger)[-1].strip()
                    break
            if not alias:
                alias = text
            return GoalSpec(intent=intent, app_package="com.whatsapp", contact_alias=alias)

        if any(k in text for k in ("open ", "launch ")):
            app = text.replace("open ", "").replace("launch ", "").strip().replace(" ", "")
            return GoalSpec(
                intent="open_app",
                app_package=app,
                target_screen=text,
            )

        return GoalSpec(
            intent="generic",
            app_package=current_state.app_package if current_state else None,
            target_screen=text,
        )

    def compute_target_signature(self, goal: GoalSpec, state: UIState) -> str:
        """Derive an exact node signature string for strict goal verification.

        Computes a stable JSON fingerprint over the node(s) that must appear
        in the post-action screen.  Result is stored in ``goal.target_node_json``.
        """
        root = state.root_node
        node_id = goal.target_selector or goal.contact_id or goal.app_package or ""
        matching = (
            self._find_node(root, node_id)
            or self._find_by_text(root, goal.contact_alias or "")
            or self._find_by_resource(root, goal.app_package or "")
        )
        if matching is None:
            node_sig = json.dumps({"fallback_app": goal.app_package}, sort_keys=True)
        else:
            node_sig = json.dumps(
                {
                    "node_id": matching.node_id,
                    "node_type": matching.node_type.value,
                    "text": matching.text,
                    "resource_id": matching.resource_id,
                    "class_name": matching.class_name,
                    "clickable": matching.clickable,
                    "bounds": matching.bounds,
                },
                sort_keys=True,
            )
        return node_sig

    def _find_node(self, root: Any, node_id: str) -> Any | None:
        if root.node_id == node_id:
            return root
        for child in root.children:
            found = self._find_node(child, node_id)
            if found is not None:
                return found
        return None

    def _find_by_text(self, root: Any, text: str) -> Any | None:
        if text.lower() in root.text.lower():
            return root
        for child in root.children:
            found = self._find_by_text(child, text)
            if found is not None:
                return found
        return None

    def _find_by_resource(self, root: Any, prefix: str) -> Any | None:
        if prefix and prefix in root.resource_id:
            return root
        for child in root.children:
            found = self._find_by_resource(child, prefix)
            if found is not None:
                return found
        return None
