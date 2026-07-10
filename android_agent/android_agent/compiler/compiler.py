"""Command → Goal Compiler.

Converts a natural-language user command into a structured ``GoalSpec`` that
downstream components can act on and verify.

Design invariants
-----------------
- The produced spec must carry ``SuccessCriteria`` — declarative predicates a
  post-action state must satisfy. Fuzzy goal definitions are a reward-hacking
  vector, so predicates are exact substring / equality checks only.
- Criteria describe the DESIRED state, never a snapshot of the current one.
  (Snapshotting the pre-action tree made verification circular: any goal
  already visible passed trivially, any goal not yet visible could never
  pass.)
- Alias resolution is mandatory; unresolved aliases hard-fail at compile time.
- LLM output is validated against a fixed JSON schema before use.
"""

from __future__ import annotations

import re
from typing import Any, Literal

from android_agent.compiler.alias_resolver import AliasResolutionError, AliasStore
from android_agent.exceptions import GoalCompilationError
from android_agent.models import (
    CommandInput,
    GoalSpec,
    NodePredicate,
    SuccessCriteria,
    UIState,
)
from android_agent.verifier.verifier import criteria_for_goal

# Friendly app name → package. The heuristic compiler only ever emits packages
# from this table; the LLM path may emit any package it knows.
APP_PACKAGES: dict[str, str] = {
    "whatsapp": "com.whatsapp",
    "gmail": "com.google.android.gm",
    "settings": "com.android.settings",
    "phone": "com.google.android.dialer",
    "dialer": "com.google.android.dialer",
    "messages": "com.google.android.apps.messaging",
    "chrome": "com.android.chrome",
    "youtube": "com.google.android.youtube",
    "camera": "com.google.android.GoogleCamera",
    "maps": "com.google.android.apps.maps",
    "calendar": "com.google.android.calendar",
    "clock": "com.google.android.deskclock",
    "photos": "com.google.android.apps.photos",
}

_CURRENT_SCHEMA_VERSION = 2
_SCHEMA: dict[str, Any] = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "type": "object",
    "required": ["intent"],
    "properties": {
        "intent": {
            "type": "string",
            "enum": ["open_app", "open_chat", "compose_message", "navigate", "generic"],
        },
        "app_package": {"type": "string"},
        "contact_alias": {"type": "string"},
        "message_text": {"type": "string"},
        "target_screen": {"type": "string"},
        "success": {
            "type": "object",
            "properties": {
                "app_package": {"type": "string"},
                "activity_contains": {"type": "string"},
                "required_nodes": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "text_contains": {"type": "string"},
                            "content_desc_contains": {"type": "string"},
                            "resource_id_contains": {"type": "string"},
                            "clickable": {"type": "boolean"},
                        },
                        "additionalProperties": False,
                    },
                },
            },
            "additionalProperties": False,
        },
    },
    "additionalProperties": False,
}

_Intent = Literal["open_app", "open_chat", "compose_message", "navigate", "generic"]

# "text ammi on whatsapp saying I'm on my way" → alias="ammi", app="whatsapp",
# message="I'm on my way". Alias capture stops at connective words so it never
# swallows the rest of the sentence.
_CHAT_RE = re.compile(
    r"\b(?:text|message|send(?:\s+a\s+message\s+to)?)\s+"
    r"(?P<alias>.+?)"
    r"(?:\s+(?:on|in|via)\s+(?P<app>\w+))?"
    r"(?:\s+(?:saying|that|:)\s+(?P<message>.+))?$",
    re.IGNORECASE,
)
_OPEN_RE = re.compile(r"\b(?:open|launch|start)\s+(?P<app>[\w .]+)", re.IGNORECASE)


class CommandGoalCompiler:
    """Compiles ``CommandInput`` → ``GoalSpec``.

    Parameters
    ----------
    alias_store:
        Persistent alias resolution table. Required unless ``allow_unresolved=True``.
    llm_provider:
        Any callable with signature ``fn(CommandInput, UIState | None) -> dict``.
        The compiler does not bundle an LLM — pass one of the providers from
        ``android_agent.policy`` or your own.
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
        """Return a validated ``GoalSpec`` with non-empty success criteria.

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
                spec.contact_id = self.alias_store.resolve(
                    spec.contact_alias,
                    app_package=spec.app_package,
                    user_id=user_id,
                )
            except AliasResolutionError:
                if not self.allow_unresolved:
                    raise

        if spec.success.is_empty():
            spec.success = criteria_for_goal(spec)
        if spec.success.is_empty():
            raise GoalCompilationError(
                f"Could not derive success criteria for command {command.raw_text!r}; "
                "goal would be unverifiable."
            )
        return spec

    def _heuristic_compile(
        self, command: CommandInput, current_state: UIState | None
    ) -> GoalSpec:
        """Fallback keyword-based compiler when no LLM is configured.

        This is a deterministic shim, not a replacement for the LLM path.
        """
        text = command.raw_text.strip().lower()

        chat = _CHAT_RE.search(text)
        if chat:
            app_word = (chat.group("app") or ("whatsapp" if "whatsapp" in text else "")).strip()
            package = APP_PACKAGES.get(app_word)
            alias = chat.group("alias").strip()
            # "open whatsapp and text ammi" leaves "and" in front of the verb;
            # trim any leading app-opening clause remnants from the alias.
            alias = re.sub(r"^(?:and|then)\s+", "", alias)
            message = (chat.group("message") or "").strip() or None
            intent: _Intent = "compose_message" if message else "open_chat"
            return GoalSpec(
                intent=intent,
                app_package=package or APP_PACKAGES["whatsapp"],
                contact_alias=alias,
                message_text=message,
            )

        opened = _OPEN_RE.search(text)
        if opened:
            app_word = opened.group("app").strip().split(" and ")[0].strip()
            package = APP_PACKAGES.get(app_word)
            if package is None:
                raise GoalCompilationError(
                    f"Unknown app {app_word!r}. Heuristic compiler only knows: "
                    f"{', '.join(sorted(APP_PACKAGES))}. Configure an LLM provider "
                    "for arbitrary apps."
                )
            return GoalSpec(intent="open_app", app_package=package, target_screen=app_word)

        # Generic navigation within the current app: require the named screen
        # to actually appear.
        return GoalSpec(
            intent="generic",
            app_package=current_state.app_package if current_state else None,
            target_screen=text,
            success=SuccessCriteria(
                app_package=current_state.app_package if current_state else None,
                required_nodes=[NodePredicate(text_contains=text)] if text else [],
            ),
        )
