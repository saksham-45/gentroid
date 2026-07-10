"""Core data models and type aliases shared across the package."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field


class ActionType(StrEnum):
    TAP = "tap"
    LONG_PRESS = "long_press"
    SWIPE = "swipe"
    TYPE = "type"
    BACK = "back"
    HOME = "home"
    SCROLL = "scroll"
    WAIT = "wait"
    LAUNCH_APP = "launch_app"


class NodeType(StrEnum):
    VIEW = "view"
    TEXT = "text"
    BUTTON = "button"
    EDIT_TEXT = "edit_text"
    IMAGE = "image"
    LIST = "list"
    ITEM = "item"
    SCROLL_VIEW = "scroll_view"
    RECYCLER = "recycler"


class UITreeNode(BaseModel):
    node_id: str = Field(description="Stable accessibility node ID from the view hierarchy")
    node_type: NodeType
    text: str = Field(default="")
    content_description: str = Field(default="")
    resource_id: str = Field(default="")
    class_name: str = Field(default="")
    clickable: bool = False
    checkable: bool = False
    checked: bool = False
    enabled: bool = True
    visible: bool = True
    bounds: str = Field(default="", description="bracket notation [l,t,r,b]")
    parent_id: str | None = None
    children: list[UITreeNode] = Field(default_factory=list)


class UIState(BaseModel):
    app_package: str = Field(description="Foreground package, e.g. com.whatsapp")
    activity: str = Field(default="")
    screenshot_hash: str = Field(default="", description="SHA-256 of screenshot pixels for OOD detection")
    root_node: UITreeNode
    timestamp_ms: int = Field(description="Monotonic device timestamp")


class Action(BaseModel):
    type: ActionType
    node_id: str = Field(default="", description="Target node for node-dependent actions")
    text: str = Field(default="", description="Text payload for TYPE, package name for LAUNCH_APP")
    swipe_direction: str = Field(default="", description="up/down/left/right")
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)

    model_config = {"use_enum_values": True}


class NodePredicate(BaseModel):
    """Exact-match condition that some node in the post-action tree must satisfy.

    All set fields must match the SAME node. Matching is exact
    case-insensitive substring on the text fields and exact equality on the
    rest — deliberately no fuzzy/embedding matching (reward-hacking vector).
    """

    text_contains: str | None = None
    content_desc_contains: str | None = None
    resource_id_contains: str | None = None
    node_type: NodeType | None = None
    clickable: bool | None = None


class SuccessCriteria(BaseModel):
    """Declarative post-conditions a state must satisfy for the goal to count.

    Unlike a pre-action node snapshot, predicates are computable before the
    target screen has ever been seen — they describe what must become true,
    not what currently is.
    """

    app_package: str | None = Field(default=None, description="Required foreground package")
    activity_contains: str | None = None
    required_nodes: list[NodePredicate] = Field(default_factory=list)

    def is_empty(self) -> bool:
        return (
            self.app_package is None
            and self.activity_contains is None
            and not self.required_nodes
        )


class GoalSpec(BaseModel):
    intent: Literal["open_app", "open_chat", "compose_message", "navigate", "generic"]
    app_package: str | None = None
    contact_alias: str | None = None
    contact_id: str | None = None
    message_text: str | None = None
    target_screen: str | None = None
    success: SuccessCriteria = Field(default_factory=SuccessCriteria)


class CommandInput(BaseModel):
    raw_text: str = Field(description="Raw user command (typed or transcribed)")
    source: Literal["text", "voice"] = "text"
    device_timestamp_ms: int


class StepRecord(BaseModel):
    """One observe→act step, kept for the policy prompt and trace logging."""

    action: Action
    reasoning: str = ""
    app_package: str = ""


class ActionTrace(BaseModel):
    trace_id: str = Field(description="UUID for this execution attempt")
    command: CommandInput
    goal: GoalSpec
    steps: list[StepRecord] = Field(default_factory=list)
    goal_verified: bool = False
    verification_error: str | None = None
    num_steps: int = 0
    success: bool = False
    aborted: bool = False
    aborted_reason: str | None = None


class RewardBreakdown(BaseModel):
    steps_penalty: float = 0.0
    goal_bonus: float = 0.0
    kl_penalty: float = 0.0
    total: float = 0.0
