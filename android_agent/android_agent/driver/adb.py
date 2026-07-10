"""ADB-backed device driver.

Observes the device via ``uiautomator dump`` (accessibility XML) and acts via
``adb shell input``. No on-device app required — this is the fastest path to
a working demo: plug in a phone with USB debugging (or a Redroid/emulator
instance) and go. An AccessibilityService-based on-device driver can replace
this later behind the same ``DeviceDriver`` interface.
"""

from __future__ import annotations

import re
import subprocess
import time
import xml.etree.ElementTree as ET

from android_agent.driver.base import DeviceDriver
from android_agent.exceptions import SimulatorConnectionError
from android_agent.models import Action, ActionType, NodeType, UIState, UITreeNode

# uiautomator class → our coarse node types
_CLASS_TO_TYPE: dict[str, NodeType] = {
    "android.widget.EditText": NodeType.EDIT_TEXT,
    "android.widget.AutoCompleteTextView": NodeType.EDIT_TEXT,
    "android.widget.MultiAutoCompleteTextView": NodeType.EDIT_TEXT,
    "android.widget.Button": NodeType.BUTTON,
    "android.widget.ImageButton": NodeType.BUTTON,
    "android.widget.TextView": NodeType.TEXT,
    "android.widget.ImageView": NodeType.IMAGE,
    "android.widget.ListView": NodeType.LIST,
    "androidx.recyclerview.widget.RecyclerView": NodeType.RECYCLER,
    "android.widget.ScrollView": NodeType.SCROLL_VIEW,
    "android.widget.HorizontalScrollView": NodeType.SCROLL_VIEW,
    "androidx.core.widget.NestedScrollView": NodeType.SCROLL_VIEW,
}

# uiautomator bounds attr is "[l,t][r,b]"; our models use "[l,t,r,b]"
_BOUNDS_RE = re.compile(r"\[(-?\d+),(-?\d+)\]\[(-?\d+),(-?\d+)\]")
_FOCUS_RE = re.compile(r"([A-Za-z0-9_.]+)/([A-Za-z0-9_.$]+)")

_KEYEVENTS = {ActionType.BACK: "4", ActionType.HOME: "3"}


class AdbDriver(DeviceDriver):
    """Drive a device over adb (USB, emulator, or Redroid via `adb connect`)."""

    def __init__(
        self,
        serial: str | None = None,
        adb_path: str = "adb",
        settle_seconds: float = 1.0,
        timeout: float = 20.0,
    ) -> None:
        self.serial = serial
        self.adb_path = adb_path
        self.settle_seconds = settle_seconds
        self.timeout = timeout
        self._screen: tuple[int, int] | None = None

    # ------------------------------------------------------------- plumbing

    def _adb(self, *args: str) -> str:
        cmd = [self.adb_path]
        if self.serial:
            cmd += ["-s", self.serial]
        cmd += list(args)
        try:
            out = subprocess.run(
                cmd, capture_output=True, text=True, timeout=self.timeout, check=False
            )
        except FileNotFoundError as exc:
            raise SimulatorConnectionError(
                f"adb binary not found at {self.adb_path!r}; install platform-tools"
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise SimulatorConnectionError(f"adb timed out: {' '.join(args)}") from exc
        if out.returncode != 0:
            raise SimulatorConnectionError(
                f"adb {' '.join(args)} failed: {out.stderr.strip() or out.stdout.strip()}"
            )
        return out.stdout

    # ------------------------------------------------------------ observing

    def get_state(self) -> UIState:
        xml = self._dump_hierarchy()
        root = parse_hierarchy(xml)
        package, activity = self._foreground()
        return UIState(
            app_package=package,
            activity=activity,
            root_node=root,
            timestamp_ms=time.monotonic_ns() // 1_000_000,
        )

    def _dump_hierarchy(self) -> str:
        # exec-out avoids the on-device temp file dance; output is the XML
        # followed by a status line we strip.
        out = self._adb("exec-out", "uiautomator", "dump", "/dev/tty")
        start = out.find("<?xml")
        end = out.rfind("</hierarchy>")
        if start == -1 or end == -1:
            raise SimulatorConnectionError(
                f"uiautomator dump returned no hierarchy: {out[:200]!r}"
            )
        return out[start : end + len("</hierarchy>")]

    def _foreground(self) -> tuple[str, str]:
        out = self._adb("shell", "dumpsys", "window")
        for line in out.splitlines():
            if "mCurrentFocus" in line or "mFocusedApp" in line:
                match = _FOCUS_RE.search(line)
                if match:
                    return match.group(1), match.group(2)
        return "unknown", ""

    def screen_size(self) -> tuple[int, int]:
        if self._screen is None:
            out = self._adb("shell", "wm", "size")
            match = re.search(r"(\d+)x(\d+)", out)
            self._screen = (int(match.group(1)), int(match.group(2))) if match else (1080, 2340)
        return self._screen

    # --------------------------------------------------------------- acting

    def execute(self, action: Action, state: UIState) -> None:
        kind = ActionType(action.type)
        if kind == ActionType.WAIT:
            time.sleep(self.settle_seconds)
            return
        if kind in _KEYEVENTS:
            self._adb("shell", "input", "keyevent", _KEYEVENTS[kind])
        elif kind == ActionType.LAUNCH_APP:
            self._adb(
                "shell", "monkey", "-p", action.text,
                "-c", "android.intent.category.LAUNCHER", "1",
            )
        elif kind == ActionType.TYPE:
            self._adb("shell", "input", "text", _escape_input_text(action.text))
        elif kind in (ActionType.TAP, ActionType.LONG_PRESS):
            x, y = self._resolve_center(action, state)
            if kind == ActionType.TAP:
                self._adb("shell", "input", "tap", str(x), str(y))
            else:
                # long-press = swipe in place with a hold duration
                self._adb("shell", "input", "swipe", str(x), str(y), str(x), str(y), "600")
        elif kind in (ActionType.SWIPE, ActionType.SCROLL):
            self._swipe(action.swipe_direction or "up")
        time.sleep(self.settle_seconds)

    def _resolve_center(self, action: Action, state: UIState) -> tuple[int, int]:
        node = find_node(state.root_node, action.node_id)
        if node is None:
            raise SimulatorConnectionError(
                f"Node {action.node_id!r} not present in the observed state"
            )
        match = _BOUNDS_RE.match(node.bounds) if "][" in node.bounds else None
        if match:
            left, top, right, bottom = (int(g) for g in match.groups())
        else:
            parts = node.bounds.strip("[]").split(",")
            left, top, right, bottom = (int(p) for p in parts)
        return (left + right) // 2, (top + bottom) // 2

    def _swipe(self, direction: str) -> None:
        w, h = self.screen_size()
        cx, cy = w // 2, h // 2
        span_y, span_x = h // 3, w // 3
        coords = {
            "up": (cx, cy + span_y // 2, cx, cy - span_y // 2),
            "down": (cx, cy - span_y // 2, cx, cy + span_y // 2),
            "left": (cx + span_x // 2, cy, cx - span_x // 2, cy),
            "right": (cx - span_x // 2, cy, cx + span_x // 2, cy),
        }
        x1, y1, x2, y2 = coords.get(direction, coords["up"])
        self._adb("shell", "input", "swipe", str(x1), str(y1), str(x2), str(y2), "300")


# ------------------------------------------------------------------ parsing


def parse_hierarchy(xml: str) -> UITreeNode:
    """Parse a uiautomator dump into our UITreeNode tree.

    Node ids are index paths ("0.2.1") — deterministic within a single dump,
    which is all the policy needs (it re-observes before every action).
    """
    tree = ET.fromstring(xml)
    children = [_parse_node(child, str(i)) for i, child in enumerate(tree)]
    if len(children) == 1:
        return children[0]
    return UITreeNode(
        node_id="root", node_type=NodeType.VIEW, bounds=_screen_bounds(children),
        children=children,
    )


def _parse_node(elem: ET.Element, node_id: str) -> UITreeNode:
    bounds = ""
    match = _BOUNDS_RE.match(elem.get("bounds", ""))
    if match:
        left, top, right, bottom = match.groups()
        bounds = f"[{left},{top},{right},{bottom}]"
    class_name = elem.get("class", "")
    return UITreeNode(
        node_id=node_id,
        node_type=_CLASS_TO_TYPE.get(class_name, NodeType.VIEW),
        text=elem.get("text", ""),
        content_description=elem.get("content-desc", ""),
        resource_id=elem.get("resource-id", ""),
        class_name=class_name,
        clickable=elem.get("clickable") == "true",
        checkable=elem.get("checkable") == "true",
        checked=elem.get("checked") == "true",
        enabled=elem.get("enabled", "true") == "true",
        visible=True,  # uiautomator only dumps visible nodes
        bounds=bounds,
        children=[
            _parse_node(child, f"{node_id}.{i}") for i, child in enumerate(elem)
        ],
    )


def _screen_bounds(children: list[UITreeNode]) -> str:
    for child in children:
        if child.bounds:
            return child.bounds
    return ""


def find_node(root: UITreeNode, node_id: str) -> UITreeNode | None:
    if root.node_id == node_id:
        return root
    for child in root.children:
        found = find_node(child, node_id)
        if found is not None:
            return found
    return None


def _escape_input_text(text: str) -> str:
    """Escape a payload for `adb shell input text` (spaces become %s)."""
    escaped = text
    for ch in ("\\", "\"", "'", "(", ")", "&", ";", "|", "<", ">", "$", "`"):
        escaped = escaped.replace(ch, "\\" + ch)
    return escaped.replace(" ", "%s")
