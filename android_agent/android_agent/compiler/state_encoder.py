"""Accessibility-tree state encoder.

Converts a ``UIState`` (LXML tree of accessibility nodes) into a compact
token sequence consumable by a sequence model.
"""

from __future__ import annotations

from android_agent.models import UIState, UITreeNode


class StateEncoder:
    """Encodes a ``UIState`` into a newline-delimited textual representation.

    Design
    ------
    Uses only structure explicitly surfaced by ``AccessibilityService`` — no
    vision encoder. The encoding is lossy in a controlled way: node text and
    resource IDs are preserved; pixel geometry is represented as coarse
    sector tags (top-left, center, etc.) so spatial reasoning generalizes
    across screen sizes and form factors.
    """

    SECTOR_MAP: dict[str, int] = {}

    @classmethod
    def _init_sectors(cls) -> None:
        if cls.SECTOR_MAP:
            return
        tag_idx = 0
        for h in ("top", "mid", "bot"):
            for w in ("left", "center", "right"):
                cls.SECTOR_MAP[f"{h}-{w}"] = tag_idx
                tag_idx += 1
        cls.SECTOR_MAP["unknown"] = tag_idx

    def __init__(self, max_nodes: int = 256, include_children: bool = True) -> None:
        self.max_nodes = max_nodes
        self.include_children = include_children
        self._init_sectors()

    @staticmethod
    def _parse_bounds(bounds_str: str) -> tuple[str, str, str, str]:
        """Parse '[l,t,r,b]' into (left, top, right, bottom)."""
        clean = bounds_str.strip("[]")
        parts = clean.split(",")
        if len(parts) == 4:
            return parts[0].strip(), parts[1].strip(), parts[2].strip(), parts[3].strip()
        return "", "", "", ""

    def _sector(self, bounds_str: str) -> str:
        left, top, right, bottom = self._parse_bounds(bounds_str)
        try:
            mid_x = (int(left) + int(right)) / 2
            mid_y = (int(top) + int(bottom)) / 2
            img_w = max(1, int(right) - int(left))
            img_h = max(1, int(bottom) - int(top))
            horiz = "left" if mid_x < img_w * 0.33 else "right" if mid_x > img_w * 0.67 else "center"
            vert = "top" if mid_y < img_h * 0.33 else "bot" if mid_y > img_h * 0.67 else "mid"
            return f"{vert}-{horiz}"
        except (ValueError, ZeroDivisionError):
            return "unknown"

    def _encode_node(self, node: UITreeNode, depth: int = 0) -> str:
        indent = "  " * depth
        parts: list[str] = [
            f"{indent}<{node.node_type.value}",
            f"id={node.node_id}",
        ]
        if node.text:
            safe = node.text.replace("\n", " ").replace("'", "")
            parts.append(f"text='{safe}'")
        if node.resource_id:
            parts.append(f"rid={node.resource_id.split('.')[-1]}")
        if node.content_description:
            safe_cd = node.content_description.replace("'", "")
            parts.append(f"cd='{safe_cd}'")
        parts.append(f"clickable={'Y' if node.clickable else 'N'}")
        if node.bounds:
            parts.append(f"sector={self._sector(node.bounds)}")
        if not node.enabled or not node.visible:
            parts.append("disabled" if not node.enabled else "invisible")
        header = " ".join(parts)

        if self.include_children and node.children:
            child_lines = [self._encode_node(c, depth + 1) for c in node.children[: self.max_nodes]]
            return f"{header}>\n" + "\n".join(child_lines) + f"\n{indent}</{node.node_type.value}>"
        return f"{header} />"

    def encode(self, state: UIState) -> str:
        lines: list[str] = [
            f"<state app={state.app_package}",
        ]
        if state.activity:
            lines[-1] += f" activity={state.activity.split('.')[-1]}"
        if state.screenshot_hash:
            lines.append(f"  screenshot_sha256={state.screenshot_hash[:16]}")
        lines.append(
            self._encode_node(state.root_node),
        )
        return "\n".join(lines)

    def encode_sequence(self, states: list[UIState]) -> str:
        return "\n\n".join(self.encode(s) for s in states)

    def node_count(self, state: UIState) -> int:
        def count(node: UITreeNode) -> int:
            return 1 + sum(count(c) for c in node.children)
        return count(state.root_node)
