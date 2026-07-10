"""Accessibility-tree state encoder.

Converts a ``UIState`` (tree of accessibility nodes) into a compact,
newline-delimited textual representation consumable by an LLM policy or a
small sequence model.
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
    sector tags (top-left, center, etc.) relative to the SCREEN so spatial
    reasoning generalizes across screen sizes and form factors.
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
        self.max_nodes = max_nodes  # global budget across the whole tree
        self.include_children = include_children
        self._init_sectors()

    @staticmethod
    def _parse_bounds(bounds_str: str) -> tuple[int, int, int, int] | None:
        """Parse '[l,t,r,b]' into ints, or None if malformed."""
        parts = bounds_str.strip("[]").split(",")
        if len(parts) != 4:
            return None
        try:
            left, top, right, bottom = (int(p.strip()) for p in parts)
        except ValueError:
            return None
        return left, top, right, bottom

    def _sector(self, bounds_str: str, screen_w: int, screen_h: int) -> str:
        parsed = self._parse_bounds(bounds_str)
        if parsed is None or screen_w <= 0 or screen_h <= 0:
            return "unknown"
        left, top, right, bottom = parsed
        # Node midpoint relative to the screen, NOT the node's own extent —
        # dividing by the node's own width put everything in "bot-right".
        mid_x = (left + right) / 2
        mid_y = (top + bottom) / 2
        horiz = "left" if mid_x < screen_w * 0.33 else "right" if mid_x > screen_w * 0.67 else "center"
        vert = "top" if mid_y < screen_h * 0.33 else "bot" if mid_y > screen_h * 0.67 else "mid"
        return f"{vert}-{horiz}"

    def _encode_node(
        self,
        node: UITreeNode,
        screen_w: int,
        screen_h: int,
        depth: int,
        budget: list[int],
    ) -> str | None:
        if budget[0] <= 0:
            return None
        budget[0] -= 1

        indent = "  " * depth
        parts: list[str] = [
            f"{indent}<{node.node_type.value}",
            f"id={node.node_id}",
        ]
        if node.text:
            safe = node.text.replace("\n", " ").replace("'", "")
            parts.append(f"text='{safe}'")
        if node.resource_id:
            parts.append(f"rid={node.resource_id.split('/')[-1]}")
        if node.content_description:
            safe_cd = node.content_description.replace("'", "")
            parts.append(f"cd='{safe_cd}'")
        parts.append(f"clickable={'Y' if node.clickable else 'N'}")
        if node.bounds:
            parts.append(f"sector={self._sector(node.bounds, screen_w, screen_h)}")
        if not node.enabled or not node.visible:
            parts.append("disabled" if not node.enabled else "invisible")
        header = " ".join(parts)

        if self.include_children and node.children:
            child_lines = []
            for child in node.children:
                encoded = self._encode_node(child, screen_w, screen_h, depth + 1, budget)
                if encoded is None:
                    break
                child_lines.append(encoded)
            if child_lines:
                return f"{header}>\n" + "\n".join(child_lines) + f"\n{indent}</{node.node_type.value}>"
        return f"{header} />"

    def encode(self, state: UIState) -> str:
        # The root node is (nearly always) full-screen; its bounds stand in
        # for the display size so the encoder needs no extra plumbing.
        root_bounds = self._parse_bounds(state.root_node.bounds) if state.root_node.bounds else None
        if root_bounds:
            screen_w = root_bounds[2] - root_bounds[0]
            screen_h = root_bounds[3] - root_bounds[1]
        else:
            screen_w = screen_h = 0

        lines: list[str] = [f"<state app={state.app_package}"]
        if state.activity:
            lines[-1] += f" activity={state.activity.split('.')[-1]}"
        if state.screenshot_hash:
            lines.append(f"  screenshot_sha256={state.screenshot_hash[:16]}")
        budget = [self.max_nodes]
        encoded_root = self._encode_node(state.root_node, screen_w, screen_h, 0, budget)
        if encoded_root:
            lines.append(encoded_root)
        return "\n".join(lines)

    def encode_sequence(self, states: list[UIState]) -> str:
        return "\n\n".join(self.encode(s) for s in states)

    def node_count(self, state: UIState) -> int:
        def count(node: UITreeNode) -> int:
            return 1 + sum(count(c) for c in node.children)

        return count(state.root_node)
