"""Tests for the ADB driver's parsing and command construction (no device)."""

from __future__ import annotations

from android_agent.driver.adb import _escape_input_text, find_node, parse_hierarchy
from android_agent.models import NodeType

SAMPLE_DUMP = """<?xml version='1.0' encoding='UTF-8' standalone='yes' ?>
<hierarchy rotation="0">
  <node index="0" text="" resource-id="" class="android.widget.FrameLayout"
        package="com.whatsapp" content-desc="" checkable="false" checked="false"
        clickable="false" enabled="true" focusable="false" focused="false"
        scrollable="false" long-clickable="false" password="false" selected="false"
        bounds="[0,0][1080,2340]">
    <node index="0" text="Ammi" resource-id="com.whatsapp:id/conversation_contact_name"
          class="android.widget.TextView" package="com.whatsapp" content-desc=""
          checkable="false" checked="false" clickable="true" enabled="true"
          focusable="true" focused="false" scrollable="false" long-clickable="false"
          password="false" selected="false" bounds="[150,120][500,190]"/>
    <node index="1" text="" resource-id="com.whatsapp:id/entry"
          class="android.widget.EditText" package="com.whatsapp"
          content-desc="Type a message" checkable="false" checked="false"
          clickable="true" enabled="true" focusable="true" focused="true"
          scrollable="false" long-clickable="true" password="false" selected="false"
          bounds="[0,2100][900,2250]"/>
  </node>
</hierarchy>
"""


class TestParseHierarchy:
    def test_parses_tree_shape(self) -> None:
        root = parse_hierarchy(SAMPLE_DUMP)
        assert root.node_id == "0"
        assert len(root.children) == 2

    def test_bounds_converted_to_flat_format(self) -> None:
        root = parse_hierarchy(SAMPLE_DUMP)
        assert root.bounds == "[0,0,1080,2340]"
        assert root.children[0].bounds == "[150,120,500,190]"

    def test_class_mapped_to_node_type(self) -> None:
        root = parse_hierarchy(SAMPLE_DUMP)
        assert root.children[0].node_type == NodeType.TEXT
        assert root.children[1].node_type == NodeType.EDIT_TEXT

    def test_attributes_extracted(self) -> None:
        root = parse_hierarchy(SAMPLE_DUMP)
        name = root.children[0]
        assert name.text == "Ammi"
        assert name.resource_id == "com.whatsapp:id/conversation_contact_name"
        assert name.clickable is True
        entry = root.children[1]
        assert entry.content_description == "Type a message"

    def test_node_ids_are_index_paths(self) -> None:
        root = parse_hierarchy(SAMPLE_DUMP)
        assert root.children[0].node_id == "0.0"
        assert root.children[1].node_id == "0.1"
        assert find_node(root, "0.1") is root.children[1]

    def test_find_node_missing_returns_none(self) -> None:
        root = parse_hierarchy(SAMPLE_DUMP)
        assert find_node(root, "9.9.9") is None


class TestInputEscaping:
    def test_spaces_become_percent_s(self) -> None:
        assert _escape_input_text("on my way") == "on%smy%sway"

    def test_shell_metacharacters_escaped(self) -> None:
        escaped = _escape_input_text("a&b;c")
        assert "\\&" in escaped
        assert "\\;" in escaped
