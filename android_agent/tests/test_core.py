"""Comprehensive unit tests for core components."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from android_agent.compiler.alias_resolver import AliasStore
from android_agent.compiler.compiler import CommandGoalCompiler, CommandInput, GoalSpec, UIState
from android_agent.compiler.state_encoder import StateEncoder
from android_agent.exceptions import (
    AliasResolutionError,
    GoalVerificationError,
)
from android_agent.models import NodeType, UITreeNode
from android_agent.verifier.verifier import GoalVerifier


def make_node(
    node_id: str,
    node_type: NodeType = NodeType.VIEW,
    text: str = "",
    resource_id: str = "",
    content_description: str = "",
    clickable: bool = False,
    enabled: bool = True,
    visible: bool = True,
    children: list | None = None,
    bounds: str = "[0,0,100,100]",
) -> UITreeNode:
    return UITreeNode(
        node_id=node_id,
        node_type=node_type,
        text=text,
        resource_id=resource_id,
        content_description=content_description,
        clickable=clickable,
        checkable=False,
        checked=False,
        enabled=enabled,
        visible=visible,
        bounds=bounds,
        children=children or [],
    )


def make_state(root: UITreeNode, app: str = "com.test.app") -> UIState:
    return UIState(app_package=app, root_node=root, timestamp_ms=0)


class TestAliasStore:
    def test_upsert_then_resolve(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db = Path(tmpdir) / "aliases.db"
            with AliasStore(db) as store:
                store.upsert("ammi", "contact.123", "com.whatsapp")
                assert store.resolve("ammi", "com.whatsapp") == "contact.123"

    def test_resolve_missing_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            with AliasStore(Path(tmpdir) / "aliases.db") as store:
                with pytest.raises(AliasResolutionError):
                    store.resolve("nobody", "com.whatsapp")

    def test_update_overwrites_previous(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db = Path(tmpdir) / "aliases.db"
            with AliasStore(db) as store:
                store.upsert("ammi", "v1", "com.whatsapp")
                store.upsert("ammi", "v2", "com.whatsapp")
                assert store.resolve("ammi", "com.whatsapp") == "v2"

    def test_user_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db = Path(tmpdir) / "aliases.db"
            with AliasStore(db) as store:
                store.upsert("x", "id_a", "com.app", user_id="alice")
                store.upsert("x", "id_b", "com.app", user_id="bob")
                assert store.resolve("x", "com.app", user_id="alice") == "id_a"
                assert store.resolve("x", "com.app", user_id="bob") == "id_b"

    def test_bootstrap_seed_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db = Path(tmpdir) / "aliases.db"
            with AliasStore(db) as store:
                store.bootstrap_seed([{"alias": "a", "identifier": "1"}])
                store.bootstrap_seed([{"alias": "a", "identifier": "2"}])
                assert store.resolve("a", "*") == "2"

    def test_export_import_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db1 = Path(tmpdir) / "a.db"
            db2 = Path(tmpdir) / "b.db"
            with AliasStore(db1) as src:
                src.upsert("k", "v", "com.app")
            with AliasStore(db2) as dst:
                with AliasStore(db1) as src:
                    dst.import_(src.export())
                with AliasStore(db1) as src:
                    assert dst.resolve("k", "com.app") == src.resolve("k", "com.app")

    def test_case_insensitive_alias(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            with AliasStore(Path(tmpdir) / "aliases.db") as store:
                store.upsert("Mom", "contact.7", "com.whatsapp")
                assert store.resolve("mom", "com.whatsapp") == "contact.7"

    def test_resolution_log(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db = Path(tmpdir) / "aliases.db"
            with AliasStore(db) as store:
                store.upsert("dad", "id_dad", "com.whatsapp")
                rows = [
                    (r["alias"], r["identifier"])
                    for r in store._conn.execute(
                        "SELECT alias, identifier FROM resolution_log"
                    ).fetchall()
                ]
                assert rows == [("dad", "id_dad")]

    def test_multiple_apps_same_alias(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            with AliasStore(Path(tmpdir) / "aliases.db") as store:
                store.upsert("bob", "bob_wa", "com.whatsapp")
                store.upsert("bob", "bob_tg", "com.telegram")
                assert store.resolve("bob", "com.whatsapp") == "bob_wa"
                assert store.resolve("bob", "com.telegram") == "bob_tg"


class TestStateEncoder:
    def test_basic_encode(self) -> None:
        root = make_node("n1", text="Hello", clickable=True, bounds="[0,0,100,200]")
        state = make_state(root)
        encoded = StateEncoder().encode(state)
        assert "com.test.app" in encoded
        assert "Hello" in encoded
        assert "n1" in encoded

    def test_children_recursion(self) -> None:
        child = make_node("child", text="item", clickable=False)
        parent = make_node("parent", clickable=True, children=[child])
        state = make_state(parent)
        encoded = StateEncoder().encode(state)
        assert "parent" in encoded
        assert "child" in encoded
        assert "item" in encoded

    def test_bounds_parsing(self) -> None:
        root = make_node("n", bounds="[0,0,1080,2340]")
        state = make_state(root)
        encoded = StateEncoder().encode(state)
        assert "sector" in encoded

    def test_malformed_bounds(self) -> None:
        root = make_node("n", bounds="not_valid")
        state = make_state(root)
        encoded = StateEncoder().encode(state)
        assert "sector=unknown" in encoded

    def test_disabled_flag(self) -> None:
        root = make_node("n", enabled=False)
        state = make_state(root)
        encoded = StateEncoder().encode(state)
        assert "disabled" in encoded

    def test_max_nodes_truncation(self) -> None:
        children = [make_node(f"c{i}", clickable=False) for i in range(30)]
        root = make_node("r", clickable=False, children=children)
        state = make_state(root)
        encoder = StateEncoder(max_nodes=5)
        encoded = encoder.encode(state)
        assert "c5" not in encoded

    def test_node_count(self) -> None:
        children = [make_node(f"c{i}") for i in range(5)]
        root = make_node("r", children=children)
        state = make_state(root)
        assert StateEncoder().node_count(state) == 6

    def test_contact_description_encoded(self) -> None:
        root = make_node("n", content_description="profile picture", clickable=True)
        state = make_state(root)
        encoded = StateEncoder().encode(state)
        assert "cd='profile picture'" in encoded


class TestGoalVerifier:
    def test_exact_match_success(self) -> None:
        node = make_node("n1", text="Send", clickable=True)
        state = make_state(node)
        spec = GoalSpec(
            intent="open_app",
            app_package="com.test",
            target_node_json=json.dumps({
                "node_id": "n1",
                "node_type": "view",
                "text": "Send",
                "resource_id": "",
                "clickable": True,
                "bounds": "[0,0,100,100]",
            }, sort_keys=True),
        )
        GoalVerifier().verify(spec, state)

    def test_app_mismatch(self) -> None:
        state = make_state(make_node("n1"), app="com.other")
        verifier = GoalVerifier()
        with pytest.raises(GoalVerificationError):
            verifier.verify(
                GoalSpec(intent="open_app", app_package="com.test", target_node_json=""),
                state,
            )

    def test_node_id_not_found(self) -> None:
        root = make_node("n1")
        state = make_state(root)
        verifier = GoalVerifier()
        with pytest.raises(GoalVerificationError):
            verifier.verify(
                GoalSpec(
                    intent="open_app",
                    app_package="com.test",
                    target_node_json=json.dumps({"node_id": "missing"}, sort_keys=True),
                ),
                state,
            )

    def test_bounds_tolerance(self) -> None:
        node = make_node("n1", bounds="[0,0,100,100]")
        state = make_state(node)
        verifier = GoalVerifier(bounds_tolerance_px=10)
        spec = GoalSpec(
            intent="open_app",
            app_package="com.test",
            target_node_json=json.dumps({
                "node_id": "n1",
                "node_type": "view",
                "text": "",
                "resource_id": "",
                "clickable": False,
                "bounds": "[3,3,103,103]",
            }, sort_keys=True),
        )
        verifier.verify(spec, state)

    def test_bounds_exceed_tolerance(self) -> None:
        node = make_node("n1", bounds="[0,0,100,100]")
        state = make_state(node)
        verifier = GoalVerifier(bounds_tolerance_px=2)
        spec = GoalSpec(
            intent="open_app",
            app_package="com.test",
            target_node_json=json.dumps({
                "node_id": "n1",
                "node_type": "view",
                "text": "",
                "resource_id": "",
                "clickable": False,
                "bounds": "[0,0,200,100]",
            }, sort_keys=True),
        )
        with pytest.raises(GoalVerificationError):
            verifier.verify(spec, state)

    def test_text_mismatch(self) -> None:
        node = make_node("n1", text="Hello")
        state = make_state(node)
        verifier = GoalVerifier()
        spec = GoalSpec(
            intent="open_app",
            app_package="com.test",
            target_node_json=json.dumps({
                "node_id": "n1",
                "node_type": "view",
                "text": "Wrong",
                "resource_id": "",
                "clickable": False,
                "bounds": "[0,0,100,100]",
            }, sort_keys=True),
        )
        with pytest.raises(GoalVerificationError):
            verifier.verify(spec, state)


class TestCommandGoalCompiler:
    @pytest.fixture()
    def store(self, tmp_path: Path) -> AliasStore:
        db = tmp_path / "aliases.db"
        store = AliasStore(db)
        store.bootstrap_seed([{"alias": "ammi", "identifier": "contact.123", "app_package": "com.whatsapp"}])
        return store

    def test_resolve_alias(self, store: AliasStore) -> None:
        compiler = CommandGoalCompiler(alias_store=store)
        cmd = CommandInput(raw_text="open whatsapp and text ammi", device_timestamp_ms=0)
        goal = compiler.compile(cmd, None)
        assert goal.contact_id == "contact.123"
        assert goal.app_package == "com.whatsapp"

    def test_missing_alias_raises(self, store: AliasStore) -> None:
        compiler = CommandGoalCompiler(alias_store=store, allow_unresolved=False)
        cmd = CommandInput(raw_text="open whatsapp and text stranger", device_timestamp_ms=0)
        with pytest.raises(AliasResolutionError):
            compiler.compile(cmd)

    def test_heuristic_open_app(self, store: AliasStore) -> None:
        compiler = CommandGoalCompiler(alias_store=store)
        cmd = CommandInput(raw_text="open gmail", device_timestamp_ms=0)
        goal = compiler.compile(cmd)
        assert goal.intent == "open_app"
        assert goal.app_package == "gmail"

    def test_signature_computed(self, store: AliasStore) -> None:
        compiler = CommandGoalCompiler(alias_store=store)
        root = make_node("n1", text="Chat", clickable=True, bounds="[10,20,100,200]")
        state = make_state(root, app="com.whatsapp")
        cmd = CommandInput(raw_text="open gmail", device_timestamp_ms=0)
        goal = compiler.compile(cmd, state)
        assert goal.target_node_json
        parsed = json.loads(goal.target_node_json)
        assert parsed["node_id"] == "n1"
        assert parsed["text"] == "Chat"
