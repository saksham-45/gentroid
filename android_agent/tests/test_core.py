"""Comprehensive unit tests for core components."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from android_agent.compiler.alias_resolver import AliasStore
from android_agent.compiler.compiler import CommandGoalCompiler
from android_agent.compiler.state_encoder import StateEncoder
from android_agent.exceptions import (
    AliasResolutionError,
    GoalCompilationError,
    GoalVerificationError,
)
from android_agent.models import (
    CommandInput,
    GoalSpec,
    NodePredicate,
    NodeType,
    SuccessCriteria,
    UIState,
    UITreeNode,
)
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


def make_state(root: UITreeNode, app: str = "com.test.app", activity: str = "") -> UIState:
    return UIState(app_package=app, activity=activity, root_node=root, timestamp_ms=0)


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

    def test_exact_app_match_beats_wildcard(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            with AliasStore(Path(tmpdir) / "aliases.db") as store:
                store.upsert("mom", "wildcard_id", "*")
                store.upsert("mom", "whatsapp_id", "com.whatsapp")
                assert store.resolve("mom", "com.whatsapp") == "whatsapp_id"
                assert store.resolve("mom", "com.telegram") == "wildcard_id"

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

    def test_sector_is_screen_relative(self) -> None:
        # A small node at the top-left of a 1080x2340 screen must encode as
        # top-left; the old node-relative math put everything in bot-right.
        child = make_node("c", text="menu", bounds="[10,10,110,110]")
        root = make_node("r", bounds="[0,0,1080,2340]", children=[child])
        encoded = StateEncoder().encode(make_state(root))
        assert "sector=top-left" in encoded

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
    def _goal(self, criteria: SuccessCriteria) -> GoalSpec:
        return GoalSpec(intent="generic", success=criteria)

    def test_app_package_match(self) -> None:
        state = make_state(make_node("n1"), app="com.whatsapp")
        goal = self._goal(SuccessCriteria(app_package="com.whatsapp"))
        GoalVerifier().verify(goal, state)

    def test_app_mismatch(self) -> None:
        state = make_state(make_node("n1"), app="com.other")
        goal = self._goal(SuccessCriteria(app_package="com.test"))
        with pytest.raises(GoalVerificationError):
            GoalVerifier().verify(goal, state)

    def test_node_predicate_matches_deep_node(self) -> None:
        chat_title = make_node("t", text="Ammi", node_type=NodeType.TEXT)
        root = make_node("r", children=[make_node("mid", children=[chat_title])])
        state = make_state(root, app="com.whatsapp")
        goal = self._goal(
            SuccessCriteria(
                app_package="com.whatsapp",
                required_nodes=[NodePredicate(text_contains="ammi")],
            )
        )
        assert GoalVerifier().is_satisfied(goal, state)

    def test_all_fields_must_match_same_node(self) -> None:
        # "send" text on one node, clickable on another — predicate requiring
        # both on one node must fail.
        text_node = make_node("a", text="Send", clickable=False)
        button = make_node("b", text="other", clickable=True)
        root = make_node("r", children=[text_node, button])
        state = make_state(root)
        goal = self._goal(
            SuccessCriteria(
                required_nodes=[NodePredicate(text_contains="send", clickable=True)]
            )
        )
        assert not GoalVerifier().is_satisfied(goal, state)

    def test_missing_predicate_fails(self) -> None:
        state = make_state(make_node("n1", text="Home"), app="com.whatsapp")
        goal = self._goal(
            SuccessCriteria(
                app_package="com.whatsapp",
                required_nodes=[NodePredicate(text_contains="ammi")],
            )
        )
        failure = GoalVerifier().explain_failure(goal, state)
        assert failure is not None and "predicate" in failure

    def test_empty_criteria_never_verify(self) -> None:
        state = make_state(make_node("n1"))
        goal = self._goal(SuccessCriteria())
        with pytest.raises(GoalVerificationError):
            GoalVerifier().verify(goal, state)

    def test_activity_substring(self) -> None:
        state = make_state(make_node("n1"), app="com.whatsapp", activity="com.whatsapp.Conversation")
        goal = self._goal(
            SuccessCriteria(app_package="com.whatsapp", activity_contains="conversation")
        )
        assert GoalVerifier().is_satisfied(goal, state)


class TestCommandGoalCompiler:
    @pytest.fixture()
    def store(self, tmp_path: Path) -> AliasStore:
        db = tmp_path / "aliases.db"
        store = AliasStore(db)
        store.bootstrap_seed(
            [{"alias": "ammi", "identifier": "contact.123", "app_package": "com.whatsapp"}]
        )
        return store

    def _cmd(self, text: str) -> CommandInput:
        return CommandInput(raw_text=text, device_timestamp_ms=0)

    def test_resolve_alias(self, store: AliasStore) -> None:
        compiler = CommandGoalCompiler(alias_store=store)
        goal = compiler.compile(self._cmd("open whatsapp and text ammi"))
        assert goal.contact_id == "contact.123"
        assert goal.app_package == "com.whatsapp"
        assert goal.contact_alias == "ammi"

    def test_alias_extraction_stops_at_app_clause(self, store: AliasStore) -> None:
        compiler = CommandGoalCompiler(alias_store=store)
        goal = compiler.compile(self._cmd("text ammi on whatsapp"))
        assert goal.contact_alias == "ammi"
        assert goal.app_package == "com.whatsapp"

    def test_message_extraction(self, store: AliasStore) -> None:
        compiler = CommandGoalCompiler(alias_store=store)
        goal = compiler.compile(self._cmd("text ammi on whatsapp saying I am on my way"))
        assert goal.intent == "compose_message"
        assert goal.message_text == "i am on my way"

    def test_missing_alias_raises(self, store: AliasStore) -> None:
        compiler = CommandGoalCompiler(alias_store=store, allow_unresolved=False)
        with pytest.raises(AliasResolutionError):
            compiler.compile(self._cmd("open whatsapp and text stranger"))

    def test_heuristic_open_app_maps_package(self, store: AliasStore) -> None:
        compiler = CommandGoalCompiler(alias_store=store)
        goal = compiler.compile(self._cmd("open gmail"))
        assert goal.intent == "open_app"
        assert goal.app_package == "com.google.android.gm"
        assert goal.success.app_package == "com.google.android.gm"

    def test_unknown_app_raises(self, store: AliasStore) -> None:
        compiler = CommandGoalCompiler(alias_store=store)
        with pytest.raises(GoalCompilationError):
            compiler.compile(self._cmd("open definitely_not_an_app"))

    def test_criteria_never_empty(self, store: AliasStore) -> None:
        compiler = CommandGoalCompiler(alias_store=store)
        goal = compiler.compile(self._cmd("open whatsapp and text ammi"))
        assert not goal.success.is_empty()
        assert goal.success.app_package == "com.whatsapp"
        assert any(p.text_contains == "ammi" for p in goal.success.required_nodes)

    def test_llm_output_used_when_provider_configured(self, store: AliasStore) -> None:
        def fake_llm(command, state):
            return {
                "intent": "open_app",
                "app_package": "com.spotify.music",
                "success": {"app_package": "com.spotify.music"},
            }

        compiler = CommandGoalCompiler(alias_store=store, llm_provider=fake_llm)
        goal = compiler.compile(self._cmd("play some music"))
        assert goal.app_package == "com.spotify.music"

    def test_llm_schema_violation_raises(self, store: AliasStore) -> None:
        def bad_llm(command, state):
            return {"intent": "hack_the_planet"}

        compiler = CommandGoalCompiler(alias_store=store, llm_provider=bad_llm)
        with pytest.raises(GoalCompilationError):
            compiler.compile(self._cmd("do something"))
