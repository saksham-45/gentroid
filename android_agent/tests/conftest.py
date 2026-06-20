"""Shared fixtures for all test modules."""

from __future__ import annotations

from pathlib import Path

import pytest

from android_agent.compiler.alias_resolver import AliasStore


@pytest.fixture()
def alias_db(tmp_path: Path) -> Path:
    return tmp_path / "aliases.db"


@pytest.fixture()
def alias_store(tmp_path: Path) -> AliasStore:
    db = tmp_path / "aliases.db"
    return AliasStore(db)


@pytest.fixture()
def seeded_alias_store(alias_store: AliasStore) -> AliasStore:
    alias_store.bootstrap_seed([
        {"alias": "ammi", "identifier": "contact.123", "app_package": "com.whatsapp"},
        {"alias": "dad",  "identifier": "contact.456", "app_package": "com.whatsapp"},
        {"alias": "mom",  "identifier": "contact.789", "app_package": "com.whatsapp"},
    ])
    return alias_store
