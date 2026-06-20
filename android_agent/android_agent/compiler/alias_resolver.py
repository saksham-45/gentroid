"""Contact alias resolution.

Stores persistent mappings from user-defined aliases to contact identifiers.
Resolution data lives outside model weights so it is never silently reset
during merging, distillation, or fine-tune.
"""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from typing import Any

from android_agent.exceptions import AliasResolutionError


class AliasStore:
    """SQLite-backed alias lookup table.

    Tables
    ------
    aliases(id, alias, identifier, app_package, user_id)
    resolution_log(id, alias, identifier, app_package, timestamp_ms)

    All lookups are exact; fuzzy matching is intentionally not supported.
    """

    def __init__(self, db_path: str | os.PathLike[str]) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(
            str(self.db_path), check_same_thread=False, isolation_level=None
        )
        self._conn.row_factory = sqlite3.Row
        self._migrate()

    def _migrate(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS aliases (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                alias       TEXT NOT NULL,
                identifier  TEXT NOT NULL,
                app_package TEXT NOT NULL,
                user_id     TEXT NOT NULL DEFAULT 'default',
                UNIQUE(alias, app_package, user_id)
            );
            CREATE TABLE IF NOT EXISTS resolution_log (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                alias       TEXT NOT NULL,
                identifier  TEXT NOT NULL,
                app_package TEXT NOT NULL,
                timestamp_ms INTEGER NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_aliases_lookup
                ON aliases (alias, app_package, user_id);
            """
        )

    def upsert(
        self, alias: str, identifier: str, app_package: str, user_id: str = "default"
    ) -> None:
        """Insert or update a mapping, logging the resolution event."""
        self._conn.execute(
            """
            INSERT INTO aliases (alias, identifier, app_package, user_id)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(alias, app_package, user_id) DO UPDATE
              SET identifier = excluded.identifier
            """,
            (alias.lower().strip(), identifier, app_package, user_id),
        )
        self._conn.execute(
            """
            INSERT INTO resolution_log (alias, identifier, app_package, timestamp_ms)
            VALUES (?, ?, ?, strftime('%s', 'now') * 1000)
            """,
            (alias.lower().strip(), identifier, app_package),
        )

    def resolve(self, alias: str, app_package: str | None, user_id: str = "default") -> str:
        """Return the identifier for ``alias`` or raise ``AliasResolutionError``."""
        rows = self._conn.execute(
            """
            SELECT identifier FROM aliases
            WHERE alias = ? AND app_package = ? AND user_id = ?
               OR alias = ? AND app_package = '*' AND user_id = ?
               OR alias = ? AND app_package IS NULL AND user_id = ?
            """,
            (
                alias.lower().strip(),
                app_package,
                user_id,
                alias.lower().strip(),
                user_id,
                alias.lower().strip(),
                user_id,
            ),
        ).fetchall()

        if not rows:
            raise AliasResolutionError(
                f"Alias '{alias}' not found for app_package={app_package!r} (user={user_id!r}). "
                "Please seed the alias table during onboarding."
            )

        return rows[0]["identifier"]

    def bootstrap_seed(self, mappings: list[dict[str, str]]) -> None:
        """Bulk-seed the store, ignoring duplicates."""
        for row in mappings:
            self.upsert(
                alias=row["alias"],
                identifier=row["identifier"],
                app_package=row.get("app_package", "*"),
                user_id=row.get("user_id", "default"),
            )

    def export(self) -> list[dict[str, str]]:
        return [
            dict(row)
            for row in self._conn.execute(
                "SELECT alias, identifier, app_package, user_id FROM aliases"
            ).fetchall()
        ]

    def import_(self, rows: list[dict[str, str]]) -> None:
        for row in rows:
            self._conn.execute(
                """
                INSERT OR IGNORE INTO aliases (alias, identifier, app_package, user_id)
                VALUES (?, ?, ?, ?)
                """,
                (
                    row["alias"].lower().strip(),
                    row["identifier"],
                    row.get("app_package", "*"),
                    row.get("user_id", "default"),
                ),
            )

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> AliasStore:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
