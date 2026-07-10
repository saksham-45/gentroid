"""Tests for CLI module (no device, no network)."""

from __future__ import annotations

import subprocess
import sys


def run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "android_agent.cli", *args],
        capture_output=True,
        text=True,
    )


class TestCLI:
    def test_help_flag(self) -> None:
        result = run_cli("--help")
        assert result.returncode == 0
        assert "android-agent" in result.stdout

    def test_version_flag(self) -> None:
        result = run_cli("--version")
        assert result.returncode == 0
        assert "0.2.0" in result.stdout

    def test_run_help(self) -> None:
        result = run_cli("run", "--help")
        assert result.returncode == 0
        assert "COMMAND" in result.stdout

    def test_run_dry_run_compiles_goal(self, tmp_path) -> None:
        result = run_cli("--db", str(tmp_path / "a.db"), "run", "--dry-run", "open gmail")
        assert result.returncode == 0
        assert "DRY RUN" in result.stdout
        assert "com.google.android.gm" in result.stdout

    def test_run_dry_run_unknown_app_fails(self, tmp_path) -> None:
        result = run_cli("--db", str(tmp_path / "a.db"), "run", "--dry-run", "open notanapp")
        assert result.returncode == 1
        assert "failed" in result.stdout.lower()

    def test_alias_add_and_list(self, tmp_path) -> None:
        db = str(tmp_path / "a.db")
        added = run_cli("--db", db, "alias", "add", "ammi", "contact.123", "--app", "com.whatsapp")
        assert added.returncode == 0
        listed = run_cli("--db", db, "alias", "list")
        assert listed.returncode == 0
        assert "ammi" in listed.stdout
        assert "contact.123" in listed.stdout

    def test_train_help(self) -> None:
        result = run_cli("train", "--help")
        assert result.returncode == 0
        assert "epochs" in result.stdout
