"""Tests for CLI module."""

from __future__ import annotations

import subprocess
import sys


class TestCLI:
    def test_help_flag(self) -> None:
        result = subprocess.run(
            [sys.executable, "-m", "android_agent.cli", "--help"],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0
        assert "android-agent" in result.stdout

    def test_version_flag(self) -> None:
        result = subprocess.run(
            [sys.executable, "-m", "android_agent.cli", "--version"],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0
        assert "0.1.0" in result.stdout

    def test_run_help(self) -> None:
        result = subprocess.run(
            [sys.executable, "-m", "android_agent.cli", "run", "--help"],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0
        assert "COMMAND" in result.stdout

    def test_run_with_command(self) -> None:
        result = subprocess.run(
            [sys.executable, "-m", "android_agent.cli", "run", "open gmail"],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0
        assert "Executing" in result.stdout

    def test_run_dry_run(self) -> None:
        result = subprocess.run(
            [sys.executable, "-m", "android_agent.cli", "run", "--dry-run", "open gmail"],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0
        assert "DRY RUN" in result.stdout

    def test_train_help(self) -> None:
        result = subprocess.run(
            [sys.executable, "-m", "android_agent.cli", "train", "--help"],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0
        assert "epochs" in result.stdout
