"""Command-line interface for the Android Agent.

Provides entry point for running the agent and accessing core functionality.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="android-agent",
        description="On-device Android automation agent",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Example: %(prog)s run --command \"open whatsapp and text ammi\""
    )
    parser.add_argument(
        "--version",
        action="version",
        version="%(prog)s 0.1.0"
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Run command
    run_parser = subparsers.add_parser("run", help="Execute a command sequence")
    run_parser.add_argument("raw_command", nargs="?", metavar="COMMAND", help="Natural language command")
    run_parser.add_argument("--dry-run", action="store_true", help="Show what would be executed without running")
    run_parser.add_argument("--verbose", action="store_true", help="Enable verbose output")

    # Train command
    train_parser = subparsers.add_parser("train", help="Train the agent")
    train_parser.add_argument("--data", type=Path, help="Path to training data directory")
    train_parser.add_argument("--epochs", type=int, default=1, help="Number of training epochs")

    # Simulate command
    sim_parser = subparsers.add_parser("simulate", help="Simulate Android device state")
    sim_parser.add_argument("--app", help="Target app package")
    sim_parser.add_argument("--action", help="Action to simulate")

    args = parser.parse_args()

    if args.command == "run":
        if args.raw_command:
            if args.verbose:
                print(f"[RUN] Command: {args.raw_command}")
            if args.dry_run:
                print("[DRY RUN] Would execute the following command sequence:")
            else:
                print(f"[RUN] Executing: {args.raw_command}")
        else:
            parser.print_help()
        return 0

    elif args.command == "train":
        print(f"Training agent with epochs={args.epochs}")
        if args.data:
            print(f"Using data directory: {args.data}")
        return 0

    elif args.command == "simulate":
        print(f"Simulating app={args.app}, action={args.action}")
        return 0

    else:
        parser.print_help()
        return 1

if __name__ == "__main__":
    sys.exit(main())
