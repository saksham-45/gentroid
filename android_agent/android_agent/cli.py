"""Command-line interface for the Android Agent.

Wires the real pipeline: adb driver + LLM policy + alias store + safety.

Examples
--------
    android-agent run "open whatsapp and text ammi"        # Anthropic policy
    android-agent run "open settings" --provider ollama --model qwen2.5:1.5b-instruct
    android-agent run "open gmail" --dry-run               # compile only
    android-agent dump                                     # print encoded screen
    android-agent alias add ammi contact.123 --app com.whatsapp
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

DEFAULT_DB = Path.home() / ".android_agent" / "aliases.db"
DEFAULT_TRACES = Path("data/logs/traces.jsonl")


def _build_agent(args: argparse.Namespace):
    from android_agent.compiler.alias_resolver import AliasStore
    from android_agent.core import AndroidAgent
    from android_agent.driver import AdbDriver, MockDriver
    from android_agent.utils import TraceLogger

    store = AliasStore(args.db)

    llm_provider = None
    policy = None
    if args.provider == "anthropic":
        from android_agent.policy import AnthropicGoalCompilerProvider, AnthropicPolicy

        model = args.model or "claude-opus-4-8"
        policy = AnthropicPolicy(model=model)
        llm_provider = AnthropicGoalCompilerProvider(model=model)
    elif args.provider == "ollama":
        from android_agent.policy import OpenAICompatPolicy

        policy = OpenAICompatPolicy(
            model=args.model or "qwen2.5:1.5b-instruct", base_url=args.base_url
        )
        # goal compilation stays heuristic: small models are for the per-step
        # action head; the command grammar is narrow enough for the shim.

    driver = None
    if args.driver == "adb":
        driver = AdbDriver(serial=args.serial)
    elif args.driver == "mock":
        driver = MockDriver()

    return AndroidAgent(
        alias_store=store,
        llm_provider=llm_provider,
        policy=policy,
        driver=driver,
        trace_logger=TraceLogger(args.traces),
        max_steps=args.max_steps,
    )


def _cmd_run(args: argparse.Namespace) -> int:
    if args.dry_run:
        from android_agent.compiler.alias_resolver import AliasStore
        from android_agent.compiler.compiler import CommandGoalCompiler
        from android_agent.models import CommandInput

        compiler = CommandGoalCompiler(AliasStore(args.db), allow_unresolved=True)
        try:
            goal = compiler.compile(CommandInput(raw_text=args.raw_command, device_timestamp_ms=0))
        except Exception as exc:
            print(f"[DRY RUN] Compilation failed: {exc}")
            return 1
        print("[DRY RUN] Compiled goal:")
        print(goal.model_dump_json(indent=2, exclude_none=True))
        return 0

    print(f"[RUN] Executing: {args.raw_command}")
    agent = _build_agent(args)
    result = agent.execute_command(args.raw_command)
    for i, action in enumerate(result.pop("actions", []), 1):
        print(f"  step {i}: {action.type} node={action.node_id or '-'} text={action.text or '-'}")
    result.pop("terminal_state", None)
    print(json.dumps(result, indent=2))
    return 0 if result["success"] else 1


def _cmd_dump(args: argparse.Namespace) -> int:
    from android_agent.compiler.state_encoder import StateEncoder
    from android_agent.driver import AdbDriver

    state = AdbDriver(serial=args.serial).get_state()
    print(StateEncoder(max_nodes=args.max_nodes).encode(state))
    return 0


def _cmd_alias(args: argparse.Namespace) -> int:
    from android_agent.compiler.alias_resolver import AliasStore

    store = AliasStore(args.db)
    if args.alias_command == "add":
        store.upsert(args.alias, args.identifier, args.app or "*")
        print(f"Saved: {args.alias} -> {args.identifier} (app={args.app or '*'})")
    elif args.alias_command == "list":
        for row in store.export():
            print(f"{row['alias']:20s} {row['identifier']:30s} app={row['app_package']}")
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    print(f"Training agent with epochs={args.epochs}")
    if args.data:
        print(f"Using data directory: {args.data}")
    print("(training pipeline is scaffolding — collect traces with `run` first)")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="android-agent",
        description="LLM-in-the-loop Android automation agent",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='Example: %(prog)s run "open whatsapp and text ammi"',
    )
    parser.add_argument("--version", action="version", version="%(prog)s 0.2.0")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB, help="Alias database path")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    run_parser = subparsers.add_parser("run", help="Execute a natural-language command")
    run_parser.add_argument("raw_command", metavar="COMMAND", help="Natural language command")
    run_parser.add_argument(
        "--provider",
        choices=["anthropic", "ollama", "none"],
        default="anthropic" if os.environ.get("ANTHROPIC_API_KEY") else "none",
        help="LLM policy provider (default: anthropic if ANTHROPIC_API_KEY set, else none)",
    )
    run_parser.add_argument("--model", help="Model ID for the chosen provider")
    run_parser.add_argument(
        "--base-url", default="http://localhost:11434", help="OpenAI-compatible endpoint (ollama)"
    )
    run_parser.add_argument(
        "--driver", choices=["adb", "mock", "none"], default="adb", help="Device driver"
    )
    run_parser.add_argument("--serial", help="adb device serial (for multiple devices)")
    run_parser.add_argument("--max-steps", type=int, default=12)
    run_parser.add_argument("--traces", type=Path, default=DEFAULT_TRACES)
    run_parser.add_argument(
        "--dry-run", action="store_true", help="Compile the goal and print it without acting"
    )

    dump_parser = subparsers.add_parser("dump", help="Print the encoded current screen")
    dump_parser.add_argument("--serial", help="adb device serial")
    dump_parser.add_argument("--max-nodes", type=int, default=256)

    alias_parser = subparsers.add_parser("alias", help="Manage contact aliases")
    alias_sub = alias_parser.add_subparsers(dest="alias_command", required=True)
    add_parser = alias_sub.add_parser("add", help="Add or update an alias")
    add_parser.add_argument("alias")
    add_parser.add_argument("identifier")
    add_parser.add_argument("--app", help="App package, defaults to wildcard")
    alias_sub.add_parser("list", help="List aliases")

    train_parser = subparsers.add_parser("train", help="Train on collected traces (scaffolding)")
    train_parser.add_argument("--data", type=Path, help="Path to training data directory")
    train_parser.add_argument("--epochs", type=int, default=1, help="Number of training epochs")

    args = parser.parse_args()
    if args.command == "run":
        return _cmd_run(args)
    if args.command == "dump":
        return _cmd_dump(args)
    if args.command == "alias":
        return _cmd_alias(args)
    if args.command == "train":
        return _cmd_train(args)
    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
