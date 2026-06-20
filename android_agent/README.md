# android-agent

On-device Android automation agent combining imitation learning (IL) and reinforcement learning (RL) to navigate Android via accessibility-tree state and natural-language commands.

## Development

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pre-commit install
pytest
```

## Architecture

```
compiler/   Command → Goal Spec (with strict verification signatures)
simulator/  AndroidEnv / Redroid instance management
policy/     Frozen base model + per-user LoRA adapter
verifier/   Exact accessibility-tree goal matching
training/   BC, DAgger, HER, expert iteration, offline RL
utils/      Tokenizer, logging, metrics, type helpers
```

## Key Design Principles

- **No fuzzy goals** — verification uses exact node IDs and structured hashes
- **Aliases outside weights** — contact resolution stored in SQLite, never distilled away
- **Safety-first** — payment/delete dialogs hard-stop regardless of policy confidence
- **Idempotent tests** — run any test in isolation; no shared mutable global state
