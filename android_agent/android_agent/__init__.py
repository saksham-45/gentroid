"""On-device Android automation agent.

Hybrid IL + RL agent for navigating Android via accessibility-tree state and
natural-language commands. Each subpackage mirrors a first-principles concern:

- compiler:   command → structured, verifiable goal spec
- simulator:  AndroidEnv / Redroid instance management
- policy:     frozen base model + per-user LoRA adapter
- verifier:   strict accessibility-tree goal matching
- training:   offline RL, BC, DAgger, HER, expert iteration
- utils:      shared helpers (tokenizer, logging, metrics)
"""

__version__ = "0.1.0"
