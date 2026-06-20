"""Structured exception hierarchy for the android-agent package."""


class AndroidAgentError(Exception):
    """Base exception for all android-agent errors."""


class GoalCompilationError(AndroidAgentError):
    """Raised when command → goal compilation fails or is ambiguous."""


class GoalVerificationError(AndroidAgentError):
    """Raised when the verifier cannot confirm goal satisfaction."""


class SimulatorConnectionError(AndroidAgentError):
    """Raised when an Android simulator/emulator instance is unreachable."""


class AdapterLoadError(AndroidAgentError):
    """Raised when a LoRA adapter fails to load or merge."""


class AliasResolutionError(AndroidAgentError):
    """Raised when a user-defined alias (e.g. 'ammi') cannot be resolved."""


class TrainingDataError(AndroidAgentError):
    """Raised when logged trace data is corrupt, missing, or insufficient."""


class SafetyGuardrailError(AndroidAgentError):
    """Raised when an action triggers a hard safety stop."""


class StateEncodingError(AndroidAgentError):
    """Raised when the accessibility-tree state cannot be encoded."""
