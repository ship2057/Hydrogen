"""H6 IR + state-transfer scaffolding (no LLM, no attention, no KV)."""
from .schema import IR_VERSION, STATE_SCHEMA, H6S_STATE_SCHEMA, IRValidationError, canonical_json, program_digest, frame_digest, make_frame, validate_program, validate_frame
from .runtime import Machine, IRRuntimeError, IRBlocked
from .bus import StateBus, StateBusError

__all__ = [
    "IR_VERSION", "STATE_SCHEMA", "H6S_STATE_SCHEMA", "IRValidationError",
    "canonical_json", "program_digest", "frame_digest", "make_frame",
    "validate_program", "validate_frame", "Machine", "IRRuntimeError", "IRBlocked",
    "StateBus", "StateBusError",
]
