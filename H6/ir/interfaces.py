"""Stable component boundaries. H6-R may be LLM but only returns validated IR; H6-O only decodes."""
from __future__ import annotations
from typing import Any, Protocol
from .schema import validate_program

class Router(Protocol):
    def route(self, request: Any) -> dict:
        """Return an H6 IR program (validated), never an answer string."""
        ...

class Decoder(Protocol):
    def decode(self, state: dict) -> dict:
        """Read an answer/patch from an explicit H6-S state; no answer generation in H6-S."""
        ...

def accept_routed_program(program: Any) -> dict:
    """H6-R boundary: validate IR, reject anything that is not a program."""
    validate_program(program)
    return program

def require_abstain_or_value(result: dict) -> bool:
    if not isinstance(result, dict) or "status" not in result:
        return False
    return result["status"] in ("halted", "abstained", "blocked", "step_limit")
