"""Stable IR and state-frame schema for H6. v0.1 is deliberately small and strict.

Stability rules:
- IR_VERSION/STATE_SCHEMA are explicit; unknown versions are rejected.
- Unknown fields and unknown ops are rejected; no implicit coercion.
- Canonical JSON is sorted, compact, UTF-8; digests are sha256 of canonical bytes.
- IR values (const/registers) are JSON scalars: null, bool, int, str. No float in IR.
- StateFrame payload may be JSON (including finite floats for H6-S cell snapshots).
"""
from __future__ import annotations
import hashlib, json, math, re
from typing import Any, Mapping

IR_VERSION = "h6-ir/0.1"
STATE_SCHEMA = "h6-state/0.1"
H6S_STATE_SCHEMA = "h6s-state/0.1"
REG_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

class IRValidationError(ValueError):
    pass

def is_scalar(v: Any) -> bool:
    return v is None or type(v) in (bool, int, str)

def canonical_json(obj: Any) -> str:
    """Canonical JSON; reject NaN/Inf, non-string keys, non-JSON values."""
    try:
        return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as e:
        raise IRValidationError(f"not canonical-JSON serializable: {e}") from e

def _sha256(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()

def program_digest(program: Mapping[str, Any]) -> str:
    return _sha256(canonical_json(program))

# Allowed fields per op. No optional unknown fields are allowed.
OP_FIELDS = {
    "const": {"dst", "value"},
    "copy": {"dst", "src"},
    "load": {"dst", "base", "index"},
    "store": {"base", "index", "src"},
    "add": {"dst", "a", "b"},
    "sub": {"dst", "a", "b"},
    "mul": {"dst", "a", "b"},
    "xor": {"dst", "a", "b"},
    "eq": {"dst", "a", "b"},
    "ne": {"dst", "a", "b"},
    "lt": {"dst", "a", "b"},
    "le": {"dst", "a", "b"},
    "gt": {"dst", "a", "b"},
    "ge": {"dst", "a", "b"},
    "jmp": {"target"},
    "jz": {"cond", "target"},
    "jnz": {"cond", "target"},
    "push": {"src"},
    "pop": {"dst"},
    "send": {"channel", "src", "dst"},
    "recv": {"channel", "dst"},
    "emit": {"src"},
    "halt": {"reg"},
    "abstain": {"reason"},
    "nop": set(),
}

def _is_reg(name: Any) -> bool:
    return isinstance(name, str) and bool(REG_NAME_RE.match(name))

def _require_reg(instr: Mapping[str, Any], key: str, idx: int) -> None:
    if key not in instr or not _is_reg(instr[key]):
        raise IRValidationError(f"instruction {idx}: {key} must be a valid register name")

def validate_program(program: Any) -> None:
    if not isinstance(program, dict):
        raise IRValidationError("program must be an object")
    required = {"ir_version", "program_id", "module_id", "inputs", "code"}
    allowed = required | {"metadata"}
    missing = required - set(program)
    if missing:
        raise IRValidationError(f"program missing fields: {sorted(missing)}")
    unknown = set(program) - allowed
    if unknown:
        raise IRValidationError(f"program unknown fields: {sorted(unknown)}")
    if program["ir_version"] != IR_VERSION:
        raise IRValidationError(f"unsupported ir_version {program['ir_version']!r}; expected {IR_VERSION!r}")
    for k in ("program_id", "module_id"):
        if not isinstance(program[k], str) or not program[k]:
            raise IRValidationError(f"{k} must be a non-empty string")
    inputs = program["inputs"]
    if not isinstance(inputs, list) or any(not _is_reg(x) for x in inputs) or len(set(inputs)) != len(inputs):
        raise IRValidationError("inputs must be a list of unique valid register names")
    code = program["code"]
    if not isinstance(code, list) or not code:
        raise IRValidationError("code must be a non-empty list")
    if len(code) > 10000:
        raise IRValidationError("code too long (max 10000 instructions)")
    if "metadata" in program and not isinstance(program["metadata"], dict):
        raise IRValidationError("metadata must be an object")
    if "metadata" in program:
        canonical_json(program["metadata"])
    n = len(code)
    for i, ins in enumerate(code):
        if not isinstance(ins, dict):
            raise IRValidationError(f"instruction {i}: must be an object")
        if "op" not in ins or not isinstance(ins["op"], str):
            raise IRValidationError(f"instruction {i}: op missing/not string")
        op = ins["op"]
        if op not in OP_FIELDS:
            raise IRValidationError(f"instruction {i}: unknown op {op!r}")
        fields = OP_FIELDS[op]
        present = set(ins) - {"op"}
        if present != fields:
            raise IRValidationError(f"instruction {i} {op}: fields must be exactly {sorted(fields)}, got {sorted(present)}")
        if op == "const":
            _require_reg(ins, "dst", i)
            if not is_scalar(ins["value"]):
                raise IRValidationError(f"instruction {i}: const value must be scalar")
        elif op in ("copy", "emit", "push"):
            _require_reg(ins, "src", i)
            if op == "copy": _require_reg(ins, "dst", i)
        elif op in ("add", "sub", "mul", "xor", "eq", "ne", "lt", "le", "gt", "ge"):
            _require_reg(ins, "dst", i)
            _require_reg(ins, "a", i)
            _require_reg(ins, "b", i)
        elif op in ("jmp",):
            t = ins["target"]
            if type(t) is not int or not (0 <= t < n): raise IRValidationError(f"instruction {i}: target out of range")
        elif op in ("jz", "jnz"):
            _require_reg(ins, "cond", i)
            t = ins["target"]
            if type(t) is not int or not (0 <= t < n): raise IRValidationError(f"instruction {i}: target out of range")
        elif op == "load":
            _require_reg(ins, "dst", i); _require_reg(ins, "base", i); _require_reg(ins, "index", i)
        elif op == "store":
            _require_reg(ins, "base", i); _require_reg(ins, "index", i); _require_reg(ins, "src", i)
        elif op == "pop":
            _require_reg(ins, "dst", i)
        elif op == "send":
            if not isinstance(ins["channel"], str) or not ins["channel"]: raise IRValidationError(f"instruction {i}: channel must be non-empty string")
            _require_reg(ins, "src", i)
            if not isinstance(ins["dst"], str) or not ins["dst"]: raise IRValidationError(f"instruction {i}: dst must be non-empty string")
        elif op == "recv":
            if not isinstance(ins["channel"], str) or not ins["channel"]: raise IRValidationError(f"instruction {i}: channel must be non-empty string")
            _require_reg(ins, "dst", i)
        elif op == "halt":
            _require_reg(ins, "reg", i)
        elif op == "abstain":
            if not isinstance(ins["reason"], str) or not ins["reason"]: raise IRValidationError(f"instruction {i}: reason must be non-empty string")
        # nop has no fields
    # all jump targets already checked; no implicit fallthrough rewriting

def make_frame(*, state_schema: str, src: str, dst: str, channel: str, step: int, payload: Any, frame_id: str | None = None) -> dict:
    if state_schema not in (STATE_SCHEMA, H6S_STATE_SCHEMA):
        raise IRValidationError(f"unsupported state_schema {state_schema!r}")
    for k, v in (("src", src), ("dst", dst), ("channel", channel)):
        if not isinstance(v, str) or not v:
            raise IRValidationError(f"{k} must be a non-empty string")
    if type(step) is not int or step < 0:
        raise IRValidationError("step must be a non-negative int")
    canonical_json(payload)
    core = {"state_schema": state_schema, "src": src, "dst": dst, "channel": channel, "step": step, "payload": payload}
    if frame_id is None:
        frame_id = _sha256(canonical_json(core))[:24]
    if not isinstance(frame_id, str) or not frame_id:
        raise IRValidationError("frame_id must be a non-empty string")
    f = dict(core, frame_id=frame_id)
    f["checksum"] = _sha256(canonical_json(f))
    return f

def frame_digest(frame: Mapping[str, Any]) -> str:
    return _sha256(canonical_json({k: v for k, v in frame.items() if k != "checksum"}))

def validate_frame(frame: Any) -> None:
    if not isinstance(frame, dict):
        raise IRValidationError("frame must be an object")
    fields = {"state_schema", "frame_id", "src", "dst", "channel", "step", "payload", "checksum"}
    if set(frame) != fields:
        raise IRValidationError(f"frame fields must be exactly {sorted(fields)}")
    if frame["state_schema"] not in (STATE_SCHEMA, H6S_STATE_SCHEMA):
        raise IRValidationError(f"unsupported state_schema {frame['state_schema']!r}")
    for k in ("frame_id", "src", "dst", "channel"):
        if not isinstance(frame[k], str) or not frame[k]:
            raise IRValidationError(f"frame {k} must be non-empty string")
    if type(frame["step"]) is not int or frame["step"] < 0:
        raise IRValidationError("frame step must be non-negative int")
    canonical_json(frame["payload"])
    want = _sha256(canonical_json({k: v for k, v in frame.items() if k != "checksum"}))
    if frame["checksum"] != want:
        raise IRValidationError("frame checksum mismatch")

def _finite_numbers(v: Any) -> bool:
    if isinstance(v, float): return math.isfinite(v)
    if isinstance(v, list): return all(_finite_numbers(x) for x in v)
    if isinstance(v, dict): return all(isinstance(k, str) and _finite_numbers(x) for k, x in v.items())
    return v is None or type(v) in (bool, int, str)
