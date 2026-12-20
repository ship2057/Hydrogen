"""Deterministic reference runtime for H6 IR v0.1. No attention, no KV, no LLM."""
from __future__ import annotations
from typing import Any
from .schema import IRValidationError, STATE_SCHEMA, validate_program, make_frame, is_scalar, validate_frame

class IRRuntimeError(RuntimeError):
    pass

class IRBlocked(Exception):
    """recv could not get a frame; caller may retry after bus delivery."""

def _int(v: Any, who: str) -> int:
    if type(v) is not int:
        raise IRRuntimeError(f"{who} expects int, got {type(v).__name__}")
    return v

def _bool(v: Any, who: str) -> bool:
    if type(v) is not bool:
        raise IRRuntimeError(f"{who} expects bool, got {type(v).__name__}")
    return v

class Machine:
    """One H6-S module execution context. State is explicit; no hidden KV."""
    def __init__(self, program: dict, *, inputs: dict | None = None, bus: Any = None, max_steps: int = 10000, trace: bool = True):
        validate_program(program)
        if type(max_steps) is not int or max_steps <= 0:
            raise IRRuntimeError("max_steps must be positive int")
        self.program = program
        self.module_id = program["module_id"]
        self.bus = bus
        self.max_steps = max_steps
        self.trace_enabled = trace
        self.regs: dict[str, Any] = {}
        for name in program["inputs"]:
            if inputs is None or name not in inputs:
                raise IRRuntimeError(f"missing input register {name!r}")
            v = inputs[name]
            if not is_scalar(v):
                raise IRRuntimeError(f"input {name!r} must be scalar")
            self.regs[name] = v
        if inputs is not None:
            extra = set(inputs) - set(program["inputs"])
            if extra:
                raise IRRuntimeError(f"unexpected inputs: {sorted(extra)}")
        self.stack: list[Any] = []
        self.heap: dict[str, Any] = {}
        self.pc = 0
        self.steps = 0
        self.status = "ready"  # ready|halted|abstained|blocked|step_limit|error
        self.output: Any = None
        self.emitted: list[Any] = []
        self.trace: list[dict] = []

    def _reg(self, name: str) -> Any:
        if name not in self.regs:
            raise IRRuntimeError(f"undefined register {name!r}")
        return self.regs[name]

    def _set(self, name: str, value: Any) -> None:
        if not is_scalar(value):
            raise IRRuntimeError(f"register {name!r} must hold scalar")
        self.regs[name] = value

    def _heap_key(self, base: Any, index: Any) -> str:
        return f"{_int(base, 'load/store base')}:{_int(index, 'load/store index')}"

    def snapshot(self) -> dict:
        return {
            "program_id": self.program["program_id"], "module_id": self.module_id,
            "pc": self.pc, "steps": self.steps, "status": self.status,
            "regs": dict(self.regs), "stack": list(self.stack), "heap": dict(self.heap),
            "emitted": list(self.emitted), "output": self.output,
        }

    def state_frame(self, *, dst: str = "bus", channel: str = "state") -> dict:
        return make_frame(state_schema=STATE_SCHEMA, src=self.module_id, dst=dst, channel=channel,
                          step=self.steps, payload={"snapshot": self.snapshot()})

    def step(self) -> None:
        if self.status != "ready":
            return
        if self.steps >= self.max_steps:
            self.status = "step_limit"
            return
        code = self.program["code"]
        if not (0 <= self.pc < len(code)):
            self.status = "error"
            raise IRRuntimeError(f"pc out of range: {self.pc}")
        ins = code[self.pc]
        op = ins["op"]
        self.pc += 1
        self.steps += 1
        before = self.pc - 1
        try:
            self._exec(ins, op)
        except IRBlocked:
            # recv: rewind to allow retry; no partial state change
            self.pc = before
            self.steps -= 1
            self.status = "blocked"
            raise
        if self.trace_enabled:
            self.trace.append({"step": self.steps, "pc": before, "op": op})

    def _exec(self, ins: dict, op: str) -> None:
        if op == "const":
            self._set(ins["dst"], ins["value"])
        elif op == "copy":
            self._set(ins["dst"], self._reg(ins["src"]))
        elif op == "load":
            self._set(ins["dst"], self.heap.get(self._heap_key(self._reg(ins["base"]), self._reg(ins["index"])), 0))
        elif op == "store":
            self.heap[self._heap_key(self._reg(ins["base"]), self._reg(ins["index"]))] = self._reg(ins["src"])
        elif op in ("add", "sub", "mul", "xor"):
            a = _int(self._reg(ins["a"]), op); b = _int(self._reg(ins["b"]), op)
            self._set(ins["dst"], {"add": a + b, "sub": a - b, "mul": a * b, "xor": a ^ b}[op])
        elif op in ("eq", "ne"):
            a = self._reg(ins["a"]); b = self._reg(ins["b"])
            same = (type(a) is type(b) and a == b)
            self._set(ins["dst"], same if op == "eq" else not same)
        elif op in ("lt", "le", "gt", "ge"):
            a = _int(self._reg(ins["a"]), op); b = _int(self._reg(ins["b"]), op)
            self._set(ins["dst"], {"lt": a < b, "le": a <= b, "gt": a > b, "ge": a >= b}[op])
        elif op == "jmp":
            self.pc = ins["target"]
        elif op in ("jz", "jnz"):
            c = _bool(self._reg(ins["cond"]), op)
            if (op == "jz" and not c) or (op == "jnz" and c):
                self.pc = ins["target"]
        elif op == "push":
            self.stack.append(self._reg(ins["src"]))
        elif op == "pop":
            if not self.stack: raise IRRuntimeError("pop on empty stack")
            self._set(ins["dst"], self.stack.pop())
        elif op == "send":
            if self.bus is None: raise IRRuntimeError("send without bus")
            f = make_frame(state_schema=STATE_SCHEMA, src=self.module_id, dst=ins["dst"],
                           channel=ins["channel"], step=self.steps,
                           payload={"value": self._reg(ins["src"])})
            self.bus.send(f)
        elif op == "recv":
            if self.bus is None: raise IRRuntimeError("recv without bus")
            f = self.bus.recv(self.module_id, ins["channel"])
            if f is None: raise IRBlocked()
            payload = f.get("payload")
            if not isinstance(payload, dict) or "value" not in payload:
                raise IRRuntimeError("recv payload must contain value")
            self._set(ins["dst"], payload["value"])
        elif op == "emit":
            self.emitted.append(self._reg(ins["src"]))
        elif op == "halt":
            self.output = self._reg(ins["reg"])
            self.status = "halted"
        elif op == "abstain":
            self.output = {"abstain": ins["reason"]}
            self.status = "abstained"
        elif op == "nop":
            pass
        else:
            raise IRRuntimeError(f"unknown op {op!r}")

    def run(self) -> dict:
        try:
            while self.status == "ready" and self.steps < self.max_steps:
                self.step()
            if self.status == "ready":
                self.status = "step_limit"
        except IRBlocked:
            pass
        return self.snapshot()
