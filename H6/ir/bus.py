"""Explicit state-transfer bus for H6 modules. FIFO, bounded, checksummed, no KV."""
from __future__ import annotations
from collections import deque
from typing import Any
from .schema import validate_frame, IRValidationError

class StateBusError(RuntimeError):
    pass

class StateBus:
    def __init__(self, routes: dict | None = None, capacity: int = 64):
        if type(capacity) is not int or capacity <= 0:
            raise StateBusError("capacity must be positive int")
        # routes: (src, channel) -> dst, or channel -> dst; used only when frame dst is empty.
        self.routes = dict(routes or {})
        self.capacity = capacity
        self._queues: dict[tuple[str, str], deque] = {}
        self._registered: set[str] = set()
        self._log: list[dict] = []

    def register(self, module_id: str) -> None:
        if not isinstance(module_id, str) or not module_id:
            raise StateBusError("module_id must be non-empty string")
        self._registered.add(module_id)

    def _resolve(self, frame: dict) -> dict:
        dst = frame.get("dst")
        if not dst:
            dst = self.routes.get((frame["src"], frame["channel"]), self.routes.get(frame["channel"]))
            if not dst:
                raise StateBusError(f"no route for {frame['src']}/{frame['channel']}")
            frame = dict(frame); frame["dst"] = dst
        return frame

    def send(self, frame: dict) -> dict:
        try:
            validate_frame(frame)
        except IRValidationError as e:
            raise StateBusError(str(e)) from e
        frame = self._resolve(frame)
        key = (frame["dst"], frame["channel"])
        q = self._queues.setdefault(key, deque())
        if len(q) >= self.capacity:
            raise StateBusError(f"queue full for {frame['dst']}/{frame['channel']}")
        q.append(frame)
        self._registered.add(frame["src"]); self._registered.add(frame["dst"])
        self._log.append({"src": frame["src"], "dst": frame["dst"], "channel": frame["channel"], "frame_id": frame["frame_id"]})
        return frame

    def recv(self, module_id: str, channel: str):
        q = self._queues.get((module_id, channel))
        if not q:
            return None
        return q.popleft()

    def pending(self, module_id: str = "", channel: str = "") -> int:
        if module_id and channel:
            return len(self._queues.get((module_id, channel), ()))
        return sum(len(q) for q in self._queues.values())

    def log(self) -> list[dict]:
        return list(self._log)

    def clear(self) -> None:
        self._queues.clear(); self._log.clear()
