"""H6-S cell snapshot <-> StateFrame adapter (pure Python, no torch dependency)."""
from __future__ import annotations
from typing import Any
from .schema import H6S_STATE_SCHEMA, IRValidationError, make_frame, validate_frame, is_scalar

class H6SStateAdapter:
    """Serializes explicit cell states for transfer; does not hide state in KV."""
    def __init__(self, *, n: int = 128, dim: int = 128, module_id: str = "h6s"):
        if type(n) is not int or n <= 0 or type(dim) is not int or dim <= 0:
            raise IRValidationError("n and dim must be positive ints")
        self.n = n; self.dim = dim; self.module_id = module_id

    def validate_cells(self, cells: Any) -> None:
        if not isinstance(cells, list) or len(cells) != self.n:
            raise IRValidationError(f"cells must be list of length {self.n}")
        for row in cells:
            if not isinstance(row, list) or len(row) != self.dim:
                raise IRValidationError(f"each cell must be list of length {self.dim}")
            if any(type(x) not in (int, float) or x != x for x in row):
                raise IRValidationError("cell values must be finite numbers")

    def export_frame(self, cells: list[list[float]], *, dst: str, channel: str = "h6s.state", step: int = 0) -> dict:
        self.validate_cells(cells)
        return make_frame(state_schema=H6S_STATE_SCHEMA, src=self.module_id, dst=dst,
                          channel=channel, step=step, payload={"kind": "h6s.cells", "n": self.n, "dim": self.dim, "cells": cells})

    def import_frame(self, frame: dict) -> list[list[float]]:
        validate_frame(frame)
        if frame["state_schema"] != H6S_STATE_SCHEMA:
            raise IRValidationError("not an H6-S state frame")
        p = frame["payload"]
        if not isinstance(p, dict) or p.get("kind") != "h6s.cells":
            raise IRValidationError("bad H6-S payload kind")
        if p.get("n") != self.n or p.get("dim") != self.dim:
            raise IRValidationError("H6-S cell shape mismatch")
        cells = p.get("cells")
        self.validate_cells(cells)
        return cells
