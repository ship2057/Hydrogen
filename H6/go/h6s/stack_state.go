package h6s

import (
	"fmt"
	h6ir "hydrogen/h6/ir"
)

func validateStackState(state [][]float64) error {
	if len(state) != 4 {
		return fmt.Errorf("stack state must have 4 cells")
	}
	for i, row := range state {
		if len(row) != 128 {
			return fmt.Errorf("stack state[%d] must have dim 128", i)
		}
	}
	return nil
}

func MakeStackStateFrame(moduleID, dst string, step int64, programID string, state [][]float64) (h6ir.Frame, error) {
	if err := validateStackState(state); err != nil {
		return nil, err
	}
	payload := map[string]any{"kind": "h6s.stack", "n": 4, "dim": 128, "region": "stack", "program_id": programID, "cells": state}
	return h6ir.MakeFrame(h6ir.H6SStateSchema, moduleID, dst, "h6s.stack", step, payload, "")
}

func ImportStackStateFrame(f h6ir.Frame) ([][]float64, error) {
	if err := h6ir.ValidateFrame(f); err != nil {
		return nil, err
	}
	p, ok := f["payload"].(map[string]any)
	if !ok {
		return nil, fmt.Errorf("payload must be object")
	}
	if k, _ := p["kind"].(string); k != "h6s.stack" {
		return nil, fmt.Errorf("bad kind")
	}
	if r, _ := p["region"].(string); r != "stack" {
		return nil, fmt.Errorf("bad region")
	}
	if n, ok := p["n"].(int); !ok || n != 4 {
		if n64, ok2 := p["n"].(int64); !ok2 || n64 != 4 {
			return nil, fmt.Errorf("bad n")
		}
	}
	if d, ok := p["dim"].(int); !ok || d != 128 {
		if d64, ok2 := p["dim"].(int64); !ok2 || d64 != 128 {
			return nil, fmt.Errorf("bad dim")
		}
	}
	prog, _ := p["program_id"].(string)
	if prog == "" {
		return nil, fmt.Errorf("missing program_id")
	}
	var cells [][]float64
	if typed, ok := p["cells"].([][]float64); ok {
		cells = typed
	} else if raw, ok := p["cells"].([]any); ok {
		cells = make([][]float64, len(raw))
		for i, rr := range raw {
			row, ok := rr.([]any)
			if !ok {
				return nil, fmt.Errorf("bad row")
			}
			cells[i] = make([]float64, len(row))
			for j, x := range row {
				v, ok := x.(float64)
				if !ok {
					return nil, fmt.Errorf("bad value")
				}
				cells[i][j] = v
			}
		}
	} else {
		return nil, fmt.Errorf("missing cells")
	}
	if err := validateStackState(cells); err != nil {
		return nil, err
	}
	return cells, nil
}
