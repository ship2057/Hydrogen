package h6s

// Explicit H6-S state transfer frames. No hidden state/KV; shape is checked.
import (
	"fmt"
	h6ir "hydrogen/h6/ir"
)

type RegState struct {
	Cells     [][]float64
	Region    string
	ProgramID string
	Step      int64
}

func validateRegState(state [][]float64) error {
	if len(state) != 8 {
		return fmt.Errorf("state must have 8 cells")
	}
	for i, row := range state {
		if len(row) != 128 {
			return fmt.Errorf("state[%d] must have dim 128", i)
		}
		for _, v := range row {
			if v != v {
				return fmt.Errorf("state[%d] NaN", i)
			}
		}
	}
	return nil
}

func MakeRegStateFrame(moduleID, dst string, step int64, programID string, state [][]float64) (h6ir.Frame, error) {
	if err := validateRegState(state); err != nil {
		return nil, err
	}
	payload := map[string]any{"kind": "h6s.state", "n": 8, "dim": 128, "region": "register", "program_id": programID, "cells": state}
	return h6ir.MakeFrame(h6ir.H6SStateSchema, moduleID, dst, "h6s.state", step, payload, "")
}

func ImportRegStateFrame(f h6ir.Frame) (*RegState, error) {
	if err := h6ir.ValidateFrame(f); err != nil {
		return nil, err
	}
	if s, _ := f["state_schema"].(string); s != h6ir.H6SStateSchema {
		return nil, fmt.Errorf("not an H6-S state frame")
	}
	p, ok := f["payload"].(map[string]any)
	if !ok {
		return nil, fmt.Errorf("payload must be object")
	}
	if k, _ := p["kind"].(string); k != "h6s.state" {
		return nil, fmt.Errorf("bad payload kind")
	}
	toInt := func(v any) (int64, bool) {
		switch x := v.(type) {
		case int:
			return int64(x), true
		case int64:
			return x, true
		case float64:
			return int64(x), x == float64(int64(x))
		default:
			return 0, false
		}
	}
	if n, ok := toInt(p["n"]); !ok || n != 8 {
		return nil, fmt.Errorf("bad n")
	}
	if d, ok := toInt(p["dim"]); !ok || d != 128 {
		return nil, fmt.Errorf("bad dim")
	}
	region, _ := p["region"].(string)
	if region != "register" {
		return nil, fmt.Errorf("bad region")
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
				return nil, fmt.Errorf("bad cell row")
			}
			cells[i] = make([]float64, len(row))
			for j, x := range row {
				v, ok := x.(float64)
				if !ok {
					if iv, ok2 := toInt(x); ok2 {
						v = float64(iv)
					} else {
						return nil, fmt.Errorf("bad cell value")
					}
				}
				cells[i][j] = v
			}
		}
	} else {
		return nil, fmt.Errorf("cells missing")
	}
	if err := validateRegState(cells); err != nil {
		return nil, err
	}
	step, _ := f["step"].(int64)
	return &RegState{Cells: cells, Region: "register", ProgramID: prog, Step: step}, nil
}
