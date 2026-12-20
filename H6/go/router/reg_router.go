// Package router is the symbolic H6-R baseline: structured request -> validated H6-IR.
// It only routes/compiles; it never produces an answer. A later H6-R LLM may replace
// this front-end only if it returns the same validated IR and remains non-answer.
package router

import (
	"encoding/json"
	"fmt"
	h6ir "hydrogen/h6/ir"
)

type RegRequest struct {
	Kind         string           `json:"kind"`
	Inputs       map[string]int   `json:"inputs"`
	Instructions []map[string]any `json:"instructions"`
}

func RouteRegRequest(req RegRequest) (*h6ir.Program, error) {
	if req.Kind != "reg_exec" {
		return nil, fmt.Errorf("unsupported kind %q", req.Kind)
	}
	insNames := []string{"r0", "r1", "r2", "r3", "r4", "r5", "r6", "r7"}
	if len(req.Inputs) != 8 {
		return nil, fmt.Errorf("expected exactly r0..r7 inputs")
	}
	for _, n := range insNames {
		if _, ok := req.Inputs[n]; !ok {
			return nil, fmt.Errorf("missing input %s", n)
		}
	}
	code := make([]any, 0, len(req.Instructions))
	for i, in := range req.Instructions {
		op, _ := in["op"].(string)
		sw := func(k string) (string, bool) { v, ok := in[k].(string); return v, ok }
		iv := func(k string) (int64, bool) {
			switch v := in[k].(type) {
			case int:
				return int64(v), true
			case int64:
				return v, true
			case float64:
				if v == float64(int64(v)) {
					return int64(v), true
				}
			}
			return 0, false
		}
		m := map[string]any{"op": op}
		switch op {
		case "const":
			d, ok := sw("dst")
			if !ok {
				return nil, fmt.Errorf("instruction %d: missing dst", i)
			}
			v, ok := iv("value")
			if !ok {
				return nil, fmt.Errorf("instruction %d: missing int value", i)
			}
			m["dst"] = d
			m["value"] = v
		case "copy":
			d, _ := sw("dst")
			s, _ := sw("src")
			if d == "" || s == "" {
				return nil, fmt.Errorf("instruction %d: copy needs dst/src", i)
			}
			m["dst"] = d
			m["src"] = s
		case "add", "sub", "xor":
			d, _ := sw("dst")
			a, _ := sw("a")
			b, _ := sw("b")
			if d == "" || a == "" || b == "" {
				return nil, fmt.Errorf("instruction %d: %s needs dst/a/b", i, op)
			}
			m["dst"] = d
			m["a"] = a
			m["b"] = b
		case "halt":
			r, _ := sw("reg")
			if r == "" {
				return nil, fmt.Errorf("instruction %d: halt needs reg", i)
			}
			m["reg"] = r
		default:
			return nil, fmt.Errorf("instruction %d: unsupported H6-R symbolic op %q", i, op)
		}
		code = append(code, m)
	}
	inputs := make([]any, len(insNames))
	for i, n := range insNames {
		inputs[i] = n
	}
	prog := map[string]any{"ir_version": h6ir.IRVersion, "program_id": "h6r.reg", "module_id": "h6s", "inputs": inputs, "code": code, "metadata": map[string]any{"router": "symbolic-reg-v0.1"}}
	p, err := h6ir.ParseProgramValue(prog)
	if err != nil {
		return nil, err
	}
	return p, nil
}

func DecodeRegRequestJSON(data []byte) (RegRequest, error) {
	var req RegRequest
	if err := json.Unmarshal(data, &req); err != nil {
		return RegRequest{}, err
	}
	return req, nil
}
