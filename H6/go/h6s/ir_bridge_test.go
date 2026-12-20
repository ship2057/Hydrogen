package h6s_test

import (
	h6s "hydrogen/h6/h6s"
	h6ir "hydrogen/h6/ir"
	"testing"
)

func TestMinimalIRExecution(t *testing.T) {
	m, _, err := h6s.LoadRegModel("model_reg.json")
	if err != nil {
		t.Fatal(err)
	}
	code := []any{
		map[string]any{"op": "const", "dst": "r1", "value": int64(3)},
		map[string]any{"op": "add", "dst": "r0", "a": "r0", "b": "r1"},
		map[string]any{"op": "xor", "dst": "r2", "a": "r2", "b": "r1"},
		map[string]any{"op": "sub", "dst": "r3", "a": "r3", "b": "r1"},
		map[string]any{"op": "copy", "dst": "r4", "src": "r1"},
		map[string]any{"op": "halt", "reg": "r0"},
	}
	pv := map[string]any{"ir_version": h6ir.IRVersion, "program_id": "minimal.reg", "module_id": "h6s", "inputs": []any{"r0", "r1", "r2", "r3", "r4", "r5", "r6", "r7"}, "code": code}
	p, err := h6ir.ParseProgramValue(pv)
	if err != nil {
		t.Fatal(err)
	}
	res, err := m.ExecuteRegIR(p, map[string]int{"r0": 2, "r1": 0, "r2": 1, "r3": 5, "r4": 0, "r5": 0, "r6": 0, "r7": 0})
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("H6-S predicted=%d reference=%d match=%v regs=%v native_ops=%d", res.Predicted, res.Reference, res.Match, res.Registers, res.NativeOps)
	if !res.Match || res.Predicted != 5 {
		t.Fatalf("unexpected result %+v", res)
	}
}

func TestIRUnsupportedAndOverflow(t *testing.T) {
	m, _, err := h6s.LoadRegModel("model_reg.json")
	if err != nil {
		t.Fatal(err)
	}
	base := []any{"r0", "r1", "r2", "r3", "r4", "r5", "r6", "r7"}
	// load is outside the minimal H6-S reg subset: abstain/error
	p1, _ := h6ir.ParseProgramValue(map[string]any{"ir_version": h6ir.IRVersion, "program_id": "bad", "module_id": "h6s", "inputs": base, "code": []any{map[string]any{"op": "load", "dst": "r0", "base": "r1", "index": "r2"}, map[string]any{"op": "halt", "reg": "r0"}}})
	if _, err := m.ExecuteRegIR(p1, map[string]int{}); err == nil {
		t.Fatal("unsupported load accepted")
	}
	// 15 + 3 = 18 > 15: H6-S mod-16 would differ, reject
	code := []any{map[string]any{"op": "const", "dst": "r1", "value": int64(3)}, map[string]any{"op": "add", "dst": "r0", "a": "r0", "b": "r1"}, map[string]any{"op": "halt", "reg": "r0"}}
	p2, _ := h6ir.ParseProgramValue(map[string]any{"ir_version": h6ir.IRVersion, "program_id": "ovf", "module_id": "h6s", "inputs": base, "code": code})
	if _, err := m.ExecuteRegIR(p2, map[string]int{"r0": 15}); err == nil {
		t.Fatal("overflow not rejected")
	}
}
