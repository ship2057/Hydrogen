package h6s_test

import (
	h6s "hydrogen/h6/h6s"
	h6ir "hydrogen/h6/ir"
	"testing"
)

func loopProgram() *h6ir.Program {
	code := []any{
		map[string]any{"op": "const", "dst": "r1", "value": int64(0)},
		map[string]any{"op": "const", "dst": "r2", "value": int64(0)},
		map[string]any{"op": "const", "dst": "r3", "value": int64(1)},
		map[string]any{"op": "lt", "dst": "r4", "a": "r1", "b": "r0"},
		map[string]any{"op": "jz", "cond": "r4", "target": int64(8)},
		map[string]any{"op": "add", "dst": "r2", "a": "r2", "b": "r1"},
		map[string]any{"op": "add", "dst": "r1", "a": "r1", "b": "r3"},
		map[string]any{"op": "jmp", "target": int64(3)},
		map[string]any{"op": "halt", "reg": "r2"},
	}
	p, err := h6ir.ParseProgramValue(map[string]any{"ir_version": h6ir.IRVersion, "program_id": "loop.sum", "module_id": "h6s", "inputs": []any{"r0", "r1", "r2", "r3", "r4", "r5", "r6", "r7"}, "code": code})
	if err != nil {
		panic(err)
	}
	return p
}

func TestLoopStaticSpecialization(t *testing.T) {
	m, _, err := h6s.LoadRegModel("model_reg.json")
	if err != nil {
		t.Fatal(err)
	}
	p := loopProgram()
	for _, n := range []int{0, 1, 3, 5} {
		in := map[string]int{"r0": n, "r1": 0, "r2": 0, "r3": 0, "r4": 0, "r5": 0, "r6": 0, "r7": 0}
		res, err := m.ExecuteRegIRLoop(p, in)
		if err != nil {
			t.Fatalf("n=%d: %v", n, err)
		}
		t.Logf("n=%d H6-S=%d ref=%d match=%v native_ops=%d regs=%v", n, res.Predicted, res.Reference, res.Match, res.NativeOps, res.Registers)
		want := n * (n - 1) / 2
		if res.Reference != want || res.Predicted != want || !res.Match {
			t.Fatalf("n=%d want %d got %+v", n, want, res)
		}
	}
	// n=7: H6-IR sum 21 is outside 0..15, and H6-S native is mod 16: reject rather than lie.
	in := map[string]int{"r0": 7, "r1": 0, "r2": 0, "r3": 0, "r4": 0, "r5": 0, "r6": 0, "r7": 0}
	if _, err := m.ExecuteRegIRLoop(p, in); err == nil {
		t.Fatal("overflow not rejected")
	}
}
