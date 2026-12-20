package e2e_test

import (
	"encoding/json"
	h6s "hydrogen/h6/h6s"
	h6o "hydrogen/h6/output"
	h6r "hydrogen/h6/router"
	"testing"
)

func TestTinyCodeLoopToH6S(t *testing.T) {
	m, _, err := h6s.LoadRegModel("../h6s/model_reg.json")
	if err != nil {
		t.Fatal(err)
	}
	src := "r2 = 0\nfor r1 in 0..r0:\n    r2 += r1\nreturn r2\n"
	p, err := h6r.CompileTinyCode(src)
	if err != nil {
		t.Fatal(err)
	}
	in := map[string]int{"r0": 5, "r1": 0, "r2": 0, "r3": 0, "r4": 0, "r5": 0, "r6": 0, "r7": 0}
	res, err := m.ExecuteRegIRLoop(p, in)
	if err != nil {
		t.Fatal(err)
	}
	out := h6o.DecodeRegResult(res)
	raw, _ := json.Marshal(out)
	t.Logf("tiny code -> H6-IR -> H6-S -> H6-O: %s", raw)
	if out["status"] != "ok" || out["answer"] != 10 {
		t.Fatalf("bad output %v", out)
	}
}

func TestTinyCodeTwoLoops(t *testing.T) {
	m, _, err := h6s.LoadRegModel("../h6s/model_reg.json")
	if err != nil {
		t.Fatal(err)
	}
	src := "r2 = 0\nr3 = 0\nfor r1 in 0..r0:\n    r2 += r1\nfor r4 in 0..r0:\n    r3 += r4\nreturn r2\n"
	p, err := h6r.CompileTinyCode(src)
	if err != nil {
		t.Fatal(err)
	}
	in := map[string]int{"r0": 5, "r1": 0, "r2": 0, "r3": 0, "r4": 0, "r5": 0, "r6": 0, "r7": 0}
	res, err := m.ExecuteRegIRLoop(p, in)
	if err != nil {
		t.Fatal(err)
	}
	if !res.Match || res.Predicted != 10 || res.Registers[3] != 10 {
		t.Fatalf("two loops: %+v", res)
	}
	t.Logf("two loops n=5: H6-S=%d ref=%d regs=%v native_ops=%d", res.Predicted, res.Reference, res.Registers, res.NativeOps)
}

func TestTinyCodeFunctionAndIf(t *testing.T) {
	m, _, err := h6s.LoadRegModel("../h6s/model_reg.json")
	if err != nil {
		t.Fatal(err)
	}
	src := "def bump():\n    r2 += r1\nend\nr2 = 0\nr4 = 1\nfor r1 in 0..r0:\n    call bump\nif r0 == 5: r2 += r4\nreturn r2\n"
	p, err := h6r.CompileTinyCode(src)
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct{ n, want int }{{4, 6}, {5, 11}} {
		in := map[string]int{"r0": tc.n, "r1": 0, "r2": 0, "r3": 0, "r4": 1, "r5": 0, "r6": 0, "r7": 0}
		res, err := m.ExecuteRegIRLoop(p, in)
		if err != nil {
			t.Fatal(err)
		}
		if !res.Match || res.Predicted != tc.want {
			t.Fatalf("function+if n=%d want %d: %+v", tc.n, tc.want, res)
		}
		t.Logf("function+if n=%d: H6-S=%d ref=%d regs=%v native_ops=%d", tc.n, res.Predicted, res.Reference, res.Registers, res.NativeOps)
	}
}

func TestTinyCodeUnsupported(t *testing.T) {
	bad := []string{"while r1 < r0:\n    r2 += r1\nreturn r2", "r2 = 0\nreturn r2"}
	for _, s := range bad {
		if _, err := h6r.CompileTinyCode(s); err == nil {
			t.Fatalf("unsupported accepted: %q", s)
		}
	}
}
