package h6s

import (
	"math"
	"testing"
)

// simulateIRRef mirrors h6s_core.simulate_ir_ref exactly.
func simulateIRRef(opNames []string, args []int) []int {
	st := make([]int, 0, 4)
	for i, op := range opNames {
		a := args[i]
		switch op {
		case "push":
			st = append([]int{a % 16}, st...)
		case "pop":
			if len(st) > 0 {
				st = st[1:]
			}
		case "add", "sub", "xor":
			if len(st) < 2 {
				st = append([]int{a % 16}, st...)
			} else {
				top, sec := st[0], st[1]
				st = st[2:]
				var v int
				switch op {
				case "add":
					v = (top + sec) % 16
				case "sub":
					v = (top - sec) % 16
					if v < 0 {
						v += 16
					}
				case "xor":
					v = top ^ sec
				}
				st = append([]int{v}, st...)
			}
		case "dup":
			if len(st) < 4 && len(st) > 0 {
				st = append([]int{st[0]}, st...)
			}
		case "swap":
			if len(st) >= 2 {
				st[0], st[1] = st[1], st[0]
			}
		}
	}
	for len(st) < 4 {
		st = append(st, 0)
	}
	return st[:4]
}

func TestStackParity(t *testing.T) {
	m, cases, err := LoadStackModel("stack_model.json")
	if err != nil {
		t.Fatal(err)
	}
	if len(cases) != 4 {
		t.Fatalf("want 4 parity cases, got %d", len(cases))
	}
	seen := map[int]bool{}
	for _, c := range cases {
		if len(c.Ops) != c.Length || len(c.Args) != c.Length {
			t.Fatalf("case %d bad ops/args/length", c.Case)
		}
		for _, o := range c.Ops {
			seen[o] = true
		}
		logits, arg, state, err := m.ForwardIRState(c.Ops, c.Args)
		if err != nil {
			t.Fatal(err)
		}
		maxLogitDiff := 0.0
		for i := range logits {
			for j := range logits[i] {
				d := math.Abs(logits[i][j] - c.Logits[i][j])
				if d > maxLogitDiff {
					maxLogitDiff = d
				}
			}
		}
		maxStateDiff := 0.0
		for i := range state {
			for j := range state[i] {
				d := math.Abs(state[i][j] - c.State[i][j])
				if d > maxStateDiff {
					maxStateDiff = d
				}
			}
		}
		for i := range arg {
			if arg[i] != c.Argmax[i] {
				t.Fatalf("case %d (%s) cell %d: go argmax %d, torch %d (logit maxdiff %g)", c.Case, c.Name, i, arg[i], c.Argmax[i], maxLogitDiff)
			}
		}
		ref := simulateIRRef(c.OpNames, c.Args)
		for i := range ref {
			if ref[i] != c.Reference[i] {
				t.Fatalf("case %d reference mismatch: go-ref %v, torch-ref %v", c.Case, ref, c.Reference)
			}
			if arg[i] != ref[i] {
				t.Fatalf("case %d (%s) cell %d: model argmax %d != reference %d", c.Case, c.Name, i, arg[i], ref[i])
			}
		}
		t.Logf("case %d %-16s K=%d argmax=%v ref=%v max_abs_logit_diff=%.3e max_abs_state_diff=%.3e",
			c.Case, c.Name, c.Length, arg, ref, maxLogitDiff, maxStateDiff)
		if maxLogitDiff > 2e-3 {
			t.Fatalf("case %d logit parity diff %g too large", c.Case, maxLogitDiff)
		}
		if maxStateDiff > 2e-3 {
			t.Fatalf("case %d state parity diff %g too large", c.Case, maxStateDiff)
		}
	}
	if len(seen) != 7 {
		t.Fatalf("parity cases must cover all 7 IR ops, got %v", seen)
	}
	for op := IROpPush; op <= IROpSwap; op++ {
		if !seen[op] {
			t.Fatalf("op id %d not covered by parity cases", op)
		}
	}
}

func TestStackNamesAndValidation(t *testing.T) {
	m, _, err := LoadStackModel("stack_model.json")
	if err != nil {
		t.Fatal(err)
	}
	wantOps := []string{"push", "pop", "add", "sub", "xor", "dup", "swap"}
	if len(m.IROps) != len(wantOps) {
		t.Fatalf("ir_ops = %v", m.IROps)
	}
	for i, o := range wantOps {
		if m.IROps[i] != o {
			t.Fatalf("ir_ops[%d] = %q, want %q", i, m.IROps[i], o)
		}
	}
	if len(m.IRAddrs) != 4 || m.IRAddrs[0] != 104 || m.IRAddrs[1] != 105 || m.IRAddrs[2] != 107 || m.IRAddrs[3] != 111 {
		t.Fatalf("ir_addrs = %v", m.IRAddrs)
	}
	if _, _, err := m.ForwardIR([]int{0, 1}, []int{0}); err == nil {
		t.Fatal("expected ops/args length mismatch error")
	}
	if _, _, err := m.ForwardIR([]int{7}, []int{0}); err == nil {
		t.Fatal("expected bad op id error")
	}
	if _, _, err := m.ForwardIR([]int{IROpPush}, []int{16}); err == nil {
		t.Fatal("expected bad arg error")
	}
	if _, _, err := m.ForwardIR([]int{IROpPush}, []int{0}); err != nil {
		t.Fatalf("valid push failed: %v", err)
	}
}
