package h6s

import (
	"math"
	"testing"
)

func TestRegParity(t *testing.T) {
	m, cases, err := LoadRegModel("model_reg.json")
	if err != nil {
		t.Fatal(err)
	}
	if len(cases) == 0 {
		t.Fatal("no cases")
	}
	for _, c := range cases {
		logits, arg, err := m.ForwardReg(c.Init, c.Program)
		if err != nil {
			t.Fatal(err)
		}
		maxDiff := 0.0
		for i := range logits {
			for j := range logits[i] {
				d := math.Abs(logits[i][j] - c.Logits[i][j])
				if d > maxDiff {
					maxDiff = d
				}
			}
		}
		for i := range arg {
			if arg[i] != c.Argmax[i] {
				t.Fatalf("case %d register %d: go argmax %d, torch %d (maxdiff %g)", c.Case, i, arg[i], c.Argmax[i], maxDiff)
			}
		}
		t.Logf("case %d len=%d max_abs_logit_diff=%.3e", c.Case, c.Length, maxDiff)
		if maxDiff > 2e-3 {
			t.Fatalf("case %d parity diff %g too large", c.Case, maxDiff)
		}
	}
}
