package lm

import (
	"math"
	"testing"
)

func TestParity(t *testing.T) {
	m, cases, err := LoadModel("model_h6lm.json")
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range cases {
		logits, state, err := m.Forward(c.Tokens)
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
		for i := range logits {
			if argmax(logits[i]) != c.Argmax[i] {
				t.Fatalf("case %d pos %d argmax mismatch (maxdiff %.3g)", c.Case, i, maxDiff)
			}
		}
		if maxDiff > 2e-3 {
			t.Fatalf("case %d parity diff %g", c.Case, maxDiff)
		}
		t.Logf("case %d len=%d max_logit_diff=%.3e state=%dx%d", c.Case, c.Length, maxDiff, len(state), len(state[0]))
	}
}

func TestGenerate(t *testing.T) {
	m, _, err := LoadModel("model_h6lm.json")
	if err != nil {
		t.Fatal(err)
	}
	out, err := m.Generate([]byte("Hydrogen "), 16)
	if err != nil {
		t.Fatal(err)
	}
	if len(out) != 25 {
		t.Fatalf("len %d", len(out))
	}
	t.Logf("generated: %q", string(out))
}
