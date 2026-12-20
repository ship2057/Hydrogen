package h6s_test

import (
	h6bus "hydrogen/h6/bus"
	h6s "hydrogen/h6/h6s"
	"math"
	"testing"
)

func TestContinuationUsesTransferredState(t *testing.T) {
	m, cases, err := h6s.LoadRegModel("model_reg.json")
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range cases {
		if c.Continuation == nil {
			t.Fatal("missing continuation")
		}
		_, _, state, err := m.ForwardRegState(c.Init, c.Program)
		if err != nil {
			t.Fatal(err)
		}
		f, err := h6s.MakeRegStateFrame("producer", "consumer", int64(len(c.Program)), "cont", state)
		if err != nil {
			t.Fatal(err)
		}
		bus := h6bus.New(1)
		if err := bus.Send(f); err != nil {
			t.Fatal(err)
		}
		fp, ok := bus.Recv("consumer", "h6s.state")
		if !ok {
			t.Fatal("no frame")
		}
		st, err := h6s.ImportRegStateFrame(*fp)
		if err != nil {
			t.Fatal(err)
		}
		logits, arg, contState, err := m.ForwardRegStateFrom(st.Cells, c.Continuation.Program)
		if err != nil {
			t.Fatal(err)
		}
		d := 0.0
		for i := range logits {
			for j := range logits[i] {
				x := math.Abs(logits[i][j] - c.Continuation.Logits[i][j])
				if x > d {
					d = x
				}
			}
		}
		for i := range arg {
			if arg[i] != c.Continuation.Argmax[i] {
				t.Fatalf("case %d reg %d argmax %d != %d", c.Case, i, arg[i], c.Continuation.Argmax[i])
			}
		}
		sd := 0.0
		for i := range contState {
			for j := range contState[i] {
				x := math.Abs(contState[i][j] - c.Continuation.State[i][j])
				if x > sd {
					sd = x
				}
			}
		}
		if d > 2e-3 || sd > 2e-3 {
			t.Fatalf("case %d continuation logits diff %.3e state diff %.3e", c.Case, d, sd)
		}
		t.Logf("case %d continuation argmax=%v logit_diff=%.2e state_diff=%.2e", c.Case, arg, d, sd)
	}
}
