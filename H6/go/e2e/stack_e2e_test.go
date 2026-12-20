package e2e_test

import (
	"encoding/json"
	h6bus "hydrogen/h6/bus"
	h6s "hydrogen/h6/h6s"
	h6o "hydrogen/h6/output"
	h6r "hydrogen/h6/router"
	"hydrogen/h6/stackir"
	"testing"
)

func TestStackProfileEndToEnd(t *testing.T) {
	m, _, err := h6s.LoadStackModel("../h6s/stack_model.json")
	if err != nil {
		t.Fatal(err)
	}
	p, err := h6r.CompileStackCode("2 3 + 1 ^ dup swap halt")
	if err != nil {
		t.Fatal(err)
	}
	ops, args, err := stackir.IDs(p)
	if err != nil {
		t.Fatal(err)
	}
	_, pred, state, err := m.ForwardIRState(ops, args)
	if err != nil {
		t.Fatal(err)
	}
	ref, err := stackir.Simulate(p)
	if err != nil {
		t.Fatal(err)
	}
	out := h6o.DecodeStackResult(pred, ref)
	raw, _ := json.Marshal(out)
	t.Logf("stack profile -> H6-O: %s", raw)
	if out["status"] != "ok" || out["answer"] != 4 {
		t.Fatalf("bad stack output %v", out)
	}
	// Optional state transfer of the 4x128 stack state through the explicit bus.
	f, err := h6s.MakeStackStateFrame("h6s-producer", "h6s-consumer", int64(len(ops)), p.ProgramID, state)
	if err != nil {
		t.Fatal(err)
	}
	bus := h6bus.New(1)
	if err := bus.Send(f); err != nil {
		t.Fatal(err)
	}
	fp, ok := bus.Recv("h6s-consumer", "h6s.stack")
	if !ok {
		t.Fatal("no stack frame")
	}
	st, err := h6s.ImportStackStateFrame(*fp)
	if err != nil {
		t.Fatal(err)
	}
	if len(st) != 4 {
		t.Fatal("bad stack state")
	}
	t.Logf("stack state transferred: cells=%d checksum=%v", len(st), f["checksum"])
}
