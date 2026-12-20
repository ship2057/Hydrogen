package h6s_test

import (
	h6bus "hydrogen/h6/bus"
	h6s "hydrogen/h6/h6s"
	h6ir "hydrogen/h6/ir"
	"math"
	"testing"
	"time"
)

func maxDiff(a, b [][]float64) float64 {
	d := 0.0
	for i := range a {
		for j := range a[i] {
			x := math.Abs(a[i][j] - b[i][j])
			if x > d {
				d = x
			}
		}
	}
	return d
}

func TestRegStateParity(t *testing.T) {
	m, cases, err := h6s.LoadRegModel("model_reg.json")
	if err != nil {
		t.Fatal(err)
	}
	c := cases[0]
	_, _, state, err := m.ForwardRegState(c.Init, c.Program)
	if err != nil {
		t.Fatal(err)
	}
	d := maxDiff(state, c.State)
	if d > 2e-3 {
		t.Fatalf("state parity diff %g", d)
	}
	t.Logf("state vs PyTorch max diff %.3e", d)
}

func TestTwoActorStateTransfer(t *testing.T) {
	m, cases, err := h6s.LoadRegModel("model_reg.json")
	if err != nil {
		t.Fatal(err)
	}
	c := cases[1]
	bus := h6bus.New(4)
	type prod struct {
		state [][]float64
		frame h6ir.Frame
		err   error
	}
	pch := make(chan prod, 1)
	go func() {
		_, _, state, err := m.ForwardRegState(c.Init, c.Program)
		if err != nil {
			pch <- prod{err: err}
			return
		}
		f, err := h6s.MakeRegStateFrame("h6s-producer", "h6s-consumer", int64(len(c.Program)), "case-1", state)
		if err == nil {
			err = bus.Send(f)
		}
		pch <- prod{state: state, frame: f, err: err}
	}()
	type cons struct {
		state [][]float64
		err   error
	}
	cch := make(chan cons, 1)
	go func() {
		deadline := time.Now().Add(2 * time.Second)
		for time.Now().Before(deadline) {
			fp, ok := bus.Recv("h6s-consumer", "h6s.state")
			if !ok {
				time.Sleep(time.Millisecond)
				continue
			}
			st, err := h6s.ImportRegStateFrame(*fp)
			if err != nil {
				cch <- cons{err: err}
				return
			}
			cch <- cons{state: st.Cells}
			return
		}
		cch <- cons{err: h6ir.ErrBlocked}
	}()
	p := <-pch
	if p.err != nil {
		t.Fatal(p.err)
	}
	cr := <-cch
	if cr.err != nil {
		t.Fatal(cr.err)
	}
	if d := maxDiff(p.state, c.State); d > 2e-3 {
		t.Fatalf("producer state vs torch %g", d)
	}
	if d := maxDiff(p.state, cr.state); d != 0 {
		t.Fatalf("consumer state differs %g", d)
	}
	if bus.Pending("h6s-consumer", "h6s.state") != 0 {
		t.Fatal("frame left in queue")
	}
	if p.frame["state_schema"] != h6ir.H6SStateSchema {
		t.Fatal("schema")
	}
	t.Logf("two actors transferred 8x128 state, checksum=%v", p.frame["checksum"])
}
