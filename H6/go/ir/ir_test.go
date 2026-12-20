package ir_test

import (
	"encoding/json"
	h6bus "hydrogen/h6/bus"
	h6ir "hydrogen/h6/ir"
	"os"
	"testing"
)

func load(t *testing.T, name string) any {
	b, err := os.ReadFile("../../ir/examples/" + name)
	if err != nil {
		t.Fatal(err)
	}
	v, err := h6ir.DecodeJSON(b)
	if err != nil {
		t.Fatal(err)
	}
	return v
}

func prog(module string, inputs []any, code []any) map[string]any {
	return map[string]any{"ir_version": h6ir.IRVersion, "program_id": "t." + module, "module_id": module, "inputs": inputs, "code": code}
}

func TestValidateAndDigest(t *testing.T) {
	p := load(t, "add_two.json")
	if err := h6ir.ValidateProgram(p); err != nil {
		t.Fatal(err)
	}
	bad := load(t, "add_two.json").(map[string]any)
	bad["ir_version"] = "h6-ir/9.9"
	if err := h6ir.ValidateProgram(bad); err == nil {
		t.Fatal("bad version accepted")
	}
	bad2 := load(t, "add_two.json").(map[string]any)
	bad2["code"].([]any)[0].(map[string]any)["op"] = "attention"
	if err := h6ir.ValidateProgram(bad2); err == nil {
		t.Fatal("unknown op accepted")
	}
	bad3 := load(t, "add_two.json").(map[string]any)
	bad3["code"].([]any)[0].(map[string]any)["extra"] = 1
	if err := h6ir.ValidateProgram(bad3); err == nil {
		t.Fatal("extra field accepted")
	}
	bad4 := prog("m", []any{}, []any{map[string]any{"op": "jmp", "target": int64(2)}})
	if err := h6ir.ValidateProgram(bad4); err == nil {
		t.Fatal("out of range jump accepted")
	}
	bad5 := prog("m", []any{}, []any{map[string]any{"op": "const", "dst": "x", "value": 1.5}})
	if err := h6ir.ValidateProgram(bad5); err == nil {
		t.Fatal("float const accepted")
	}
	d1, _ := h6ir.ProgramDigest(p)
	d2, _ := h6ir.ProgramDigest(p)
	if d1 != d2 {
		t.Fatal("digest unstable")
	}
}

func TestRuntimeAdd(t *testing.T) {
	v := load(t, "add_two.json")
	p, err := h6ir.ParseProgramValue(v)
	if err != nil {
		t.Fatal(err)
	}
	m, err := h6ir.NewMachine(p, map[string]any{"x": int64(2), "y": int64(3)}, nil, 100)
	if err != nil {
		t.Fatal(err)
	}
	r := m.Run()
	if r.Status != "halted" || r.Output != int64(5) {
		t.Fatalf("got %+v", r)
	}
}

func TestRuntimeLoopStackHeap(t *testing.T) {
	code := []any{
		map[string]any{"op": "const", "dst": "i", "value": int64(0)}, map[string]any{"op": "const", "dst": "s", "value": int64(0)},
		map[string]any{"op": "const", "dst": "one", "value": int64(1)}, map[string]any{"op": "lt", "dst": "cond", "a": "i", "b": "n"},
		map[string]any{"op": "jz", "cond": "cond", "target": int64(8)}, map[string]any{"op": "add", "dst": "s", "a": "s", "b": "i"},
		map[string]any{"op": "add", "dst": "i", "a": "i", "b": "one"}, map[string]any{"op": "jmp", "target": int64(3)},
		map[string]any{"op": "halt", "reg": "s"},
	}
	p, err := h6ir.ParseProgramValue(prog("m", []any{"n"}, code))
	if err != nil {
		t.Fatal(err)
	}
	m, _ := h6ir.NewMachine(p, map[string]any{"n": int64(5)}, nil, 1000)
	r := m.Run()
	if r.Output != int64(10) {
		t.Fatalf("loop output %v", r.Output)
	}
	code2 := []any{
		map[string]any{"op": "push", "src": "x"}, map[string]any{"op": "pop", "dst": "y"},
		map[string]any{"op": "const", "dst": "base", "value": int64(10)}, map[string]any{"op": "const", "dst": "idx", "value": int64(2)},
		map[string]any{"op": "store", "base": "base", "index": "idx", "src": "y"},
		map[string]any{"op": "load", "dst": "z", "base": "base", "index": "idx"}, map[string]any{"op": "halt", "reg": "z"},
	}
	p2, _ := h6ir.ParseProgramValue(prog("m", []any{"x"}, code2))
	m2, _ := h6ir.NewMachine(p2, map[string]any{"x": int64(7)}, nil, 100)
	if m2.Run().Output != int64(7) {
		t.Fatal("heap failed")
	}
}

func TestAbstainAndStepLimit(t *testing.T) {
	p, _ := h6ir.ParseProgramValue(prog("m", []any{}, []any{map[string]any{"op": "abstain", "reason": "missing test"}}))
	m, _ := h6ir.NewMachine(p, map[string]any{}, nil, 10)
	if m.Run().Status != "abstained" {
		t.Fatal("abstain")
	}
	p2, _ := h6ir.ParseProgramValue(prog("m", []any{}, []any{map[string]any{"op": "jmp", "target": int64(0)}}))
	m2, _ := h6ir.NewMachine(p2, map[string]any{}, nil, 7)
	if m2.Run().Status != "step_limit" {
		t.Fatal("limit")
	}
}

func TestStateTransfer(t *testing.T) {
	bus := h6bus.New(4)
	ps, _ := h6ir.ParseProgramValue(load(t, "send_value.json"))
	pc, _ := h6ir.ParseProgramValue(load(t, "recv_value.json"))
	prod, _ := h6ir.NewMachine(ps, map[string]any{"x": int64(41)}, bus, 100)
	pr := prod.Run()
	if pr.Status != "halted" {
		t.Fatalf("producer %+v", pr)
	}
	if bus.Pending("consumer", "data") != 1 {
		t.Fatal("no frame queued")
	}
	cons, _ := h6ir.NewMachine(pc, map[string]any{}, bus, 100)
	cr := cons.Run()
	if cr.Status != "halted" || cr.Output != int64(41) {
		t.Fatalf("consumer %+v", cr)
	}
}

func TestFramingAndTamper(t *testing.T) {
	f, err := h6ir.MakeFrame(h6ir.StateSchema, "a", "b", "c", 0, map[string]any{"value": int64(1)}, "")
	if err != nil {
		t.Fatal(err)
	}
	if err := h6ir.ValidateFrame(f); err != nil {
		t.Fatal(err)
	}
	f["payload"].(map[string]any)["value"] = int64(2)
	if err := h6ir.ValidateFrame(f); err == nil {
		t.Fatal("tamper accepted")
	}
	raw, _ := json.Marshal(f)
	if len(raw) == 0 {
		t.Fatal("bad json")
	}
}

func TestRecvBlocked(t *testing.T) {
	bus := h6bus.New(1)
	p, _ := h6ir.ParseProgramValue(load(t, "recv_value.json"))
	m, _ := h6ir.NewMachine(p, map[string]any{}, bus, 100)
	r := m.Run()
	if r.Status != "blocked" || r.Steps != 0 {
		t.Fatalf("got %+v", r)
	}
}
