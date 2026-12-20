package e2e_test

import (
	"encoding/json"
	h6s "hydrogen/h6/h6s"
	h6o "hydrogen/h6/output"
	h6r "hydrogen/h6/router"
	"testing"
)

func TestMinimalEndToEnd(t *testing.T) {
	m, _, err := h6s.LoadRegModel("../h6s/model_reg.json")
	if err != nil {
		t.Fatal(err)
	}
	reqJSON := []byte(`{"kind":"reg_exec","inputs":{"r0":2,"r1":0,"r2":1,"r3":5,"r4":0,"r5":0,"r6":0,"r7":0},"instructions":[{"op":"const","dst":"r1","value":3},{"op":"add","dst":"r0","a":"r0","b":"r1"},{"op":"xor","dst":"r2","a":"r2","b":"r1"},{"op":"sub","dst":"r3","a":"r3","b":"r1"},{"op":"copy","dst":"r4","src":"r1"},{"op":"halt","reg":"r0"}]}`)
	req, err := h6r.DecodeRegRequestJSON(reqJSON)
	if err != nil {
		t.Fatal(err)
	}
	p, err := h6r.RouteRegRequest(req)
	if err != nil {
		t.Fatal(err)
	}
	res, err := m.ExecuteRegIR(p, req.Inputs)
	if err != nil {
		t.Fatal(err)
	}
	out := h6o.DecodeRegResult(res)
	raw, _ := json.Marshal(out)
	t.Logf("H6-R -> H6-IR -> H6-S -> H6-O: %s", raw)
	if out["status"] != "ok" || out["answer"] != 5 {
		t.Fatalf("bad output %v", out)
	}
}
