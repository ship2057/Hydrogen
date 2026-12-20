import copy, json, os, sys, unittest
from ir.schema import IR_VERSION, IRValidationError, H6S_STATE_SCHEMA, canonical_json, make_frame, validate_program, validate_frame
from ir.runtime import Machine, IRBlocked, IRRuntimeError
from ir.bus import StateBus, StateBusError
from ir.h6s_adapter import H6SStateAdapter
from ir.interfaces import accept_routed_program

HERE = os.path.dirname(__file__)
EX = os.path.join(os.path.dirname(HERE), "examples")

def load(name):
    with open(os.path.join(EX, name), encoding="utf-8") as f:
        return json.load(f)

def prog(module, inputs, code):
    return {"ir_version": IR_VERSION, "program_id": "t." + module, "module_id": module, "inputs": inputs, "code": code}

class TestValidation(unittest.TestCase):
    def test_add_example_valid(self):
        validate_program(load("add_two.json"))
    def test_unknown_version_rejected(self):
        p = load("add_two.json"); p["ir_version"] = "h6-ir/9.9"
        with self.assertRaises(IRValidationError): validate_program(p)
    def test_unknown_op_rejected(self):
        p = prog("m", [], [{"op": "attention", "dst": "x"}]); p
        with self.assertRaises(IRValidationError): validate_program(p)
    def test_unknown_field_rejected(self):
        p = load("add_two.json"); p["code"][0]["extra"] = 1
        with self.assertRaises(IRValidationError): validate_program(p)
    def test_jump_out_of_range(self):
        p = prog("m", [], [{"op": "jmp", "target": 2}])
        with self.assertRaises(IRValidationError): validate_program(p)
    def test_float_const_rejected(self):
        p = prog("m", [], [{"op": "const", "dst": "x", "value": 1.5}])
        with self.assertRaises(IRValidationError): validate_program(p)
    def test_routing_boundary_accepts_ir_only(self):
        accept_routed_program(load("add_two.json"))
        with self.assertRaises(IRValidationError): accept_routed_program({"answer": "print(1)"})
    def test_canonical_and_digest(self):
        a = {"b": 1, "a": [2, {"z": 3, "y": 4}]}
        b = {"a": [2, {"y": 4, "z": 3}], "b": 1}
        self.assertEqual(canonical_json(a), canonical_json(b))

class TestRuntime(unittest.TestCase):
    def test_add(self):
        m = Machine(load("add_two.json"), inputs={"x": 2, "y": 3}); r = m.run()
        self.assertEqual(r["status"], "halted"); self.assertEqual(r["output"], 5)
    def test_loop_sum(self):
        code = [
            {"op": "const", "dst": "i", "value": 0}, {"op": "const", "dst": "s", "value": 0},
            {"op": "const", "dst": "one", "value": 1}, {"op": "lt", "dst": "cond", "a": "i", "b": "n"},
            {"op": "jz", "cond": "cond", "target": 8}, {"op": "add", "dst": "s", "a": "s", "b": "i"},
            {"op": "add", "dst": "i", "a": "i", "b": "one"}, {"op": "jmp", "target": 3},
            {"op": "halt", "reg": "s"},
        ]
        m = Machine(prog("m", ["n"], code), inputs={"n": 5}); r = m.run()
        self.assertEqual(r["output"], 10); self.assertEqual(r["steps"], 31)
    def test_stack_and_heap(self):
        code = [
            {"op": "push", "src": "x"}, {"op": "pop", "dst": "y"},
            {"op": "const", "dst": "base", "value": 10}, {"op": "const", "dst": "idx", "value": 2},
            {"op": "store", "base": "base", "index": "idx", "src": "y"},
            {"op": "load", "dst": "z", "base": "base", "index": "idx"}, {"op": "halt", "reg": "z"},
        ]
        r = Machine(prog("m", ["x"], code), inputs={"x": 7}).run()
        self.assertEqual(r["output"], 7)
    def test_abstain(self):
        p = prog("m", [], [{"op": "abstain", "reason": "missing test"}])
        r = Machine(p).run(); self.assertEqual(r["status"], "abstained"); self.assertIn("missing test", r["output"]["abstain"])
    def test_step_limit(self):
        p = prog("m", [], [{"op": "jmp", "target": 0}])
        r = Machine(p, max_steps=7).run(); self.assertEqual(r["status"], "step_limit"); self.assertEqual(r["steps"], 7)
    def test_type_error(self):
        p = prog("m", ["x"], [{"op": "add", "dst": "y", "a": "x", "b": "x"}, {"op": "halt", "reg": "y"}])
        with self.assertRaises(IRRuntimeError): Machine(p, inputs={"x": True}).run()

class TestBus(unittest.TestCase):
    def test_state_transfer(self):
        bus = StateBus(); bus.register("producer"); bus.register("consumer")
        p = Machine(load("send_value.json"), inputs={"x": 41}, bus=bus).run()
        self.assertEqual(p["status"], "halted")
        self.assertEqual(bus.pending("consumer", "data"), 1)
        c = Machine(load("recv_value.json"), bus=bus).run()
        self.assertEqual(c["status"], "halted"); self.assertEqual(c["output"], 41)
    def test_fifo_and_capacity(self):
        bus = StateBus(capacity=2)
        for i in range(2):
            bus.send(make_frame(state_schema="h6-state/0.1", src="a", dst="b", channel="c", step=i, payload={"value": i}))
        with self.assertRaises(StateBusError):
            bus.send(make_frame(state_schema="h6-state/0.1", src="a", dst="b", channel="c", step=2, payload={"value": 2}))
        f1 = bus.recv("b", "c"); f2 = bus.recv("b", "c")
        self.assertEqual([f1["payload"]["value"], f2["payload"]["value"]], [0, 1])
    def test_tamper(self):
        f = make_frame(state_schema="h6-state/0.1", src="a", dst="b", channel="c", step=0, payload={"value": 1})
        f["payload"]["value"] = 2
        with self.assertRaises(IRValidationError): validate_frame(f)
    def test_recv_blocks(self):
        bus = StateBus()
        m = Machine(load("recv_value.json"), bus=bus)
        r = m.run()
        self.assertEqual(r["status"], "blocked"); self.assertEqual(r["steps"], 0)
    def test_h6s_snapshot(self):
        a = H6SStateAdapter(n=2, dim=2, module_id="s0")
        cells = [[1.0, 2.0], [3.0, 4.0]]
        f = a.export_frame(cells, dst="s1", step=3)
        self.assertEqual(f["state_schema"], H6S_STATE_SCHEMA)
        self.assertEqual(a.import_frame(f), cells)
        with self.assertRaises(IRValidationError): a.import_frame(a.export_frame([[1.0]], dst="s1"))

if __name__ == "__main__": unittest.main()
