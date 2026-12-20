package main

import (
	"fmt"
	h6bus "hydrogen/h6/bus"
	h6ir "hydrogen/h6/ir"
)

func load(s string) *h6ir.Program {
	p, err := h6ir.ParseProgram([]byte(s))
	if err != nil {
		panic(err)
	}
	return p
}

func main() {
	bus := h6bus.New(16)
	producer := load(`{"ir_version":"h6-ir/0.1","program_id":"demo.send","module_id":"producer","inputs":["x"],"code":[{"op":"send","channel":"data","src":"x","dst":"consumer"},{"op":"halt","reg":"x"}]}`)
	consumer := load(`{"ir_version":"h6-ir/0.1","program_id":"demo.recv","module_id":"consumer","inputs":[],"code":[{"op":"recv","channel":"data","dst":"y"},{"op":"emit","src":"y"},{"op":"halt","reg":"y"}]}`)
	mp, _ := h6ir.NewMachine(producer, map[string]any{"x": int64(41)}, bus, 100)
	rp := mp.Run()
	mc, _ := h6ir.NewMachine(consumer, map[string]any{}, bus, 100)
	rc := mc.Run()
	fmt.Printf("producer=%s consumer=%s output=%v emitted=%v pending=%d\n", rp.Status, rc.Status, rc.Output, rc.Emitted, bus.Pending("consumer", "data"))
}
