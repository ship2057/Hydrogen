package bus_test

import (
	h6bus "hydrogen/h6/bus"
	h6ir "hydrogen/h6/ir"
	"sync"
	"testing"
)

func TestFIFOAndCapacity(t *testing.T) {
	b := h6bus.New(2)
	for i := int64(0); i < 2; i++ {
		f, _ := h6ir.MakeFrame(h6ir.StateSchema, "a", "b", "c", i, map[string]any{"value": i}, "")
		if err := b.Send(f); err != nil {
			t.Fatal(err)
		}
	}
	f, _ := h6ir.MakeFrame(h6ir.StateSchema, "a", "b", "c", 99, map[string]any{"value": int64(99)}, "")
	if err := b.Send(f); err == nil {
		t.Fatal("capacity not enforced")
	}
	for i := int64(0); i < 2; i++ {
		fp, ok := b.Recv("b", "c")
		if !ok || (*fp)["payload"].(map[string]any)["value"] != i {
			t.Fatalf("fifo %v", fp)
		}
	}
}

func TestConcurrentProducers(t *testing.T) {
	b := h6bus.New(256)
	var wg sync.WaitGroup
	producers := 8
	per := 32
	for p := 0; p < producers; p++ {
		wg.Add(1)
		go func(p int) {
			defer wg.Done()
			for i := 0; i < per; i++ {
				f, _ := h6ir.MakeFrame(h6ir.StateSchema, "p", "consumer", "data", int64(i), map[string]any{"value": int64(p*1000 + i)}, "")
				if err := b.Send(f); err != nil {
					t.Error(err)
					return
				}
			}
		}(p)
	}
	wg.Wait()
	count := 0
	for {
		if _, ok := b.Recv("consumer", "data"); !ok {
			break
		}
		count++
	}
	if count != producers*per {
		t.Fatalf("got %d, want %d", count, producers*per)
	}
}
