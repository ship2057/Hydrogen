package main

import (
	"flag"
	"fmt"
	"runtime"
	"time"

	h6lm "hydrogen/h6/lm"
)

func main() {
	modelPath := flag.String("model", "lm/model_h6lm.json", "model json")
	prompt := flag.String("prompt", "Hydrogen ", "prompt")
	n := flag.Int("n", 32, "bytes to generate")
	flag.Parse()
	runtime.GOMAXPROCS(runtime.NumCPU())
	t0 := time.Now()
	m, _, err := h6lm.LoadModel(*modelPath)
	if err != nil {
		panic(err)
	}
	loadMS := time.Since(t0).Milliseconds()
	var ms0, ms1 runtime.MemStats
	runtime.ReadMemStats(&ms0)
	t1 := time.Now()
	out, err := m.Generate([]byte(*prompt), *n)
	if err != nil {
		panic(err)
	}
	genMS := time.Since(t1).Milliseconds()
	runtime.ReadMemStats(&ms1)
	fmt.Printf("load_ms=%d gen_ms=%d bytes=%d ms_per_byte=%.2f heap_alloc_mb=%.2f total_alloc_mb=%.2f\n", loadMS, genMS, len(out), float64(genMS)/float64(*n), float64(ms1.HeapAlloc)/1e6, float64(ms1.TotalAlloc)/1e6)
	fmt.Printf("state_cells=128 state_dim=128 state_kb=64 no_kv=true no_attention=true\n")
	fmt.Printf("OUTPUT:%q\n", string(out))
}
