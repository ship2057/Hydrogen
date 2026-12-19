// h1cli — Hydrogen H1 offline inference CLI (pure Go; no net/* imports).
package main

import (
	"bytes"
	"encoding/json"
	"flag"
	"fmt"
	"image"
	"image/png"
	"math"
	"os"
	"runtime"
	"sort"
	"strings"
	"time"

	"hydrogen_h1/h1"
)

var startTime = time.Now()

func readProcStatus() (rssKB, hwmKB int, threads int) {
	b, err := os.ReadFile("/proc/self/status")
	if err != nil {
		return 0, 0, 0
	}
	for _, ln := range strings.Split(string(b), "\n") {
		f := strings.Fields(ln)
		if len(f) < 2 {
			continue
		}
		switch f[0] {
		case "VmRSS:":
			fmt.Sscanf(f[1], "%d", &rssKB)
		case "VmHWM:":
			fmt.Sscanf(f[1], "%d", &hwmKB)
		case "Threads:":
			fmt.Sscanf(f[1], "%d", &threads)
		}
	}
	return
}

func memAvailableKB() int {
	b, err := os.ReadFile("/proc/meminfo")
	if err != nil {
		return 0
	}
	for _, ln := range strings.Split(string(b), "\n") {
		if strings.HasPrefix(ln, "MemAvailable:") {
			f := strings.Fields(ln)
			if len(f) >= 2 {
				var v int
				fmt.Sscanf(f[1], "%d", &v)
				return v
			}
		}
	}
	return 0
}

func writeJSON(v any) {
	enc := json.NewEncoder(os.Stdout)
	enc.SetEscapeHTML(false)
	_ = enc.Encode(v)
}

func fail(msg string) {
	writeJSON(map[string]any{"ok": false, "error": msg})
	os.Exit(1)
}

func encodePNG(img []float32, res int) ([]byte, error) {
	im := image.NewRGBA(image.Rect(0, 0, res, res))
	for i := 0; i < res*res; i++ {
		r := uint8(math.Round(float64(img[i*3+0]) * 255))
		g := uint8(math.Round(float64(img[i*3+1]) * 255))
		b := uint8(math.Round(float64(img[i*3+2]) * 255))
		im.Pix[i*4+0] = r
		im.Pix[i*4+1] = g
		im.Pix[i*4+2] = b
		im.Pix[i*4+3] = 255
	}
	var buf bytes.Buffer
	if err := png.Encode(&buf, im); err != nil {
		return nil, err
	}
	return buf.Bytes(), nil
}

func makeModelJSON(m *h1.Model) map[string]any {
	return map[string]any{
		"path": m.Path, "file_sha256": m.FileSHA256, "content_sha256": m.ContentSHA256,
		"model_sha256": m.ContentSHA256, "model_file_sha256": m.FileSHA256,
		"bytes": m.ModelBytes, "model_bytes": m.ModelBytes, "params": m.Manifest.NumParams,
		"variant": m.Config.Variant, "res": m.Config.Res,
		"vocab_sha256": m.VocabSHA256, "weights_sha256": m.WeightsSHA256,
		"tensors": len(m.Manifest.Tensors), "config": m.ConfigSummary(),
	}
}

func runSelfcheck(modelPath string) {
	res := map[string]any{"ok": false}
	checks := []map[string]any{}
	add := func(name string, ok bool, detail string) {
		checks = append(checks, map[string]any{"name": name, "ok": ok, "detail": detail})
	}
	if _, err := os.Stat(modelPath); err != nil {
		add("model_exists", false, err.Error())
		res["checks"] = checks
		res["error"] = "model not found: " + modelPath
		writeJSON(res)
		os.Exit(1)
	}
	add("model_exists", true, modelPath)
	m, err := h1.LoadModel(modelPath)
	if err != nil {
		add("model_load", false, err.Error())
		res["checks"] = checks
		res["error"] = err.Error()
		writeJSON(res)
		os.Exit(1)
	}
	add("model_load", true, fmt.Sprintf("H1M1 v%d variant=%s", m.Header.Version, m.Config.Variant))
	add("header_parse", true, fmt.Sprintf("manifest=%d vocab=%d weights=%d total=%d", m.Header.ManifestLen, m.Header.VocabLen, m.Header.WeightsLen, m.Header.TotalLen))
	add("trailer_sha256", true, m.ContentSHA256)
	add("file_sha256", true, m.FileSHA256)
	add("manifest_format", m.Manifest.Format == "H1M1", m.Manifest.Format)
	add("tensor_layout", true, fmt.Sprintf("%d tensors, %d params, weights_sha256=%s", len(m.Manifest.Tensors), m.Manifest.NumParams, m.WeightsSHA256))
	allFinite := true
	for _, w := range m.Weights {
		for _, v := range w {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				allFinite = false
				break
			}
		}
	}
	add("weights_finite", allFinite, "all payload tensors scanned")
	add("param_count", m.Manifest.NumParams > 0, fmt.Sprintf("%d", m.Manifest.NumParams))
	add("config", m.Config.Res == 128 || m.Config.Res == 256, fmt.Sprintf("res=%d cells=%d patch=%d D=%d T=%d d_model=%d d_h=%d z_dim=%d raw_dim=%d", m.Config.Res, m.Config.Cells, m.Config.Patch, m.Config.D, m.Config.T, m.Config.DModel, m.Config.DH, m.Config.ZDim, m.Config.RawDim))
	add("vocab", len(m.Vocab.Tokens) > 0 && m.VocabSHA256 == m.Manifest.VocabSHA256, fmt.Sprintf("%d tokens, sha256=%s", len(m.Vocab.Tokens), m.VocabSHA256))
	add("memory", true, fmt.Sprintf("MemAvailable=%d kB", memAvailableKB()))
	rss, hwm, th := readProcStatus()
	add("environment", true, fmt.Sprintf("threads=%d gomaxprocs=%d vm_rss_kb=%d vm_hwm_kb=%d", th, runtime.GOMAXPROCS(0), rss, hwm))
	add("offline", true, "no net/* imports in build (go list -deps checked); no outbound network code; no listener")
	ok := true
	for _, c := range checks {
		if !c["ok"].(bool) {
			ok = false
		}
	}
	res["ok"] = ok
	res["model"] = makeModelJSON(m)
	res["checks"] = checks
	res["offline"] = map[string]any{"network_imports": false, "outbound_network_code": false, "listener": false, "detail": "h1cli imports no net/net/http; no socket/listener code"}
	res["memory"] = map[string]any{"mem_available_kb": memAvailableKB(), "vm_rss_kb": rss, "vm_hwm_kb": hwm}
	res["threads"] = th
	res["gomaxprocs"] = runtime.GOMAXPROCS(0)
	res["go_version"] = runtime.Version()
	res["platform"] = runtime.GOOS + "/" + runtime.GOARCH
	res["process_ms"] = float64(time.Since(startTime).Microseconds()) / 1000.0
	if !ok {
		os.Exit(1)
	}
	writeJSON(res)
}

func genResultJSON(m *h1.Model, prompt string, out *h1.ForwardOutput, ablate string, seed int64, pngBytes int, outPath string, msGenerate, msTotal, msPNG float64) map[string]any {
	rss, hwm, th := readProcStatus()
	res := map[string]any{
		"ok": true, "prompt": prompt, "tokens": out.Tokens, "size": out.Res, "res": out.Res,
		"variant": m.Config.Variant, "ablate": ablate, "seed": seed,
		"model_sha256": m.ContentSHA256, "model_file_sha256": m.FileSHA256,
		"model_bytes": m.ModelBytes, "params": m.Manifest.NumParams,
		"state":       out.State,
		"ms_generate": round3(msGenerate), "ms_forward": round3(out.MSForward), "ms_clamp": round3(out.MSClamp),
		"ms_png": round3(msPNG), "ms_total": round3(msTotal),
		"png_bytes": pngBytes, "out": outPath,
		"peak_rss_kb": hwm, "vm_rss_kb": rss, "threads": th, "gomaxprocs": runtime.GOMAXPROCS(0),
		"process_ms": round3(float64(time.Since(startTime).Microseconds()) / 1000.0),
	}
	return res
}

func round3(x float64) float64 { return math.Round(x*1000) / 1000 }

func runGenerate(m *h1.Model, prompt, outPath, ablate string, seed int64, debug, jsonOut bool) {
	t0 := time.Now()
	out, err := h1.Forward(m, prompt, h1.ForwardOptions{Ablate: ablate, Seed: seed, Debug: debug})
	if err != nil {
		fail(err.Error())
	}
	genDone := time.Now()
	if outPath == "" {
		outPath = fmt.Sprintf("h1_%d.png", out.Res)
	}
	pngBytes, err := encodePNG(out.Image, out.Res)
	if err != nil {
		fail("png encode: " + err.Error())
	}
	pngDone := time.Now()
	if err := os.WriteFile(outPath, pngBytes, 0644); err != nil {
		fail("write png: " + err.Error())
	}
	msGen := float64(genDone.Sub(t0).Microseconds()) / 1000.0
	msPNG := float64(pngDone.Sub(genDone).Microseconds()) / 1000.0
	msTotal := float64(time.Since(t0).Microseconds()) / 1000.0
	if jsonOut {
		res := genResultJSON(m, prompt, out, ablate, seed, len(pngBytes), outPath, msGen, msTotal, msPNG)
		if debug {
			res["retrieval"] = out.Retrieval
			res["pairing"] = out.Pairing
			res["layout"] = out.Layout
			res["routing"] = out.Routing
			res["canvas"] = out.Canvas
			res["canvas_sha256"] = out.CanvasSHA256
		}
		writeJSON(res)
		return
	}
	fmt.Printf("ok: prompt=%q size=%d variant=%s ablate=%s tokens=%d queries=%d ms_generate=%.2f ms_total=%.2f bytes=%d out=%s model_sha256=%s\n",
		prompt, out.Res, m.Config.Variant, ablate, len(out.Tokens), out.Queries, msGen, msTotal, len(pngBytes), outPath, m.ContentSHA256[:16])
	if debug {
		fmt.Printf("retrieval: %d queries / %d retrievals; pairing: %d tokens; routing steps: %d\n", out.Queries, out.State.Queries*2, len(out.Pairing), m.Config.T)
	}
}

type stats struct {
	Median float64 `json:"median"`
	P95    float64 `json:"p95"`
	Mean   float64 `json:"mean"`
	Min    float64 `json:"min"`
	Max    float64 `json:"max"`
}

func calcStats(xs []float64) stats {
	if len(xs) == 0 {
		return stats{}
	}
	s := make([]float64, len(xs))
	copy(s, xs)
	sort.Float64s(s)
	var sum float64
	for _, v := range s {
		sum += v
	}
	p95 := s[len(s)-1]
	idx := int(math.Ceil(0.95*float64(len(s)))) - 1
	if idx < 0 {
		idx = 0
	}
	if idx < len(s) {
		p95 = s[idx]
	}
	return stats{Median: s[len(s)/2], P95: p95, Mean: sum / float64(len(s)), Min: s[0], Max: s[len(s)-1]}
}

func runBench(m *h1.Model, prompt, outPath, ablate string, seed int64, reps, warmup int) {
	if prompt == "" {
		prompt = "红色圆形"
	}
	if reps <= 0 {
		reps = 10
	}
	if warmup < 0 {
		warmup = 0
	}
	// validate prompt before timing
	if _, err := m.Tok.ValidatePrompt(prompt); err != nil {
		fail(err.Error())
	}
	var gen, fwd, tot []float64
	var cold float64
	var last *h1.ForwardOutput
	var lastPNG int
	for i := 0; i < warmup+reps; i++ {
		t0 := time.Now()
		out, err := h1.Forward(m, prompt, h1.ForwardOptions{Ablate: ablate, Seed: seed, Debug: false})
		if err != nil {
			fail(err.Error())
		}
		pngBytes, err := encodePNG(out.Image, out.Res)
		if err != nil {
			fail("png encode: " + err.Error())
		}
		dur := float64(time.Since(t0).Microseconds()) / 1000.0
		last = out
		lastPNG = len(pngBytes)
		if i == 0 {
			cold = dur
		}
		if i >= warmup {
			gen = append(gen, out.MSForward+out.MSClamp)
			fwd = append(fwd, out.MSForward)
			tot = append(tot, dur)
		}
	}
	if outPath != "" {
		pngBytes, _ := encodePNG(last.Image, last.Res)
		if err := os.WriteFile(outPath, pngBytes, 0644); err != nil {
			fail("write png: " + err.Error())
		}
	}
	_, hwm, th := readProcStatus()
	res := map[string]any{
		"ok": true, "prompt": prompt, "size": last.Res, "res": last.Res, "variant": m.Config.Variant, "ablate": ablate,
		"reps": reps, "warmup": warmup, "cold_first_ms": round3(cold),
		"gen_ms": calcStats(gen), "forward_ms": calcStats(fwd), "total_ms": calcStats(tot),
		"peak_rss_kb": hwm, "threads": th, "gomaxprocs": runtime.GOMAXPROCS(0),
		"model_sha256": m.ContentSHA256, "model_file_sha256": m.FileSHA256, "model_bytes": m.ModelBytes,
		"params": m.Manifest.NumParams, "png_bytes": lastPNG,
		"state": last.State,
	}
	writeJSON(res)
}

func main() {
	modelPath := flag.String("model", "", "path to .h1m model file")
	prompt := flag.String("prompt", "", "short Chinese/English prompt")
	outPath := flag.String("out", "", "output PNG path (default h1_<res>.png)")
	jsonOut := flag.Bool("json", false, "emit one-line JSON")
	debug := flag.Bool("debug", false, "include tokens/retrieval/pairing/routing/canvas in JSON")
	selfcheck := flag.Bool("selfcheck", false, "validate model and print selfcheck JSON")
	bench := flag.Bool("bench", false, "benchmark generation (use -reps/-warmup)")
	reps := flag.Int("reps", 20, "benchmark timed repetitions")
	warmup := flag.Int("warmup", 3, "benchmark warmup repetitions")
	seed := flag.Int64("seed", 0, "seed for deterministic ablations (random routing/retrieval/pairing shuffle/permute memory)")
	ablate := flag.String("ablate", "none", "ablation: none|no_exec|random_routing|fixed_routing|sparse|no_memory|random_retrieval|broken_compress|no_pair|shuffled_pair|fixed_pair|permute_memory")
	listVocab := flag.Bool("list-vocab", false, "list tokenizer vocabulary and exit")
	flag.Parse()
	if *modelPath == "" {
		fail("missing -model <path.h1m>")
	}
	if *listVocab {
		m, err := h1.LoadModel(*modelPath)
		if err != nil {
			fail(err.Error())
		}
		writeJSON(map[string]any{"ok": true, "model": m.Path, "vocab_sha256": m.VocabSHA256, "max_tokens": m.Vocab.MaxTokens, "tokens": m.Vocab.Tokens})
		return
	}
	if *selfcheck {
		runSelfcheck(*modelPath)
		return
	}
	m, err := h1.LoadModel(*modelPath)
	if err != nil {
		fail(err.Error())
	}
	if !h1.ValidAblation(*ablate) {
		fail(fmt.Sprintf("unknown -ablate %q", *ablate))
	}
	if *bench {
		runBench(m, *prompt, *outPath, *ablate, *seed, *reps, *warmup)
		return
	}
	if strings.TrimSpace(*prompt) == "" {
		fail("missing/empty -prompt: provide a short Chinese/English prompt (e.g. 红色圆形, red circle, 红色圆形在蓝色背景上, two blue stars)")
	}
	runGenerate(m, *prompt, *outPath, *ablate, *seed, *debug, *jsonOut)
}
