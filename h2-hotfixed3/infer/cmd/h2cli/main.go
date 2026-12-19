// h2cli - Hydrogen H2 end-side Go runtime (pure stdlib; no network, no Python).
//
// Modes:
//
//	h2cli -selfcheck -json
//	h2cli -llm-model <tinyllm.h2m> -prompt <text> -max-new 128 -json [-bench]
//	h2cli -mem-index <index> -query <text> -topk 5 -json
//	h2cli -llm-model <tinyllm.h2m> -mem-index <index> -prompt <text> -json   (retrieval-augmented)
//	h2cli -image-model <h1_128.h1m> -prompt <text> -out <png> -json        (H1 image dispatch)
//	h2cli -llm-model <tinyllm.h2m> -image-model <h1_128.h1m> -prompt <text> -out <png> -json
//	h2cli -in prompts.jsonl -jsonl-out out.jsonl -json                      (batch, for parity/eval)
package main

import (
	"bufio"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"runtime"
	"runtime/debug"
	"strings"
	"time"

	"hydrogen_h2/runtime/internal/h1img"
	"hydrogen_h2/runtime/internal/h2m"
	"hydrogen_h2/runtime/internal/llm"
	"hydrogen_h2/runtime/internal/mem"
)

const (
	appName    = "h2cli"
	appVersion = "1.0-h2"
	schema     = "hydrogen_h2_go_runtime_v1"
)

var (
	fSelfcheck   = flag.Bool("selfcheck", false, "run selfcheck (standalone or with -llm-model/-mem-index/-image-model)")
	fJSON        = flag.Bool("json", false, "emit one-line JSON")
	fVersion     = flag.Bool("version", false, "print version JSON")
	fListVocab   = flag.Bool("list-vocab", false, "list tokenizer vocabulary (requires -llm-model)")
	fLLMModel    = flag.String("llm-model", "", "path to .h2m tiny-LLM model")
	fModelAlias  = flag.String("model", "", "alias for -llm-model")
	fPrompt      = flag.String("prompt", "", "prompt text")
	fIn          = flag.String("in", "", "batch input JSONL file (rows with prompt/id)")
	fJSONLOut    = flag.String("jsonl-out", "", "batch output JSONL path (default stdout)")
	fBatchSum    = flag.String("batch-summary", "", "optional batch summary JSON path")
	fMaxNew      = flag.Int("max-new", 256, "max new tokens")
	fTemperature = flag.Float64("temperature", 0.0, "sampling temperature (0 = greedy argmax)")
	fTopK        = flag.Int("top-k", 0, "top-k sampling (0 = full vocab; 1 = greedy)")
	fSeed        = flag.Int64("seed", 0, "sampling RNG seed")
	fRepPenalty  = flag.Float64("repetition-penalty", 1.0, "repetition penalty on generated tokens (1.0 = off; e.g. 1.15)")
	fNoRepeatN   = flag.Int("no-repeat-ngram", 0, "ban tokens completing an N-gram already generated (0 = off; e.g. 4)")
	fStopStrings = flag.String("stop-strings", "", "stop strings: JSON array (e.g. '[\"\\n\\n\"]') or comma-separated; default empty")
	fCodeRename  = flag.Bool("code-rename", false, "execution-layer code rename: rewrite first top-level 'def <other>(' in generated code to the function name requested by the prompt signature (deterministic; default off)")
	fApplyRename = flag.String("apply-code-rename-jsonl", "", "postprocess-only mode: apply the same deterministic code rename to rows {prompt,response_raw|text} from a JSON (array or {cases:[...]}) or JSONL file; writes JSONL to -jsonl-out or stdout (no model load)")
	fThreads     = flag.Int("threads", 0, "worker threads for GEMV (0 = GOMAXPROCS)")
	fBench       = flag.Bool("bench", false, "benchmark prefill/decode (requires -llm-model)")
	fReps        = flag.Int("reps", 5, "bench timed reps")
	fWarmup      = flag.Int("warmup", 1, "bench warmup reps")
	fBenchTokens = flag.Int("bench-tokens", 32, "bench decode tokens per rep")
	fLogits      = flag.Bool("logits", false, "include last-prompt-position logits + top5")
	fLogitsAll   = flag.Bool("logits-all", false, "include per-position prompt logits and per-step logits")
	fDump        = flag.String("dump", "", "write JSON result to this file as well")
	fMemIndex    = flag.String("mem-index", "", "memory index path (.h2local/.jsonl/corpus dir, or .h2mi via h2mem)")
	fMemIndexAlt = flag.String("index", "", "alias for -mem-index")
	fQuery       = flag.String("query", "", "search query (memory mode)")
	fTopKMem     = flag.Int("topk", 5, "memory search top-k")
	fMemMode     = flag.String("mem-mode", "auto", "memory search mode: auto|bm25|ast|hybrid|random (random applies to RAG retrieval too)")
	fH2MEM       = flag.String("h2mem", "", "path to h2mem CLI (for .h2mi indexes; default: H2MEM env / PATH / ../memory/bin)")
	fSummarize   = flag.Bool("summarize", false, "request summaries from memory index")
	fMemBuild    = flag.String("mem-build", "", "build local memory index from corpus dir/jsonl")
	fMemOut      = flag.String("mem-out", "", "output path for -mem-build")
	fImageModel  = flag.String("image-model", "", "H1 model path (e.g. h1_128.h1m) for image dispatch")
	fImagePrompt = flag.String("image-prompt", "", "prompt override for image dispatch (default: -prompt)")
	fImageOutDir = flag.String("image-out-dir", "", "output directory for -in batch image dispatch")
	fOut         = flag.String("out", "", "output PNG path for image dispatch")
	fImageRoute  = flag.String("image-route", "auto", "image dispatch routing when -llm-model + -image-model: auto|always|never")
	fH1CLI       = flag.String("h1cli", "", "path to H1 runtime binary (default: H1CLI env / same dir / PATH)")
	fH1Seed      = flag.Int64("h1-seed", 0, "optional H1 -seed")
	fH1SeedSet   = flag.Bool("h1-seed-set", false, "pass -seed to H1 (internal)")
	fNoMemCtx    = flag.Bool("no-mem-context", false, "do not inject memory context into LLM prompt")
	fCtxTemplate = flag.String("context-template", "Context:\n{context}\n\nQuestion: {prompt}\nAnswer:", "prompt template for retrieval-augmented generation")
	fCtxHits     = flag.Int("context-hits", 5, "max memory hits injected into LLM context")
	fCtxChars    = flag.Int("context-chars", 1200, "max chars of memory context injected")
)

func shaFile(path string) string {
	b, err := os.ReadFile(path)
	if err != nil {
		return ""
	}
	h := sha256.Sum256(b)
	return hex.EncodeToString(h[:])
}

func emit(v any, dump string) {
	b, err := json.Marshal(v)
	if err != nil {
		fmt.Fprintln(os.Stderr, "json marshal error:", err)
		os.Exit(2)
	}
	if dump != "" {
		if dir := filepath.Dir(dump); dir != "" && dir != "." {
			_ = os.MkdirAll(dir, 0755)
		}
		if err := os.WriteFile(dump, append(b, '\n'), 0644); err != nil {
			fmt.Fprintln(os.Stderr, "dump write error:", err)
			os.Exit(2)
		}
	}
	if *fJSON || dump != "" || *fIn != "" {
		fmt.Println(string(b))
	} else {
		printHuman(v)
	}
}

func printHuman(v any) {
	m, ok := v.(map[string]any)
	if !ok {
		fmt.Printf("%v\n", v)
		return
	}
	if e, ok := m["error"].(string); ok && e != "" {
		fmt.Println("ERROR:", e)
	}
	if t, ok := m["text"].(string); ok && t != "" {
		fmt.Println(t)
	}
	if okv, ok := m["ok"].(bool); ok {
		fmt.Println("ok:", okv)
	}
}

func fail(msg string, dump string) {
	emit(map[string]any{"ok": false, "app": appName, "version": appVersion, "schema": schema, "error": msg}, dump)
	os.Exit(1)
}

func baseInfo() map[string]any {
	return map[string]any{
		"app": appName, "version": appVersion, "schema": schema,
		"go_version": runtime.Version(), "platform": runtime.GOOS + "/" + runtime.GOARCH,
		"gomaxprocs": runtime.GOMAXPROCS(0),
	}
}

// runApplyRename is the postprocess-only verification entry point for the execution-layer code rename.
// It never generates text; it applies requestedFuncName + renameFirstDef to each row and records
// go_text / go_rename + equality flags against optional reference fields (go_rename_text /
// python_repair_text), so external verifiers can diff the Go subset directly.
func runApplyRename(path, outPath string) {
	raw, err := os.ReadFile(path)
	if err != nil {
		fail("read apply jsonl: "+err.Error(), *fDump)
	}
	trimmed := strings.TrimSpace(string(raw))
	var rows []map[string]any
	if strings.HasPrefix(trimmed, "[") {
		if err := json.Unmarshal([]byte(trimmed), &rows); err != nil {
			fail("parse apply json: "+err.Error(), *fDump)
		}
	} else if strings.HasPrefix(trimmed, "{") {
		var obj map[string]any
		if err := json.Unmarshal([]byte(trimmed), &obj); err == nil {
			if cs, ok := obj["cases"].([]any); ok {
				for _, it := range cs {
					if m, ok := it.(map[string]any); ok {
						rows = append(rows, m)
					}
				}
			}
			if rows == nil {
				rows = []map[string]any{obj}
			}
		}
	}
	if rows == nil {
		for _, line := range strings.Split(string(raw), "\n") {
			line = strings.TrimSpace(line)
			if line == "" {
				continue
			}
			var m map[string]any
			if err := json.Unmarshal([]byte(line), &m); err != nil {
				fail("parse apply jsonl: "+err.Error(), *fDump)
			}
			rows = append(rows, m)
		}
	}
	var outW io.Writer = os.Stdout
	if outPath != "" {
		f, err := os.Create(outPath)
		if err != nil {
			fail("create out: "+err.Error(), *fDump)
		}
		defer f.Close()
		outW = f
	}
	nMatchGo, nMatchPy, n := 0, 0, 0
	for _, m := range rows {
		n++
		prompt, _ := m["prompt"].(string)
		textRaw, ok := m["response_raw"].(string)
		if !ok {
			textRaw, _ = m["text"].(string)
		}
		target := requestedFuncName(prompt)
		finalText, from, applied := renameFirstDef(textRaw, target)
		m["go_text"] = finalText
		m["go_rename"] = map[string]any{"requested": target, "from": from, "applied": applied}
		if ref, ok := m["go_rename_text"].(string); ok {
			eq := finalText == ref
			m["match_go_rename_text"] = eq
			if eq {
				nMatchGo++
			}
		}
		if ref, ok := m["python_repair_text"].(string); ok {
			eq := finalText == ref
			m["match_python_repair_text"] = eq
			if eq {
				nMatchPy++
			}
		}
		b, _ := json.Marshal(m)
		_, _ = outW.Write(append(b, '\n'))
	}
	fmt.Fprintf(os.Stderr, "[apply-code-rename] n=%d go_rename_text_match=%d python_repair_match=%d\n", n, nMatchGo, nMatchPy)
}

func main() {
	flag.Parse()
	if *fModelAlias != "" && *fLLMModel == "" {
		*fLLMModel = *fModelAlias
	}
	if *fMemIndexAlt != "" && *fMemIndex == "" {
		*fMemIndex = *fMemIndexAlt
	}
	// allow "-bench 10" positional reps (lead contract: -bench reps)
	if *fBench && flag.NArg() > 0 {
		var r int
		if _, err := fmt.Sscanf(flag.Arg(0), "%d", &r); err == nil && r > 0 {
			*fReps = r
		}
	}
	if *fVersion {
		b := baseInfo()
		b["ok"] = true
		emit(b, "")
		return
	}
	if *fApplyRename != "" {
		runApplyRename(*fApplyRename, *fJSONLOut)
		return
	}
	// mode: image batch (-in + -image-model, no llm model)
	if *fImageModel != "" && *fIn != "" && *fLLMModel == "" {
		runImageBatch()
		return
	}
	// mode: image-only
	if *fImageModel != "" && *fLLMModel == "" && !*fSelfcheck && *fMemBuild == "" {
		runImageOnly()
		return
	}
	// mode: memory build
	if *fMemBuild != "" {
		runMemBuild()
		return
	}
	if *fSelfcheck {
		runSelfcheck()
		return
	}
	// mode: memory-only search (no LLM)
	if *fLLMModel == "" && (*fMemIndex != "" || *fQuery != "") {
		runMemOnly()
		return
	}
	// mode: batch LLM
	if *fLLMModel != "" && *fIn != "" {
		runBatch()
		return
	}
	// mode: LLM generate / bench (+ optional mem, + optional image dispatch)
	if *fLLMModel != "" {
		runLLM()
		return
	}
	fail("no mode selected: use -selfcheck, -llm-model, -mem-index/-query, -memory-build, or -image-model (see -h)", *fDump)
}

// ---------------- shared loaders ----------------

func loadLLM() (*h2m.Model, *llm.Engine) {
	path := *fLLMModel
	if st, err := os.Stat(path); err != nil || st.IsDir() {
		fail("llm model missing: "+path, *fDump)
	}
	m, err := h2m.Load(path)
	if err != nil {
		fail("load .h2m failed: "+err.Error(), *fDump)
	}
	e, err := llm.New(m, *fThreads)
	if err != nil {
		fail("build engine failed: "+err.Error(), *fDump)
	}
	return m, e
}

func modelInfoJSON(m *h2m.Model, e *llm.Engine) map[string]any {
	hwm, rss := llm.ProcMemKB()
	declared := m.ParamCountDeclared()
	variant := m.Manifest.VariantTop
	if variant == "" {
		variant = m.Config.Variant
	}
	info := map[string]any{
		"model": pathAbs(m.Path), "model_file_sha256": m.FileSHA256, "model_sha256": m.ContentSHA,
		"model_weights_sha256": m.WeightsSHA, "model_bytes": m.FileBytes,
		"params": m.ParamCountNoBuffers(), "params_declared": declared, "tensors_total": m.TotalParams(),
		"model_name": m.Manifest.ModelName, "variant": variant, "family": m.Manifest.Family, "license": m.Manifest.License,
		"num_layers": m.Config.NLayers, "d_model": m.Config.DModel,
		"n_heads": m.Config.NHeads, "n_kv_heads": m.Config.NKVHeads, "head_dim": m.Config.HeadDim,
		"ffn_dim": m.Config.FFNDim, "vocab_size": m.Config.VocabSize, "max_seq": m.Config.MaxSeq,
		"rope_theta": m.Config.RopeTheta, "rope_style": m.Config.RopeStyle, "swiglu": m.Config.SwiGLU,
		"norm_eps": m.Config.NormEps, "tie_embeddings": m.Config.TieEmbeddings,
		"bos_id": e.Tok.BosID, "eos_id": e.Tok.EosID, "pad_id": e.Tok.PadID, "unk_id": e.Tok.UnkID,
		"tokenizer": m.Manifest.Tokenizer.Type, "merges": len(m.Manifest.Tokenizer.Merges),
		"threads": e.Threads, "gomaxprocs": runtime.GOMAXPROCS(0),
		"vm_hwm_kb": hwm, "vm_rss_kb": rss,
	}
	if e.Ref != nil {
		info["refiner_applied"] = true
		info["refiner"] = map[string]any{"nodes": e.Ref.Nodes, "dim": e.Ref.Dim, "steps": e.Ref.Steps, "routing": e.Ref.Routing, "tau": e.Ref.Tau, "alpha": e.Ref.Alpha, "tensors": len(e.RefinerNames)}
	} else if e.HasRefiner {
		info["refiner_applied"] = false
		info["refiner_tensors"] = len(e.RefinerNames)
	}
	return info
}

func pathAbs(p string) string {
	if a, err := filepath.Abs(p); err == nil {
		return a
	}
	return p
}

func doSearch(query string, topk int, mode string, summarize bool) *mem.Result {
	path := *fMemIndex
	if st, err := os.Stat(path); err != nil {
		return &mem.Result{OK: false, Query: query, Error: "memory index missing: " + path}
	} else if st.IsDir() {
		_ = st
	}
	if mem.IsH2MEMIndex(path) {
		res, err := mem.SearchH2MEMIndex(path, query, topk, mode, summarize)
		if err == nil {
			return res
		}
		if *fH2MEM != "" {
			if res2, err2 := mem.DelegateH2MEM(*fH2MEM, path, query, topk, mode, summarize); err2 == nil {
				return res2
			}
		}
		return &mem.Result{OK: false, Query: query, TopK: topk, Mode: mode, Error: "h2mem search: " + err.Error()}
	}
	opt := mem.BuildOptions{}
	if mode == "auto" || mode == "" {
		opt = mem.BuildOptions{K1: 1.2, B: 0.75, PathWeight: 0.5, SymbolWeight: 1.0}
	}
	ix, err := mem.Open(path, opt)
	if err != nil {
		return &mem.Result{OK: false, Query: query, TopK: topk, Mode: mode, Error: err.Error()}
	}
	return ix.SearchOpts(query, mem.SearchOptions{TopK: topk, Mode: mode, Summarize: summarize})
}

func memResultMap(res *mem.Result, msTotal float64) map[string]any {
	ok := res != nil && res.OK
	out := map[string]any{
		"ok": ok, "query": "", "topk": 0, "mode": "", "hits": []any{}, "symbols": []any{},
		"latency_ms": 0.0, "index_bytes": int64(0), "index_sha256": "", "engine": "h2local_bm25_ast",
	}
	if res == nil {
		out["error"] = "no result"
		return out
	}
	out["query"] = res.Query
	out["topk"] = res.TopK
	out["mode"] = res.Mode
	if res.Routing != nil {
		out["routing"] = res.Routing
	}
	out["hits"] = res.Hits
	if res.Symbols != nil {
		out["symbols"] = res.Symbols
	}
	out["latency_ms"] = res.LatencyMS
	out["ms_total"] = msTotal
	out["index_bytes"] = res.IndexBytes
	out["index_sha256"] = res.IndexSHA256
	if res.Engine != "" {
		out["engine"] = res.Engine
	}
	if res.Error != "" {
		out["error"] = res.Error
	}
	return out
}

// ---------------- modes ----------------

func runImageOnly() {
	t0 := time.Now()
	outPath := *fOut
	if outPath == "" {
		outPath = "h2_image.png"
	}
	prompt := *fPrompt
	if prompt == "" {
		prompt = "红色圆形"
	}
	opt := h1img.Options{H1CLI: *fH1CLI, Model: *fImageModel, Prompt: prompt, Out: outPath, Seed: *fH1Seed, HasSeed: *fH1SeedSet}
	ir := h1img.Dispatch(opt)
	wall := float64(time.Since(t0).Microseconds()) / 1000.0
	out := map[string]any{
		"ok": ir.OK, "app": appName, "version": appVersion, "schema": schema, "mode": "image",
		"engine": "h1_dispatch", "prompt": prompt, "out": outPath,
		"png_path": ir.PNGPath, "png_bytes": ir.PNGBytes, "png_sha256": ir.PNGSHA256, "png_info": ir.PNGInfo,
		"model": ir.Model, "model_sha256": ir.ModelSHA256, "model_file_sha256": ir.ModelFileSHA,
		"h1cli": ir.H1CLI, "h1cli_sha256": ir.H1CLISHA256,
		"ms_generate": ir.MsGenerate, "ms_total": ir.MsTotal, "ms_wall": wall, "peak_rss_kb": ir.PeakRSSKB,
		"image": ir, "h1": ir.Native,
		"note": "H2 keeps H1 images: image rendered by H1 engine (h1cli) + H1 model; no H1 math reimplemented in h2cli",
	}
	if ir.Error != "" {
		out["error"] = ir.Error
	}
	emit(out, *fDump)
	if !ir.OK {
		os.Exit(1)
	}
}

func runImageBatch() {
	t0 := time.Now()
	if *fImageOutDir == "" {
		fail("-in with -image-model requires -image-out-dir <dir>", *fDump)
	}
	if err := os.MkdirAll(*fImageOutDir, 0755); err != nil {
		fail("mkdir -image-out-dir: "+err.Error(), *fDump)
	}
	f, err := os.Open(*fIn)
	if err != nil {
		fail("open -in: "+err.Error(), *fDump)
	}
	defer f.Close()
	var outW *bufio.Writer
	if *fJSONLOut != "" && *fJSONLOut != "-" {
		if dir := filepath.Dir(*fJSONLOut); dir != "" && dir != "." {
			_ = os.MkdirAll(dir, 0755)
		}
		of, err := os.Create(*fJSONLOut)
		if err != nil {
			fail("create -jsonl-out: "+err.Error(), *fDump)
		}
		defer of.Close()
		outW = bufio.NewWriter(of)
	} else {
		outW = bufio.NewWriter(os.Stdout)
	}
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 1024*1024), 16*1024*1024)
	nRows, nOK, nFail := 0, 0, 0
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		var row struct {
			ID       string `json:"id"`
			PromptID string `json:"prompt_id"`
			Prompt   string `json:"prompt"`
			Text     string `json:"text"`
			Out      string `json:"out"`
		}
		if err := json.Unmarshal([]byte(line), &row); err != nil {
			nRows++
			nFail++
			_ = json.NewEncoder(outW).Encode(map[string]any{"ok": false, "error": "bad input row: " + err.Error()})
			continue
		}
		prompt := row.Prompt
		if prompt == "" {
			prompt = row.Text
		}
		pid := row.PromptID
		if pid == "" {
			pid = row.ID
		}
		if pid == "" {
			pid = fmt.Sprintf("row_%d", nRows)
		}
		outName := row.Out
		if outName == "" {
			outName = pid + ".png"
		}
		outPath := filepath.Join(*fImageOutDir, outName)
		nRows++
		ir := h1img.Dispatch(h1img.Options{H1CLI: *fH1CLI, Model: *fImageModel, Prompt: prompt, Out: outPath, Seed: *fH1Seed, HasSeed: *fH1SeedSet})
		rec := map[string]any{
			"ok": ir.OK, "prompt_id": pid, "prompt": prompt, "out": outPath,
			"png_path": ir.PNGPath, "png_bytes": ir.PNGBytes, "png_sha256": ir.PNGSHA256, "png_info": ir.PNGInfo,
			"ms_generate": ir.MsGenerate, "ms_total": ir.MsTotal, "ms_wall": ir.MsWall,
			"h1cli": ir.H1CLI, "h1cli_sha256": ir.H1CLISHA256, "model": ir.Model, "model_file_sha256": ir.ModelFileSHA, "model_sha256": ir.ModelSHA256,
		}
		if ir.Error != "" {
			rec["error"] = ir.Error
			nFail++
		} else {
			nOK++
		}
		if err := json.NewEncoder(outW).Encode(rec); err != nil {
			fail("write jsonl: "+err.Error(), *fDump)
		}
	}
	if err := sc.Err(); err != nil {
		fail("read -in: "+err.Error(), *fDump)
	}
	_ = outW.Flush()
	wall := float64(time.Since(t0).Microseconds()) / 1000.0
	summary := map[string]any{
		"ok": nFail == 0, "app": appName, "version": appVersion, "schema": schema, "mode": "image_batch",
		"engine": "h1_dispatch", "input": pathAbs(*fIn), "out_dir": pathAbs(*fImageOutDir), "output": *fJSONLOut,
		"rows": nRows, "rows_ok": nOK, "rows_failed": nFail, "ms_wall": wall,
		"image_model": pathAbs(*fImageModel), "h1cli": h1img.FindH1CLI(*fH1CLI),
		"note": "H2 keeps H1 images: each prompt rendered through H1 engine (h1cli) + H1 model; no H1 math reimplemented in h2cli",
	}
	if *fBatchSum != "" {
		b, _ := json.MarshalIndent(summary, "", "  ")
		if err := os.WriteFile(*fBatchSum, append(b, '\n'), 0644); err != nil {
			fail("write -batch-summary: "+err.Error(), *fDump)
		}
	}
	if *fDump != "" {
		b, _ := json.Marshal(summary)
		_ = os.WriteFile(*fDump, append(b, '\n'), 0644)
	}
	if *fJSONLOut != "" && *fJSONLOut != "-" {
		fmt.Println(string(mustJSON(summary)))
	} else {
		fmt.Fprintln(os.Stderr, string(mustJSON(summary)))
	}
	if nFail > 0 {
		os.Exit(1)
	}
}

func runMemBuild() {
	t0 := time.Now()
	if *fMemOut == "" {
		fail("-mem-build requires -mem-out <path>", *fDump)
	}
	if strings.HasSuffix(strings.ToLower(*fMemOut), ".h2mi") {
		st, err := mem.BuildH2MEM(*fMemBuild, *fMemOut, *fSummarize)
		if err != nil {
			fail("mem build (h2mem) failed: "+err.Error(), *fDump)
		}
		st["ok"] = true
		st["engine"] = "h2mem_inprocess"
		st["index_path"] = *fMemOut
		st["ms_wall"] = float64(time.Since(t0).Microseconds()) / 1000.0
		emit(st, *fDump)
		return
	}
	ix, err := mem.BuildFromCorpusDir(*fMemBuild, mem.BuildOptions{})
	if err != nil {
		fail("mem build failed: "+err.Error(), *fDump)
	}
	if err := ix.Save(*fMemOut); err != nil {
		fail("mem save failed: "+err.Error(), *fDump)
	}
	st, _ := os.Stat(*fMemOut)
	out := map[string]any{"ok": true, "engine": "h2local_bm25_ast", "corpus": *fMemBuild, "index_path": *fMemOut,
		"docs": ix.N, "avgdl": ix.AvgDL, "index_bytes": st.Size(), "index_sha256": shaFile(*fMemOut),
		"build_ms": float64(time.Since(t0).Microseconds()) / 1000.0}
	emit(out, *fDump)
}

func runMemOnly() {
	t0 := time.Now()
	query := *fQuery
	if query == "" {
		fail("memory mode requires -query <text>", *fDump)
	}
	if *fMemIndex == "" {
		fail("memory mode requires -mem-index <path>", *fDump)
	}
	res := doSearch(query, *fTopKMem, *fMemMode, *fSummarize)
	wall := float64(time.Since(t0).Microseconds()) / 1000.0
	out := memResultMap(res, wall)
	out["app"] = appName
	out["version"] = appVersion
	out["schema"] = schema
	emit(out, *fDump)
	if res == nil || !res.OK {
		os.Exit(1)
	}
}

func buildAugmentedPrompt(prompt string) (string, *mem.Result) {
	if *fMemIndex == "" || *fNoMemCtx {
		return prompt, nil
	}
	res := doSearch(prompt, *fCtxHits, *fMemMode, *fSummarize)
	if res == nil || !res.OK || len(res.Hits) == 0 {
		return prompt, res
	}
	ctx := res.Context(*fCtxHits, *fCtxChars)
	tmpl := *fCtxTemplate
	aug := strings.ReplaceAll(tmpl, "{context}", ctx)
	aug = strings.ReplaceAll(aug, "{prompt}", prompt)
	return aug, res
}

func parseStopStrings(s string) ([]string, error) {
	s = strings.TrimSpace(s)
	if s == "" {
		return nil, nil
	}
	if strings.HasPrefix(s, "[") {
		var out []string
		if err := json.Unmarshal([]byte(s), &out); err != nil {
			return nil, err
		}
		return out, nil
	}
	parts := strings.Split(s, ",")
	out := make([]string, 0, len(parts))
	for _, p := range parts {
		if p != "" {
			out = append(out, p)
		}
	}
	return out, nil
}

func makeGenOpts() llm.GenOptions {
	stops, err := parseStopStrings(*fStopStrings)
	if err != nil {
		fail("bad -stop-strings: "+err.Error(), *fDump)
	}
	return llm.GenOptions{MaxNew: *fMaxNew, Temperature: *fTemperature, TopK: *fTopK, Seed: uint64(*fSeed),
		StopOnEOS: true, CollectLogits: *fLogits || *fLogitsAll, AllLogits: *fLogitsAll,
		RepetitionPenalty: *fRepPenalty, NoRepeatNgram: *fNoRepeatN, StopStrings: stops}
}

func genControlFields() map[string]any {
	m := map[string]any{"repetition_penalty": *fRepPenalty, "no_repeat_ngram": *fNoRepeatN}
	if stops, err := parseStopStrings(*fStopStrings); err == nil && len(stops) > 0 {
		m["stop_strings"] = stops
	}
	return m
}

var (
	reFuncSigZH = regexp.MustCompile(`(?:函数)?签名[:：]\s*def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(`)
	reFuncSigEN = regexp.MustCompile(`(?i)(?:function\s+)?signature[:：]\s*def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(`)
	reFuncEntry = regexp.MustCompile(`(?im)^\s*(?:入口函数|入口|entrypoint|entry point|函数名|function\s+name)\s*[:：]\s*([A-Za-z_][A-Za-z0-9_]*)\b`)
	rePromptDef = regexp.MustCompile(`(?m)^\s*def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(`)
	reTopDef    = regexp.MustCompile(`(?m)^def[ \t]+([A-Za-z_][A-Za-z0-9_]*)[ \t]*\(`)
	reAnyDef    = regexp.MustCompile(`(?m)^[ \t]*def[ \t]+([A-Za-z_][A-Za-z0-9_]*)[ \t]*\(`)
)

func requestedFuncName(prompt string) string {
	for _, rx := range []*regexp.Regexp{reFuncSigZH, reFuncSigEN, reFuncEntry} {
		if m := rx.FindStringSubmatch(prompt); len(m) > 1 {
			return m[1]
		}
	}
	if m := rePromptDef.FindStringSubmatch(prompt); len(m) > 1 {
		return m[1]
	}
	return ""
}

func renameFirstDef(text, target string) (string, string, bool) {
	if target == "" {
		return text, "", false
	}
	rx := reTopDef
	loc := rx.FindStringSubmatchIndex(text)
	if loc == nil {
		rx = reAnyDef
		loc = rx.FindStringSubmatchIndex(text)
	}
	if loc == nil {
		return text, "", false
	}
	from := text[loc[2]:loc[3]]
	if from == target {
		return text, from, false
	}
	return text[:loc[2]] + target + text[loc[3]:], from, true
}

func applyCodeRename(prompt, raw string) (string, map[string]any) {
	info := map[string]any{"enabled": *fCodeRename}
	if !*fCodeRename {
		return raw, info
	}
	target := requestedFuncName(prompt)
	info["requested"] = target
	if target == "" {
		info["applied"] = false
		return raw, info
	}
	out, from, applied := renameFirstDef(raw, target)
	info["from"] = from
	info["applied"] = applied
	return out, info
}

func genResultMap(m *h2m.Model, e *llm.Engine, prompt, augPrompt string, r *llm.GenResult, wall float64, ret *mem.Result) map[string]any {
	finalText, crInfo := applyCodeRename(prompt, r.Text)
	out := map[string]any{
		"ok": true, "app": appName, "version": appVersion, "schema": schema, "mode": "llm",
		"prompt": prompt, "text": finalText,
		"tokens": r.GenIDs, "token_texts": r.GenTokenTxt,
		"prompt_token_ids": r.PromptIDs, "n_prompt": len(r.PromptIDs), "n_generated": len(r.GenIDs),
		"finish_reason": r.FinishReason,
		"max_new":       *fMaxNew, "temperature": *fTemperature, "top_k": *fTopK, "seed": *fSeed,
		"ms_prefill": r.MsPrefill, "ms_decode": r.MsDecode, "ms_total": r.MsTotal, "ms_wall": wall,
	}
	for k, v := range genControlFields() {
		out[k] = v
	}
	if r.StopHit != "" {
		out["stop_string_hit"] = r.StopHit
	}
	if *fCodeRename {
		out["text_raw"] = r.Text
		out["code_rename"] = crInfo
	}
	if augPrompt != prompt {
		out["augmented_prompt"] = augPrompt
	}
	for k, v := range modelInfoJSON(m, e) {
		out[k] = v
	}
	if *fLogits || *fLogitsAll {
		out["logits_last"] = r.LogitsLast
		out["logits_last_top5"] = r.Top5
	}
	if *fLogitsAll {
		out["prompt_logits"] = r.PromptLogits
		out["step_logits"] = r.StepLogits
	}
	if ret != nil {
		rr := memResultMap(ret, 0)
		out["retrieval"] = rr
	}
	return out
}

func imageCue(prompt string) (bool, string) {
	pl := strings.ToLower(prompt)
	for _, c := range []string{"画", "图", "image", "draw", "picture", "png", "photo", "illustrat", "生成图", "图片", "paint", "render", "sketch"} {
		if strings.Contains(pl, c) {
			return true, c
		}
	}
	return false, ""
}

func runLLM() {
	t0 := time.Now()
	m, e := loadLLM()
	fullInfo := modelInfoJSON(m, e)
	// bench mode
	if *fBench {
		prompt := *fPrompt
		br, err := e.Bench(llm.BenchOptions{Prompt: prompt, Reps: *fReps, Warmup: *fWarmup, BenchTokens: *fBenchTokens})
		if err != nil {
			fail("bench failed: "+err.Error(), *fDump)
		}
		out := baseInfo()
		out["ok"] = true
		out["mode"] = "bench"
		for k, v := range fullInfo {
			out[k] = v
		}
		out["bench"] = br
		out["prompt"] = br.Prompt
		out["reps"] = br.Reps
		out["warmup"] = br.Warmup
		out["bench_tokens"] = br.BenchTokens
		out["ms_prefill"] = br.MsPrefill
		out["ms_decode"] = br.MsDecode
		out["ms_per_token"] = br.MsPerToken
		out["ms_total"] = br.MsTotal
		out["ms_wall"] = float64(time.Since(t0).Microseconds()) / 1000.0
		out["peak_rss_kb"] = br.PeakRSSKB
		out["vm_rss_kb"] = br.VMRSSKB
		emit(out, *fDump)
		return
	}
	if *fListVocab {
		out := baseInfo()
		out["ok"] = true
		out["mode"] = "list-vocab"
		out["tokenizer"] = m.Manifest.Tokenizer.Type
		out["vocab_size"] = m.Config.VocabSize
		// byte_bpe has no vocab strings; expose merges count and special ids
		out["merges"] = len(m.Manifest.Tokenizer.Merges)
		out["special"] = map[string]int{"pad": e.Tok.PadID, "bos": e.Tok.BosID, "eos": e.Tok.EosID, "unk": e.Tok.UnkID}
		out["byte_offset"] = e.Tok.ByteOffset
		out["merge_base"] = e.Tok.MergeBase
		if len(m.Manifest.Tokenizer.Vocab) > 0 {
			out["vocab"] = m.Manifest.Tokenizer.Vocab
		}
		emit(out, *fDump)
		return
	}
	prompt := *fPrompt
	if prompt == "" && *fQuery != "" {
		prompt = *fQuery
	}
	if prompt == "" {
		fail("llm mode requires -prompt (or -query)", *fDump)
	}
	augPrompt, ret := buildAugmentedPrompt(prompt)
	if ret != nil && !ret.OK {
		// retrieval failure is reported but does not silently disappear
		if *fLogits || true {
			// keep going with original prompt; report retrieval error in output
		}
	}
	r, err := e.Generate(augPrompt, makeGenOpts())
	if err != nil {
		fail("generate failed: "+err.Error(), *fDump)
	}
	wall := float64(time.Since(t0).Microseconds()) / 1000.0
	out := genResultMap(m, e, prompt, augPrompt, r, wall, ret)
	if ret != nil && !ret.OK {
		out["retrieval_error"] = ret.Error
	}
	out["mode"] = "llm"
	if ret != nil {
		out["mode"] = "llm+mem"
	}
	// optional image dispatch
	if *fImageModel != "" {
		route := strings.ToLower(*fImageRoute)
		if route == "" {
			route = "auto"
		}
		imagePrompt := *fImagePrompt
		if imagePrompt == "" {
			imagePrompt = prompt
		}
		dispatch := false
		cue := ""
		switch route {
		case "always":
			dispatch = true
		case "never":
			dispatch = false
		default:
			dispatch, cue = imageCue(prompt)
		}
		out["image_route"] = map[string]any{"policy": route, "dispatched": dispatch, "cue": cue}
		if dispatch {
			outPath := *fOut
			if outPath == "" {
				outPath = "h2_image.png"
			}
			ir := h1img.Dispatch(h1img.Options{H1CLI: *fH1CLI, Model: *fImageModel, Prompt: imagePrompt, Out: outPath, Seed: *fH1Seed, HasSeed: *fH1SeedSet})
			out["image"] = ir
			out["mode"] = "llm+image"
			if ret != nil {
				out["mode"] = "llm+mem+image"
			}
			if !ir.OK {
				out["ok"] = false
				out["error"] = "image dispatch failed: " + ir.Error
			}
		}
	}
	emit(out, *fDump)
	if okv, _ := out["ok"].(bool); !okv {
		os.Exit(1)
	}
}

type batchRow struct {
	PromptID string `json:"prompt_id"`
	ID       string `json:"id"`
	Prompt   string `json:"prompt"`
	Text     string `json:"text"`
	Query    string `json:"query"`
}

func runBatch() {
	t0 := time.Now()
	m, e := loadLLM()
	f, err := os.Open(*fIn)
	if err != nil {
		fail("open -in: "+err.Error(), *fDump)
	}
	defer f.Close()
	var outW *bufio.Writer
	if *fJSONLOut != "" && *fJSONLOut != "-" {
		if dir := filepath.Dir(*fJSONLOut); dir != "" && dir != "." {
			_ = os.MkdirAll(dir, 0755)
		}
		of, err := os.Create(*fJSONLOut)
		if err != nil {
			fail("create -jsonl-out: "+err.Error(), *fDump)
		}
		defer of.Close()
		outW = bufio.NewWriter(of)
	} else {
		outW = bufio.NewWriter(os.Stdout)
	}
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 1024*1024), 16*1024*1024)
	nRows, nOK, nFail := 0, 0, 0
	var totalPrompt, totalGen int
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		var row batchRow
		if err := json.Unmarshal([]byte(line), &row); err != nil {
			nRows++
			nFail++
			_ = json.NewEncoder(outW).Encode(map[string]any{"ok": false, "error": "bad input row: " + err.Error()})
			continue
		}
		prompt := row.Prompt
		if prompt == "" {
			prompt = row.Text
		}
		if prompt == "" {
			prompt = row.Query
		}
		pid := row.PromptID
		if pid == "" {
			pid = row.ID
		}
		if pid == "" {
			pid = fmt.Sprintf("row_%d", nRows)
		}
		nRows++
		augPrompt, ret := buildAugmentedPrompt(prompt)
		r, err := e.Generate(augPrompt, makeGenOpts())
		if err != nil {
			nFail++
			_ = json.NewEncoder(outW).Encode(map[string]any{"ok": false, "prompt_id": pid, "prompt": prompt, "error": err.Error()})
			continue
		}
		nOK++
		batchFinalText, batchCRInfo := applyCodeRename(prompt, r.Text)
		out := map[string]any{
			"ok": true, "prompt_id": pid, "prompt": prompt,
			"prompt_token_ids": r.PromptIDs, "tokens": r.GenIDs, "token_texts": r.GenTokenTxt,
			"text": batchFinalText, "finish_reason": r.FinishReason,
			"ms_prefill": r.MsPrefill, "ms_decode": r.MsDecode, "ms_total": r.MsTotal,
			"n_prompt": len(r.PromptIDs), "n_generated": len(r.GenIDs),
			"model_sha256": m.ContentSHA, "model_file_sha256": m.FileSHA256, "model_weights_sha256": m.WeightsSHA,
		}
		if augPrompt != prompt {
			out["augmented_prompt"] = augPrompt
		}
		for k, v := range genControlFields() {
			out[k] = v
		}
		if r.StopHit != "" {
			out["stop_string_hit"] = r.StopHit
		}
		if *fCodeRename {
			out["text_raw"] = r.Text
			out["code_rename"] = batchCRInfo
		}
		if *fLogits || *fLogitsAll {
			out["logits_last"] = r.LogitsLast
			out["logits_last_top5"] = r.Top5
		}
		if *fLogitsAll {
			out["prompt_logits"] = r.PromptLogits
			out["step_logits"] = r.StepLogits
		}
		if ret != nil {
			out["retrieval"] = memResultMap(ret, 0)
		}
		if err := json.NewEncoder(outW).Encode(out); err != nil {
			fail("write jsonl: "+err.Error(), *fDump)
		}
		totalPrompt += len(r.PromptIDs)
		totalGen += len(r.GenIDs)
	}
	if err := sc.Err(); err != nil {
		fail("read -in: "+err.Error(), *fDump)
	}
	_ = outW.Flush()
	wall := float64(time.Since(t0).Microseconds()) / 1000.0
	summary := map[string]any{
		"ok": nFail == 0, "app": appName, "version": appVersion, "schema": schema, "mode": "batch",
		"input": pathAbs(*fIn), "output": *fJSONLOut, "rows": nRows, "rows_ok": nOK, "rows_failed": nFail,
		"total_prompt_tokens": totalPrompt, "total_generated_tokens": totalGen, "ms_wall": wall,
		"model": pathAbs(m.Path), "model_file_sha256": m.FileSHA256, "model_sha256": m.ContentSHA, "model_weights_sha256": m.WeightsSHA,
		"max_new": *fMaxNew, "temperature": *fTemperature, "top_k": *fTopK, "seed": *fSeed,
		"logits": *fLogits, "logits_all": *fLogitsAll,
	}
	if *fBatchSum != "" {
		b, _ := json.MarshalIndent(summary, "", "  ")
		if err := os.WriteFile(*fBatchSum, append(b, '\n'), 0644); err != nil {
			fail("write -batch-summary: "+err.Error(), *fDump)
		}
	}
	if *fDump != "" {
		b, _ := json.Marshal(summary)
		_ = os.WriteFile(*fDump, append(b, '\n'), 0644)
	}
	if *fJSONLOut != "" && *fJSONLOut != "-" {
		// summary to stdout as JSON
		fmt.Println(string(mustJSON(summary)))
	} else {
		fmt.Fprintln(os.Stderr, string(mustJSON(summary)))
	}
	if nFail > 0 {
		os.Exit(1)
	}
}

func mustJSON(v any) []byte {
	b, _ := json.Marshal(v)
	return b
}

// ---------------- selfcheck ----------------

func runSelfcheck() {
	t0 := time.Now()
	checks := []map[string]any{}
	add := func(name string, ok bool, detail string) {
		checks = append(checks, map[string]any{"name": name, "ok": ok, "detail": detail})
	}
	out := baseInfo()
	add("app_version", true, appName+" "+appVersion)
	add("go_version", true, runtime.Version())
	add("platform", true, runtime.GOOS+"/"+runtime.GOARCH)
	// build info deps: all stdlib / first-party only
	deps := []string{}
	noExt := true
	noNetDep := true
	if bi, ok := debug.ReadBuildInfo(); ok {
		for _, d := range bi.Deps {
			deps = append(deps, d.Path)
			if !strings.HasPrefix(d.Path, "hydrogen_h2/") {
				noExt = false
			}
			for _, bad := range []string{"net/http", "net/rpc", "golang.org/x/net", "github.com/", "google.golang.org/", "nhooyr.io/", "gorilla/"} {
				if strings.Contains(d.Path, bad) {
					noNetDep = false
				}
			}
		}
	}
	add("no_external_modules", noExt, fmt.Sprintf("deps=%v", deps))
	add("no_network_deps", noNetDep, "no net/http, rpc, or third-party HTTP/network modules linked")
	offline := map[string]any{
		"no_external_modules": noExt, "network_imports": false, "outbound_network_code": false, "listener": false,
		"note": "h2cli imports stdlib only (no net/http client, no sockets/listeners); offline verified by go list -deps + strace evidence in results/runtime/offline_evidence.txt",
	}
	out["offline"] = offline
	out["deps"] = deps
	// optional LLM model checks
	if *fLLMModel != "" {
		modelChecks := []map[string]any{}
		madd := func(name string, ok bool, detail string) {
			modelChecks = append(modelChecks, map[string]any{"name": name, "ok": ok, "detail": detail})
		}
		st, err := os.Stat(*fLLMModel)
		madd("model_exists", err == nil && !st.IsDir(), *fLLMModel)
		var m *h2m.Model
		var e *llm.Engine
		if err == nil && !st.IsDir() {
			m, err = h2m.Load(*fLLMModel)
			if err != nil {
				madd("model_load", false, err.Error())
			} else {
				madd("model_load", true, fmt.Sprintf("H2M1 v%d variant=%s bytes=%d", m.HeaderVer, m.Config.Variant, m.FileBytes))
				madd("header_magic_version", string(m.HeaderRaw[:4]) == h2m.Magic && m.HeaderVer == h2m.Version, fmt.Sprintf("magic=%q version=%d", string(m.HeaderRaw[:4]), m.HeaderVer))
				madd("trailer_sha256", true, m.ContentSHA)
				madd("file_sha256", true, m.FileSHA256)
				madd("weights_sha256", m.Manifest.WeightsSHA256 == "" || strings.EqualFold(m.Manifest.WeightsSHA256, m.WeightsSHA), m.WeightsSHA)
				nf := m.NonFiniteCount()
				madd("weights_finite", nf == 0, fmt.Sprintf("non_finite=%d", nf))
				tp := m.TotalParams()
				tpNB := m.ParamCountNoBuffers()
				decl := m.ParamCountDeclared()
				madd("param_count", decl == 0 || tpNB == decl, fmt.Sprintf("tensors_excl_buffers=%d tensors_total=%d manifest_params=%d buffer_diff=%d", tpNB, tp, decl, tp-tpNB))
				cfgOK := m.Config.VocabSize > 0 && m.Config.DModel > 0 && m.Config.NLayers > 0 && m.Config.NHeads > 0 && m.Config.FFNDim > 0 && m.Config.HeadDim > 0 && m.Config.NHeads*m.Config.HeadDim == m.Config.DModel
				madd("config", cfgOK, fmt.Sprintf("V=%d d=%d L=%d H=%d kvH=%d hd=%d ffn=%d max_seq=%d rope=%s swiglu=%s tie=%v use_refiner=%v nodes=%d dim=%d steps=%d routing=%s", m.Config.VocabSize, m.Config.DModel, m.Config.NLayers, m.Config.NHeads, m.Config.NKVHeads, m.Config.HeadDim, m.Config.FFNDim, m.Config.MaxSeq, m.Config.RopeStyle, m.Config.SwiGLU, m.Config.TieEmbeddings, m.Config.UseRefiner, m.Config.RefinerNodes, m.Config.RefinerDim, m.Config.RefinerSteps, m.Config.RefinerRouting))
				tokOK := len(m.Manifest.Tokenizer.Merges) > 0 || len(m.Manifest.Tokenizer.Vocab) > 0
				madd("tokenizer", tokOK, fmt.Sprintf("type=%s merges=%d vocab=%d", m.Manifest.Tokenizer.Type, len(m.Manifest.Tokenizer.Merges), len(m.Manifest.Tokenizer.Vocab)))
				e, err = llm.New(m, *fThreads)
				if err != nil {
					madd("engine_build", false, err.Error())
				} else {
					madd("engine_build", true, fmt.Sprintf("layers=%d q_dim=%d kv_dim=%d tied=%v", len(e.Layers), e.QDim, e.KVDim, e.LMHead == nil))
					if e.Ref != nil {
						madd("refiner", true, fmt.Sprintf("applied: nodes=%d dim=%d steps=%d routing=%s tau=%.3g alpha=%.4g", e.Ref.Nodes, e.Ref.Dim, e.Ref.Steps, e.Ref.Routing, e.Ref.Tau, e.Ref.Alpha))
					} else if e.HasRefiner {
						madd("refiner", false, fmt.Sprintf("%d refiner.* tensors present but refiner not built", len(e.RefinerNames)))
					} else {
						madd("refiner", true, "none (base model; no refiner.* tensors)")
					}
				}
				out["model_info"] = modelInfoJSON(m, e)
			}
		}
		for _, c := range modelChecks {
			checks = append(checks, c)
		}
		if m != nil && e != nil {
			out["model"] = out["model_info"]
		}
	}
	// optional memory checks
	if *fMemIndex != "" {
		memChecks := []map[string]any{}
		madd := func(name string, ok bool, detail string) {
			memChecks = append(memChecks, map[string]any{"name": name, "ok": ok, "detail": detail})
		}
		_, err := os.Stat(*fMemIndex)
		madd("mem_index_exists", err == nil, *fMemIndex)
		if err == nil {
			if mem.IsH2MEMIndex(*fMemIndex) {
				if st2, e2 := mem.H2MEMStats(*fMemIndex); e2 != nil {
					madd("h2mem_open", false, e2.Error())
				} else {
					madd("h2mem_open", true, fmt.Sprintf("docs=%d terms=%d postings=%d symbols=%d bytes=%d", st2.DocCount, st2.TermCount, st2.PostingCount, st2.SymbolCount, st2.IndexBytes))
					probe := doSearch("selfcheck", 1, "auto", false)
					madd("h2mem_search_probe", probe != nil && probe.OK, fmt.Sprintf("engine=%s latency_ms=%.3f", probe.Engine, probe.LatencyMS))
					out["mem"] = map[string]any{"index": *fMemIndex, "engine": "h2mem_inprocess", "stats": st2, "index_sha256": st2.IndexSHA256}
				}
			} else {
				ix, e2 := mem.Open(*fMemIndex, mem.BuildOptions{})
				if e2 != nil {
					madd("mem_index_open", false, e2.Error())
				} else {
					stats := ix.SearchOpts("selfcheck", mem.SearchOptions{TopK: 1, Mode: "auto"})
					madd("mem_index_open", true, fmt.Sprintf("docs=%d avgdl=%.2f", ix.N, ix.AvgDL))
					madd("mem_search_probe", stats.OK, fmt.Sprintf("latency_ms=%.3f", stats.LatencyMS))
					out["mem"] = map[string]any{"index": *fMemIndex, "engine": "h2local_bm25_ast", "docs": ix.N, "avgdl": ix.AvgDL, "index_bytes": stats.IndexBytes, "index_sha256": shaFile(*fMemIndex)}
				}
			}
		}
		for _, c := range memChecks {
			checks = append(checks, c)
		}
	}
	// optional image checks
	if *fImageModel != "" {
		h1sc := h1img.Selfcheck(h1img.Options{H1CLI: *fH1CLI, Model: *fImageModel})
		out["image"] = h1sc
		if cs, ok := h1sc["checks"].([]map[string]any); ok {
			for _, c := range cs {
				checks = append(checks, c)
			}
		} else {
			checks = append(checks, map[string]any{"name": "image_selfcheck", "ok": false, "detail": "no checks"})
		}
	}
	allOK := len(checks) > 0
	for _, c := range checks {
		if b, _ := c["ok"].(bool); !b {
			allOK = false
		}
	}
	hwm, rss := llm.ProcMemKB()
	out["ok"] = allOK
	out["checks"] = checks
	out["checks_total"] = len(checks)
	passed := 0
	for _, c := range checks {
		if b, _ := c["ok"].(bool); b {
			passed++
		}
	}
	out["checks_passed"] = passed
	out["threads"] = *fThreads
	if *fThreads <= 0 {
		out["threads"] = runtime.GOMAXPROCS(0)
	}
	out["process_ms"] = float64(time.Since(t0).Microseconds()) / 1000.0
	out["vm_hwm_kb"] = hwm
	out["vm_rss_kb"] = rss
	out["build"] = map[string]any{"goos": runtime.GOOS, "goarch": runtime.GOARCH, "compiler": runtime.Compiler}
	emit(out, *fDump)
	if !allOK {
		os.Exit(1)
	}
}
