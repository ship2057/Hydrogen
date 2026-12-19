// SPDX-License-Identifier: AGPL-3.0-or-later
// H2-hotfixed parallel trial runner ("hypercube tasting").
// Standard library only; build static: CGO_ENABLED=0 go build -trimpath -ldflags "-s -w" -o bin/trial_runner .
//
// Each trial config (JSONL, flat keys) is executed as an independent worker process:
//
//	python <script> --config <trial_cfg.json> --out <trial_dir>
//
// with HIP_VISIBLE_DEVICES=0, a unique out dir, per-trial log, and incremental
// metrics monitoring (<out>/metrics.json or <out>/train_log.csv) for early stop.
// Mutations/crossover produce further generations; results go to trials.csv,
// best_config.json (+ per-family best configs). No fabricated rows: only workers
// that actually ran (or were explicitly early-stopped) appear.
package main

import (
	"bufio"
	"bytes"
	"encoding/csv"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"math"
	"math/rand"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"
)

// ---------------------------------------------------------------- space definition
type Spec struct {
	Kind      string // "float", "int", "cat"
	Min       float64
	Max       float64
	Step      float64
	Log       bool
	Values    []interface{}
	Default   interface{}
	Precision int
}

type Space map[string]Spec

func llmSpace() Space {
	return Space{
		"refiner_steps":       {Kind: "cat", Values: []interface{}{0.0, 2.0, 4.0, 6.0}, Default: 4.0},
		"refiner_nodes":       {Kind: "cat", Values: []interface{}{4.0, 8.0, 16.0}, Default: 8.0},
		"routing":             {Kind: "cat", Values: []interface{}{"content", "random", "none"}, Default: "content"},
		"refiner_tau":         {Kind: "float", Min: 0.3, Max: 3.0, Log: true, Default: 1.0, Precision: 3},
		"entropy_lambda":      {Kind: "float", Min: 0.0, Max: 0.05, Default: 0.01, Precision: 4},
		"balance_lambda":      {Kind: "float", Min: 0.0, Max: 0.05, Default: 0.01, Precision: 4},
		"alpha_init":          {Kind: "float", Min: 0.02, Max: 0.5, Log: true, Default: 0.1, Precision: 4},
		"refiner_top_k":       {Kind: "cat", Values: []interface{}{0.0, 2.0, 4.0, 8.0}, Default: 0.0},
		"noise":               {Kind: "float", Min: 0.0, Max: 0.12, Default: 0.0, Precision: 4},
		"retrieval_k":         {Kind: "cat", Values: []interface{}{0.0, 2.0, 4.0, 8.0}, Default: 4.0},
		"retrieval_chars":     {Kind: "cat", Values: []interface{}{300.0, 600.0, 900.0}, Default: 600.0},
		"identity_oversample": {Kind: "float", Min: 1.0, Max: 4.0, Default: 1.0, Precision: 2},
		"lr":                  {Kind: "float", Min: 3e-4, Max: 2e-3, Log: true, Default: 1e-3, Precision: 6},
		"min_lr":              {Kind: "float", Min: 2e-5, Max: 2e-4, Log: true, Default: 8e-5, Precision: 6},
		"weight_decay":        {Kind: "cat", Values: []interface{}{0.02, 0.05, 0.1, 0.2}, Default: 0.1},
		"dropout":             {Kind: "float", Min: 0.0, Max: 0.15, Default: 0.0, Precision: 3},
		"warmup":              {Kind: "int", Min: 30, Max: 150, Step: 10, Default: 80},
		"steps":               {Kind: "cat", Values: []interface{}{300.0, 400.0, 500.0, 600.0}, Default: 400.0},
		"model_size":          {Kind: "cat", Values: []interface{}{"small", "base"}, Default: "base"},
		"seed":                {Kind: "cat", Values: []interface{}{20261219.0, 20261220.0, 20261221.0}, Default: 20261219.0},
	}
}

func imageSpace() Space {
	return Space{
		"T":                  {Kind: "cat", Values: []interface{}{0.0, 2.0, 4.0, 6.0}, Default: 4.0},
		"route_tau":          {Kind: "float", Min: 0.5, Max: 2.0, Log: true, Default: 1.0, Precision: 3},
		"route_ent_floor":    {Kind: "float", Min: 0.35, Max: 0.70, Default: 0.55, Precision: 3},
		"route_ent_ceil":     {Kind: "float", Min: 0.78, Max: 0.98, Default: 0.85, Precision: 3},
		"route_ent_lambda":   {Kind: "float", Min: 0.1, Max: 1.2, Default: 0.5, Precision: 3},
		"route_lb_lambda":    {Kind: "float", Min: 0.1, Max: 1.2, Default: 0.5, Precision: 3},
		"route_cell_lambda":  {Kind: "float", Min: 0.1, Max: 1.2, Default: 0.5, Precision: 3},
		"mem_addr_key_scale": {Kind: "float", Min: 0.02, Max: 0.16, Default: 0.08, Precision: 4},
		"mem_addr_val_scale": {Kind: "float", Min: 0.10, Max: 0.40, Default: 0.25, Precision: 4},
		"variant":            {Kind: "cat", Values: []interface{}{"full", "full", "full", "no_comp", "no_mem"}, Default: "full"},
		"steps":              {Kind: "cat", Values: []interface{}{300.0, 400.0, 600.0}, Default: 400.0},
		"lr":                 {Kind: "float", Min: 5e-4, Max: 2e-3, Log: true, Default: 1e-3, Precision: 6},
		"warmup":             {Kind: "int", Min: 30, Max: 100, Step: 10, Default: 60},
		"batch":              {Kind: "cat", Values: []interface{}{24.0, 32.0}, Default: 32.0},
		"seed":               {Kind: "cat", Values: []interface{}{20261219.0, 20261220.0, 20261221.0}, Default: 20261219.0},
	}
}

func scriptForFamily(family, root, llmScript, imageScript string) string {
	if family == "image" {
		if imageScript != "" {
			return imageScript
		}
		return filepath.Join(root, "trial_runner", "image_trial.py")
	}
	if llmScript != "" {
		return llmScript
	}
	return filepath.Join(root, "llm_train", "train_trial.py")
}

// ---------------------------------------------------------------- helpers
func deepCopyMap(m map[string]interface{}) map[string]interface{} {
	b, _ := json.Marshal(m)
	var out map[string]interface{}
	_ = json.Unmarshal(b, &out)
	return out
}

func asFloat(v interface{}, def float64) float64 {
	switch x := v.(type) {
	case float64:
		return x
	case float32:
		return float64(x)
	case int:
		return float64(x)
	case int64:
		return float64(x)
	case json.Number:
		f, err := x.Float64()
		if err == nil {
			return f
		}
	case string:
		f, err := strconv.ParseFloat(strings.TrimSpace(x), 64)
		if err == nil {
			return f
		}
	}
	return def
}

func asString(v interface{}, def string) string {
	if v == nil {
		return def
	}
	switch x := v.(type) {
	case string:
		return x
	case float64:
		if x == math.Trunc(x) {
			return strconv.FormatInt(int64(x), 10)
		}
		return strconv.FormatFloat(x, 'g', -1, 64)
	case bool:
		return strconv.FormatBool(x)
	}
	return fmt.Sprintf("%v", v)
}

func roundTo(v float64, prec int) float64 {
	p := math.Pow(10, float64(prec))
	return math.Round(v*p) / p
}

func clamp(v, lo, hi float64) float64 {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}

func randn(rng *rand.Rand) float64 {
	// Box-Muller
	u1 := rng.Float64()
	if u1 < 1e-12 {
		u1 = 1e-12
	}
	u2 := rng.Float64()
	return math.Sqrt(-2.0*math.Log(u1)) * math.Cos(2.0*math.Pi*u2)
}

func mutateValue(sp Spec, cur interface{}, rng *rand.Rand) interface{} {
	switch sp.Kind {
	case "cat":
		if len(sp.Values) == 0 {
			return cur
		}
		curS := asString(cur, "")
		var cands []interface{}
		for _, v := range sp.Values {
			if asString(v, "") != curS {
				cands = append(cands, v)
			}
		}
		if len(cands) == 0 {
			return sp.Values[rng.Intn(len(sp.Values))]
		}
		return cands[rng.Intn(len(cands))]
	case "float":
		def := asFloat(sp.Default, (sp.Min+sp.Max)/2)
		c := asFloat(cur, def)
		var nv float64
		if sp.Log && c > 0 && sp.Min > 0 {
			nv = c * math.Exp(randn(rng)*0.30)
		} else {
			nv = c + randn(rng)*0.22*(sp.Max-sp.Min)
		}
		nv = clamp(nv, sp.Min, sp.Max)
		prec := sp.Precision
		if prec == 0 {
			prec = 4
		}
		return roundTo(nv, prec)
	case "int":
		def := asFloat(sp.Default, sp.Min)
		c := asFloat(cur, def)
		step := sp.Step
		if step <= 0 {
			step = 1
		}
		delta := float64(rng.Intn(3)-1) * step
		if delta == 0 {
			if rng.Float64() < 0.5 {
				delta = step
			} else {
				delta = -step
			}
		}
		nv := clamp(c+delta, sp.Min, sp.Max)
		return math.Round(nv/step) * step
	}
	return cur
}

func orderedKeys(sp Space) []string {
	ks := make([]string, 0, len(sp))
	for k := range sp {
		ks = append(ks, k)
	}
	sort.Strings(ks)
	return ks
}

func expandDerived(cfg map[string]interface{}, family string) {
	if family == "llm" {
		if s, ok := cfg["routing"]; ok && asString(s, "") == "none" {
			cfg["use_refiner"] = false
		} else if asFloat(cfg["refiner_steps"], 4) <= 0 {
			cfg["use_refiner"] = false
		} else {
			cfg["use_refiner"] = true
		}
		if ms := asString(cfg["model_size"], "base"); ms == "small" {
			cfg["d_model"] = 384.0
			cfg["n_layers"] = 4.0
			cfg["n_heads"] = 6.0
			cfg["ffn_dim"] = 1024.0
		} else {
			cfg["d_model"] = 512.0
			cfg["n_layers"] = 6.0
			cfg["n_heads"] = 8.0
			cfg["ffn_dim"] = 1408.0
		}
		// keep use_refiner consistent with routing/steps
	}
	if family == "image" {
		fl := asFloat(cfg["route_ent_floor"], 0.55)
		ce := asFloat(cfg["route_ent_ceil"], 0.85)
		if ce < fl+0.02 {
			cfg["route_ent_ceil"] = roundTo(clamp(fl+0.10, 0.78, 0.98), 3)
		}
		cfg["base_core"] = defaultStr(cfg["base_core"], os.Getenv("H2_BASE_CORE"))
		if asString(cfg["base_core"], "") == "" {
			cfg["base_core"] = "/ship-ai/Hydrogen/h2-hotfixed/h2_base/hypercube_core"
		}
		cfg["data_dir"] = defaultStr(cfg["data_dir"], "/ship-ai/Hydrogen/h2/h1_ref/data")
		cfg["eval_every"] = asFloat(cfg["eval_every"], 100.0)
		cfg["threads"] = asFloat(cfg["threads"], 4.0)
	}
}

func defaultStr(v interface{}, def string) string {
	s := asString(v, "")
	if s == "" {
		return def
	}
	return s
}

func mutateConfig(base map[string]interface{}, sp Space, rng *rand.Rand, family string) map[string]interface{} {
	out := deepCopyMap(base)
	keys := orderedKeys(sp)
	nMut := 1 + rng.Intn(2)
	if rng.Float64() < 0.25 {
		nMut = 3
	}
	used := map[string]bool{}
	for i := 0; i < nMut; i++ {
		k := keys[rng.Intn(len(keys))]
		if used[k] {
			continue
		}
		used[k] = true
		out[k] = mutateValue(sp[k], out[k], rng)
	}
	expandDerived(out, family)
	return out
}

func crossoverConfig(a, b map[string]interface{}, sp Space, rng *rand.Rand, family string) map[string]interface{} {
	out := map[string]interface{}{}
	for _, k := range orderedKeys(sp) {
		if rng.Float64() < 0.5 {
			if v, ok := a[k]; ok {
				out[k] = v
			} else if v, ok := b[k]; ok {
				out[k] = v
			}
		} else {
			if v, ok := b[k]; ok {
				out[k] = v
			} else if v, ok := a[k]; ok {
				out[k] = v
			}
		}
	}
	// carry over non-space keys from parent a (data paths etc.)
	for k, v := range a {
		if _, inSpace := sp[k]; !inSpace {
			if _, exists := out[k]; !exists {
				out[k] = v
			}
		}
	}
	expandDerived(out, family)
	return out
}

// ---------------------------------------------------------------- result rows
var csvHeader = []string{
	"trial_id", "generation", "family", "origin", "parents", "status", "exit_code",
	"primary_metric_name", "primary_metric", "higher_is_better", "best_step", "best_metric",
	"refiner_steps", "refiner_nodes", "refiner_routing", "refiner_tau", "entropy_lambda", "balance_lambda",
	"alpha_init", "refiner_top_k", "noise", "retrieval_k", "retrieval_chars", "identity_oversample", "refusal_oversample", "task_oversample", "data_mix", "data_version", "task_target_frac", "task_include", "epoch_size", "identity_short_only",
	"compression", "memory_mode", "lr", "min_lr", "weight_decay", "dropout", "warmup", "batch_size", "grad_accum", "steps",
	"d_model", "n_layers", "n_heads", "ffn_dim", "model_size", "seed", "variant",
	"val_loss", "final_val_loss", "val_ppl", "train_loss", "tokens_seen", "supervised_tokens",
	"proxy_identity_acc", "proxy_boundary_acc", "proxy_refusal_acc", "proxy_identity_keyfact_acc", "proxy_boundary_n", "proxy_ir_valid_rate", "proxy_ir_intent_acc", "proxy_code_compile_rate",
	"proxy_task_composite", "proxy_dialogue_acc", "proxy_dialogue_n", "proxy_memory_acc", "proxy_memory_retrieval_acc", "proxy_memory_compression_acc", "proxy_memory_n", "proxy_code_unit_rate", "proxy_code_tested_n", "proxy_ir_steps_acc", "proxy_ir_semantic_rate", "proxy_bucket_n", "proxy_ablation_no_refiner_composite", "proxy_ablation_random_routing_composite", "proxy_ablation_no_rag_composite", "proxy_ablation_refiner_available", "proxy_ablation_rag_available", "ablation_no_refiner_delta", "ablation_random_routing_delta", "ablation_no_rag_delta",
	"psnr", "ssim", "permute_memory_psnr", "sparse_psnr", "sparse_identical_count", "random_routing_psnr",
	"fixed_routing_psnr", "no_exec_psnr", "no_memory_psnr", "no_pair_psnr", "random_retrieval_psnr",
	"ent_q", "ent_r", "ent_e", "maxp_q", "maxp_e", "cell_nonmajority_q", "cell_nonmajority_r",
	"cell_nonmajority_e", "top1_dims_e", "ret_top1", "ret_top2", "params", "backbone_params", "refiner_params",
	"latency_ms_per_step", "elapsed_s", "rss_peak_mb", "rss_avg_mb", "start_utc", "end_utc",
	"trial_dir", "config_path", "log_path", "result_path", "ckpt_path", "metrics_json", "notes",
}

func makeRow(cfg map[string]interface{}, family string, metrics map[string]interface{}, info map[string]interface{}) map[string]string {
	row := map[string]string{}
	set := func(col, val string) { row[col] = val }
	getM := func(keys ...string) (interface{}, bool) {
		for _, k := range keys {
			if v, ok := metrics[k]; ok && v != nil {
				return v, true
			}
		}
		return nil, false
	}
	setNum := func(col string, keys ...string) {
		if v, ok := getM(keys...); ok {
			set(col, formatMetric(v))
		}
	}
	setStr := func(col string, keys ...string) {
		if v, ok := getM(keys...); ok {
			set(col, asString(v, ""))
		}
	}
	set("trial_id", asString(cfg["trial_id"], ""))
	set("generation", asString(cfg["generation"], "0"))
	set("family", family)
	set("origin", asString(cfg["origin"], "initial"))
	if ps, ok := cfg["parents"]; ok {
		b, _ := json.Marshal(ps)
		set("parents", string(b))
	}
	set("status", asString(info["status"], ""))
	set("exit_code", asString(info["exit_code"], ""))
	// primary
	pn := asString(info["primary_metric_name"], "")
	if pn != "" {
		set("primary_metric_name", pn)
	}
	if v, ok := info["primary_metric"]; ok && v != nil {
		set("primary_metric", formatMetric(v))
	}
	set("higher_is_better", asString(info["higher_is_better"], ""))
	if v, ok := info["best_step"]; ok && v != nil {
		set("best_step", formatMetric(v))
	}
	if v, ok := info["best_metric"]; ok && v != nil {
		set("best_metric", formatMetric(v))
	}

	// config params
	paramMap := map[string][]string{
		"refiner_steps":       {"refiner_steps", "T"},
		"refiner_nodes":       {"refiner_nodes", "nodes"},
		"refiner_routing":     {"routing", "refiner_routing", "routing_mode"},
		"refiner_tau":         {"refiner_tau", "route_tau", "tau"},
		"entropy_lambda":      {"entropy_lambda", "route_ent_lambda"},
		"balance_lambda":      {"balance_lambda", "route_lb_lambda"},
		"alpha_init":          {"alpha_init", "alpha"},
		"refiner_top_k":       {"refiner_top_k", "top_k", "topk"},
		"noise":               {"noise", "route_noise"},
		"retrieval_k":         {"retrieval_k", "memory_k"},
		"retrieval_chars":     {"retrieval_chars", "memory_chars"},
		"identity_oversample": {"identity_oversample"}, "refusal_oversample": {"refusal_oversample"},
		"data_mix":     {"data_mix"},
		"data_version": {"data_version"}, "epoch_size": {"epoch_size"}, "identity_short_only": {"identity_short_only"},
		"compression": {"compression", "memory_mode", "variant"},
		"memory_mode": {"memory_mode", "retrieval_k", "variant"},
		"lr":          {"lr"}, "min_lr": {"min_lr"}, "weight_decay": {"weight_decay"},
		"dropout": {"dropout"}, "warmup": {"warmup"},
		"batch_size": {"batch_size", "batch"}, "grad_accum": {"grad_accum"}, "steps": {"steps"},
		"d_model": {"d_model"}, "n_layers": {"n_layers"}, "n_heads": {"n_heads"}, "ffn_dim": {"ffn_dim"},
		"model_size": {"model_size"}, "seed": {"seed"}, "variant": {"variant"},
	}
	for col, keys := range paramMap {
		for _, k := range keys {
			if v, ok := cfg[k]; ok && v != nil {
				set(col, asString(v, ""))
				break
			}
		}
	}
	// family specific extras / derived flag columns
	if asString(cfg["variant"], "") != "" && row["variant"] == "" {
		set("variant", asString(cfg["variant"], ""))
	}
	if family == "llm" {
		if v, ok := cfg["task_oversample"]; ok && v != nil {
			b, _ := json.Marshal(v)
			if string(b) != "{}" {
				set("task_oversample", string(b))
			}
		}
		for _, ck := range []string{"task_target_frac", "task_include"} {
			if v, ok := cfg[ck]; ok && v != nil {
				b, _ := json.Marshal(v)
				if string(b) != "{}" && string(b) != "[]" && string(b) != "null" {
					set(ck, string(b))
				}
			}
		}
		if rc, ok := cfg["retrieval_chars"]; ok && asString(rc, "") != "" {
			set("compression", fmt.Sprintf("compressed_ctx_%s", asString(rc, "")))
		} else {
			set("compression", "compressed_ctx_default")
		}
		if rk, ok := cfg["retrieval_k"]; ok {
			if asFloat(rk, 0) == 0 {
				set("memory_mode", "none")
			} else {
				set("memory_mode", fmt.Sprintf("retrieval_k%s", asString(rk, "")))
			}
		}
		if row["memory_mode"] == "" {
			set("memory_mode", "retrieval")
		}
		if row["data_mix"] == "" {
			set("data_mix", "hotfixed")
		}
		if row["refiner_routing"] != "" {
			// keep routing column explicit; refiner_steps==0/routing none means no refiner
		}
	} else {
		v := asString(cfg["variant"], "full")
		set("compression", func() string {
			if v == "no_comp" {
				return "raw_ctx"
			}
			return "compressed_z256"
		}())
		if v == "no_mem" {
			set("memory_mode", "none")
		} else {
			set("memory_mode", "fixed_address_retrieval")
		}
	}
	// metrics
	setNum("val_loss", "best_val_loss", "val_loss")
	setNum("final_val_loss", "final_val_loss")
	setNum("val_ppl", "val_ppl", "best_val_ppl")
	setNum("train_loss", "train_loss", "final_train_loss")
	setNum("tokens_seen", "tokens_seen")
	setNum("supervised_tokens", "supervised_tokens")
	setNum("proxy_identity_acc", "proxy_identity_acc", "identity_acc", "identity")
	setNum("proxy_boundary_acc", "proxy_boundary_acc", "boundary_acc", "refusal_acc")
	setNum("proxy_refusal_acc", "proxy_refusal_acc", "refusal_acc", "boundary_acc")
	setNum("proxy_identity_keyfact_acc", "proxy_identity_keyfact_acc", "identity_keyfact_acc")
	setNum("proxy_boundary_n", "proxy_boundary_n", "proxy_refusal_n")
	setNum("proxy_ir_valid_rate", "proxy_ir_valid_rate", "ir_valid_rate", "ir")
	setNum("proxy_ir_intent_acc", "proxy_ir_intent_acc", "ir_intent_acc")
	setNum("proxy_code_compile_rate", "proxy_code_compile_rate", "code_compile_rate", "code")
	setNum("proxy_task_composite", "proxy_task_composite", "task_composite")
	setNum("proxy_dialogue_acc", "proxy_dialogue_acc", "dialogue_acc")
	setNum("proxy_dialogue_n", "proxy_dialogue_n")
	setNum("proxy_memory_acc", "proxy_memory_acc", "memory_acc")
	setNum("proxy_memory_retrieval_acc", "proxy_memory_retrieval_acc")
	setNum("proxy_memory_compression_acc", "proxy_memory_compression_acc")
	setNum("proxy_memory_n", "proxy_memory_n")
	setNum("proxy_code_unit_rate", "proxy_code_unit_rate", "code_unit_rate")
	setNum("proxy_code_tested_n", "proxy_code_tested_n")
	setNum("proxy_ir_steps_acc", "proxy_ir_steps_acc", "ir_steps_acc")
	setNum("proxy_ir_semantic_rate", "proxy_ir_semantic_rate")
	setNum("proxy_bucket_n", "proxy_bucket_n")
	setNum("proxy_ablation_no_refiner_composite", "proxy_ablation_no_refiner_composite")
	setNum("proxy_ablation_random_routing_composite", "proxy_ablation_random_routing_composite")
	setNum("proxy_ablation_no_rag_composite", "proxy_ablation_no_rag_composite")
	setNum("proxy_ablation_refiner_available", "proxy_ablation_refiner_available")
	setNum("proxy_ablation_rag_available", "proxy_ablation_rag_available")
	setNum("ablation_no_refiner_delta", "ablation_no_refiner_delta")
	setNum("ablation_random_routing_delta", "ablation_random_routing_delta")
	setNum("ablation_no_rag_delta", "ablation_no_rag_delta")
	setNum("psnr", "psnr", "psnr_mean")
	setNum("ssim", "ssim", "ssim_mean")
	setNum("permute_memory_psnr", "permute_memory_psnr")
	setNum("sparse_psnr", "sparse_psnr")
	setNum("sparse_identical_count", "sparse_identical", "sparse_identical_count")
	setNum("random_routing_psnr", "random_routing_psnr")
	setNum("fixed_routing_psnr", "fixed_routing_psnr")
	setNum("no_exec_psnr", "no_exec_psnr")
	setNum("no_memory_psnr", "no_memory_psnr")
	setNum("no_pair_psnr", "no_pair_psnr")
	setNum("random_retrieval_psnr", "random_retrieval_psnr")
	setNum("ent_q", "ent_q")
	setNum("ent_r", "ent_r")
	setNum("ent_e", "ent_e")
	setNum("maxp_q", "maxp_q")
	setNum("maxp_e", "maxp_e", "maxp_r")
	setNum("cell_nonmajority_q", "cell_nonmajority_q")
	setNum("cell_nonmajority_r", "cell_nonmajority_r")
	setNum("cell_nonmajority_e", "cell_nonmajority_e")
	setNum("top1_dims_e", "top1_dims_e")
	setNum("ret_top1", "ret_top1")
	setNum("ret_top2", "ret_top2")
	setNum("params", "params")
	setNum("backbone_params", "backbone_params")
	setNum("refiner_params", "refiner_params")
	setNum("latency_ms_per_step", "latency_ms_per_step", "ms_per_step")
	setNum("elapsed_s", "elapsed_s")
	if info["elapsed_s"] != nil {
		set("elapsed_s", formatMetric(info["elapsed_s"]))
	}
	setNum("rss_peak_mb", "rss_peak_mb")
	setNum("rss_avg_mb", "rss_avg_mb")
	if v, ok := info["rss_peak_mb"]; ok && v != nil {
		set("rss_peak_mb", formatMetric(v))
	}
	if v, ok := info["rss_avg_mb"]; ok && v != nil {
		set("rss_avg_mb", formatMetric(v))
	}
	if row["latency_ms_per_step"] == "" && row["elapsed_s"] != "" {
		stepsRun := asFloat(metrics["steps_run"], asFloat(metrics["steps"], asFloat(cfg["steps"], 0)))
		if el, e := strconv.ParseFloat(row["elapsed_s"], 64); e == nil && stepsRun > 0 {
			set("latency_ms_per_step", formatMetric(roundTo(1000.0*el/stepsRun, 2)))
		}
	}
	setStr("start_utc", "start_utc")
	setStr("end_utc", "end_utc")
	for _, col := range []string{"trial_dir", "config_path", "log_path", "result_path", "ckpt_path", "notes"} {
		if v, ok := info[col]; ok && v != nil {
			set(col, asString(v, ""))
		}
	}
	if v, ok := metrics["ckpt_path"]; ok && row["ckpt_path"] == "" {
		set("ckpt_path", asString(v, ""))
	}
	mj, _ := json.Marshal(metrics)
	set("metrics_json", string(mj))
	return row
}

func formatMetric(v interface{}) string {
	switch x := v.(type) {
	case float64:
		if math.IsInf(x, 1) {
			return "inf"
		}
		if math.IsInf(x, -1) {
			return "-inf"
		}
		if math.IsNaN(x) {
			return "nan"
		}
		return strconv.FormatFloat(x, 'g', -1, 64)
	case string:
		return x
	default:
		return asString(v, "")
	}
}

func writeCSV(path string, rows []map[string]string) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	defer f.Close()
	w := csv.NewWriter(f)
	if err := w.Write(csvHeader); err != nil {
		return err
	}
	for _, r := range rows {
		rec := make([]string, len(csvHeader))
		for i, h := range csvHeader {
			rec[i] = r[h]
		}
		if err := w.Write(rec); err != nil {
			return err
		}
	}
	w.Flush()
	return w.Error()
}

func loadExistingRows(path string) []map[string]string {
	f, err := os.Open(path)
	if err != nil {
		return nil
	}
	defer f.Close()
	r := csv.NewReader(f)
	r.FieldsPerRecord = -1
	recs, err := r.ReadAll()
	if err != nil || len(recs) < 2 {
		return nil
	}
	header := recs[0]
	var rows []map[string]string
	for _, rec := range recs[1:] {
		m := map[string]string{}
		for i, h := range header {
			if i < len(rec) {
				m[h] = rec[i]
			}
		}
		if m["trial_id"] != "" {
			rows = append(rows, m)
		}
	}
	return rows
}

// ---------------------------------------------------------------- monitors
type Job struct {
	ID           string
	Family       string
	Config       map[string]interface{}
	Gen          int
	Origin       string
	Parents      []string
	TrialDir     string
	CfgPath      string
	LogPath      string
	ResultPath   string
	MetricsPath  string
	TrainLogPath string
	Cmd          *exec.Cmd
	LogFile      *os.File
	script       string
}

type Outcome struct {
	Status           string // completed, early_stopped, timeout, failed, killed
	ExitCode         int
	Elapsed          float64
	RSSPeak          float64
	RSSAvg           float64
	Primary          float64
	HasMetric        bool
	PrimaryName      string
	Higher           bool
	BestStep         float64
	BestMetric       float64
	Metrics          map[string]interface{}
	ResolvedCfg      map[string]interface{}
	Notes            string
	KilledByPatience bool
	TimedOut         bool
}

type MonitorState struct {
	Best         float64
	HasBest      bool
	BestStep     float64
	Last         float64
	HasLast      bool
	LastStep     float64
	Evals        int
	SinceImprove int
	Higher       bool
	PrimaryName  string
	LastKey      string
}

func readJSONMap(path string) (map[string]interface{}, bool) {
	data, err := os.ReadFile(path)
	if err != nil || len(bytes.TrimSpace(data)) == 0 {
		return nil, false
	}
	var m map[string]interface{}
	if err := json.Unmarshal(data, &m); err != nil {
		return nil, false
	}
	return m, true
}

func readTrainLogLast(path string) (step, valLoss float64, hasStep, hasVal bool) {
	data, err := os.ReadFile(path)
	if err != nil {
		return 0, 0, false, false
	}
	// keep only complete lines
	idx := bytes.LastIndexByte(data, '\n')
	if idx < 0 {
		return 0, 0, false, false
	}
	lines := strings.Split(string(data[:idx]), "\n")
	if len(lines) < 2 {
		return 0, 0, false, false
	}
	r := csv.NewReader(strings.NewReader(strings.Join(lines, "\n")))
	r.FieldsPerRecord = -1
	recs, err := r.ReadAll()
	if err != nil || len(recs) < 2 {
		return 0, 0, false, false
	}
	header := recs[0]
	si, vi := -1, -1
	for i, h := range header {
		h = strings.TrimSpace(strings.TrimPrefix(h, "\ufeff"))
		if h == "step" {
			si = i
		}
		if h == "val_loss" {
			vi = i
		}
	}
	if vi < 0 {
		return 0, 0, false, false
	}
	for i := len(recs) - 1; i >= 1; i-- {
		rec := recs[i]
		if len(rec) <= vi {
			continue
		}
		s := strings.TrimSpace(rec[vi])
		if s == "" || s == "nan" || strings.EqualFold(s, "none") {
			continue
		}
		v, err := strconv.ParseFloat(s, 64)
		if err != nil || math.IsNaN(v) || math.IsInf(v, 0) {
			continue
		}
		st := 0.0
		if si >= 0 && len(rec) > si {
			if sv, e := strconv.ParseFloat(strings.TrimSpace(rec[si]), 64); e == nil {
				st = sv
			}
		}
		return st, v, true, true
	}
	return 0, 0, false, false
}

func readProcRSSMB(pid int) (rss, hwm float64) {
	b, err := os.ReadFile(fmt.Sprintf("/proc/%d/status", pid))
	if err != nil {
		return 0, 0
	}
	for _, line := range strings.Split(string(b), "\n") {
		fields := strings.Fields(line)
		if len(fields) >= 2 {
			if fields[0] == "VmRSS:" || fields[0] == "VmHWM:" {
				v, e := strconv.ParseFloat(fields[1], 64)
				if e == nil {
					mb := v / 1024.0
					if fields[0] == "VmRSS:" {
						rss = mb
					} else {
						hwm = mb
					}
				}
			}
		}
	}
	return
}

func killGroup(pid int, sig syscall.Signal) {
	if pid <= 0 {
		return
	}
	_ = syscall.Kill(-pid, sig)
	_ = syscall.Kill(pid, sig)
}

func metricsFromFileAndState(job *Job, st *MonitorState, higher bool, primaryName string, trainLog bool) (map[string]interface{}, float64, bool) {
	metrics := map[string]interface{}{}
	if m, ok := readJSONMap(job.MetricsPath); ok {
		for k, v := range m {
			metrics[k] = v
		}
	}
	if m, ok := readJSONMap(job.ResultPath); ok {
		for k, v := range m {
			if _, exists := metrics[k]; !exists {
				metrics[k] = v
			}
		}
	}
	val, has := 0.0, false
	if v, ok := metrics["primary_metric"]; ok {
		val = asFloat(v, 0)
		has = true
	} else if job.Family == "image" {
		if v, ok := metrics["psnr"]; ok {
			val = asFloat(v, 0)
			has = true
		} else if v, ok := metrics["psnr_mean"]; ok {
			val = asFloat(v, 0)
			has = true
		}
	} else {
		for _, k := range []string{"best_val_loss", "val_loss", "final_val_loss"} {
			if v, ok := metrics[k]; ok {
				val = asFloat(v, 0)
				has = true
				break
			}
		}
	}
	if !has && st.HasBest {
		val = st.Best
		has = true
	}
	return metrics, val, has
}

func runTrial(job *Job, python string, modelDir string, root string, workers int,
	llmPatience, imagePatience int, minStepsLLM, minStepsImage float64,
	llmTimeout, imageTimeout float64, runnerPatience bool, workerThreads int) Outcome {
	out := Outcome{Status: "failed", ExitCode: -1, PrimaryName: "", Higher: job.Family != "llm"}
	start := time.Now()
	startUTC := start.UTC().Format(time.RFC3339)
	logPath := job.LogPath
	_ = os.MkdirAll(filepath.Dir(logPath), 0o755)
	_ = os.MkdirAll(job.TrialDir, 0o755)
	lf, err := os.Create(logPath)
	if err != nil {
		out.Notes = "cannot create log: " + err.Error()
		return out
	}
	job.LogFile = lf
	cmd := exec.Command(python, job.script, "--config", job.CfgPath, "--out", job.TrialDir)
	cmd.Stdout = lf
	cmd.Stderr = lf
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	env := []string{}
	for _, e := range os.Environ() {
		if strings.HasPrefix(e, "HIP_VISIBLE_DEVICES=") || strings.HasPrefix(e, "CUDA_VISIBLE_DEVICES=") {
			continue
		}
		env = append(env, e)
	}
	ts := strconv.Itoa(workerThreads)
	env = append(env, "HIP_VISIBLE_DEVICES=0", "PYTHONUNBUFFERED=1",
		"OMP_NUM_THREADS="+ts, "MKL_NUM_THREADS="+ts, "OPENBLAS_NUM_THREADS="+ts, "NUMEXPR_NUM_THREADS="+ts,
		"H2_TRIAL_ID="+job.ID, "H2_TRIAL_MODEL_DIR="+modelDir,
		"H2_HOTFIXED_ROOT="+root, "H2_BASE="+filepath.Join(root, "h2_base"))
	cmd.Env = env
	if err := cmd.Start(); err != nil {
		lf.Close()
		out.Notes = "start failed: " + err.Error()
		return out
	}
	pid := cmd.Process.Pid
	doneCh := make(chan error, 1)
	go func() { doneCh <- cmd.Wait() }()

	higher := job.Family != "llm"
	primaryName := "psnr"
	if job.Family == "llm" {
		primaryName = "best_val_loss"
	}
	patience := imagePatience
	minSteps := minStepsImage
	timeoutS := imageTimeout
	if job.Family == "llm" {
		patience = llmPatience
		minSteps = minStepsLLM
		timeoutS = llmTimeout
	}
	st := MonitorState{Higher: higher, PrimaryName: primaryName}
	tol := 0.02 // psnr dB
	if job.Family == "llm" {
		tol = 0.0015 // relative
	}
	killedPatience := false
	timedOut := false
	rssPeak, rssSum, rssN := 0.0, 0.0, 0
	finished := false
	var waitErr error
	ticker := time.NewTicker(350 * time.Millisecond)
	defer ticker.Stop()
	// helper update from latest sources
	refresh := func() {
		if job.Family == "llm" {
			// train_log.csv has live val_loss rows
			step, vl, _, hv := readTrainLogLast(job.TrainLogPath)
			if hv {
				key := fmt.Sprintf("%.0f:%.6f", step, vl)
				if key != st.LastKey {
					st.LastKey = key
					st.Evals++
					if !st.HasBest || vl < st.Best-tol*math.Abs(st.Best) {
						st.Best = vl
						st.HasBest = true
						st.BestStep = step
						st.SinceImprove = 0
					} else {
						st.SinceImprove++
					}
					st.Last = vl
					st.HasLast = true
					st.LastStep = step
				}
			}
			if m, ok := readJSONMap(job.MetricsPath); ok {
				for _, k := range []string{"best_val_loss", "final_val_loss", "val_loss"} {
					if v, ok := m[k]; ok {
						f := asFloat(v, 0)
						if !st.HasBest || f < st.Best {
							st.Best = f
							st.HasBest = true
						}
					}
				}
				if v, ok := m["best_step"]; ok {
					st.LastStep = asFloat(v, st.LastStep)
				}
			}
		} else {
			if m, ok := readJSONMap(job.MetricsPath); ok {
				if v, ok := m["primary_metric"]; ok {
					f := asFloat(v, 0)
					step := asFloat(m["step"], 0)
					key := fmt.Sprintf("%.0f:%.5f", step, f)
					if key != st.LastKey {
						st.LastKey = key
						st.Evals++
						if !st.HasBest || f > st.Best+tol {
							st.Best = f
							st.HasBest = true
							st.BestStep = step
							st.SinceImprove = 0
						} else {
							st.SinceImprove++
						}
						st.Last = f
						st.HasLast = true
						st.LastStep = step
					}
				}
			}
		}
	}
	for !finished {
		select {
		case err := <-doneCh:
			waitErr = err
			finished = true
		case <-ticker.C:
			refresh()
			if rss, hwm := readProcRSSMB(pid); rss > 0 || hwm > 0 {
				if hwm > rssPeak {
					rssPeak = hwm
				}
				if rss > rssPeak {
					rssPeak = rss
				}
				rssSum += rss
				rssN++
			}
			elapsed := time.Since(start).Seconds()
			if elapsed > timeoutS {
				timedOut = true
				killGroup(pid, syscall.SIGTERM)
				select {
				case err := <-doneCh:
					waitErr = err
					finished = true
				case <-time.After(2 * time.Second):
					killGroup(pid, syscall.SIGKILL)
					select {
					case err := <-doneCh:
						waitErr = err
						finished = true
					case <-time.After(3 * time.Second):
						finished = true
					}
				}
				break
			}
			if runnerPatience && patience > 0 && st.Evals > 0 && st.SinceImprove >= patience && st.LastStep >= minSteps {
				killedPatience = true
				killGroup(pid, syscall.SIGTERM)
				select {
				case err := <-doneCh:
					waitErr = err
					finished = true
				case <-time.After(2 * time.Second):
					killGroup(pid, syscall.SIGKILL)
					select {
					case err := <-doneCh:
						waitErr = err
						finished = true
					case <-time.After(3 * time.Second):
						finished = true
					}
				}
				break
			}
		}
	}
	lf.Close()
	elapsed := time.Since(start).Seconds()
	if rss, hwm := readProcRSSMB(pid); rss > 0 || hwm > 0 {
		if hwm > rssPeak {
			rssPeak = hwm
		}
		if rss > rssPeak {
			rssPeak = rss
		}
	}
	refresh()
	out.Elapsed = elapsed
	out.RSSPeak = rssPeak
	if rssN > 0 {
		out.RSSAvg = rssSum / float64(rssN)
	}
	exitCode := 0
	if waitErr != nil {
		var ee *exec.ExitError
		if errors.As(waitErr, &ee) {
			exitCode = ee.ExitCode()
		} else if killedPatience || timedOut {
			exitCode = 143
		} else {
			exitCode = -1
		}
	}
	if killedPatience || timedOut {
		exitCode = 143
	}
	out.ExitCode = exitCode
	out.TimedOut = timedOut
	out.KilledByPatience = killedPatience
	metrics, val, has := metricsFromFileAndState(job, &st, higher, primaryName, job.Family == "llm")
	out.Metrics = metrics
	if has {
		out.Primary = val
		out.HasMetric = true
	}
	if st.HasBest {
		out.BestMetric = st.Best
		out.BestStep = st.BestStep
		if out.BestStep == 0 {
			out.BestStep = st.LastStep
		}
	}
	if st.HasLast {
		out.Primary = st.Last
	}
	// r3: llm may declare primary_metric (e.g. task_composite) + higher_is_better in metrics.json
	if job.Family == "llm" {
		if v, ok := metrics["primary_metric"]; ok {
			out.Primary = asFloat(v, out.Primary)
			if pn, ok2 := metrics["primary_metric_name"].(string); ok2 && pn != "" {
				out.PrimaryName = pn
			} else {
				out.PrimaryName = "best_val_loss"
			}
			if hb, ok2 := metrics["higher_is_better"].(bool); ok2 {
				out.Higher = hb
			} else {
				out.Higher = false
			}
		} else if st.HasBest {
			out.Primary = st.Best
			out.PrimaryName = "best_val_loss"
			out.Higher = false
		} else {
			out.PrimaryName = "best_val_loss"
			out.Higher = false
		}
	} else {
		out.PrimaryName = "psnr"
		out.Higher = higher
	}
	if job.Family == "llm" {
		if _, ok := metrics["best_val_loss"]; !ok && st.HasBest {
			metrics["best_val_loss"] = st.Best
		}
		if _, ok := metrics["final_val_loss"]; !ok && st.HasLast {
			metrics["final_val_loss"] = st.Last
		}
	} else {
		if _, ok := metrics["psnr"]; !ok && st.HasBest {
			metrics["psnr"] = st.Best
		}
	}
	// status
	earlyStoppedByWorker := false
	if v, ok := metrics["early_stopped"]; ok {
		if b, ok := v.(bool); ok && b {
			earlyStoppedByWorker = true
		}
	}
	if timedOut {
		out.Status = "timeout"
	} else if killedPatience {
		out.Status = "early_stopped"
		out.Notes = "runner early-stop (patience)"
	} else if exitCode == 0 {
		if earlyStoppedByWorker {
			out.Status = "early_stopped"
			out.Notes = "worker early-stop"
		} else {
			out.Status = "completed"
		}
	} else {
		out.Status = "failed"
		if out.Notes == "" {
			out.Notes = fmt.Sprintf("exit code %d", exitCode)
		}
	}
	out.Metrics["start_utc"] = startUTC
	out.Metrics["end_utc"] = time.Now().UTC().Format(time.RFC3339)
	if rc, ok := readJSONMap(filepath.Join(job.TrialDir, "config_used.json")); ok {
		out.ResolvedCfg = rc
	}
	return out
}

// ---------------------------------------------------------------- main
type rowWithOrder struct {
	Seq int
	Row map[string]string
}

func rowPrimary(row map[string]string) (float64, bool) {
	if row["primary_metric"] == "" {
		return 0, false
	}
	v, err := strconv.ParseFloat(row["primary_metric"], 64)
	if err != nil || math.IsNaN(v) {
		return 0, false
	}
	return v, true
}

func rowHigher(row map[string]string) bool {
	return row["higher_is_better"] != "false"
}

func better(a, b float64, higher bool) bool {
	if higher {
		return a > b
	}
	return a < b
}

func main() {
	root := "/ship-ai/Hydrogen/h2-hotfixed3"
	py := "/ship-ai/rongqing/shared/pyenv-vllm/bin/python"
	var (
		configsPath    = flag.String("configs", "", "initial trial configs JSONL (flat JSON objects with trial_id/family)")
		outDir         = flag.String("out", filepath.Join(root, "results", "trials"), "results/trials output dir")
		modelDir       = flag.String("model-dir", filepath.Join(root, "models", "trials"), "model output dir passed to workers")
		python         = flag.String("python", py, "python interpreter")
		llmScript      = flag.String("llm-script", "", "LLM worker script (default <root>/llm_train/train_trial.py)")
		imageScript    = flag.String("image-script", "", "image worker script (default <root>/trial_runner/image_trial.py)")
		workers        = flag.Int("workers", 4, "max concurrent worker processes on GPU0")
		generations    = flag.Int("generations", 1, "number of generations (gen0 = initial configs; >1 evolves)")
		popSize        = flag.Int("pop-size", 8, "children per family per evolved generation")
		elites         = flag.Int("elites", 3, "elite count for mutation/crossover")
		seed           = flag.Int64("seed", 20261219, "RNG seed for mutation/crossover")
		runnerPatience = flag.Bool("runner-patience", true, "enable runner-side early-stop monitoring")
		llmPatience    = flag.Int("llm-patience", 4, "runner early-stop patience in evals for LLM (val_loss)")
		imagePatience  = flag.Int("image-patience", 2, "runner early-stop patience in evals for image (psnr)")
		minStepsLLM    = flag.Float64("min-steps-llm", 120, "min step before runner early-stop (llm)")
		minStepsImage  = flag.Float64("min-steps-image", 200, "min step before runner early-stop (image)")
		llmTimeout     = flag.Float64("llm-timeout-s", 900, "wall timeout per LLM trial")
		imageTimeout   = flag.Float64("image-timeout-s", 420, "wall timeout per image trial")
		maxTrials      = flag.Int("max-trials", 0, "limit number of new trials this invocation (0 = all)")
		resume         = flag.Bool("resume", true, "skip trial_ids already completed/early_stopped in trials.csv")
		force          = flag.Bool("force", false, "re-run even if trial_id exists")
		dryRun         = flag.Bool("dry-run", false, "print planned worker commands without running")
		noEvolve       = flag.Bool("no-evolve", false, "disable evolution even if generations>1")
		evolveRounds   = flag.Int("evolve-rounds", 0, "run N additional evolved generations only (skips gen0; uses existing trials.csv; families taken from --configs)")
		crossoverProb  = flag.Float64("crossover-prob", 0.35, "probability a child is a crossover of two elites (else mutation of one elite)")
		eliteDataMix   = flag.String("elite-data-mix", "", "if set, only rows with this data_mix are eligible as evolution parents")
		bestDataMix    = flag.String("best-data-mix", "", "if set and any row of a family matches, best config for that family is chosen among rows with this data_mix (else all)")
		workerThreads  = flag.Int("worker-threads", 4, "OMP/MKL/OPENBLAS thread cap per worker process (avoids CPU thrash with N workers)")
	)
	flag.Parse()
	_ = noEvolve
	_ = root
	if *configsPath == "" {
		fmt.Fprintln(os.Stderr, "error: --configs <jsonl> required")
		os.Exit(2)
	}
	_ = os.MkdirAll(*outDir, 0o755)
	_ = os.MkdirAll(*modelDir, 0o755)
	_ = os.MkdirAll(filepath.Join(*outDir, "configs"), 0o755)
	_ = os.MkdirAll(filepath.Join(*outDir, "logs"), 0o755)
	_ = os.MkdirAll(filepath.Join(*outDir, "worker_out"), 0o755)
	csvPath := filepath.Join(*outDir, "trials.csv")
	existing := loadExistingRows(csvPath)
	existingByID := map[string]map[string]string{}
	for _, r := range existing {
		existingByID[r["trial_id"]] = r
	}
	allRows := append([]map[string]string{}, existing...)

	// load initial configs
	var initial []map[string]interface{}
	f, err := os.Open(*configsPath)
	if err != nil {
		fmt.Fprintln(os.Stderr, "cannot open configs:", err)
		os.Exit(2)
	}
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 1024*1024), 8*1024*1024)
	lineNo := 0
	for sc.Scan() {
		lineNo++
		line := strings.TrimSpace(sc.Text())
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		var m map[string]interface{}
		if err := json.Unmarshal([]byte(line), &m); err != nil {
			fmt.Fprintf(os.Stderr, "configs line %d: %v\n", lineNo, err)
			os.Exit(2)
		}
		initial = append(initial, m)
	}
	f.Close()
	if len(initial) == 0 {
		fmt.Fprintln(os.Stderr, "no configs loaded")
		os.Exit(2)
	}
	rng := rand.New(rand.NewSource(*seed))
	globalSeq := len(existing)
	usedIDs := map[string]bool{}
	for id := range existingByID {
		usedIDs[id] = true
	}
	newID := func(family string, gen int, tag string) string {
		for {
			globalSeq++
			id := fmt.Sprintf("%s_g%d_%s_%04d", family, gen, tag, globalSeq)
			if !usedIDs[id] {
				usedIDs[id] = true
				return id
			}
		}
	}
	// assign trial ids and generations for initial configs
	for i, c := range initial {
		fam := asString(c["family"], "llm")
		if _, ok := c["family"]; !ok {
			c["family"] = fam
		}
		if asString(c["trial_id"], "") == "" {
			c["trial_id"] = newID(fam, 0, "init")
		}
		if _, ok := c["generation"]; !ok {
			c["generation"] = 0.0
		}
		if _, ok := c["origin"]; !ok {
			c["origin"] = "initial"
		}
		expandDerived(c, fam)
		initial[i] = c
	}
	spaces := map[string]Space{"llm": llmSpace(), "image": imageSpace()}
	familiesInInit := map[string]bool{}
	for _, c := range initial {
		familiesInInit[asString(c["family"], "llm")] = true
	}

	totalNew := 0
	runGeneration := func(gen int, cfgs []map[string]interface{}, genLabel string) {
		var jobs []*Job
		for _, c := range cfgs {
			fam := asString(c["family"], "llm")
			id := asString(c["trial_id"], "")
			if id == "" {
				id = newID(fam, gen, "t")
				c["trial_id"] = id
			}
			if *resume && !*force {
				if r, ok := existingByID[id]; ok {
					st := r["status"]
					if st == "completed" || st == "early_stopped" {
						fmt.Printf("[runner] skip existing %s (%s, primary=%s)\n", id, st, r["primary_metric"])
						continue
					}
				}
			}
			if *maxTrials > 0 && totalNew >= *maxTrials {
				continue
			}
			if _, ok := c["generation"]; !ok {
				c["generation"] = float64(gen)
			}
			if _, ok := c["origin"]; !ok {
				c["origin"] = "initial"
			}
			expandDerived(c, fam)
			trialDir := filepath.Join(*outDir, "worker_out", id)
			cfgPath := filepath.Join(*outDir, "configs", id+".json")
			logPath := filepath.Join(*outDir, "logs", id+".log")
			// inject paths for worker
			c["trial_id"] = id
			c["family"] = fam
			c["out_dir"] = trialDir
			c["model_dir"] = *modelDir
			b, _ := json.MarshalIndent(c, "", "  ")
			if err := os.WriteFile(cfgPath, b, 0o644); err != nil {
				fmt.Println("[runner] cannot write config:", err)
				continue
			}
			script := scriptForFamily(fam, root, *llmScript, *imageScript)
			j := &Job{
				ID: id, Family: fam, Config: deepCopyMap(c), Gen: gen,
				Origin:   asString(c["origin"], "initial"),
				TrialDir: trialDir, CfgPath: cfgPath, LogPath: logPath,
				ResultPath:   filepath.Join(trialDir, "result.json"),
				MetricsPath:  filepath.Join(trialDir, "metrics.json"),
				TrainLogPath: filepath.Join(trialDir, "train_log.csv"),
				script:       script,
			}
			if ps, ok := c["parents"]; ok {
				if arr, ok := ps.([]interface{}); ok {
					for _, v := range arr {
						j.Parents = append(j.Parents, asString(v, ""))
					}
				}
			}
			jobs = append(jobs, j)
			totalNew++
		}
		if len(jobs) == 0 {
			fmt.Printf("[runner] generation %d (%s): no new jobs\n", gen, genLabel)
			return
		}
		fmt.Printf("[runner] generation %d (%s): %d jobs, workers=%d\n", gen, genLabel, len(jobs), *workers)
		if *dryRun {
			for _, j := range jobs {
				fmt.Printf("  DRY %s: %s %s --config %s --out %s\n", j.ID, *python, j.script, j.CfgPath, j.TrialDir)
			}
			return
		}
		sem := make(chan struct{}, *workers)
		var wg sync.WaitGroup
		var mu sync.Mutex
		record := func(j *Job, oc Outcome) {
			info := map[string]interface{}{
				"status": oc.Status, "exit_code": float64(oc.ExitCode), "primary_metric_name": oc.PrimaryName,
				"higher_is_better": oc.Higher, "elapsed_s": roundTo(oc.Elapsed, 2),
				"rss_peak_mb": roundTo(oc.RSSPeak, 1), "rss_avg_mb": roundTo(oc.RSSAvg, 1),
				"trial_dir": j.TrialDir, "config_path": j.CfgPath, "log_path": j.LogPath,
				"result_path": j.ResultPath, "notes": oc.Notes,
				"start_utc": oc.Metrics["start_utc"], "end_utc": oc.Metrics["end_utc"],
			}
			if oc.HasMetric {
				info["primary_metric"] = oc.Primary
			}
			if oc.BestStep != 0 {
				info["best_step"] = oc.BestStep
			}
			if oc.BestMetric != 0 || oc.HasMetric {
				info["best_metric"] = oc.Primary
			}
			metrics := oc.Metrics
			if metrics == nil {
				metrics = map[string]interface{}{}
			}
			cfgRow := deepCopyMap(j.Config)
			if oc.ResolvedCfg != nil {
				merged := deepCopyMap(oc.ResolvedCfg)
				for k, v := range j.Config {
					if k == "trial_id" || k == "family" || k == "generation" || k == "origin" || k == "parents" || k == "data_mix" || k == "model_size" || k == "out_dir" || k == "model_dir" {
						merged[k] = v
					}
				}
				cfgRow = merged
			}
			row := makeRow(cfgRow, j.Family, metrics, info)
			mu.Lock()
			existingByID[j.ID] = row
			replaced := false
			for idx, r := range allRows {
				if r["trial_id"] == j.ID {
					allRows[idx] = row
					replaced = true
					break
				}
			}
			if !replaced {
				allRows = append(allRows, row)
			}
			_ = writeCSV(csvPath, allRows)
			mu.Unlock()
		}
		for _, j := range jobs {
			wg.Add(1)
			go func(job *Job) {
				defer wg.Done()
				sem <- struct{}{}
				defer func() { <-sem }()
				fmt.Printf("[runner] START %s (%s gen=%d origin=%s)\n", job.ID, job.Family, job.Gen, job.Origin)
				oc := runTrial(job, *python, *modelDir, root, *workers, *llmPatience, *imagePatience,
					*minStepsLLM, *minStepsImage, *llmTimeout, *imageTimeout, *runnerPatience, *workerThreads)
				if oc.HasMetric {
					fmt.Printf("[runner] DONE  %s status=%s primary=%s %.5f exit=%d elapsed=%.1fs rss=%.0fMB\n",
						job.ID, oc.Status, oc.PrimaryName, oc.Primary, oc.ExitCode, oc.Elapsed, oc.RSSPeak)
				} else {
					fmt.Printf("[runner] DONE  %s status=%s exit=%d elapsed=%.1fs notes=%s\n",
						job.ID, oc.Status, oc.ExitCode, oc.Elapsed, oc.Notes)
				}
				record(job, oc)
			}(j)
		}
		wg.Wait()
	}

	// generation 0 + evolution plan
	evolveList := []int{}
	if *evolveRounds > 0 {
		maxGen := 0
		for _, r := range allRows {
			if g, e := strconv.Atoi(r["generation"]); e == nil && g > maxGen {
				maxGen = g
			}
		}
		for i := 0; i < *evolveRounds; i++ {
			evolveList = append(evolveList, maxGen+1+i)
		}
	} else {
		runGeneration(0, initial, "initial")
		for gen := 1; gen < *generations; gen++ {
			evolveList = append(evolveList, gen)
		}
	}
	// evolve
	for _, gen := range evolveList {
		if *dryRun {
			break
		}
		var next []map[string]interface{}
		for _, fam := range sortedFamilies(familiesInInit) {
			sp := spaces[fam]
			type cand struct {
				cfg map[string]interface{}
				val float64
				ok  bool
				id  string
			}
			var cands []cand
			for _, r := range allRows {
				if r["family"] != fam || r["origin"] == "baseline" {
					continue
				}
				if r["status"] != "completed" && r["status"] != "early_stopped" {
					continue
				}
				if *eliteDataMix != "" && r["data_mix"] != *eliteDataMix {
					continue
				}
				v, ok := rowPrimary(r)
				if !ok {
					continue
				}
				cfgPath := r["config_path"]
				m, ok2 := readJSONMap(cfgPath)
				if !ok2 {
					continue
				}
				cands = append(cands, cand{cfg: m, val: v, ok: true, id: r["trial_id"]})
			}
			if len(cands) == 0 {
				continue
			}
			higher := fam != "llm"
			if fam == "llm" {
				for _, r := range allRows {
					if r["family"] == fam && r["origin"] != "baseline" && (r["status"] == "completed" || r["status"] == "early_stopped") && (*eliteDataMix == "" || r["data_mix"] == *eliteDataMix) {
						if _, ok := rowPrimary(r); ok {
							higher = rowHigher(r)
							break
						}
					}
				}
			}
			sort.Slice(cands, func(i, j int) bool {
				return better(cands[i].val, cands[j].val, higher)
			})
			k := *elites
			if k > len(cands) {
				k = len(cands)
			}
			eliteCs := cands[:k]
			for c := 0; c < *popSize; c++ {
				var child map[string]interface{}
				origin := "mutate"
				var parents []string
				r := rng.Float64()
				if r < *crossoverProb && len(eliteCs) >= 2 {
					a := eliteCs[rng.Intn(len(eliteCs))]
					b := eliteCs[rng.Intn(len(eliteCs))]
					if a.id == b.id {
						b = eliteCs[(rng.Intn(len(eliteCs))+1)%len(eliteCs)]
					}
					child = crossoverConfig(a.cfg, b.cfg, sp, rng, fam)
					origin = "crossover"
					parents = []string{a.id, b.id}
				} else {
					a := eliteCs[rng.Intn(len(eliteCs))]
					child = mutateConfig(a.cfg, sp, rng, fam)
					parents = []string{a.id}
				}
				// clean provenance keys and assign id
				for _, kk := range []string{"trial_id", "generation", "origin", "parents", "out_dir", "model_dir"} {
					delete(child, kk)
				}
				child["family"] = fam
				child["generation"] = float64(gen)
				child["origin"] = origin
				child["parents"] = parents
				child["trial_id"] = newID(fam, gen, origin[:3])
				if dd, _ := child["data_dir"].(string); strings.Contains(dd, "data_raw_early") {
					child["data_mix"] = "base"
				} else if tp, _ := child["train_path"].(string); strings.Contains(tp, "data_raw_early") {
					child["data_mix"] = "base"
				}
				expandDerived(child, fam)
				next = append(next, child)
			}
		}
		if len(next) == 0 {
			fmt.Println("[runner] no candidates to evolve")
			break
		}
		// save gen configs
		gp := filepath.Join(*outDir, "configs", fmt.Sprintf("gen%d.jsonl", gen))
		var buf bytes.Buffer
		for _, c := range next {
			b, _ := json.Marshal(c)
			buf.Write(b)
			buf.WriteByte('\n')
		}
		_ = os.WriteFile(gp, buf.Bytes(), 0o644)
		runGeneration(gen, next, fmt.Sprintf("evolved -> %s", gp))
	}
	if *dryRun {
		return
	}
	_ = writeCSV(csvPath, allRows)

	// best configs per family
	best := map[string]map[string]interface{}{}
	famSet := map[string]bool{}
	for _, r := range allRows {
		if r["family"] != "" {
			famSet[r["family"]] = true
		}
	}
	for fam := range famSet {
		var bestRow map[string]string
		var bestVal float64
		filterMix := false
		if *bestDataMix != "" {
			for _, r := range allRows {
				if r["family"] == fam && r["origin"] != "baseline" && r["data_mix"] == *bestDataMix && (r["status"] == "completed" || r["status"] == "early_stopped") {
					filterMix = true
					break
				}
			}
		}
		for _, r := range allRows {
			if r["family"] != fam || r["origin"] == "baseline" {
				continue
			}
			if r["status"] != "completed" && r["status"] != "early_stopped" {
				continue
			}
			if filterMix && r["data_mix"] != *bestDataMix {
				continue
			}
			v, ok := rowPrimary(r)
			if !ok {
				continue
			}
			higher := rowHigher(r)
			if bestRow == nil || better(v, bestVal, higher) {
				bestRow = r
				bestVal = v
			}
		}
		if bestRow == nil {
			continue
		}
		cfg, _ := readJSONMap(bestRow["config_path"])
		var metrics map[string]interface{}
		if bestRow["metrics_json"] != "" {
			_ = json.Unmarshal([]byte(bestRow["metrics_json"]), &metrics)
		}
		updated := time.Now().UTC().Format(time.RFC3339)
		entry := map[string]interface{}{
			"family": fam, "trial_id": bestRow["trial_id"], "status": bestRow["status"],
			"primary_metric_name": bestRow["primary_metric_name"], "primary_metric": bestVal,
			"higher_is_better": rowHigher(bestRow), "best_step": bestRow["best_step"],
			"config_path": bestRow["config_path"], "ckpt_path": bestRow["ckpt_path"],
			"log_path": bestRow["log_path"], "trial_dir": bestRow["trial_dir"],
			"elapsed_s": bestRow["elapsed_s"], "config": cfg, "metrics": metrics, "updated_utc": updated,
		}
		best[fam] = entry
		b, _ := json.MarshalIndent(entry, "", "  ")
		_ = os.WriteFile(filepath.Join(*outDir, "best_"+fam+"_config.json"), b, 0o644)
	}
	allBest := map[string]interface{}{
		"updated_utc": time.Now().UTC().Format(time.RFC3339),
		"selection":   "completed or early_stopped trials only; baseline rows excluded; highest psnr (image) / highest declared primary_metric (llm r3: task_composite; carried r1/r2 rows: lowest best_val_loss)",
		"best":        best,
		"n_trials":    len(allRows),
	}
	b, _ := json.MarshalIndent(allBest, "", "  ")
	_ = os.WriteFile(filepath.Join(*outDir, "best_config.json"), b, 0o644)
	// summary JSON
	statuses := map[string]int{}
	famCounts := map[string]int{}
	for _, r := range allRows {
		statuses[r["status"]]++
		famCounts[r["family"]]++
	}
	sum := map[string]interface{}{
		"updated_utc": time.Now().UTC().Format(time.RFC3339), "n_trials": len(allRows),
		"status_counts": statuses, "family_counts": famCounts,
		"families_with_best": func() []string {
			var out []string
			for k := range best {
				out = append(out, k)
			}
			sort.Strings(out)
			return out
		}(),
	}
	sb, _ := json.MarshalIndent(sum, "", "  ")
	_ = os.WriteFile(filepath.Join(*outDir, "summary.json"), sb, 0o644)
	fmt.Printf("[runner] done: %d rows in %s; best families: %v\n", len(allRows), csvPath, sum["families_with_best"])
}

func sortedFamilies(m map[string]bool) []string {
	var out []string
	for k := range m {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}
