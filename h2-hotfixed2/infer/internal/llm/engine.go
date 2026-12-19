package llm

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"hydrogen_h2/runtime/internal/h2m"
)

type Stats struct {
	Median float64 `json:"median"`
	P95    float64 `json:"p95"`
	Mean   float64 `json:"mean"`
	Min    float64 `json:"min"`
	Max    float64 `json:"max"`
	N      int     `json:"n"`
}

func CalcStats(vals []float64) Stats {
	if len(vals) == 0 {
		return Stats{}
	}
	s := append([]float64{}, vals...)
	sort.Float64s(s)
	pct := func(p float64) float64 {
		idx := int(math.Ceil(p/100.0*float64(len(s)))) - 1
		if idx < 0 {
			idx = 0
		}
		if idx >= len(s) {
			idx = len(s) - 1
		}
		return s[idx]
	}
	sum := 0.0
	for _, v := range s {
		sum += v
	}
	return Stats{Median: pct(50), P95: pct(95), Mean: sum / float64(len(s)), Min: s[0], Max: s[len(s)-1], N: len(s)}
}

// Linear is a row-major weight matrix; y = W x.
type Linear struct {
	w          []float32
	out, in    int
	transposed bool // false: stored [out][in]; true: stored [in][out]
	name       string
}

func newLinear(t *h2m.Tensor, out, in int, name string) (*Linear, error) {
	if t == nil {
		return nil, fmt.Errorf("missing tensor %s", name)
	}
	transposed := false
	if len(t.Shape) == 2 {
		switch {
		case t.Shape[0] == out && t.Shape[1] == in:
			transposed = false
		case t.Shape[0] == in && t.Shape[1] == out:
			transposed = true
		default:
			return nil, fmt.Errorf("tensor %s shape %v incompatible with [out=%d,in=%d]", t.Name, t.Shape, out, in)
		}
	} else if out == in && int(t.Numel) == out*in {
		transposed = false
	} else {
		return nil, fmt.Errorf("tensor %s shape %v not 2D for [out=%d,in=%d]", t.Name, t.Shape, out, in)
	}
	if int(t.Numel) != out*in {
		return nil, fmt.Errorf("tensor %s numel %d != %d*%d", t.Name, t.Numel, out, in)
	}
	return &Linear{w: t.Data, out: out, in: in, transposed: transposed, name: name}, nil
}

func dot(a, b []float32) float32 {
	var s float32
	n := len(a)
	if len(b) < n {
		n = len(b)
	}
	i := 0
	for ; i+3 < n; i += 4 {
		s += a[i]*b[i] + a[i+1]*b[i+1] + a[i+2]*b[i+2] + a[i+3]*b[i+3]
	}
	for ; i < n; i++ {
		s += a[i] * b[i]
	}
	return s
}

// MatVec computes y = W x. Parallel over output rows when large; each y[o] is computed in a
// fixed sequential order so the result is deterministic regardless of thread count.
func (l *Linear) MatVec(x, y []float32, threads int) {
	if threads < 1 {
		threads = 1
	}
	out, in := l.out, l.in
	w := l.w
	if !l.transposed {
		work := func(lo, hi int) {
			for o := lo; o < hi; o++ {
				y[o] = dot(w[o*in:(o+1)*in], x)
			}
		}
		if threads == 1 || out*in < 131072 {
			work(0, out)
			return
		}
		nw := threads
		if nw > out {
			nw = out
		}
		var wg sync.WaitGroup
		chunk := (out + nw - 1) / nw
		for k := 0; k < nw; k++ {
			lo := k * chunk
			hi := lo + chunk
			if hi > out {
				hi = out
			}
			if lo >= hi {
				break
			}
			wg.Add(1)
			go func(lo, hi int) {
				defer wg.Done()
				work(lo, hi)
			}(lo, hi)
		}
		wg.Wait()
		return
	}
	// transposed: w[i*out+o]
	work := func(lo, hi int) {
		for o := lo; o < hi; o++ {
			var s float32
			for i := 0; i < in; i++ {
				s += w[i*out+o] * x[i]
			}
			y[o] = s
		}
	}
	if threads == 1 || out*in < 131072 {
		work(0, out)
		return
	}
	nw := threads
	if nw > out {
		nw = out
	}
	var wg sync.WaitGroup
	chunk := (out + nw - 1) / nw
	for k := 0; k < nw; k++ {
		lo := k * chunk
		hi := lo + chunk
		if hi > out {
			hi = out
		}
		if lo >= hi {
			break
		}
		wg.Add(1)
		go func(lo, hi int) {
			defer wg.Done()
			work(lo, hi)
		}(lo, hi)
	}
	wg.Wait()
}

type Layer struct {
	attnNorm, ffnNorm []float32
	wq, wk, wv, wo    *Linear
	wg, wu, wd        *Linear
}

// Refiner is the H2 hypercube refiner applied to the final normed hidden state
// (causal, per-position; exact semantics matched to llm_from_scratch/infer_ref.py).
type Refiner struct {
	Nodes, Dim, Steps           int
	Routing                     string // "content" | "random"
	Tau                         float64
	Alpha                       float32
	NodeInit                    []float32 // [N*Dim]
	WV, WR, WA, WG, WM, WUp, WO *Linear
	RandRoute                   []float32 // [maxSeq*N]
	Nbrs                        [][]int
}

type Engine struct {
	M            *h2m.Model
	Cfg          h2m.Config
	Tok          *Tokenizer
	Layers       []Layer
	TokEmb       []float32
	Norm         []float32
	LMHead       *Linear
	Threads      int
	HasRefiner   bool
	RefinerNames []string
	Ref          *Refiner
	// dims
	DModel, NLayers, NHeads, NKVHeads, HeadDim, FFNDim, VocabSize int
	QDim, KVDim                                                   int
	Eps, Theta                                                    float64
	RopeStyle                                                     string
	invFreq                                                       []float64
}

func getTensor(m *h2m.Model, names ...string) *h2m.Tensor {
	for _, n := range names {
		if t, ok := m.Tensors[n]; ok {
			return t
		}
	}
	return nil
}

func layerTensor(m *h2m.Model, i int, names ...string) *h2m.Tensor {
	for _, n := range names {
		for _, pat := range []string{"layers.%d." + n, "model.layers.%d." + n, "layers.%d." + n + ".weight", "model.layers.%d." + n + ".weight"} {
			if t, ok := m.Tensors[fmt.Sprintf(pat, i)]; ok {
				return t
			}
		}
	}
	return nil
}

// New builds an inference engine from a loaded .h2m model.
func New(m *h2m.Model, threads int) (*Engine, error) {
	if threads <= 0 {
		threads = runtime.GOMAXPROCS(0)
	}
	cfg := m.Config
	tok, err := NewTokenizer(cfg, m.Manifest.Tokenizer)
	if err != nil {
		return nil, err
	}
	e := &Engine{M: m, Cfg: cfg, Tok: tok, Threads: threads,
		DModel: cfg.DModel, NLayers: cfg.NLayers, NHeads: cfg.NHeads, NKVHeads: cfg.NKVHeads,
		HeadDim: cfg.HeadDim, FFNDim: cfg.FFNDim, VocabSize: cfg.VocabSize,
		Eps: cfg.NormEps, Theta: cfg.RopeTheta, RopeStyle: cfg.RopeStyle}
	e.QDim = e.NHeads * e.HeadDim
	e.KVDim = e.NKVHeads * e.HeadDim
	if e.QDim != e.DModel {
		return nil, fmt.Errorf("n_heads*head_dim (%d) != d_model (%d)", e.QDim, e.DModel)
	}
	if e.NHeads%e.NKVHeads != 0 {
		return nil, fmt.Errorf("n_heads %d not divisible by n_kv_heads %d", e.NHeads, e.NKVHeads)
	}
	if e.HeadDim%2 != 0 {
		return nil, fmt.Errorf("head_dim %d must be even for RoPE", e.HeadDim)
	}
	half := e.HeadDim / 2
	e.invFreq = make([]float64, half)
	for i := 0; i < half; i++ {
		e.invFreq[i] = 1.0 / math.Pow(e.Theta, float64(2*i)/float64(e.HeadDim))
	}
	te := getTensor(m, "tok_emb", "embed_tokens", "wte", "tok_embeddings", "model.embed_tokens.weight", "model.tok_emb")
	if te == nil {
		return nil, fmt.Errorf("missing token embedding tensor (tok_emb)")
	}
	if int(te.Numel) != e.VocabSize*e.DModel {
		if len(te.Shape) == 2 && te.Shape[0] == e.DModel && te.Shape[1] == e.VocabSize {
			// transpose into [V][d]
			tr := make([]float32, te.Numel)
			for v := 0; v < e.VocabSize; v++ {
				for d := 0; d < e.DModel; d++ {
					tr[v*e.DModel+d] = te.Data[d*e.VocabSize+v]
				}
			}
			te = &h2m.Tensor{Name: te.Name, Shape: []int{e.VocabSize, e.DModel}, Data: tr, Numel: te.Numel}
		} else {
			return nil, fmt.Errorf("tok_emb numel %d != vocab*d_model %d", te.Numel, e.VocabSize*e.DModel)
		}
	}
	e.TokEmb = te.Data
	nt := getTensor(m, "norm", "final_norm", "ln_f", "model.norm.weight", "model.norm")
	if nt == nil {
		return nil, fmt.Errorf("missing final norm tensor")
	}
	if int(nt.Numel) != e.DModel {
		return nil, fmt.Errorf("final norm numel %d != d_model %d", nt.Numel, e.DModel)
	}
	e.Norm = nt.Data
	// lm_head: absent when tied
	if !cfg.TieEmbeddings {
		lh := getTensor(m, "lm_head", "output", "model.lm_head.weight")
		if lh == nil {
			return nil, fmt.Errorf("tie_embeddings=false but lm_head tensor missing")
		}
		if len(lh.Shape) == 2 && lh.Shape[0] == e.VocabSize && lh.Shape[1] == e.DModel {
			e.LMHead = &Linear{w: lh.Data, out: e.VocabSize, in: e.DModel, name: "lm_head"}
		} else if len(lh.Shape) == 2 && lh.Shape[0] == e.DModel && lh.Shape[1] == e.VocabSize {
			e.LMHead = &Linear{w: lh.Data, out: e.VocabSize, in: e.DModel, transposed: true, name: "lm_head"}
		} else {
			return nil, fmt.Errorf("lm_head shape %v incompatible [V=%d,d=%d]", lh.Shape, e.VocabSize, e.DModel)
		}
	} else if getTensor(m, "lm_head", "output", "model.lm_head.weight") != nil {
		// tied config but explicit lm_head present: honor config (tie) unless shape differs? Use tied.
	}
	// layers
	for i := 0; i < e.NLayers; i++ {
		an := layerTensor(m, i, "attn_norm", "norm1", "input_layernorm", "attention_norm")
		fn := layerTensor(m, i, "ffn_norm", "norm2", "post_attention_layernorm", "ffn_norm")
		if an == nil || fn == nil {
			return nil, fmt.Errorf("layer %d: missing norm tensor (attn_norm=%v ffn_norm=%v)", i, an != nil, fn != nil)
		}
		if int(an.Numel) != e.DModel || int(fn.Numel) != e.DModel {
			return nil, fmt.Errorf("layer %d: norm numel mismatch", i)
		}
		wq, err := newLinear(layerTensor(m, i, "wq", "q_proj", "self_attn.q_proj"), e.QDim, e.DModel, fmt.Sprintf("layers.%d.wq", i))
		if err != nil {
			return nil, err
		}
		wk, err := newLinear(layerTensor(m, i, "wk", "k_proj", "self_attn.k_proj"), e.KVDim, e.DModel, fmt.Sprintf("layers.%d.wk", i))
		if err != nil {
			return nil, err
		}
		wv, err := newLinear(layerTensor(m, i, "wv", "v_proj", "self_attn.v_proj"), e.KVDim, e.DModel, fmt.Sprintf("layers.%d.wv", i))
		if err != nil {
			return nil, err
		}
		wo, err := newLinear(layerTensor(m, i, "wo", "o_proj", "self_attn.o_proj"), e.DModel, e.QDim, fmt.Sprintf("layers.%d.wo", i))
		if err != nil {
			return nil, err
		}
		wg, err := newLinear(layerTensor(m, i, "w_gate", "gate_proj", "mlp.gate_proj"), e.FFNDim, e.DModel, fmt.Sprintf("layers.%d.w_gate", i))
		if err != nil {
			return nil, err
		}
		wu, err := newLinear(layerTensor(m, i, "w_up", "up_proj", "mlp.up_proj"), e.FFNDim, e.DModel, fmt.Sprintf("layers.%d.w_up", i))
		if err != nil {
			return nil, err
		}
		wd, err := newLinear(layerTensor(m, i, "w_down", "down_proj", "mlp.down_proj"), e.DModel, e.FFNDim, fmt.Sprintf("layers.%d.w_down", i))
		if err != nil {
			return nil, err
		}
		e.Layers = append(e.Layers, Layer{attnNorm: an.Data, ffnNorm: fn.Data, wq: wq, wk: wk, wv: wv, wo: wo, wg: wg, wu: wu, wd: wd})
	}
	// refiner tensors (hypercube variants): implement causal hypercube refiner when present.
	for _, n := range m.Order {
		if strings.HasPrefix(n, "refiner.") || strings.HasPrefix(n, "model.refiner.") {
			e.HasRefiner = true
			e.RefinerNames = append(e.RefinerNames, n)
		}
	}
	if e.HasRefiner {
		ref, err := buildRefiner(e)
		if err != nil {
			return nil, fmt.Errorf("refiner: %w", err)
		}
		e.Ref = ref
	}
	return e, nil
}

func buildRefiner(e *Engine) (*Refiner, error) {
	cfg := e.Cfg
	n := cfg.RefinerNodes
	if n <= 0 {
		n = 8
	}
	dim := cfg.RefinerDim
	if dim <= 0 {
		dim = 64
	}
	steps := cfg.RefinerSteps
	routing := cfg.RefinerRouting
	if routing == "" {
		routing = "content"
	}
	tau := cfg.RefinerTau
	if tau <= 0 {
		tau = 1.0
	}
	if n&(n-1) != 0 {
		return nil, fmt.Errorf("refiner_nodes %d must be a power of two", n)
	}
	r := &Refiner{Nodes: n, Dim: dim, Steps: steps, Routing: routing, Tau: tau}
	ni := getTensor(e.M, "refiner.node_init", "model.refiner.node_init")
	if ni == nil || len(ni.Data) != n*dim {
		return nil, fmt.Errorf("refiner.node_init missing or numel != %d*%d", n, dim)
	}
	r.NodeInit = ni.Data
	var err error
	if r.WV, err = newLinear(getTensor(e.M, "refiner.w_v", "model.refiner.w_v"), dim, e.DModel, "refiner.w_v"); err != nil {
		return nil, err
	}
	if r.WR, err = newLinear(getTensor(e.M, "refiner.w_r", "model.refiner.w_r"), n, e.DModel, "refiner.w_r"); err != nil {
		return nil, err
	}
	if r.WA, err = newLinear(getTensor(e.M, "refiner.w_a", "model.refiner.w_a"), dim, dim, "refiner.w_a"); err != nil {
		return nil, err
	}
	if r.WG, err = newLinear(getTensor(e.M, "refiner.w_g", "model.refiner.w_g"), dim, dim, "refiner.w_g"); err != nil {
		return nil, err
	}
	if r.WM, err = newLinear(getTensor(e.M, "refiner.w_m", "model.refiner.w_m"), dim, dim, "refiner.w_m"); err != nil {
		return nil, err
	}
	if r.WUp, err = newLinear(getTensor(e.M, "refiner.w_up", "model.refiner.w_up"), dim, dim, "refiner.w_up"); err != nil {
		return nil, err
	}
	if r.WO, err = newLinear(getTensor(e.M, "refiner.w_o", "model.refiner.w_o"), e.DModel, dim, "refiner.w_o"); err != nil {
		return nil, err
	}
	al := getTensor(e.M, "refiner.alpha", "model.refiner.alpha")
	if al == nil || len(al.Data) == 0 {
		return nil, fmt.Errorf("refiner.alpha missing")
	}
	r.Alpha = al.Data[0]
	if routing == "random" {
		rr := getTensor(e.M, "refiner.rand_route", "model.refiner.rand_route")
		if rr == nil {
			return nil, fmt.Errorf("refiner.rand_route missing for random routing")
		}
		if int(rr.Numel) < e.Cfg.MaxSeq*n {
			return nil, fmt.Errorf("refiner.rand_route numel %d < max_seq*nodes (%d)", rr.Numel, e.Cfg.MaxSeq*n)
		}
		r.RandRoute = rr.Data
	}
	k := 0
	for (1 << k) < n {
		k++
	}
	r.Nbrs = make([][]int, n)
	for i := 0; i < n; i++ {
		row := make([]int, k)
		for b := 0; b < k; b++ {
			row[b] = i ^ (1 << b)
		}
		r.Nbrs[i] = row
	}
	return r, nil
}

// applyRefiner updates the final normed hidden state h in place at logical position pos.
func (e *Engine) applyRefiner(s *Session, h []float32, pos int) {
	R := e.Ref
	N, Dim := R.Nodes, R.Dim
	p := s.rP
	vv := s.rVV
	agg := s.rAgg
	ss := s.rS
	mm := s.rM
	gg := s.rG
	corr := s.rCorr
	delta := s.rDelta
	tg := s.rTg
	tm := s.rTm
	tu := s.rTu
	if R.Routing == "random" {
		base := pos * N
		for i := 0; i < N; i++ {
			p[i] = R.RandRoute[base+i]
		}
	} else {
		R.WR.MatVec(h, p, e.Threads)
		maxv := p[0]
		for i := 1; i < N; i++ {
			if p[i] > maxv {
				maxv = p[i]
			}
		}
		var sum float32
		for i := 0; i < N; i++ {
			p[i] = float32(math.Exp(float64((p[i] - maxv) / float32(R.Tau))))
			sum += p[i]
		}
		inv := float32(1) / sum
		for i := 0; i < N; i++ {
			p[i] *= inv
		}
	}
	R.WV.MatVec(h, vv, e.Threads)
	for i := 0; i < N; i++ {
		s.rCumP[i] += p[i]
		pi := p[i]
		base := i * Dim
		for d := 0; d < Dim; d++ {
			s.rCumPV[base+d] += pi * vv[d]
		}
	}
	for i := 0; i < N; i++ {
		cp := s.rCumP[i]
		if cp < 1e-6 {
			cp = 1e-6
		}
		inv := float32(1) / cp
		base := i * Dim
		for d := 0; d < Dim; d++ {
			agg[base+d] = s.rCumPV[base+d] * inv
		}
	}
	// s = node_init + agg @ w_a^T (per node)
	for i := 0; i < N; i++ {
		base := i * Dim
		copy(ss[base:base+Dim], R.NodeInit[base:base+Dim])
		R.WA.MatVec(agg[base:base+Dim], tg, e.Threads)
		for d := 0; d < Dim; d++ {
			ss[base+d] += tg[d]
		}
	}
	for step := 0; step < R.Steps; step++ {
		for i := 0; i < N; i++ {
			base := i * Dim
			for d := 0; d < Dim; d++ {
				mm[base+d] = 0
			}
			for _, nb := range R.Nbrs[i] {
				nbBase := nb * Dim
				for d := 0; d < Dim; d++ {
					mm[base+d] += ss[nbBase+d]
				}
			}
			kn := float32(len(R.Nbrs[i]))
			for d := 0; d < Dim; d++ {
				mm[base+d] /= kn
			}
		}
		for i := 0; i < N; i++ {
			base := i * Dim
			R.WG.MatVec(ss[base:base+Dim], tg, e.Threads)
			R.WM.MatVec(mm[base:base+Dim], tm, e.Threads)
			for d := 0; d < Dim; d++ {
				gg[base+d] = silu(tg[d] + tm[d])
			}
		}
		for i := 0; i < N; i++ {
			base := i * Dim
			R.WUp.MatVec(gg[base:base+Dim], tu, e.Threads)
			for d := 0; d < Dim; d++ {
				ss[base+d] += tu[d]
			}
		}
	}
	for d := 0; d < Dim; d++ {
		corr[d] = 0
	}
	for i := 0; i < N; i++ {
		base := i * Dim
		pi := p[i]
		for d := 0; d < Dim; d++ {
			corr[d] += pi * ss[base+d]
		}
	}
	R.WO.MatVec(corr, delta, e.Threads)
	alpha := R.Alpha
	for d := 0; d < e.DModel; d++ {
		h[d] += alpha * delta[d]
	}
}

func rmsnorm(x, w, out []float32, eps float64) {
	n := len(x)
	var ss float64
	for i := 0; i < n; i++ {
		ss += float64(x[i]) * float64(x[i])
	}
	scale := float32(1.0 / math.Sqrt(ss/float64(n)+eps))
	for i := 0; i < n; i++ {
		out[i] = w[i] * x[i] * scale
	}
}

func silu(x float32) float32 {
	return x / (1.0 + float32(math.Exp(float64(-x))))
}

func (e *Engine) rope(v []float32, nHeads, pos int) {
	half := e.HeadDim / 2
	hd := e.HeadDim
	for h := 0; h < nHeads; h++ {
		base := h * hd
		if e.RopeStyle == "interleaved" {
			for i := 0; i < half; i++ {
				ang := float64(pos) * e.invFreq[i]
				c := float32(math.Cos(ang))
				s := float32(math.Sin(ang))
				x0 := v[base+2*i]
				x1 := v[base+2*i+1]
				v[base+2*i] = x0*c - x1*s
				v[base+2*i+1] = x0*s + x1*c
			}
		} else {
			for i := 0; i < half; i++ {
				ang := float64(pos) * e.invFreq[i]
				c := float32(math.Cos(ang))
				s := float32(math.Sin(ang))
				x1 := v[base+i]
				x2 := v[base+i+half]
				v[base+i] = x1*c - x2*s
				v[base+i+half] = x2*c + x1*s
			}
		}
	}
}

// Session holds KV cache and scratch buffers for incremental decoding.
type Session struct {
	E       *Engine
	MaxSeq  int
	Pos     int
	kCache  [][]float32
	vCache  [][]float32
	x, h    []float32
	q, k, v []float32
	attnOut []float32
	tmp     []float32
	gate    []float32
	up      []float32
	act     []float32
	scores  []float32
	logits  []float32
	// refiner scratch (allocated when e.Ref != nil)
	rCumP, rCumPV, rP, rVV, rAgg, rS, rM, rG, rCorr, rDelta, rTg, rTm, rTu []float32
}

func (e *Engine) NewSession(maxSeq int) *Session {
	if maxSeq <= 0 || maxSeq > e.Cfg.MaxSeq {
		maxSeq = e.Cfg.MaxSeq
	}
	s := &Session{E: e, MaxSeq: maxSeq}
	s.kCache = make([][]float32, e.NLayers)
	s.vCache = make([][]float32, e.NLayers)
	for l := 0; l < e.NLayers; l++ {
		s.kCache[l] = make([]float32, maxSeq*e.KVDim)
		s.vCache[l] = make([]float32, maxSeq*e.KVDim)
	}
	s.x = make([]float32, e.DModel)
	s.h = make([]float32, e.DModel)
	s.q = make([]float32, e.QDim)
	s.k = make([]float32, e.KVDim)
	s.v = make([]float32, e.KVDim)
	s.attnOut = make([]float32, e.QDim)
	s.tmp = make([]float32, e.DModel)
	s.gate = make([]float32, e.FFNDim)
	s.up = make([]float32, e.FFNDim)
	s.act = make([]float32, e.FFNDim)
	s.scores = make([]float32, maxSeq)
	s.logits = make([]float32, e.VocabSize)
	if e.Ref != nil {
		N, Dim := e.Ref.Nodes, e.Ref.Dim
		s.rCumP = make([]float32, N)
		s.rCumPV = make([]float32, N*Dim)
		s.rP = make([]float32, N)
		s.rVV = make([]float32, Dim)
		s.rAgg = make([]float32, N*Dim)
		s.rS = make([]float32, N*Dim)
		s.rM = make([]float32, N*Dim)
		s.rG = make([]float32, N*Dim)
		s.rCorr = make([]float32, Dim)
		s.rDelta = make([]float32, e.DModel)
		s.rTg = make([]float32, Dim)
		s.rTm = make([]float32, Dim)
		s.rTu = make([]float32, Dim)
	}
	return s
}

// Forward processes one token at position s.Pos and returns the next-token logits (reused buffer).
func (s *Session) Forward(tok int) ([]float32, error) {
	e := s.E
	if s.Pos >= s.MaxSeq {
		return nil, fmt.Errorf("sequence length exceeded max_seq=%d", s.MaxSeq)
	}
	if tok < 0 || tok >= e.VocabSize {
		return nil, fmt.Errorf("token id %d out of range [0,%d)", tok, e.VocabSize)
	}
	pos := s.Pos
	copy(s.x, e.TokEmb[tok*e.DModel:(tok+1)*e.DModel])
	scale := float32(1.0 / math.Sqrt(float64(e.HeadDim)))
	group := e.NHeads / e.NKVHeads
	for l := 0; l < e.NLayers; l++ {
		L := &e.Layers[l]
		rmsnorm(s.x, L.attnNorm, s.h, e.Eps)
		L.wq.MatVec(s.h, s.q, e.Threads)
		L.wk.MatVec(s.h, s.k, e.Threads)
		L.wv.MatVec(s.h, s.v, e.Threads)
		e.rope(s.q, e.NHeads, pos)
		e.rope(s.k, e.NKVHeads, pos)
		copy(s.kCache[l][pos*e.KVDim:(pos+1)*e.KVDim], s.k)
		copy(s.vCache[l][pos*e.KVDim:(pos+1)*e.KVDim], s.v)
		// attention (causal, positions 0..pos)
		for hh := 0; hh < e.NHeads; hh++ {
			kvh := hh / group
			qoff := hh * e.HeadDim
			qh := s.q[qoff : qoff+e.HeadDim]
			scores := s.scores[:pos+1]
			maxS := float32(math.Inf(-1))
			for p := 0; p <= pos; p++ {
				kp := s.kCache[l][p*e.KVDim+kvh*e.HeadDim : p*e.KVDim+(kvh+1)*e.HeadDim]
				sc := dot(qh, kp) * scale
				scores[p] = sc
				if sc > maxS {
					maxS = sc
				}
			}
			var sum float32
			for p := 0; p <= pos; p++ {
				w := float32(math.Exp(float64(scores[p] - maxS)))
				scores[p] = w
				sum += w
			}
			inv := float32(1.0) / sum
			outH := s.attnOut[qoff : qoff+e.HeadDim]
			for d := 0; d < e.HeadDim; d++ {
				outH[d] = 0
			}
			for p := 0; p <= pos; p++ {
				a := scores[p] * inv
				vp := s.vCache[l][p*e.KVDim+kvh*e.HeadDim : p*e.KVDim+(kvh+1)*e.HeadDim]
				for d := 0; d < e.HeadDim; d++ {
					outH[d] += a * vp[d]
				}
			}
		}
		L.wo.MatVec(s.attnOut, s.tmp, e.Threads)
		for i := 0; i < e.DModel; i++ {
			s.x[i] += s.tmp[i]
		}
		// ffn
		rmsnorm(s.x, L.ffnNorm, s.h, e.Eps)
		L.wg.MatVec(s.h, s.gate, e.Threads)
		L.wu.MatVec(s.h, s.up, e.Threads)
		for i := 0; i < e.FFNDim; i++ {
			s.act[i] = silu(s.gate[i]) * s.up[i]
		}
		L.wd.MatVec(s.act, s.tmp, e.Threads)
		for i := 0; i < e.DModel; i++ {
			s.x[i] += s.tmp[i]
		}
	}
	s.Pos++
	// final norm
	rmsnorm(s.x, e.Norm, s.h, e.Eps)
	if e.Ref != nil {
		e.applyRefiner(s, s.h, pos)
	}
	// logits
	if e.LMHead != nil {
		e.LMHead.MatVec(s.h, s.logits, e.Threads)
	} else {
		e.tiedLogits(s.h, s.logits)
	}
	return s.logits, nil
}

func (e *Engine) tiedLogits(h, logits []float32) {
	V, D := e.VocabSize, e.DModel
	work := func(lo, hi int) {
		for v := lo; v < hi; v++ {
			logits[v] = dot(e.TokEmb[v*D:(v+1)*D], h)
		}
	}
	if e.Threads <= 1 || V*D < 131072 {
		work(0, V)
		return
	}
	nw := e.Threads
	if nw > V {
		nw = V
	}
	var wg sync.WaitGroup
	chunk := (V + nw - 1) / nw
	for k := 0; k < nw; k++ {
		lo := k * chunk
		hi := lo + chunk
		if hi > V {
			hi = V
		}
		if lo >= hi {
			break
		}
		wg.Add(1)
		go func(lo, hi int) { defer wg.Done(); work(lo, hi) }(lo, hi)
	}
	wg.Wait()
}

// RNG: SplitMix64 for reproducible sampling.
type rng struct{ s uint64 }

func (r *rng) next() uint64 {
	r.s += 0x9e3779b97f4a7c15
	z := r.s
	z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9
	z = (z ^ (z >> 27)) * 0x94d049bb133111eb
	return z ^ (z >> 31)
}

func (r *rng) float64() float64 {
	return float64(r.next()>>11) / float64(uint64(1)<<53)
}

type GenOptions struct {
	MaxNew        int
	Temperature   float64
	TopK          int
	Seed          uint64
	StopOnEOS     bool
	CollectLogits bool
	AllLogits     bool
	ForcedTokens  []int // optional: force exact token sequence (for step-logit parity)
	// Deterministic generation controls (mirror llm_train/infer_ref.py / infer_rag.py):
	RepetitionPenalty float64  // 1.0 = off; applied to generated-so-far tokens only, before top-k/argmax
	NoRepeatNgram     int      // 0 = off; N bans tokens completing any N-gram already generated
	StopStrings       []string // default empty; checked on decoded generated text after appending a token
}

type GenResult struct {
	PromptIDs      []int       `json:"prompt_token_ids"`
	PromptTokenTxt []string    `json:"prompt_token_texts,omitempty"`
	GenIDs         []int       `json:"tokens"`
	GenTokenTxt    []string    `json:"token_texts,omitempty"`
	Text           string      `json:"text"`
	FinishReason   string      `json:"finish_reason"`
	StopHit        string      `json:"stop_string_hit,omitempty"`
	MsPrefill      float64     `json:"ms_prefill"`
	MsDecode       float64     `json:"ms_decode"`
	MsTotal        float64     `json:"ms_total"`
	LogitsLast     []float32   `json:"logits_last,omitempty"`
	Top5           []TopLogit  `json:"logits_last_top5,omitempty"`
	PromptLogits   [][]float32 `json:"prompt_logits,omitempty"`
	StepLogits     [][]float32 `json:"step_logits,omitempty"`
}

type TopLogit struct {
	ID    int     `json:"id"`
	Logit float32 `json:"logit"`
}

func TopKLogits(logits []float32, k int) []TopLogit {
	idx := make([]int, len(logits))
	for i := range idx {
		idx[i] = i
	}
	sort.Slice(idx, func(a, b int) bool {
		if logits[idx[a]] != logits[idx[b]] {
			return logits[idx[a]] > logits[idx[b]]
		}
		return idx[a] < idx[b]
	})
	if k > len(idx) {
		k = len(idx)
	}
	out := make([]TopLogit, k)
	for i := 0; i < k; i++ {
		out[i] = TopLogit{ID: idx[i], Logit: logits[idx[i]]}
	}
	return out
}

func argmax(logits []float32) int {
	best := 0
	bv := logits[0]
	for i := 1; i < len(logits); i++ {
		if logits[i] > bv {
			bv = logits[i]
			best = i
		}
	}
	return best
}

// Choose samples the next token from logits. Deterministic for temperature<=0 / topK==1.
func Choose(logits []float32, temperature float64, topK int, r *rng) int {
	if temperature <= 0 || topK == 1 {
		return argmax(logits)
	}
	n := len(logits)
	scaled := make([]float64, n)
	maxV := math.Inf(-1)
	for i, v := range logits {
		s := float64(v) / temperature
		scaled[i] = s
		if s > maxV {
			maxV = s
		}
	}
	// top-k indices
	order := make([]int, n)
	for i := range order {
		order[i] = i
	}
	if topK > 0 && topK < n {
		sort.Slice(order, func(a, b int) bool {
			if scaled[order[a]] != scaled[order[b]] {
				return scaled[order[a]] > scaled[order[b]]
			}
			return order[a] < order[b]
		})
		order = order[:topK]
	}
	var sum float64
	probs := make([]float64, len(order))
	for i, id := range order {
		p := math.Exp(scaled[id] - maxV)
		probs[i] = p
		sum += p
	}
	u := r.float64() * sum
	acc := 0.0
	for i, p := range probs {
		acc += p
		if u < acc {
			return order[i]
		}
	}
	return order[len(order)-1]
}

// applyRepetitionPenalty: for unique generated token ids so far, logit = logit/r if logit>0 else logit*r.
func applyRepetitionPenalty(logits []float32, gen []int, r float64) {
	seen := make(map[int]struct{}, len(gen))
	rf := float32(r)
	for _, id := range gen {
		if _, ok := seen[id]; ok {
			continue
		}
		seen[id] = struct{}{}
		if id < 0 || id >= len(logits) {
			continue
		}
		v := logits[id]
		if v > 0 {
			logits[id] = v / rf
		} else {
			logits[id] = v * rf
		}
	}
}

// applyNoRepeatNgram: generated tokens only; ban any token that would complete an N-gram already generated.
func applyNoRepeatNgram(logits []float32, gen []int, n int) {
	if n <= 0 {
		return
	}
	L := len(gen)
	neg := float32(math.Inf(-1))
	if n == 1 {
		for _, id := range gen {
			if id >= 0 && id < len(logits) {
				logits[id] = neg
			}
		}
		return
	}
	if L < n-1 {
		return
	}
	prefix := gen[L-(n-1):]
	for j := 0; j+n <= L; j++ {
		match := true
		for k := 0; k < n-1; k++ {
			if gen[j+k] != prefix[k] {
				match = false
				break
			}
		}
		if match {
			b := gen[j+n-1]
			if b >= 0 && b < len(logits) {
				logits[b] = neg
			}
		}
	}
}

func stopStringHit(text string, stops []string) string {
	for _, s := range stops {
		if s != "" && strings.Contains(text, s) {
			return s
		}
	}
	return ""
}

func copyF32(a []float32) []float32 {
	b := make([]float32, len(a))
	copy(b, a)
	return b
}

// Generate runs prefill + autoregressive decode.
func (e *Engine) Generate(prompt string, opt GenOptions) (*GenResult, error) {
	if opt.MaxNew <= 0 {
		opt.MaxNew = 256
	}
	promptIDs := make([]int, 0, 64)
	if e.Tok.AddBOS {
		promptIDs = append(promptIDs, e.Tok.BosID)
	}
	promptIDs = append(promptIDs, e.Tok.Encode(prompt)...)
	// Truncation policy (SPEC §7): prompt ids = [BOS]+encode(prompt); if len > max_seq-128, keep
	// [BOS] + last (max_seq-128-1) tokens (drop the head). Generation steps are then capped at
	// min(max_new, max_seq - len(prompt_ids)).
	if budget := e.Cfg.MaxSeq - 128; budget > 0 && len(promptIDs) > budget {
		keep := budget - 1
		if keep < 1 {
			keep = 1
		}
		if keep > len(promptIDs) {
			keep = len(promptIDs)
		}
		tail := append([]int{}, promptIDs[len(promptIDs)-keep:]...)
		np := make([]int, 0, keep+1)
		if e.Tok.AddBOS {
			np = append(np, e.Tok.BosID)
		}
		np = append(np, tail...)
		promptIDs = np
	}
	if len(promptIDs) > e.Cfg.MaxSeq {
		return nil, fmt.Errorf("prompt too long: %d tokens > max_seq %d", len(promptIDs), e.Cfg.MaxSeq)
	}
	maxNew := opt.MaxNew
	if len(promptIDs)+maxNew > e.Cfg.MaxSeq {
		maxNew = e.Cfg.MaxSeq - len(promptIDs)
	}
	if maxNew < 0 {
		maxNew = 0
	}
	sess := e.NewSession(e.Cfg.MaxSeq)
	res := &GenResult{PromptIDs: promptIDs, PromptTokenTxt: make([]string, len(promptIDs))}
	for i, id := range promptIDs {
		res.PromptTokenTxt[i] = e.Tok.Decode([]int{id})
	}
	t0 := time.Now()
	var logits []float32
	if opt.AllLogits {
		res.PromptLogits = make([][]float32, 0, len(promptIDs))
	}
	for _, id := range promptIDs {
		lg, err := sess.Forward(id)
		if err != nil {
			return nil, err
		}
		if !opt.AllLogits {
			logits = lg
		} else {
			res.PromptLogits = append(res.PromptLogits, copyF32(lg))
			logits = lg
		}
	}
	tPrefill := time.Since(t0)
	res.MsPrefill = float64(tPrefill.Microseconds()) / 1000.0
	if logits == nil {
		return nil, fmt.Errorf("empty prompt (no tokens)")
	}
	if opt.CollectLogits || opt.AllLogits {
		res.LogitsLast = copyF32(logits)
		res.Top5 = TopKLogits(logits, 5)
	}
	var rr rng
	rr.s = opt.Seed
	tDecode0 := time.Now()
	gen := make([]int, 0, maxNew)
	decodeSteps := 0
	if opt.CollectLogits || opt.AllLogits {
		res.StepLogits = make([][]float32, 0, maxNew)
	}
	finish := "max_new"
	work := make([]float32, len(logits))
	for len(gen) < maxNew {
		var tok int
		forced := len(opt.ForcedTokens) > len(gen)
		if forced {
			tok = opt.ForcedTokens[len(gen)]
		} else {
			// Order (per llm_train reference): raw logits -> repetition penalty (generated only) ->
			// no-repeat-ngram ban (generated only) -> greedy/argmax or sampling.
			copy(work, logits)
			if opt.RepetitionPenalty > 0 && opt.RepetitionPenalty != 1.0 && len(gen) > 0 {
				applyRepetitionPenalty(work, gen, opt.RepetitionPenalty)
			}
			if opt.NoRepeatNgram > 0 && len(gen) > 0 {
				applyNoRepeatNgram(work, gen, opt.NoRepeatNgram)
			}
			tok = Choose(work, opt.Temperature, opt.TopK, &rr)
		}
		if opt.CollectLogits || opt.AllLogits {
			res.StepLogits = append(res.StepLogits, copyF32(logits))
		}
		if opt.StopOnEOS && tok == e.Tok.EosID {
			finish = "eos"
			break
		}
		gen = append(gen, tok)
		// stop strings: checked on decoded generated text after appending; pop tokens while a stop
		// string is still contained so the stop string is excluded from output.
		if len(opt.StopStrings) > 0 {
			if hit := stopStringHit(e.Tok.Decode(gen), opt.StopStrings); hit != "" {
				for len(gen) > 0 {
					if stopStringHit(e.Tok.Decode(gen), opt.StopStrings) == "" {
						break
					}
					gen = gen[:len(gen)-1]
				}
				finish = "stop"
				res.StopHit = hit
				break
			}
		}
		if len(gen) >= maxNew {
			break
		}
		lg, err := sess.Forward(tok)
		if err != nil {
			return nil, err
		}
		logits = lg
		decodeSteps++
	}
	res.MsDecode = float64(time.Since(tDecode0).Microseconds()) / 1000.0
	res.MsTotal = float64(time.Since(t0).Microseconds()) / 1000.0
	res.GenIDs = gen
	res.GenTokenTxt = make([]string, len(gen))
	for i, id := range gen {
		res.GenTokenTxt[i] = e.Tok.Decode([]int{id})
	}
	res.Text = e.Tok.Decode(gen)
	res.FinishReason = finish
	return res, nil
}

// LogitsForTokens returns per-position next-token logits for the given full token sequence
// (teacher-forcing style: logits[i] predicts token i+1, computed from prefix tokens[0..i]).
func (e *Engine) LogitsForTokens(ids []int) ([][]float32, error) {
	sess := e.NewSession(e.Cfg.MaxSeq)
	out := make([][]float32, 0, len(ids))
	for _, id := range ids {
		lg, err := sess.Forward(id)
		if err != nil {
			return nil, err
		}
		out = append(out, copyF32(lg))
	}
	return out, nil
}

// BenchOptions controls the -bench run.
type BenchOptions struct {
	Prompt      string
	Reps        int
	Warmup      int
	BenchTokens int
	MaxSeq      int
}

type BenchResult struct {
	Prompt       string `json:"prompt"`
	PromptTokens int    `json:"prompt_tokens"`
	Reps         int    `json:"reps"`
	Warmup       int    `json:"warmup"`
	BenchTokens  int    `json:"bench_tokens"`
	MsPrefill    Stats  `json:"ms_prefill"`
	MsDecode     Stats  `json:"ms_decode"`
	MsPerToken   Stats  `json:"ms_per_token"`
	MsTotal      Stats  `json:"ms_total"`
	PeakRSSKB    int64  `json:"peak_rss_kb"`
	VMRSSKB      int64  `json:"vm_rss_kb"`
	Threads      int    `json:"threads"`
	GOMAXPROCS   int    `json:"gomaxprocs"`
}

func (e *Engine) Bench(opt BenchOptions) (*BenchResult, error) {
	if opt.Reps <= 0 {
		opt.Reps = 5
	}
	if opt.Warmup < 0 {
		opt.Warmup = 0
	}
	if opt.BenchTokens <= 0 {
		opt.BenchTokens = 32
	}
	if opt.Prompt == "" {
		opt.Prompt = "hello"
	}
	ids := append([]int{e.Tok.BosID}, e.Tok.Encode(opt.Prompt)...)
	if len(ids)+opt.BenchTokens > e.Cfg.MaxSeq {
		return nil, fmt.Errorf("bench prompt+tokens exceed max_seq")
	}
	res := &BenchResult{Prompt: opt.Prompt, PromptTokens: len(ids), Reps: opt.Reps, Warmup: opt.Warmup, BenchTokens: opt.BenchTokens, Threads: e.Threads, GOMAXPROCS: runtime.GOMAXPROCS(0)}
	var pre, dec, perTok, tot []float64
	for it := 0; it < opt.Warmup+opt.Reps; it++ {
		sess := e.NewSession(e.Cfg.MaxSeq)
		t0 := time.Now()
		var logits []float32
		for _, id := range ids {
			lg, err := sess.Forward(id)
			if err != nil {
				return nil, err
			}
			logits = lg
		}
		pMs := float64(time.Since(t0).Microseconds()) / 1000.0
		t1 := time.Now()
		for t := 0; t < opt.BenchTokens; t++ {
			tok := argmax(logits)
			if t == opt.BenchTokens-1 {
				break
			}
			lg, err := sess.Forward(tok)
			if err != nil {
				return nil, err
			}
			logits = lg
		}
		dMs := float64(time.Since(t1).Microseconds()) / 1000.0
		tt := float64(time.Since(t0).Microseconds()) / 1000.0
		if it >= opt.Warmup {
			pre = append(pre, pMs)
			dec = append(dec, dMs)
			if opt.BenchTokens > 1 {
				perTok = append(perTok, dMs/float64(opt.BenchTokens-1))
			}
			tot = append(tot, tt)
		}
	}
	res.MsPrefill = CalcStats(pre)
	res.MsDecode = CalcStats(dec)
	res.MsPerToken = CalcStats(perTok)
	res.MsTotal = CalcStats(tot)
	hwm, rss := ProcMemKB()
	res.PeakRSSKB = hwm
	res.VMRSSKB = rss
	return res, nil
}

// ProcMemKB reads VmHWM and VmRSS (kB) from /proc/self/status; -1 if unavailable.
func ProcMemKB() (int64, int64) {
	b, err := os.ReadFile("/proc/self/status")
	if err != nil {
		return -1, -1
	}
	var hwm, rss int64 = -1, -1
	for _, ln := range strings.Split(string(b), "\n") {
		f := strings.Fields(ln)
		if len(f) < 2 {
			continue
		}
		v, _ := strconv.ParseInt(f[1], 10, 64)
		switch f[0] {
		case "VmHWM:":
			hwm = v
		case "VmRSS:":
			rss = v
		}
	}
	return hwm, rss
}

// MarshalLogitsJSON is a helper for dumping logits.
func MarshalLogitsJSON(v any) ([]byte, error) { return json.Marshal(v) }
