package h1

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"math"
	"time"
)

// ---------- small float32 math helpers (float64 accumulation) ----------

func linear(x, w, b []float32, in, out int) []float32 {
	y := make([]float32, out)
	for o := 0; o < out; o++ {
		row := w[o*in : (o+1)*in]
		var acc float64
		for i := 0; i < in; i++ {
			acc += float64(row[i]) * float64(x[i])
		}
		if b != nil {
			acc += float64(b[o])
		}
		y[o] = float32(acc)
	}
	return y
}

func linearAdd(x, w, b []float32, in, out int) []float32 {
	y := make([]float32, out)
	for o := 0; o < out; o++ {
		row := w[o*in : (o+1)*in]
		var acc float64
		for i := 0; i < in; i++ {
			acc += float64(row[i]) * float64(x[i])
		}
		if b != nil {
			acc += float64(b[o])
		}
		y[o] = float32(acc)
	}
	return y
}

func layernorm(x, w, b []float32) []float32 {
	n := len(x)
	var mean float64
	for _, v := range x {
		mean += float64(v)
	}
	mean /= float64(n)
	var vv float64
	for _, v := range x {
		d := float64(v) - mean
		vv += d * d
	}
	vv /= float64(n)
	inv := 1.0 / math.Sqrt(vv+1e-5)
	y := make([]float32, n)
	for i := range x {
		y[i] = float32((float64(x[i])-mean)*inv*float64(w[i]) + float64(b[i]))
	}
	return y
}

func gelu(x float32) float32 {
	return float32(0.5 * float64(x) * (1.0 + math.Erf(float64(x)/math.Sqrt2)))
}

func geluSlice(x []float32) []float32 {
	y := make([]float32, len(x))
	for i, v := range x {
		y[i] = gelu(v)
	}
	return y
}

func sigmoid(x float32) float32 {
	return float32(1.0 / (1.0 + math.Exp(-float64(x))))
}

func softmax64(x []float64) []float64 {
	mx := math.Inf(-1)
	for _, v := range x {
		if v > mx {
			mx = v
		}
	}
	s := 0.0
	y := make([]float64, len(x))
	for i, v := range x {
		y[i] = math.Exp(v - mx)
		s += y[i]
	}
	for i := range y {
		y[i] /= s
	}
	return y
}

func dot64(a, b []float32) float64 {
	var s float64
	for i := range a {
		s += float64(a[i]) * float64(b[i])
	}
	return s
}

func l2norm(x []float32) float64 {
	var s float64
	for _, v := range x {
		s += float64(v) * float64(v)
	}
	return math.Sqrt(s)
}

func normalize(x []float32) []float32 {
	n := l2norm(x)
	y := make([]float32, len(x))
	if n == 0 {
		return y
	}
	for i, v := range x {
		y[i] = float32(float64(v) / n)
	}
	return y
}

// SplitMix64 for deterministic random routing / memory permutation.
type splitMix struct{ s uint64 }

func newSplitMix(seed uint64) *splitMix { return &splitMix{s: seed} }
func (r *splitMix) next() uint64 {
	r.s += 0x9e3779b97f4a7c15
	z := r.s
	z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9
	z = (z ^ (z >> 27)) * 0x94d049bb133111eb
	return z ^ (z >> 31)
}
func (r *splitMix) f64() float64 {
	return float64(r.next()>>11) / float64(1<<53)
}

// ---------- public types ----------

type TokenInfo struct {
	ID   int    `json:"id"`
	Text string `json:"text"`
	Kind string `json:"kind"`
}
type TopSlot struct {
	Slot   int     `json:"slot"`
	Cosine float32 `json:"cosine"`
	Weight float32 `json:"weight"`
}
type QueryDebug struct {
	QI         int       `json:"qi"`
	TokenIndex int       `json:"token_index"`
	Token      string    `json:"token"`
	Q          []float32 `json:"q"`
	Top        []TopSlot `json:"top"`
}
type RetrievalDebug struct {
	Queries []QueryDebug `json:"queries"`
	Count   int          `json:"count"`
}
type PairDebug struct {
	TokenIndex int       `json:"token_index"`
	Token      string    `json:"token"`
	ObjSlot    int       `json:"obj_slot"`
	ObjProb    []float32 `json:"obj_prob"`
	IsBG       bool      `json:"is_bg"`
	BGProb     []float32 `json:"bg_prob"`
}
type LayoutDebug struct {
	Class int       `json:"class"`
	Name  string    `json:"name"`
	Probs []float32 `json:"probs"`
}
type RoutingStep struct {
	T          int       `json:"t"`
	DimWeights []float32 `json:"dim_weights"`
	RotWeights []float32 `json:"rot_weights"`
	Effective  []float32 `json:"effective"`
	Active     []int     `json:"active"`
}
type RoutingDebug struct {
	Steps []RoutingStep `json:"steps"`
}
type StateInfo struct {
	MemoryBytes     int `json:"memory_bytes"`
	CompressedBytes int `json:"compressed_bytes"`
	RawBytes        int `json:"raw_bytes"`
	ZDim            int `json:"z_dim"`
	CanvasFloats    int `json:"canvas_floats"`
	RawFloats       int `json:"raw_floats"`
	Tokens          int `json:"tokens"`
	Queries         int `json:"queries"`
}

type ForwardOptions struct {
	Ablate string
	Seed   int64
	Debug  bool
}

type ForwardOutput struct {
	Image        []float32 // H*W*3 RGB in [0,1]
	Res          int
	Tokens       []TokenInfo
	TokenIDs     []int
	Retrieval    *RetrievalDebug
	Pairing      []PairDebug
	Layout       *LayoutDebug
	Routing      *RoutingDebug
	Canvas       []float32
	CanvasSHA256 string
	State        StateInfo
	MSForward    float64
	MSClamp      float64
	Queries      int
	NumContent   int
	EffectiveTop []int
}

var ablations = map[string]bool{
	"none": true, "no_exec": true, "random_routing": true, "fixed_routing": true, "sparse": true,
	"no_memory": true, "random_retrieval": true, "broken_compress": true,
	"no_pair": true, "shuffled_pair": true, "fixed_pair": true, "permute_memory": true,
}

func ValidAblation(s string) bool { return ablations[s] }

func defaultCanvas() []float32 {
	c := make([]float32, 11*8*8)
	for i := 0; i < 64; i++ {
		c[0*64+i] = 0.08
		c[1*64+i] = 0.08
		c[2*64+i] = 0.08
		c[4*64+i] = 0.08
		c[5*64+i] = 0.08
		c[6*64+i] = 0.08
		c[8*64+i] = 0.90
		c[9*64+i] = 0.90
		c[10*64+i] = 0.90
	}
	return c
}

func upsampleBilinear(src []float32, inW, inH, outW, outH int) []float32 {
	if inW == outW && inH == outH {
		out := make([]float32, len(src))
		copy(out, src)
		return out
	}
	out := make([]float32, outW*outH)
	scaleX := float64(inW) / float64(outW)
	scaleY := float64(inH) / float64(outH)
	for oy := 0; oy < outH; oy++ {
		sy := (float64(oy)+0.5)*scaleY - 0.5
		if sy < 0 {
			sy = 0
		}
		if sy > float64(inH-1) {
			sy = float64(inH - 1)
		}
		y0 := int(math.Floor(sy))
		y1 := y0 + 1
		if y1 >= inH {
			y1 = inH - 1
		}
		fy := sy - float64(y0)
		for ox := 0; ox < outW; ox++ {
			sx := (float64(ox)+0.5)*scaleX - 0.5
			if sx < 0 {
				sx = 0
			}
			if sx > float64(inW-1) {
				sx = float64(inW - 1)
			}
			x0 := int(math.Floor(sx))
			x1 := x0 + 1
			if x1 >= inW {
				x1 = inW - 1
			}
			fx := sx - float64(x0)
			v00 := float64(src[y0*inW+x0])
			v01 := float64(src[y0*inW+x1])
			v10 := float64(src[y1*inW+x0])
			v11 := float64(src[y1*inW+x1])
			top := v00*(1-fx) + v01*fx
			bot := v10*(1-fx) + v11*fx
			out[oy*outW+ox] = float32(top*(1-fy) + bot*fy)
		}
	}
	return out
}

func coordFeatures(cells int) []float32 {
	out := make([]float32, cells*cells*8)
	for r := 0; r < cells; r++ {
		y := -1.0 + (2.0*float64(r)+1.0)/float64(cells)
		for c := 0; c < cells; c++ {
			x := -1.0 + (2.0*float64(c)+1.0)/float64(cells)
			i := (r*cells + c) * 8
			out[i+0] = float32(x)
			out[i+1] = float32(y)
			out[i+2] = float32(x * y)
			out[i+3] = float32(x*x - y*y)
			out[i+4] = float32(math.Sin(math.Pi * x))
			out[i+5] = float32(math.Cos(math.Pi * x))
			out[i+6] = float32(math.Sin(math.Pi * y))
			out[i+7] = float32(math.Cos(math.Pi * y))
		}
	}
	return out
}

func canvasSHA(c []float32) string {
	b := make([]byte, len(c)*4)
	for i, v := range c {
		binary.LittleEndian.PutUint32(b[i*4:], math.Float32bits(v))
	}
	h := sha256.Sum256(b)
	return hex.EncodeToString(h[:])
}

// Forward runs tokenizer + model + decoder for a prompt. The caller validates the prompt first.
func Forward(m *Model, prompt string, opts ForwardOptions) (*ForwardOutput, error) {
	cfg := m.Config
	if opts.Ablate == "" {
		opts.Ablate = "none"
	}
	if !ValidAblation(opts.Ablate) {
		return nil, fmt.Errorf("unknown -ablate %q (allowed: none,no_exec,random_routing,fixed_routing,sparse,no_memory,random_retrieval,broken_compress,no_pair,shuffled_pair,fixed_pair,permute_memory)", opts.Ablate)
	}
	ids, err := m.Tok.ValidatePrompt(prompt)
	if err != nil {
		return nil, err
	}
	t0 := time.Now()
	L := cfg.MaxTokens
	Dm := cfg.DModel
	pad := m.Tok.PadID
	tokIDs := make([]int, L)
	copy(tokIDs, ids)
	for i := len(ids); i < L; i++ {
		tokIDs[i] = pad
	}
	tokens := make([]TokenInfo, 0, len(ids))
	for _, id := range ids {
		tok := m.Vocab.Tokens[id]
		tokens = append(tokens, TokenInfo{ID: id, Text: tok.Text, Kind: tok.Kind})
	}
	// content queries
	type cq struct {
		pos  int
		kind int // 0 shape, 1 color
	}
	var cqs []cq
	for pos, id := range ids {
		if id > 0 && id < len(m.Vocab.Tokens) {
			k := m.Vocab.Tokens[id].Kind
			if k == "shape" {
				cqs = append(cqs, cq{pos, 0})
			} else if k == "color" {
				cqs = append(cqs, cq{pos, 1})
			}
		}
	}
	if len(cqs) > cfg.NQueries {
		cqs = cqs[:cfg.NQueries]
	}
	Q := len(cqs)
	// ---------- text encoder ----------
	emb := m.T("text.emb")
	posW := m.T("text.pos")
	H := make([]float32, L*Dm)
	for i := 0; i < L; i++ {
		copy(H[i*Dm:(i+1)*Dm], emb[tokIDs[i]*Dm:(tokIDs[i]+1)*Dm])
		for j := 0; j < Dm; j++ {
			H[i*Dm+j] += posW[i*Dm+j]
		}
	}
	padMask := make([]bool, L)
	nReal := 0
	for i := 0; i < L; i++ {
		padMask[i] = tokIDs[i] == pad
		if !padMask[i] {
			nReal++
		}
	}
	Hd := Dm / cfg.NHeads
	for li := 0; li < cfg.NLayers; li++ {
		p := fmt.Sprintf("text.layers.%d.", li)
		// pre-LN + attention
		xln := make([]float32, L*Dm)
		for i := 0; i < L; i++ {
			copy(xln[i*Dm:(i+1)*Dm], layernorm(H[i*Dm:(i+1)*Dm], m.T(p+"ln1.w"), m.T(p+"ln1.b")))
		}
		qkvW := m.T(p + "qkv")
		qkvB := m.T(p + "qkv.bias")
		Qh := make([][]float32, cfg.NHeads*L)
		Kh := make([][]float32, cfg.NHeads*L)
		Vh := make([][]float32, cfg.NHeads*L)
		for i := 0; i < L; i++ {
			qv := linear(xln[i*Dm:(i+1)*Dm], qkvW, qkvB, Dm, 3*Dm)
			for h := 0; h < cfg.NHeads; h++ {
				off := h * Hd
				Qh[h*L+i] = qv[off : off+Hd]
				Kh[h*L+i] = qv[Dm+off : Dm+off+Hd]
				Vh[h*L+i] = qv[2*Dm+off : 2*Dm+off+Hd]
			}
		}
		attnOut := make([]float32, L*Dm)
		invSqrt := 1.0 / math.Sqrt(float64(Hd))
		for h := 0; h < cfg.NHeads; h++ {
			for i := 0; i < L; i++ {
				scores := make([]float64, L)
				for j := 0; j < L; j++ {
					if padMask[j] {
						scores[j] = -1e9
					} else {
						scores[j] = dot64(Qh[h*L+i], Kh[h*L+j]) * invSqrt
					}
				}
				pr := softmax64(scores)
				acc := make([]float64, Hd)
				for j := 0; j < L; j++ {
					if padMask[j] {
						continue
					}
					v := Vh[h*L+j]
					for k := 0; k < Hd; k++ {
						acc[k] += pr[j] * float64(v[k])
					}
				}
				for k := 0; k < Hd; k++ {
					attnOut[i*Dm+h*Hd+k] = float32(acc[k])
				}
			}
		}
		projW := m.T(p + "proj")
		projB := m.T(p + "proj.bias")
		for i := 0; i < L; i++ {
			o := linear(attnOut[i*Dm:(i+1)*Dm], projW, projB, Dm, Dm)
			for j := 0; j < Dm; j++ {
				H[i*Dm+j] += o[j]
			}
		}
		// FFN
		f1W := m.T(p + "fc1")
		f1B := m.T(p + "fc1.bias")
		f2W := m.T(p + "fc2")
		f2B := m.T(p + "fc2.bias")
		for i := 0; i < L; i++ {
			hln := layernorm(H[i*Dm:(i+1)*Dm], m.T(p+"ln2.w"), m.T(p+"ln2.b"))
			ff := linear(hln, f1W, f1B, Dm, cfg.FFN)
			ff = geluSlice(ff)
			ff = linear(ff, f2W, f2B, cfg.FFN, Dm)
			for j := 0; j < Dm; j++ {
				H[i*Dm+j] += ff[j]
			}
		}
	}
	// final LN
	for i := 0; i < L; i++ {
		copy(H[i*Dm:(i+1)*Dm], layernorm(H[i*Dm:(i+1)*Dm], m.T("text.ln_f.w"), m.T("text.ln_f.b")))
	}
	// attention pool -> c
	poolQ := m.T("text.pool_query")
	pscores := make([]float64, L)
	invSqrtD := 1.0 / math.Sqrt(float64(Dm))
	for i := 0; i < L; i++ {
		if padMask[i] {
			pscores[i] = -1e9
		} else {
			pscores[i] = dot64(H[i*Dm:(i+1)*Dm], poolQ) * invSqrtD
		}
	}
	pw := softmax64(pscores)
	c := make([]float32, Dm)
	for i := 0; i < L; i++ {
		if padMask[i] {
			continue
		}
		for j := 0; j < Dm; j++ {
			c[j] += float32(pw[i] * float64(H[i*Dm+j]))
		}
	}
	// ---------- content queries / retrieval / pairing ----------
	qProjW := m.T("text.q_proj")
	qProjB := m.T("text.q_proj.bias")
	pairObjW := m.T("pair.obj")
	pairObjB := m.T("pair.obj.bias")
	pairBgW := m.T("pair.bg")
	pairBgB := m.T("pair.bg.bias")
	layoutW := m.T("layout")
	layoutB := m.T("layout.bias")
	layoutLogits := linear(c, layoutW, layoutB, Dm, 5)
	layoutProbs := softmax64([]float64{float64(layoutLogits[0]), float64(layoutLogits[1]), float64(layoutLogits[2]), float64(layoutLogits[3]), float64(layoutLogits[4])})
	layoutClass := 0
	for i := 1; i < 5; i++ {
		if layoutLogits[i] > layoutLogits[layoutClass] {
			layoutClass = i
		}
	}
	layoutNames := []string{"center", "left", "right", "pair", "two"}
	layoutDebug := &LayoutDebug{Class: layoutClass, Name: layoutNames[layoutClass], Probs: []float32{float32(layoutProbs[0]), float32(layoutProbs[1]), float32(layoutProbs[2]), float32(layoutProbs[3]), float32(layoutProbs[4])}}
	Qs := make([][]float32, Q)
	kindQ := make([]int, Q)
	qPos := make([]int, Q)
	pairObjLogits := make([][]float32, Q)
	pairBgLogits := make([][]float32, Q)
	pairObjSel := make([]int, Q)
	pairBgSel := make([]int, Q)
	for qi, c := range cqs {
		hq := H[c.pos*Dm : (c.pos+1)*Dm]
		Qs[qi] = linear(hq, qProjW, qProjB, Dm, cfg.DKey)
		kindQ[qi] = c.kind
		qPos[qi] = c.pos
		pairObjLogits[qi] = linear(hq, pairObjW, pairObjB, Dm, 2)
		pairBgLogits[qi] = linear(hq, pairBgW, pairBgB, Dm, 2)
		pairObjSel[qi] = argmax2(pairObjLogits[qi])
		pairBgSel[qi] = argmax2(pairBgLogits[qi])
	}
	useMemory := cfg.UseMemory && opts.Ablate != "no_memory"
	// memory bank (possibly permuted consistently)
	keys := m.T("mem.keys")
	vals := m.T("mem.values")
	if opts.Ablate == "permute_memory" {
		perm := make([]int, cfg.NSlots)
		for i := range perm {
			perm[i] = i
		}
		rng := newSplitMix(uint64(opts.Seed) ^ 0x5EED1234)
		for i := cfg.NSlots - 1; i > 0; i-- {
			j := int(rng.next() % uint64(i+1))
			perm[i], perm[j] = perm[j], perm[i]
		}
		keys2 := make([]float32, len(keys))
		copy(keys2, keys)
		vals2 := make([]float32, len(vals))
		copy(vals2, vals)
		for i := 0; i < cfg.NSlots; i++ {
			copy(keys2[i*cfg.DKey:(i+1)*cfg.DKey], keys[perm[i]*cfg.DKey:(perm[i]+1)*cfg.DKey])
			copy(vals2[i*256:(i+1)*256], vals[perm[i]*256:(perm[i]+1)*256])
		}
		keys, vals = keys2, vals2
	}
	// normalize keys
	kn := make([][]float32, cfg.NSlots)
	for i := 0; i < cfg.NSlots; i++ {
		kn[i] = normalize(keys[i*cfg.DKey : (i+1)*cfg.DKey])
	}
	canvas := defaultCanvas()
	evidence := make([]float32, cfg.NQueries*256)
	var retrieval *RetrievalDebug
	var pairing []PairDebug
	// effective pairing (after ablation)
	objSel := make([]int, Q)
	bgSel := make([]bool, Q)
	for i := range Q {
		objSel[i] = pairObjSel[i]
		bgSel[i] = kindQ[i] == 1 && pairBgSel[i] == 1
	}
	switch opts.Ablate {
	case "no_pair":
		for i := 0; i < Q; i++ {
			objSel[i] = 0
			bgSel[i] = false
		}
	case "shuffled_pair":
		if Q > 1 {
			obj2 := make([]int, Q)
			bg2 := make([]bool, Q)
			for i := 0; i < Q; i++ {
				obj2[i] = objSel[(i+1)%Q]
				bg2[i] = bgSel[(i+1)%Q]
			}
			copy(objSel, obj2)
			copy(bgSel, bg2)
		}
	case "fixed_pair":
		sh, co := 0, 0
		for i := 0; i < Q; i++ {
			if kindQ[i] == 0 {
				if sh == 0 {
					objSel[i] = 0
				} else {
					objSel[i] = 1
				}
				sh++
				bgSel[i] = false
			} else {
				if co == 0 {
					objSel[i] = 0
				} else {
					objSel[i] = 1
				}
				co++
				bgSel[i] = false
			}
		}
	}
	if useMemory {
		retrieval = &RetrievalDebug{Queries: make([]QueryDebug, 0, Q)}
		pairing = make([]PairDebug, 0, Q)
		maskSum := make([][]float32, 2)
		maskSum[0] = make([]float32, 64)
		maskSum[1] = make([]float32, 64)
		colSum := make([][][]float32, 3)
		for t := 0; t < 3; t++ {
			colSum[t] = nil
		}
		for qi := 0; qi < Q; qi++ {
			q := Qs[qi]
			qn := normalize(q)
			cos := make([]float64, cfg.NSlots)
			for s := 0; s < cfg.NSlots; s++ {
				cos[s] = dot64(qn, kn[s])
			}
			// top-k (k = cfg.TopK; design uses 2; keep generic up to 16)
			k := cfg.TopK
			type pair struct {
				idx int
				cos float64
			}
			best := make([]pair, 0, k)
			for s := 0; s < cfg.NSlots; s++ {
				// insertion into descending best
				if len(best) < k {
					best = append(best, pair{s, cos[s]})
					for a := len(best) - 1; a > 0 && best[a].cos > best[a-1].cos; a-- {
						best[a], best[a-1] = best[a-1], best[a]
					}
				} else if cos[s] > best[k-1].cos {
					best[k-1] = pair{s, cos[s]}
					for a := k - 1; a > 0 && best[a].cos > best[a-1].cos; a-- {
						best[a], best[a-1] = best[a-1], best[a]
					}
				}
			}
			slots := make([]int, k)
			for j := 0; j < k; j++ {
				slots[j] = best[j].idx
			}
			if opts.Ablate == "random_retrieval" {
				rng := newSplitMix(uint64(opts.Seed) ^ 0xA11CE ^ uint64(qi*131+7))
				for j := 0; j < k; j++ {
					ns := int(rng.next() % uint64(cfg.NSlots))
					// deterministic recompute cosine for replaced slot
					best[j].cos = dot64(qn, kn[ns])
					slots[j] = ns
				}
			}
			// softmax over topk logits = cos/ret_tau (after optional random slot replacement)
			lgs := make([]float64, k)
			for j := 0; j < k; j++ {
				lgs[j] = best[j].cos / cfg.RetTau
			}
			w := softmax64(lgs)
			// weighted value [4,8,8]
			wv := make([]float32, 256)
			for j := 0; j < k; j++ {
				base := slots[j] * 256
				for x := 0; x < 256; x++ {
					wv[x] += float32(w[j]) * vals[base+x]
				}
			}
			for x := 0; x < 256; x++ {
				evidence[qi*256+x] = wv[x]
			}
			// accumulate canvas
			if kindQ[qi] == 0 {
				oi := objSel[qi]
				for x := 0; x < 64; x++ {
					maskSum[oi][x] += wv[x]
				}
			} else {
				ch := 0
				if bgSel[qi] {
					ch = 2
				} else {
					ch = objSel[qi]
				}
				colSum[ch] = append(colSum[ch], wv[64:256])
			}
			// debug records (using slots/weights before/after replacement)
			top := make([]TopSlot, k)
			for j := 0; j < k; j++ {
				top[j] = TopSlot{Slot: slots[j], Cosine: float32(best[j].cos), Weight: float32(w[j])}
			}
			retrieval.Queries = append(retrieval.Queries, QueryDebug{QI: qi, TokenIndex: qPos[qi], Token: m.Vocab.Tokens[ids[qPos[qi]]].Text, Q: q, Top: top})
			op := softmax64([]float64{float64(pairObjLogits[qi][0]), float64(pairObjLogits[qi][1])})
			bp := softmax64([]float64{float64(pairBgLogits[qi][0]), float64(pairBgLogits[qi][1])})
			pairing = append(pairing, PairDebug{TokenIndex: qPos[qi], Token: m.Vocab.Tokens[ids[qPos[qi]]].Text,
				ObjSlot: pairObjSel[qi], ObjProb: []float32{float32(op[0]), float32(op[1])},
				IsBG: kindQ[qi] == 1 && pairBgSel[qi] == 1, BGProb: []float32{float32(bp[0]), float32(bp[1])}})
		}
		retrieval.Count = Q * cfg.TopK
		// Training parity: raw context always has NQueries=8 evidence slots. For unused
		// query slots PyTorch gathers H at content_pos=0 (first token hidden) and runs
		// the same top-k retrieval; canvas/pairing/debug still only use the Q actual
		// content queries. (DESIGN_H1.md "8 query slots; unused slots use token-0 hidden".)
		for qi := Q; qi < cfg.NQueries; qi++ {
			hq := H[0:Dm]
			q := linear(hq, qProjW, qProjB, Dm, cfg.DKey)
			qn := normalize(q)
			cos := make([]float64, cfg.NSlots)
			for s := 0; s < cfg.NSlots; s++ {
				cos[s] = dot64(qn, kn[s])
			}
			k := cfg.TopK
			type pair struct {
				idx int
				cos float64
			}
			best := make([]pair, 0, k)
			for s := 0; s < cfg.NSlots; s++ {
				if len(best) < k {
					best = append(best, pair{s, cos[s]})
					for a := len(best) - 1; a > 0 && best[a].cos > best[a-1].cos; a-- {
						best[a], best[a-1] = best[a-1], best[a]
					}
				} else if cos[s] > best[k-1].cos {
					best[k-1] = pair{s, cos[s]}
					for a := k - 1; a > 0 && best[a].cos > best[a-1].cos; a-- {
						best[a], best[a-1] = best[a-1], best[a]
					}
				}
			}
			slots := make([]int, k)
			for j := 0; j < k; j++ {
				slots[j] = best[j].idx
			}
			if opts.Ablate == "random_retrieval" {
				rng := newSplitMix(uint64(opts.Seed) ^ 0xA11CE ^ uint64(qi*131+7))
				for j := 0; j < k; j++ {
					ns := int(rng.next() % uint64(cfg.NSlots))
					best[j].cos = dot64(qn, kn[ns])
					slots[j] = ns
				}
			}
			lgs := make([]float64, k)
			for j := 0; j < k; j++ {
				lgs[j] = best[j].cos / cfg.RetTau
			}
			w := softmax64(lgs)
			for j := 0; j < k; j++ {
				base := slots[j] * 256
				for x := 0; x < 256; x++ {
					evidence[qi*256+x] += float32(w[j]) * vals[base+x]
				}
			}
		}
		// build canvas from assignments + weighted values
		canvas = defaultCanvas()
		// Layout-aware placement on the 8x8 memory canvas:
		// 0 center, 1 left, 2 right, 3 pair (obj0 left, obj1 right), 4 count-two (dup obj0 left+right).
		shiftMask := func(m []float32, dx int) []float32 {
			out := make([]float32, 64)
			if dx == 0 {
				copy(out, m)
				return out
			}
			for y := 0; y < 8; y++ {
				for x := 0; x < 8; x++ {
					sx := x - dx
					if sx >= 0 && sx < 8 {
						out[y*8+x] = m[y*8+sx]
					}
				}
			}
			return out
		}
		m0 := maskSum[0]
		m1 := maskSum[1]
		switch layoutClass {
		case 1:
			m0 = shiftMask(m0, -1)
		case 2:
			m0 = shiftMask(m0, 2)
		case 3:
			m0 = shiftMask(m0, -1)
			m1 = shiftMask(m1, 2)
		case 4:
			a := shiftMask(m0, -1)
			b := shiftMask(m0, 2)
			m0 = make([]float32, 64)
			for x := 0; x < 64; x++ {
				m0[x] = a[x] + b[x]
			}
			m1 = make([]float32, 64)
		}
		for oi := 0; oi < 2; oi++ {
			m := m0
			if oi == 1 {
				m = m1
			}
			for x := 0; x < 64; x++ {
				ms := m[x]
				if ms > 1 {
					ms = 1
				}
				if ms < 0 {
					ms = 0
				}
				canvas[(3+4*oi)*64+x] = ms
			}
		}
		for ch := 0; ch < 3; ch++ {
			base := 0
			if ch == 0 {
				base = 0
			} else if ch == 1 {
				base = 4
			} else {
				base = 8
			}
			if len(colSum[ch]) == 0 {
				// defaults already set (obj 0.08 / bg 0.90)
				continue
			}
			for kc := 0; kc < 3; kc++ {
				for x := 0; x < 64; x++ {
					var s float64
					for _, c := range colSum[ch] {
						s += float64(c[kc*64+x])
					}
					canvas[(base+kc)*64+x] = float32(s / float64(len(colSum[ch])))
				}
			}
		}
		// premultiplied object layers: object RGB only where its mask is present
		for kc := 0; kc < 3; kc++ {
			for x := 0; x < 64; x++ {
				canvas[kc*64+x] *= canvas[3*64+x]
				canvas[(4+kc)*64+x] *= canvas[7*64+x]
			}
		}
	}
	// ---------- raw context + compression ----------
	raw := make([]float32, cfg.RawDim)
	// H_raw: zero padded positions
	off := 0
	for i := 0; i < L; i++ {
		if padMask[i] {
			for j := 0; j < Dm; j++ {
				raw[off+j] = 0
			}
		} else {
			copy(raw[off:off+Dm], H[i*Dm:(i+1)*Dm])
		}
		off += Dm
	}
	copy(raw[off:], evidence)
	var ctx []float32
	if cfg.UseCompress {
		h1 := linear(raw, m.T("compress.fc1"), m.T("compress.fc1.bias"), cfg.RawDim, 256)
		h1 = geluSlice(h1)
		ctx = linear(h1, m.T("compress.fc2"), m.T("compress.fc2.bias"), 256, cfg.ZDim)
	} else {
		ctx = raw
	}
	if opts.Ablate == "broken_compress" {
		ctx = make([]float32, len(ctx))
	}
	// ---------- conditioning ----------
	ctxInit := linear(ctx, m.T("init.ctx"), m.T("init.ctx.bias"), len(ctx), cfg.DH)
	cInit := linear(c, m.T("init.c"), m.T("init.c.bias"), Dm, cfg.DH)
	ctxDec := linear(ctx, m.T("dec.ctx"), m.T("dec.ctx.bias"), len(ctx), cfg.DH)
	cDec := linear(c, m.T("dec.c"), m.T("dec.c.bias"), Dm, cfg.DH)
	// routing logits
	r1 := geluSlice(linear(ctx, m.T("route.fc1"), m.T("route.fc1.bias"), len(ctx), 128))
	r2 := linear(r1, m.T("route.fc2"), m.T("route.fc2.bias"), 128, cfg.T*2*cfg.D)
	// film
	f1 := geluSlice(linear(ctx, m.T("film.fc1"), m.T("film.fc1.bias"), len(ctx), 128))
	f2 := linear(f1, m.T("film.fc2"), m.T("film.fc2.bias"), 128, cfg.T*2*cfg.DH)
	// q/r softmax per step
	qwAll := make([][]float32, cfg.T)
	rwAll := make([][]float32, cfg.T)
	localDims := cfg.LocalDims
	if len(localDims) == 0 {
		if cfg.Cells == 16 {
			localDims = []int{0, 1, 4, 5}
		} else {
			localDims = []int{0, 1, 5, 6}
		}
	}
	localSet := map[int]bool{}
	for _, d := range localDims {
		localSet[d] = true
	}
	// Content-conditioned wiring: pair/two layouts use only vertical local dims
	// and identity rotation so left/right objects never mix colours; other layouts
	// use all local dims. Ablations random/fixed use the full local set.
	verticalDims := []int{4, 5}
	if cfg.Cells == 32 {
		verticalDims = []int{5, 6}
	}
	qDims := localDims
	rDims := localDims
	if layoutClass == 3 || layoutClass == 4 {
		qDims = verticalDims
		rDims = []int{0}
	}
	qSet := map[int]bool{}
	rSet := map[int]bool{}
	for _, d := range qDims {
		qSet[d] = true
	}
	for _, d := range rDims {
		rSet[d] = true
	}
	for t := 0; t < cfg.T; t++ {
		ql := make([]float64, cfg.D)
		rl := make([]float64, cfg.D)
		for d := 0; d < cfg.D; d++ {
			ql[d] = float64(r2[t*2*cfg.D+d]) / cfg.RouteTau
			rl[d] = float64(r2[t*2*cfg.D+cfg.D+d]) / cfg.RouteTau
		}
		var qf, rf []float64
		switch opts.Ablate {
		case "random_routing":
			rng := newSplitMix(uint64(opts.Seed) ^ 0xBADF00D ^ uint64(t*7919+17))
			for d := 0; d < cfg.D; d++ {
				ql[d] = -math.Log(rng.f64() + 1e-12)
				rl[d] = -math.Log(rng.f64() + 1e-12)
			}
			qf = softmax64(ql)
			rf = softmax64(rl)
		case "fixed_routing":
			for d := 0; d < cfg.D; d++ {
				ql[d] = -1e9
				rl[d] = -1e9
			}
			ql[t%cfg.D] = 0
			rl[0] = 0
			qf = softmax64(ql)
			rf = softmax64(rl)
		default:
			for d := 0; d < cfg.D; d++ {
				if !qSet[d] {
					ql[d] = -1e9
				}
				if !rSet[d] {
					rl[d] = -1e9
				}
			}
			qf = softmax64(ql)
			rf = softmax64(rl)
		}
		qwAll[t] = toF32(qf)
		rwAll[t] = toF32(rf)
	}
	effAll := make([][]float32, cfg.T)
	for t := 0; t < cfg.T; t++ {
		eff := make([]float32, cfg.D)
		for d := 0; d < cfg.D; d++ {
			for s := 0; s < cfg.D; s++ {
				eff[(d+s)%cfg.D] += qwAll[t][d] * rwAll[t][s]
			}
		}
		if opts.Ablate == "sparse" {
			// top-2 dims, zero others, renormalize
			idx := top2Idx(eff)
			nw := make([]float32, cfg.D)
			var sum float32
			for _, j := range idx {
				sum += eff[j]
			}
			if sum == 0 {
				sum = 1
			}
			for _, j := range idx {
				nw[j] = eff[j] / sum
			}
			eff = nw
		}
		effAll[t] = eff
	}
	// ---------- hypercube init ----------
	cells := cfg.Cells
	n := cells * cells
	canvasUp := make([]float32, 11*n)
	for ch := 0; ch < 11; ch++ {
		up := upsampleBilinear(canvas[ch*64:(ch+1)*64], 8, 8, cells, cells)
		copy(canvasUp[ch*n:(ch+1)*n], up)
	}
	coords := coordFeatures(cells)
	initW1 := m.T("init.fc1")
	initB1 := m.T("init.fc1.bias")
	initW2 := m.T("init.fc2")
	initB2 := m.T("init.fc2.bias")
	X := make([]float32, n*cfg.DH)
	feat := make([]float32, 11+2*cfg.DH+8)
	for i := 0; i < n; i++ {
		for ch := 0; ch < 11; ch++ {
			feat[ch] = canvasUp[ch*n+i]
		}
		copy(feat[11:11+cfg.DH], ctxInit)
		copy(feat[11+cfg.DH:11+2*cfg.DH], cInit)
		copy(feat[11+2*cfg.DH:], coords[i*8:(i+1)*8])
		u := linear(feat, initW1, initB1, len(feat), cfg.InitHidden)
		u = geluSlice(u)
		x := linear(u, initW2, initB2, cfg.InitHidden, cfg.DH)
		copy(X[i*cfg.DH:(i+1)*cfg.DH], x)
	}
	// ---------- hypercube execution ----------
	wMsg := m.T("hyper.w_msg")
	hlnW := m.T("hyper.ln.w")
	hlnB := m.T("hyper.ln.b")
	hf1W := m.T("hyper.fc1")
	hf1B := m.T("hyper.fc1.bias")
	hf2W := m.T("hyper.fc2")
	hf2B := m.T("hyper.fc2.bias")
	alpha := m.T("hyper.alpha")[0]
	skipExec := opts.Ablate == "no_exec"
	gamma := make([]float32, cfg.DH)
	beta := make([]float32, cfg.DH)
	agg := make([]float32, cfg.DH)
	tmp := make([]float32, cfg.DH)
	for t := 0; t < cfg.T && !skipExec; t++ {
		for d := 0; d < cfg.DH; d++ {
			gamma[d] = f2[t*2*cfg.DH+d]
			beta[d] = f2[t*2*cfg.DH+cfg.DH+d]
		}
		eff := effAll[t]
		// Synchronous update: all cells read X_t, write X_{t+1}.
		oldX := X
		newX := make([]float32, len(oldX))
		copy(newX, oldX)
		// random_routing: a random cell-pairing permutation each step (strong random
		// wiring control; deterministic from seed). Fixed routing keeps hypercube dims.
		var randPerm []int
		if opts.Ablate == "random_routing" {
			randPerm = make([]int, n)
			for i := range randPerm {
				randPerm[i] = i
			}
			rng := newSplitMix(uint64(opts.Seed) ^ 0xBADF00D ^ uint64(t*7919+17))
			for i := n - 1; i > 0; i-- {
				j := int(rng.next() % uint64(i+1))
				randPerm[i], randPerm[j] = randPerm[j], randPerm[i]
			}
		}
		for i := 0; i < n; i++ {
			for d := 0; d < cfg.DH; d++ {
				agg[d] = 0
			}
			if cfg.UseHypercube {
				if randPerm != nil {
					src := oldX[randPerm[i]*cfg.DH : (randPerm[i]+1)*cfg.DH]
					copy(agg, src)
				} else {
					for e := 0; e < cfg.D; e++ {
						w := eff[e]
						if w == 0 {
							continue
						}
						nb := i ^ (1 << e)
						src := oldX[nb*cfg.DH : (nb+1)*cfg.DH]
						for d := 0; d < cfg.DH; d++ {
							agg[d] += w * src[d]
						}
					}
				}
				copy(tmp, linear(agg, wMsg, nil, cfg.DH, cfg.DH))
			} else {
				for d := 0; d < cfg.DH; d++ {
					tmp[d] = 0
				}
			}
			cur := make([]float32, cfg.DH)
			for d := 0; d < cfg.DH; d++ {
				cur[d] = oldX[i*cfg.DH+d] + tmp[d]
			}
			h := layernorm(cur, hlnW, hlnB)
			for d := 0; d < cfg.DH; d++ {
				h[d] = h[d]*(1+gamma[d]) + beta[d]
			}
			u := geluSlice(linear(h, hf1W, hf1B, cfg.DH, cfg.MLPHidden))
			u = linear(u, hf2W, hf2B, cfg.MLPHidden, cfg.DH)
			for d := 0; d < cfg.DH; d++ {
				newX[i*cfg.DH+d] = oldX[i*cfg.DH+d] + alpha*u[d]
			}
		}
		X = newX
	}
	// ---------- decoder ----------
	decW1 := m.T("dec.fc1")
	decB1 := m.T("dec.fc1.bias")
	decW2 := m.T("dec.fc2")
	decB2 := m.T("dec.fc2.bias")
	decW3 := m.T("dec.fc3")
	decB3 := m.T("dec.fc3.bias")
	P := cfg.Patch
	res := cfg.Res
	img := make([]float32, res*res*3)
	din := make([]float32, cfg.DH+8+cfg.DH+cfg.DH+11)
	for r := 0; r < cells; r++ {
		for c := 0; c < cells; c++ {
			ci := r*cells + c
			copy(din[:cfg.DH], X[ci*cfg.DH:(ci+1)*cfg.DH])
			copy(din[cfg.DH:cfg.DH+8], coords[ci*8:(ci+1)*8])
			copy(din[cfg.DH+8:2*cfg.DH+8], cDec)
			copy(din[2*cfg.DH+8:3*cfg.DH+8], ctxDec)
			for ch := 0; ch < 11; ch++ {
				din[3*cfg.DH+8+ch] = canvasUp[ch*n+ci]
			}
			d1 := geluSlice(linear(din, decW1, decB1, len(din), cfg.DecHidden))
			d2 := geluSlice(linear(d1, decW2, decB2, cfg.DecHidden, cfg.DecHidden))
			out := linear(d2, decW3, decB3, cfg.DecHidden, P*P*3)
			for py := 0; py < P; py++ {
				for px := 0; px < P; px++ {
					y := r*P + py
					x := c*P + px
					base := (py*P + px) * 3
					pi := (y*res + x) * 3
					img[pi+0] = sigmoid(out[base+0])
					img[pi+1] = sigmoid(out[base+1])
					img[pi+2] = sigmoid(out[base+2])
				}
			}
		}
	}
	// ---------- debug info ----------
	var routing *RoutingDebug
	if opts.Debug {
		routing = &RoutingDebug{Steps: make([]RoutingStep, cfg.T)}
		for t := 0; t < cfg.T; t++ {
			act := top2Idx(effAll[t])
			routing.Steps[t] = RoutingStep{T: t, DimWeights: qwAll[t], RotWeights: rwAll[t], Effective: effAll[t], Active: act}
		}
	}
	var state StateInfo
	state.CanvasFloats = 704
	state.RawFloats = cfg.RawDim
	state.Tokens = 16
	state.Queries = Q
	if cfg.UseMemory {
		state.MemoryBytes = cfg.NSlots * (cfg.DKey + 4*8*8) * 4
	}
	state.RawBytes = cfg.RawDim*4 + 11*8*8*4
	if cfg.UseCompress {
		state.CompressedBytes = cfg.ZDim*4 + 11*8*8*4
		state.ZDim = cfg.ZDim
	} else {
		state.CompressedBytes = state.RawBytes
		state.ZDim = 0
	}
	out := &ForwardOutput{
		Image: img, Res: res, Tokens: tokens, TokenIDs: ids,
		Retrieval: retrieval, Pairing: pairing, Layout: layoutDebug, Routing: routing,
		Canvas: canvas, CanvasSHA256: canvasSHA(canvas), State: state,
		Queries: Q, NumContent: len(cqs),
	}
	// clamp timing
	tc := time.Now()
	for i := range out.Image {
		if out.Image[i] < 0 {
			out.Image[i] = 0
		}
		if out.Image[i] > 1 {
			out.Image[i] = 1
		}
	}
	out.MSForward = float64(tc.Sub(t0).Microseconds()) / 1000.0
	out.MSClamp = float64(time.Since(tc).Microseconds()) / 1000.0
	return out, nil
}

func toF32(x []float64) []float32 {
	y := make([]float32, len(x))
	for i, v := range x {
		y[i] = float32(v)
	}
	return y
}

func argmax2(x []float32) int {
	if len(x) < 2 || x[0] >= x[1] {
		return 0
	}
	return 1
}

func top2Idx(x []float32) []int {
	a, b := -1, -1
	for i, v := range x {
		if a < 0 || v > x[a] {
			b = a
			a = i
		} else if b < 0 || v > x[b] {
			b = i
		}
	}
	res := []int{}
	if a >= 0 {
		res = append(res, a)
	}
	if b >= 0 {
		res = append(res, b)
	}
	return res
}
