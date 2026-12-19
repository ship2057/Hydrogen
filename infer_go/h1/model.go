// Package h1 implements the Hydrogen H1 offline inference shell.
// Pure Go standard library; no net/* imports. Model format: H1M1 (see DESIGN_H1.md).
package h1

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"sort"
	"strings"
	"unicode"
)

const (
	Magic       = "H1M1"
	HeaderSize  = 64
	TrailerSize = 32
)

type Config struct {
	Model              string  `json:"model"`
	Variant            string  `json:"variant"`
	Res                int     `json:"res"`
	Cells              int     `json:"cells"`
	Patch              int     `json:"patch"`
	D                  int     `json:"D"`
	DModel             int     `json:"d_model"`
	NLayers            int     `json:"n_layers"`
	NHeads             int     `json:"n_heads"`
	FFN                int     `json:"ffn"`
	MaxTokens          int     `json:"max_tokens"`
	DKey               int     `json:"d_key"`
	DH                 int     `json:"d_h"`
	ZDim               int     `json:"z_dim"`
	RawDim             int     `json:"raw_dim"`
	NSlots             int     `json:"n_slots"`
	NQueries           int     `json:"n_queries"`
	TopK               int     `json:"topk"`
	T                  int     `json:"T"`
	MLPHidden          int     `json:"mlp_hidden"`
	InitHidden         int     `json:"init_hidden"`
	DecHidden          int     `json:"dec_hidden"`
	UseMemory          bool    `json:"use_memory"`
	UseCompress        bool    `json:"use_compress"`
	UseHypercube       bool    `json:"use_hypercube"`
	RetTau             float64 `json:"ret_tau"`
	RouteTau           float64 `json:"route_tau"`
	RouteEntropyLambda float64 `json:"route_entropy_lambda"`
	LocalDims          []int   `json:"local_dims"`
}

type TensorInfo struct {
	Name   string `json:"name"`
	Shape  []int  `json:"shape"`
	Offset int    `json:"offset"`
	Numel  int    `json:"numel"`
}

type Manifest struct {
	Format                 string         `json:"format"`
	Model                  string         `json:"model"`
	ModelName              string         `json:"model_name"`
	Variant                string         `json:"variant"`
	ExportedUTC            string         `json:"exported_utc"`
	Config                 Config         `json:"config"`
	NumParams              int            `json:"num_params"`
	WeightsLen             int            `json:"weights_len"`
	WeightsSHA256          string         `json:"weights_sha256"`
	VocabLen               int            `json:"vocab_len"`
	VocabSHA256            string         `json:"vocab_sha256"`
	Tensors                []TensorInfo   `json:"tensors"`
	StateAccounting        map[string]any `json:"state_accounting"`
	SourceCheckpoint       string         `json:"source_checkpoint"`
	SourceCheckpointSHA256 string         `json:"source_checkpoint_sha256"`
	SourceStep             int            `json:"source_step"`
}

type VocabToken struct {
	Text    string `json:"text"`
	Kind    string `json:"kind"`
	Concept string `json:"concept,omitempty"`
	ShapeID *int   `json:"shape_id,omitempty"`
	ColorID *int   `json:"color_id,omitempty"`
	Lang    string `json:"lang,omitempty"`
}

type Vocab struct {
	Version          int          `json:"version"`
	MaxTokens        int          `json:"max_tokens"`
	Tokens           []VocabToken `json:"tokens"`
	ShapeSlotBase    int          `json:"shape_slot_base"`
	ObjcolorSlotBase int          `json:"objcolor_slot_base"`
	BgcolorSlotBase  int          `json:"bgcolor_slot_base"`
	NumSlots         int          `json:"num_slots"`
}

type Header struct {
	Version     uint32
	ManifestLen uint32
	VocabLen    uint32
	WeightsLen  uint64
	TotalLen    uint64
	Flags       uint32
	Reserved    uint32
}

type Model struct {
	Path          string
	Header        Header
	Manifest      Manifest
	Config        Config
	Vocab         Vocab
	Weights       map[string][]float32
	FileSHA256    string
	ContentSHA256 string
	VocabSHA256   string
	WeightsSHA256 string
	ModelBytes    int
	VocabBytes    []byte
	ManifestBytes []byte
	RawWeights    []byte
	Tok           *Tokenizer
}

func le32(b []byte) uint32 { return binary.LittleEndian.Uint32(b) }
func le64(b []byte) uint64 { return binary.LittleEndian.Uint64(b) }

func shaHex(b []byte) string {
	h := sha256.Sum256(b)
	return hex.EncodeToString(h[:])
}

func expectedTensors(cfg Config, vocabSize int) (map[string]int, error) {
	e := map[string]int{}
	add := func(name string, n int) { e[name] = n }
	d := cfg.DModel
	ctxDim := cfg.ZDim
	if !cfg.UseCompress {
		ctxDim = cfg.RawDim
	}
	add("text.emb", vocabSize*d)
	add("text.pos", cfg.MaxTokens*d)
	for i := 0; i < cfg.NLayers; i++ {
		p := fmt.Sprintf("text.layers.%d.", i)
		add(p+"ln1.w", d)
		add(p+"ln1.b", d)
		add(p+"qkv", 3*d*d)
		add(p+"qkv.bias", 3*d)
		add(p+"proj", d*d)
		add(p+"proj.bias", d)
		add(p+"ln2.w", d)
		add(p+"ln2.b", d)
		add(p+"fc1", cfg.FFN*d)
		add(p+"fc1.bias", cfg.FFN)
		add(p+"fc2", d*cfg.FFN)
		add(p+"fc2.bias", d)
	}
	add("text.ln_f.w", d)
	add("text.ln_f.b", d)
	add("text.pool_query", d)
	add("text.q_proj", cfg.DKey*d)
	add("text.q_proj.bias", cfg.DKey)
	add("pair.obj", 2*d)
	add("pair.obj.bias", 2)
	add("pair.bg", 2*d)
	add("pair.bg.bias", 2)
	add("layout", 5*d)
	add("layout.bias", 5)
	add("mem.keys", cfg.NSlots*cfg.DKey)
	add("mem.values", cfg.NSlots*4*8*8)
	if cfg.UseCompress {
		add("compress.fc1", 256*cfg.RawDim)
		add("compress.fc1.bias", 256)
		add("compress.fc2", cfg.ZDim*256)
		add("compress.fc2.bias", cfg.ZDim)
	}
	add("init.ctx", cfg.DH*ctxDim)
	add("init.ctx.bias", cfg.DH)
	add("init.c", cfg.DH*d)
	add("init.c.bias", cfg.DH)
	add("init.fc1", cfg.InitHidden*(11+2*cfg.DH+8))
	add("init.fc1.bias", cfg.InitHidden)
	add("init.fc2", cfg.DH*cfg.InitHidden)
	add("init.fc2.bias", cfg.DH)
	add("route.fc1", 128*ctxDim)
	add("route.fc1.bias", 128)
	add("route.fc2", cfg.T*2*cfg.D*128)
	add("route.fc2.bias", cfg.T*2*cfg.D)
	add("film.fc1", 128*ctxDim)
	add("film.fc1.bias", 128)
	add("film.fc2", cfg.T*2*cfg.DH*128)
	add("film.fc2.bias", cfg.T*2*cfg.DH)
	add("hyper.w_msg", cfg.DH*cfg.DH)
	add("hyper.ln.w", cfg.DH)
	add("hyper.ln.b", cfg.DH)
	add("hyper.fc1", cfg.MLPHidden*cfg.DH)
	add("hyper.fc1.bias", cfg.MLPHidden)
	add("hyper.fc2", cfg.DH*cfg.MLPHidden)
	add("hyper.fc2.bias", cfg.DH)
	add("hyper.alpha", 1)
	add("dec.ctx", cfg.DH*ctxDim)
	add("dec.ctx.bias", cfg.DH)
	add("dec.c", cfg.DH*d)
	add("dec.c.bias", cfg.DH)
	add("dec.fc1", cfg.DecHidden*(3*cfg.DH+19))
	add("dec.fc1.bias", cfg.DecHidden)
	add("dec.fc2", cfg.DecHidden*cfg.DecHidden)
	add("dec.fc2.bias", cfg.DecHidden)
	add("dec.fc3", cfg.Patch*cfg.Patch*3*cfg.DecHidden)
	add("dec.fc3.bias", cfg.Patch*cfg.Patch*3)
	_ = ctxDim
	return e, nil
}

func LoadModel(path string) (*Model, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read model: %w", err)
	}
	m := &Model{Path: path, ModelBytes: len(raw)}
	if len(raw) < HeaderSize+TrailerSize {
		return nil, fmt.Errorf("model too small: %d bytes", len(raw))
	}
	if string(raw[:4]) != Magic {
		return nil, fmt.Errorf("bad magic %q (want %q)", string(raw[:4]), Magic)
	}
	h := Header{
		Version: le32(raw[4:8]), ManifestLen: le32(raw[8:12]), VocabLen: le32(raw[12:16]),
		WeightsLen: le64(raw[16:24]), TotalLen: le64(raw[24:32]), Flags: le32(raw[32:36]), Reserved: le32(raw[36:40]),
	}
	m.Header = h
	if h.Version != 1 {
		return nil, fmt.Errorf("unsupported version %d", h.Version)
	}
	total := uint64(HeaderSize) + uint64(h.ManifestLen) + uint64(h.VocabLen) + h.WeightsLen + TrailerSize
	if total != h.TotalLen || int(total) != len(raw) {
		return nil, fmt.Errorf("length mismatch: header total=%d computed=%d file=%d", h.TotalLen, total, len(raw))
	}
	off := HeaderSize
	manBytes := raw[off : off+int(h.ManifestLen)]
	off += int(h.ManifestLen)
	vocBytes := raw[off : off+int(h.VocabLen)]
	off += int(h.VocabLen)
	wtBytes := raw[off : off+int(h.WeightsLen)]
	off += int(h.WeightsLen)
	trailer := raw[off : off+TrailerSize]
	content := raw[:len(raw)-TrailerSize]
	m.ContentSHA256 = hex.EncodeToString(trailer)
	if shaHex(content) != m.ContentSHA256 {
		return nil, fmt.Errorf("trailer sha256 mismatch: trailer=%s computed=%s", m.ContentSHA256, shaHex(content))
	}
	m.FileSHA256 = shaHex(raw)
	m.VocabBytes = vocBytes
	m.ManifestBytes = manBytes
	m.RawWeights = wtBytes
	var man Manifest
	if err := json.Unmarshal(manBytes, &man); err != nil {
		return nil, fmt.Errorf("manifest json: %w", err)
	}
	m.Manifest = man
	m.Config = man.Config
	cfg := m.Config
	if cfg.Res != 128 && cfg.Res != 256 {
		return nil, fmt.Errorf("unsupported res %d", cfg.Res)
	}
	if cfg.Cells*cfg.Patch != cfg.Res {
		return nil, fmt.Errorf("cells*patch != res (%d*%d!=%d)", cfg.Cells, cfg.Patch, cfg.Res)
	}
	if (1 << cfg.D) != cfg.Cells*cfg.Cells {
		return nil, fmt.Errorf("D=%d inconsistent with cells=%d", cfg.D, cfg.Cells)
	}
	if cfg.Res == 128 && cfg.Cells != 16 {
		return nil, fmt.Errorf("unexpected 128 config cells=%d (want 16)", cfg.Cells)
	}
	if cfg.Res == 256 && cfg.Cells != 32 {
		return nil, fmt.Errorf("unexpected 256 config cells=%d (want 32)", cfg.Cells)
	}
	var voc Vocab
	if err := json.Unmarshal(vocBytes, &voc); err != nil {
		return nil, fmt.Errorf("vocab json: %w", err)
	}
	m.Vocab = voc
	m.VocabSHA256 = shaHex(vocBytes)
	if man.VocabSHA256 != "" && man.VocabSHA256 != m.VocabSHA256 {
		return nil, fmt.Errorf("vocab_sha256 mismatch: manifest=%s computed=%s", man.VocabSHA256, m.VocabSHA256)
	}
	m.WeightsSHA256 = shaHex(wtBytes)
	if man.WeightsSHA256 != "" && man.WeightsSHA256 != m.WeightsSHA256 {
		return nil, fmt.Errorf("weights_sha256 mismatch: manifest=%s computed=%s", man.WeightsSHA256, m.WeightsSHA256)
	}
	if man.WeightsLen != int(h.WeightsLen) {
		return nil, fmt.Errorf("manifest weights_len=%d != header %d", man.WeightsLen, h.WeightsLen)
	}
	if int(h.VocabLen) != len(vocBytes) {
		return nil, fmt.Errorf("vocab_len mismatch")
	}
	if cfg.TopK > 16 || cfg.TopK < 1 {
		return nil, fmt.Errorf("invalid topk %d", cfg.TopK)
	}
	if cfg.NQueries < 1 || cfg.NQueries > 8 {
		return nil, fmt.Errorf("invalid n_queries %d", cfg.NQueries)
	}
	exp, _ := expectedTensors(cfg, len(voc.Tokens))
	m.Weights = make(map[string][]float32, len(exp))
	seen := map[string]bool{}
	totalParams := 0
	nfloats := int(h.WeightsLen) / 4
	if int(h.WeightsLen)%4 != 0 {
		return nil, fmt.Errorf("weights_len %d not multiple of 4", h.WeightsLen)
	}
	offsetToName := map[int]string{}
	for _, ti := range man.Tensors {
		if ti.Offset < 0 || ti.Numel < 0 || ti.Offset+ti.Numel > nfloats {
			return nil, fmt.Errorf("tensor %s out of range: off=%d numel=%d nfloats=%d", ti.Name, ti.Offset, ti.Numel, nfloats)
		}
		if _, dup := seen[ti.Name]; dup {
			return nil, fmt.Errorf("duplicate tensor %s", ti.Name)
		}
		if _, dup := offsetToName[ti.Offset]; dup {
			return nil, fmt.Errorf("overlapping tensor offset %d", ti.Offset)
		}
		offsetToName[ti.Offset] = ti.Name
		seen[ti.Name] = true
		want, ok := exp[ti.Name]
		if !ok {
			return nil, fmt.Errorf("unexpected tensor %s in manifest", ti.Name)
		}
		if want != ti.Numel {
			return nil, fmt.Errorf("tensor %s numel=%d want %d", ti.Name, ti.Numel, want)
		}
		arr := make([]float32, ti.Numel)
		base := ti.Offset * 4
		for i := 0; i < ti.Numel; i++ {
			v := math.Float32frombits(binary.LittleEndian.Uint32(wtBytes[base+i*4 : base+i*4+4]))
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				return nil, fmt.Errorf("non-finite weight %s[%d]", ti.Name, i)
			}
			arr[i] = v
		}
		m.Weights[ti.Name] = arr
		totalParams += ti.Numel
	}
	for name := range exp {
		if !seen[name] {
			return nil, fmt.Errorf("missing tensor %s", name)
		}
	}
	if totalParams != man.NumParams {
		return nil, fmt.Errorf("param count %d != manifest %d", totalParams, man.NumParams)
	}
	if man.Format != "H1M1" {
		return nil, fmt.Errorf("manifest format %q != H1M1", man.Format)
	}
	m.Tok = NewTokenizer(&m.Vocab)
	return m, nil
}

func (m *Model) T(name string) []float32 {
	w, ok := m.Weights[name]
	if !ok {
		panic("missing tensor " + name)
	}
	return w
}

// ---------- tokenizer (must mirror train_export/vocab.py) ----------

type Tokenizer struct {
	Vocab      *Vocab
	TextToID   map[string]int
	PadID      int
	UnkID      int
	ZhKeys     []string
	EnKeys     map[string]bool
	ContentIDs map[int]bool
	ShapeIDs   map[int]bool
	ColorIDs   map[int]bool
	MaxTokens  int
}

func NewTokenizer(v *Vocab) *Tokenizer {
	t := &Tokenizer{Vocab: v, TextToID: map[string]int{}, EnKeys: map[string]bool{},
		ContentIDs: map[int]bool{}, ShapeIDs: map[int]bool{}, ColorIDs: map[int]bool{}}
	t.MaxTokens = v.MaxTokens
	if t.MaxTokens <= 0 {
		t.MaxTokens = 16
	}
	for i, tok := range v.Tokens {
		t.TextToID[tok.Text] = i
		if tok.Kind == "shape" {
			t.ContentIDs[i] = true
			t.ShapeIDs[i] = true
		}
		if tok.Kind == "color" {
			t.ContentIDs[i] = true
			t.ColorIDs[i] = true
		}
		hasCJK := false
		for _, r := range tok.Text {
			if r >= 0x4e00 && r <= 0x9fff {
				hasCJK = true
			}
		}
		if hasCJK {
			t.ZhKeys = append(t.ZhKeys, tok.Text)
		} else if isASCIIAlpha(tok.Text) {
			t.EnKeys[tok.Text] = true
		}
	}
	sort.SliceStable(t.ZhKeys, func(i, j int) bool {
		li, lj := len([]rune(t.ZhKeys[i])), len([]rune(t.ZhKeys[j]))
		if li != lj {
			return li > lj
		}
		return t.ZhKeys[i] < t.ZhKeys[j]
	})
	t.PadID = t.TextToID["<pad>"]
	t.UnkID = t.TextToID["<unk>"]
	return t
}

func isASCIIAlpha(s string) bool {
	if s == "" {
		return false
	}
	for _, r := range s {
		if r > 127 || !unicode.IsLetter(r) {
			return false
		}
	}
	return true
}

func normChar(r rune) rune {
	if r >= 0xFF01 && r <= 0xFF5E {
		return r - 0xFEE0
	}
	if r == 0x3000 {
		return ' '
	}
	return r
}

func (t *Tokenizer) Tokenize(text string) []int {
	rs := []rune(text)
	for i := range rs {
		rs[i] = unicode.ToLower(normChar(rs[i]))
	}
	var ids []int
	i := 0
	for i < len(rs) && len(ids) < t.MaxTokens {
		r := rs[i]
		if r < 128 && (unicode.IsLetter(r) || unicode.IsDigit(r)) {
			j := i
			for j < len(rs) && rs[j] < 128 && (unicode.IsLetter(rs[j]) || unicode.IsDigit(rs[j])) {
				j++
			}
			w := string(rs[i:j])
			allDigits := true
			for _, c := range w {
				if c < '0' || c > '9' {
					allDigits = false
				}
			}
			if allDigits {
				if id, ok := t.TextToID[w]; ok {
					ids = append(ids, id)
				} else {
					ids = append(ids, t.UnkID)
				}
			} else {
				ids = append(ids, t.enWord(w))
			}
			i = j
			continue
		}
		matched := false
		for _, k := range t.ZhKeys {
			kr := []rune(k)
			if i+len(kr) <= len(rs) {
				ok := true
				for x := range kr {
					if rs[i+x] != kr[x] {
						ok = false
						break
					}
				}
				if ok {
					ids = append(ids, t.TextToID[k])
					i += len(kr)
					matched = true
					break
				}
			}
		}
		if matched {
			continue
		}
		if unicode.IsSpace(r) || !unicode.IsLetter(r) && !unicode.IsDigit(r) {
			i++
			continue
		}
		if r >= 0x4e00 && r <= 0x9fff {
			ids = append(ids, t.UnkID)
		}
		i++
	}
	return ids
}

func (t *Tokenizer) enWord(w string) int {
	if id, ok := t.TextToID[w]; ok && t.EnKeys[w] {
		return id
	}
	if strings.HasSuffix(w, "es") {
		if id, ok := t.TextToID[w[:len(w)-2]]; ok && t.EnKeys[w[:len(w)-2]] {
			return id
		}
	}
	if strings.HasSuffix(w, "s") {
		if id, ok := t.TextToID[w[:len(w)-1]]; ok && t.EnKeys[w[:len(w)-1]] {
			return id
		}
	}
	return t.UnkID
}

// ValidatePrompt tokenizes and rejects empty / no known shape prompts.
func (t *Tokenizer) ValidatePrompt(prompt string) ([]int, error) {
	if strings.TrimSpace(prompt) == "" {
		return nil, fmt.Errorf("empty prompt: please provide a short Chinese/English prompt containing a supported shape word")
	}
	ids := t.Tokenize(prompt)
	hasShape := false
	nContent := 0
	for _, id := range ids {
		if t.ContentIDs[id] {
			nContent++
		}
		if t.ShapeIDs[id] {
			hasShape = true
		}
	}
	if nContent == 0 {
		return nil, fmt.Errorf("no known content word in prompt %q (supported shapes: circle/ring/square/triangle/diamond/star/heart/cross/plus/hexagon/stripes/checker/dots and Chinese aliases; colors: red/blue/green/yellow/purple/orange/cyan/pink/white/black and Chinese aliases)", prompt)
	}
	if !hasShape {
		return nil, fmt.Errorf("no known shape word in prompt %q (supported shapes: circle/ring/square/triangle/diamond/star/heart/cross/plus/hexagon/stripes/checker/dots; Chinese: 圆/圆环/方块/三角/菱形/星形/爱心/十字/加号/六边形/条纹/网格/圆点)", prompt)
	}
	return ids, nil
}

func (m *Model) ConfigSummary() map[string]any {
	c := m.Config
	return map[string]any{
		"model": c.Model, "variant": c.Variant, "res": c.Res, "cells": c.Cells, "patch": c.Patch,
		"D": c.D, "d_model": c.DModel, "n_layers": c.NLayers, "n_heads": c.NHeads, "ffn": c.FFN,
		"max_tokens": c.MaxTokens, "d_key": c.DKey, "d_h": c.DH, "z_dim": c.ZDim, "raw_dim": c.RawDim,
		"n_slots": c.NSlots, "n_queries": c.NQueries, "topk": c.TopK, "T": c.T, "mlp_hidden": c.MLPHidden,
		"init_hidden": c.InitHidden, "dec_hidden": c.DecHidden,
		"use_memory": c.UseMemory, "use_compress": c.UseCompress, "use_hypercube": c.UseHypercube,
		"ret_tau": c.RetTau, "route_tau": c.RouteTau,
	}
}
