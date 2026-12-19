// Package h2m loads Hydrogen H2 tiny-LLM model files (.h2m).
//
// Format (H2M1, see llm_from_scratch/SPEC.md):
//
//	header 64B LE: magic "H2M1" | version u32 | manifest_len u32 | weights_len u32 |
//	               total_len u32 | dtype u32 (0=f32, 1=f16, 2=bf16) | reserved[40]
//	manifest JSON (UTF-8)
//	weights blob (row-major, F32 LE; tensors referenced by byte offset)
//	trailer 32B: sha256(header || manifest || weights)
//
// Pure Go stdlib; no network, no cgo.
package h2m

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"strings"
)

const (
	Magic       = "H2M1"
	Version     = 1
	HeaderSize  = 64
	TrailerSize = 32
	DTypeF32    = 0
	DTypeF16    = 1
	DTypeBF16   = 2
)

type TensorSpec struct {
	Name   string `json:"name"`
	Shape  []int  `json:"shape"`
	Offset int64  `json:"offset"` // byte offset into weights blob (auto-detected if element offsets)
	Numel  int64  `json:"numel"`
	DType  string `json:"dtype,omitempty"`
}

type RefinerConfig struct {
	Enabled bool   `json:"enabled"`
	Kind    string `json:"kind,omitempty"`
	Dim     int    `json:"dim,omitempty"`
	Hidden  int    `json:"hidden,omitempty"`
	Layers  int    `json:"layers,omitempty"`
	Steps   int    `json:"steps,omitempty"`
	Mode    string `json:"mode,omitempty"`
}

type Config struct {
	VocabSize      int            `json:"vocab_size"`
	DModel         int            `json:"d_model"`
	NLayers        int            `json:"n_layers"`
	NHeads         int            `json:"n_heads"`
	NKVHeads       int            `json:"n_kv_heads"`
	HeadDim        int            `json:"head_dim"`
	FFNDim         int            `json:"ffn_dim"`
	RopeTheta      float64        `json:"rope_theta"`
	MaxSeq         int            `json:"max_seq"`
	NormEps        float64        `json:"norm_eps"`
	TieEmbeddings  bool           `json:"tie_embeddings"`
	BosID          int            `json:"bos_id"`
	EosID          int            `json:"eos_id"`
	PadID          int            `json:"pad_id"`
	UnkID          int            `json:"unk_id"`
	RopeStyle      string         `json:"rope_style"`
	SwiGLU         string         `json:"swiglu"`
	QKVBias        bool           `json:"qkv_bias"`
	UseRefiner     bool           `json:"use_refiner,omitempty"`
	RefinerNodes   int            `json:"refiner_nodes,omitempty"`
	RefinerDim     int            `json:"refiner_dim,omitempty"`
	RefinerSteps   int            `json:"refiner_steps,omitempty"`
	RefinerRouting string         `json:"refiner_routing,omitempty"`
	RefinerTau     float64        `json:"refiner_tau,omitempty"`
	Variant        string         `json:"variant,omitempty"`
	Name           string         `json:"name,omitempty"`
	T              int            `json:"T,omitempty"`
	D              int            `json:"D,omitempty"`
	Cells          int            `json:"cells,omitempty"`
	Patch          int            `json:"patch,omitempty"`
	Refiner        *RefinerConfig `json:"refiner,omitempty"`
}

type TokenizerSpec struct {
	Type       string         `json:"type"` // byte_bpe | char | byte
	VocabSize  int            `json:"vocab_size,omitempty"`
	ByteOffset int            `json:"byte_offset,omitempty"`
	MergeBase  int            `json:"merge_base,omitempty"`
	Merges     [][]int        `json:"merges,omitempty"`
	Vocab      []string       `json:"vocab,omitempty"`
	Special    map[string]int `json:"special,omitempty"`
}

type Manifest struct {
	Format         string          `json:"format"`
	ModelName      string          `json:"model_name,omitempty"`
	VariantTop     string          `json:"variant,omitempty"`
	Family         string          `json:"family,omitempty"`
	License        string          `json:"license,omitempty"`
	ParamsTop      int64           `json:"params,omitempty"`
	BackboneParams int64           `json:"backbone_params,omitempty"`
	RefinerParams  int64           `json:"refiner_params,omitempty"`
	Config         Config          `json:"config"`
	ConfigRaw      json.RawMessage `json:"-"`
	Tokenizer      TokenizerSpec   `json:"tokenizer"`
	Tensors        []TensorSpec    `json:"tensors"`
	NumParams      int64           `json:"num_params"`
	WeightsSHA256  string          `json:"weights_sha256"`
	VocabSHA256    string          `json:"vocab_sha256,omitempty"`
}

// Tensor is a resolved view into the decoded float32 weight array.
type Tensor struct {
	Name  string
	Shape []int
	Data  []float32
	Numel int64
}

type Model struct {
	Path        string
	FileBytes   int64
	FileSHA256  string
	ContentSHA  string // trailer = sha256(header||manifest||weights)
	WeightsSHA  string // sha256(weights blob) == manifest.weights_sha256
	HeaderRaw   []byte
	ManifestRaw []byte
	Manifest    Manifest
	Config      Config
	Tensors     map[string]*Tensor
	Order       []string
	HeaderVer   uint32
	DType       uint32
}

func shaHex(b []byte) string {
	h := sha256.Sum256(b)
	return hex.EncodeToString(h[:])
}

// Load reads, validates and decodes a .h2m file.
func Load(path string) (*Model, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	if len(raw) < HeaderSize+TrailerSize {
		return nil, fmt.Errorf("file too small: %d bytes", len(raw))
	}
	hdr := raw[:HeaderSize]
	if string(hdr[:4]) != Magic {
		return nil, fmt.Errorf("bad magic %q (want %q)", string(hdr[:4]), Magic)
	}
	ver := binary.LittleEndian.Uint32(hdr[4:8])
	manLen := int(binary.LittleEndian.Uint32(hdr[8:12]))
	wtLen := int(binary.LittleEndian.Uint32(hdr[12:16]))
	totLen := int(binary.LittleEndian.Uint32(hdr[16:20]))
	dtype := binary.LittleEndian.Uint32(hdr[20:24])
	if ver != Version {
		return nil, fmt.Errorf("unsupported version %d", ver)
	}
	if dtype > DTypeBF16 {
		return nil, fmt.Errorf("unsupported dtype %d", dtype)
	}
	if manLen <= 0 || wtLen < 0 || manLen+wtLen+HeaderSize+TrailerSize != len(raw) {
		return nil, fmt.Errorf("length mismatch: manifest=%d weights=%d file=%d", manLen, wtLen, len(raw))
	}
	if totLen != len(raw) {
		return nil, fmt.Errorf("header total_len=%d != file size %d", totLen, len(raw))
	}
	manRaw := raw[HeaderSize : HeaderSize+manLen]
	wtRaw := raw[HeaderSize+manLen : HeaderSize+manLen+wtLen]
	trailer := raw[len(raw)-TrailerSize:]
	wantTrailer := sha256.Sum256(raw[:len(raw)-TrailerSize])
	if string(trailer) != string(wantTrailer[:]) {
		return nil, fmt.Errorf("trailer sha256 mismatch (content corrupted)")
	}
	var man Manifest
	if err := json.Unmarshal(manRaw, &man); err != nil {
		return nil, fmt.Errorf("manifest JSON: %w", err)
	}
	var cfgWrap struct {
		Config json.RawMessage `json:"config"`
	}
	if err := json.Unmarshal(manRaw, &cfgWrap); err != nil {
		return nil, fmt.Errorf("manifest config raw: %w", err)
	}
	man.ConfigRaw = cfgWrap.Config
	if len(man.ConfigRaw) > 0 {
		if err := json.Unmarshal(man.ConfigRaw, &man.Config); err != nil {
			return nil, fmt.Errorf("config JSON: %w", err)
		}
	}
	cfg := man.Config
	if cfg.VocabSize <= 0 || cfg.DModel <= 0 || cfg.NLayers <= 0 || cfg.NHeads <= 0 || cfg.FFNDim <= 0 {
		return nil, fmt.Errorf("incomplete config: %+v", cfg)
	}
	if cfg.HeadDim <= 0 {
		if cfg.NHeads > 0 && cfg.DModel%cfg.NHeads == 0 {
			cfg.HeadDim = cfg.DModel / cfg.NHeads
		} else {
			return nil, errors.New("config head_dim missing")
		}
	}
	if cfg.NKVHeads <= 0 {
		cfg.NKVHeads = cfg.NHeads
	}
	if cfg.RopeTheta <= 0 {
		cfg.RopeTheta = 10000.0
	}
	if cfg.NormEps <= 0 {
		cfg.NormEps = 1e-5
	}
	if cfg.MaxSeq <= 0 {
		cfg.MaxSeq = 512
	}
	if cfg.RopeStyle == "" {
		cfg.RopeStyle = "half"
	}
	if cfg.SwiGLU == "" {
		cfg.SwiGLU = "gate_up"
	}
	man.Config = cfg
	wantW := shaHex(wtRaw)
	if man.WeightsSHA256 != "" && !strings.EqualFold(man.WeightsSHA256, wantW) {
		return nil, fmt.Errorf("weights_sha256 mismatch: manifest=%s actual=%s", man.WeightsSHA256, wantW)
	}
	m := &Model{
		Path: path, FileBytes: int64(len(raw)), FileSHA256: shaHex(raw), ContentSHA: shaHex(trailer),
		WeightsSHA: wantW, HeaderRaw: append([]byte{}, hdr...), ManifestRaw: append([]byte{}, manRaw...),
		Manifest: man, Config: cfg, Tensors: map[string]*Tensor{}, HeaderVer: ver, DType: dtype,
	}
	dec, err := decodeWeights(wtRaw, dtype)
	if err != nil {
		return nil, err
	}
	// resolve tensor offsets: bytes (preferred) or elements (fallback heuristic)
	byteOffsets := true
	for _, t := range man.Tensors {
		n := t.Numel
		if n <= 0 {
			n = numel(t.Shape)
		}
		if t.Offset < 0 || t.Offset%4 != 0 || t.Offset+n*4 > int64(len(wtRaw)) {
			byteOffsets = false
			break
		}
	}
	for _, t := range man.Tensors {
		n := t.Numel
		if n <= 0 {
			n = numel(t.Shape)
		}
		var start int64
		if byteOffsets {
			start = t.Offset / 4
		} else {
			start = t.Offset
		}
		if start < 0 || start+n > int64(len(dec)) {
			return nil, fmt.Errorf("tensor %s out of range: offset=%d numel=%d weights=%d", t.Name, start, n, len(dec))
		}
		tt := &Tensor{Name: t.Name, Shape: append([]int{}, t.Shape...), Data: dec[start : start+n], Numel: n}
		m.Tensors[t.Name] = tt
		m.Order = append(m.Order, t.Name)
	}
	return m, nil
}

func numel(shape []int) int64 {
	if len(shape) == 0 {
		return 0
	}
	n := int64(1)
	for _, s := range shape {
		n *= int64(s)
	}
	return n
}

func decodeWeights(b []byte, dtype uint32) ([]float32, error) {
	switch dtype {
	case DTypeF32:
		if len(b)%4 != 0 {
			return nil, fmt.Errorf("f32 weights len %d not multiple of 4", len(b))
		}
		out := make([]float32, len(b)/4)
		for i := range out {
			out[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[i*4 : i*4+4]))
		}
		return out, nil
	case DTypeF16:
		if len(b)%2 != 0 {
			return nil, fmt.Errorf("f16 weights len %d not multiple of 2", len(b))
		}
		out := make([]float32, len(b)/2)
		for i := range out {
			out[i] = halfToFloat(binary.LittleEndian.Uint16(b[i*2 : i*2+2]))
		}
		return out, nil
	case DTypeBF16:
		if len(b)%2 != 0 {
			return nil, fmt.Errorf("bf16 weights len %d not multiple of 2", len(b))
		}
		out := make([]float32, len(b)/2)
		for i := range out {
			out[i] = math.Float32frombits(uint32(binary.LittleEndian.Uint16(b[i*2:i*2+2])) << 16)
		}
		return out, nil
	}
	return nil, fmt.Errorf("unsupported dtype %d", dtype)
}

func halfToFloat(h uint16) float32 {
	sign := uint32(h>>15) << 31
	exp := uint32((h >> 10) & 0x1f)
	frac := uint32(h & 0x3ff)
	var bits uint32
	switch exp {
	case 0:
		if frac == 0 {
			bits = sign
		} else {
			e := int32(-14)
			for frac&0x400 == 0 {
				frac <<= 1
				e--
			}
			frac &= 0x3ff
			bits = sign | uint32(e+127)<<23 | frac<<13
		}
	case 31:
		bits = sign | 0x7f800000 | frac<<13
	default:
		bits = sign | (exp-15+127)<<23 | frac<<13
	}
	return math.Float32frombits(bits)
}

// NonFiniteCount counts NaN/Inf values across all tensors.
func (m *Model) NonFiniteCount() int {
	n := 0
	for _, t := range m.Tensors {
		for _, v := range t.Data {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				n++
			}
		}
	}
	return n
}

// TotalParams sums tensor numels.
func (m *Model) TotalParams() int64 {
	var n int64
	for _, t := range m.Tensors {
		n += t.Numel
	}
	return n
}

// ParamCountDeclared returns the manifest-level parameter count (params or num_params).
func (m *Model) ParamCountDeclared() int64 {
	if m.Manifest.ParamsTop > 0 {
		return m.Manifest.ParamsTop
	}
	return m.Manifest.NumParams
}

// ParamCountNoBuffers sums tensor numels excluding known non-parameter buffers (refiner.rand_route).
func (m *Model) ParamCountNoBuffers() int64 {
	var n int64
	for name, t := range m.Tensors {
		if strings.HasSuffix(name, "rand_route") {
			continue
		}
		n += t.Numel
	}
	return n
}
