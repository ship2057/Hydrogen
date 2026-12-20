// Package ir contains the strict H6 IR v0.1 schema, reference VM, and state frames.
// No attention, no KV, no LLM; all state is explicit.
package ir

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"regexp"
	"sort"
	"strings"
)

const IRVersion = "h6-ir/0.1"
const StateSchema = "h6-state/0.1"
const H6SStateSchema = "h6s-state/0.1"

var regRe = regexp.MustCompile(`^[A-Za-z_][A-Za-z0-9_]*$`)

type Program struct {
	IRVersion string
	ProgramID string
	ModuleID  string
	Inputs    []string
	Code      []map[string]any
	Metadata  map[string]any
}

type Frame map[string]any

type Bus interface {
	Send(Frame) error
	Recv(module, channel string) (*Frame, bool)
}

func decode(v any) (any, error) {
	switch x := v.(type) {
	case json.Number:
		s := x.String()
		if strings.ContainsAny(s, ".eE") {
			f, err := x.Float64()
			if err != nil {
				return nil, err
			}
			return f, nil
		}
		i, err := x.Int64()
		if err != nil {
			return nil, err
		}
		return i, nil
	case []any:
		out := make([]any, len(x))
		for i, e := range x {
			y, err := decode(e)
			if err != nil {
				return nil, err
			}
			out[i] = y
		}
		return out, nil
	case map[string]any:
		out := make(map[string]any, len(x))
		for k, e := range x {
			y, err := decode(e)
			if err != nil {
				return nil, err
			}
			out[k] = y
		}
		return out, nil
	default:
		return v, nil
	}
}

func DecodeJSON(data []byte) (any, error) {
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.UseNumber()
	var v any
	if err := dec.Decode(&v); err != nil {
		return nil, err
	}
	return decode(v)
}

// CanonicalJSON is compact, sorted-key, UTF-8, no HTML escaping.
func CanonicalJSON(v any) ([]byte, error) {
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	enc.SetIndent("", "")
	if err := enc.Encode(v); err != nil {
		return nil, err
	}
	return bytes.TrimSuffix(buf.Bytes(), []byte("\n")), nil
}

func sha(s []byte) string { h := sha256.Sum256(s); return hex.EncodeToString(h[:]) }

func ProgramDigest(p any) (string, error) {
	b, err := CanonicalJSON(p)
	if err != nil {
		return "", err
	}
	return sha(b), nil
}

func isReg(s string) bool { return regRe.MatchString(s) }

func asMap(v any) (map[string]any, bool) { m, ok := v.(map[string]any); return m, ok }
func asSlice(v any) ([]any, bool)        { s, ok := v.([]any); return s, ok }
func asString(v any) (string, bool)      { s, ok := v.(string); return s, ok }
func asInt(v any) (int64, bool)          { i, ok := v.(int64); return i, ok }
func isScalar(v any) bool {
	switch v.(type) {
	case nil, bool, int64, string:
		return true
	}
	return false
}

var opFields = map[string]map[string]bool{
	"const": {"dst": true, "value": true}, "copy": {"dst": true, "src": true},
	"load": {"dst": true, "base": true, "index": true}, "store": {"base": true, "index": true, "src": true},
	"add": {"dst": true, "a": true, "b": true}, "sub": {"dst": true, "a": true, "b": true},
	"mul": {"dst": true, "a": true, "b": true}, "xor": {"dst": true, "a": true, "b": true},
	"eq": {"dst": true, "a": true, "b": true}, "ne": {"dst": true, "a": true, "b": true},
	"lt": {"dst": true, "a": true, "b": true}, "le": {"dst": true, "a": true, "b": true},
	"gt": {"dst": true, "a": true, "b": true}, "ge": {"dst": true, "a": true, "b": true},
	"jmp": {"target": true}, "jz": {"cond": true, "target": true}, "jnz": {"cond": true, "target": true},
	"push": {"src": true}, "pop": {"dst": true},
	"send": {"channel": true, "src": true, "dst": true}, "recv": {"channel": true, "dst": true},
	"emit": {"src": true}, "halt": {"reg": true}, "abstain": {"reason": true}, "nop": {},
}

func checkReg(m map[string]any, k string, idx int) error {
	v, ok := m[k]
	s, ok2 := asString(v)
	if !ok || !ok2 || !isReg(s) {
		return fmt.Errorf("instruction %d: %s must be register", idx, k)
	}
	return nil
}

func validateProgramValue(p any) error {
	m, ok := asMap(p)
	if !ok {
		return errors.New("program must be object")
	}
	required := []string{"ir_version", "program_id", "module_id", "inputs", "code"}
	for _, k := range required {
		if _, ok := m[k]; !ok {
			return fmt.Errorf("program missing %s", k)
		}
	}
	for k := range m {
		if k != "ir_version" && k != "program_id" && k != "module_id" && k != "inputs" && k != "code" && k != "metadata" {
			return fmt.Errorf("program unknown field %s", k)
		}
	}
	iv, _ := asString(m["ir_version"])
	if iv != IRVersion {
		return fmt.Errorf("unsupported ir_version %q", iv)
	}
	for _, k := range []string{"program_id", "module_id"} {
		s, ok := asString(m[k])
		if !ok || s == "" {
			return fmt.Errorf("%s must be non-empty string", k)
		}
	}
	ins, ok := asSlice(m["inputs"])
	if !ok {
		return errors.New("inputs must be list")
	}
	seen := map[string]bool{}
	for _, v := range ins {
		s, ok := asString(v)
		if !ok || !isReg(s) || seen[s] {
			return errors.New("inputs must be unique register names")
		}
		seen[s] = true
	}
	code, ok := asSlice(m["code"])
	if !ok || len(code) == 0 {
		return errors.New("code must be non-empty list")
	}
	if len(code) > 10000 {
		return errors.New("code too long")
	}
	if md, ok := m["metadata"]; ok {
		if _, ok := asMap(md); !ok {
			return errors.New("metadata must be object")
		}
	}
	n := len(code)
	for i, raw := range code {
		im, ok := asMap(raw)
		if !ok {
			return fmt.Errorf("instruction %d must be object", i)
		}
		opv, ok := im["op"]
		op, ok2 := asString(opv)
		if !ok || !ok2 {
			return fmt.Errorf("instruction %d op missing", i)
		}
		fields, ok := opFields[op]
		if !ok {
			return fmt.Errorf("instruction %d unknown op %q", i, op)
		}
		present := map[string]bool{}
		for k := range im {
			if k != "op" {
				present[k] = true
			}
		}
		if len(present) != len(fields) {
			return fmt.Errorf("instruction %d %s fields mismatch", i, op)
		}
		for k := range fields {
			if !present[k] {
				return fmt.Errorf("instruction %d %s missing %s", i, op, k)
			}
		}
		for k := range present {
			if !fields[k] {
				return fmt.Errorf("instruction %d %s unknown field %s", i, op, k)
			}
		}
		switch op {
		case "const":
			if err := checkReg(im, "dst", i); err != nil {
				return err
			}
			if !isScalar(im["value"]) {
				return fmt.Errorf("instruction %d const value must be scalar", i)
			}
		case "copy":
			if err := checkReg(im, "dst", i); err != nil {
				return err
			}
			if err := checkReg(im, "src", i); err != nil {
				return err
			}
		case "emit", "push":
			if err := checkReg(im, "src", i); err != nil {
				return err
			}
		case "add", "sub", "mul", "xor", "eq", "ne", "lt", "le", "gt", "ge":
			for _, k := range []string{"dst", "a", "b"} {
				if err := checkReg(im, k, i); err != nil {
					return err
				}
			}
		case "jmp":
			t, ok := asInt(im["target"])
			if !ok || t < 0 || t >= int64(n) {
				return fmt.Errorf("instruction %d target out of range", i)
			}
		case "jz", "jnz":
			if err := checkReg(im, "cond", i); err != nil {
				return err
			}
			t, ok := asInt(im["target"])
			if !ok || t < 0 || t >= int64(n) {
				return fmt.Errorf("instruction %d target out of range", i)
			}
		case "load":
			for _, k := range []string{"dst", "base", "index"} {
				if err := checkReg(im, k, i); err != nil {
					return err
				}
			}
		case "store":
			for _, k := range []string{"base", "index", "src"} {
				if err := checkReg(im, k, i); err != nil {
					return err
				}
			}
		case "pop":
			if err := checkReg(im, "dst", i); err != nil {
				return err
			}
		case "send":
			ch, ok := asString(im["channel"])
			if !ok || ch == "" {
				return fmt.Errorf("instruction %d channel invalid", i)
			}
			if err := checkReg(im, "src", i); err != nil {
				return err
			}
			d, ok := asString(im["dst"])
			if !ok || d == "" {
				return fmt.Errorf("instruction %d dst invalid", i)
			}
		case "recv":
			ch, ok := asString(im["channel"])
			if !ok || ch == "" {
				return fmt.Errorf("instruction %d channel invalid", i)
			}
			if err := checkReg(im, "dst", i); err != nil {
				return err
			}
		case "halt":
			if err := checkReg(im, "reg", i); err != nil {
				return err
			}
		case "abstain":
			r, ok := asString(im["reason"])
			if !ok || r == "" {
				return fmt.Errorf("instruction %d reason invalid", i)
			}
		}
	}
	return nil
}

func ValidateProgram(v any) error { return validateProgramValue(v) }

func ParseProgramValue(v any) (*Program, error) {
	if err := validateProgramValue(v); err != nil {
		return nil, err
	}
	m, _ := asMap(v)
	p := &Program{}
	p.IRVersion, _ = asString(m["ir_version"])
	p.ProgramID, _ = asString(m["program_id"])
	p.ModuleID, _ = asString(m["module_id"])
	ins, _ := asSlice(m["inputs"])
	for _, x := range ins {
		s, _ := asString(x)
		p.Inputs = append(p.Inputs, s)
	}
	code, _ := asSlice(m["code"])
	for _, raw := range code {
		im, _ := asMap(raw)
		cp := map[string]any{}
		for k, val := range im {
			cp[k] = val
		}
		p.Code = append(p.Code, cp)
	}
	if md, ok := m["metadata"]; ok {
		p.Metadata, _ = asMap(md)
	}
	return p, nil
}

func ParseProgram(data []byte) (*Program, error) {
	v, err := DecodeJSON(data)
	if err != nil {
		return nil, err
	}
	return ParseProgramValue(v)
}

func MakeFrame(stateSchema, src, dst, channel string, step int64, payload any, frameID string) (Frame, error) {
	if stateSchema != StateSchema && stateSchema != H6SStateSchema {
		return nil, fmt.Errorf("unsupported state_schema %q", stateSchema)
	}
	if src == "" || dst == "" || channel == "" {
		return nil, errors.New("src/dst/channel must be non-empty")
	}
	if step < 0 {
		return nil, errors.New("step must be non-negative")
	}
	if _, err := CanonicalJSON(payload); err != nil {
		return nil, err
	}
	core := map[string]any{"state_schema": stateSchema, "src": src, "dst": dst, "channel": channel, "step": step, "payload": payload}
	if frameID == "" {
		b, _ := CanonicalJSON(core)
		frameID = sha(b)[:24]
	}
	f := Frame{}
	for k, v := range core {
		f[k] = v
	}
	f["frame_id"] = frameID
	b, err := CanonicalJSON(f)
	if err != nil {
		return nil, err
	}
	f["checksum"] = sha(b)
	return f, nil
}

func frameDigest(f Frame) (string, error) {
	m := map[string]any{}
	for k, v := range f {
		if k != "checksum" {
			m[k] = v
		}
	}
	b, err := CanonicalJSON(m)
	if err != nil {
		return "", err
	}
	return sha(b), nil
}

func ValidateFrame(f Frame) error {
	fields := []string{"state_schema", "frame_id", "src", "dst", "channel", "step", "payload", "checksum"}
	if len(f) != len(fields) {
		return errors.New("frame fields mismatch")
	}
	for _, k := range fields {
		if _, ok := f[k]; !ok {
			return fmt.Errorf("frame missing %s", k)
		}
	}
	s, ok := asString(f["state_schema"])
	if !ok || (s != StateSchema && s != H6SStateSchema) {
		return fmt.Errorf("unsupported state_schema")
	}
	for _, k := range []string{"frame_id", "src", "dst", "channel"} {
		x, ok := asString(f[k])
		if !ok || x == "" {
			return fmt.Errorf("frame %s invalid", k)
		}
	}
	if _, ok := asInt(f["step"]); !ok {
		return errors.New("frame step invalid")
	}
	if _, err := CanonicalJSON(f["payload"]); err != nil {
		return err
	}
	want, err := frameDigest(f)
	if err != nil {
		return err
	}
	got, _ := asString(f["checksum"])
	if got != want {
		return errors.New("frame checksum mismatch")
	}
	return nil
}

func SortedKeys(m map[string]any) []string {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	return keys
}
