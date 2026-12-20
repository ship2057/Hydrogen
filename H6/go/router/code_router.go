// Package router: symbolic H6-R baseline. This compiler accepts a tiny register language
// with sequential bounded for-loops and emits validated H6-IR. It routes/compiles only;
// it never computes the answer. H6-S executes; H6-O decodes.
package router

import (
	"fmt"
	h6ir "hydrogen/h6/ir"
	"strconv"
	"strings"
)

func CompileTinyCode(src string) (*h6ir.Program, error) {
	var err error
	src, err = expandTinyFunctions(src)
	if err != nil {
		return nil, err
	}
	lines := strings.Split(src, "\n")
	insNames := []string{"r0", "r1", "r2", "r3", "r4", "r5", "r6", "r7"}
	code := []any{}
	seenReturn := false
	activeLoop := ""
	activeLt := -1
	activeJz := -1
	loopJmp := []int{}
	loopLt := []int{}
	closeLoop := func() {
		if activeLoop == "" {
			return
		}
		j := len(code) + 1
		code = append(code, map[string]any{"op": "add", "dst": activeLoop, "a": activeLoop, "b": "r7"}, map[string]any{"op": "jmp", "target": int64(-1)})
		loopJmp = append(loopJmp, j)
		loopLt = append(loopLt, activeLt)
		code[activeJz].(map[string]any)["target"] = int64(len(code))
		activeLoop = ""
		activeLt = -1
		activeJz = -1
	}
	for ln, raw := range lines {
		line := strings.TrimSpace(strings.SplitN(raw, "#", 2)[0])
		if line == "" {
			continue
		}
		// A non-indented statement closes an open loop body (loops use indentation).
		if activeLoop != "" && raw != "" && raw[0] != ' ' && raw[0] != '\t' {
			closeLoop()
		}
		if strings.HasPrefix(line, "return ") {
			if seenReturn {
				return nil, fmt.Errorf("line %d: multiple return", ln+1)
			}
			closeLoop()
			reg := strings.TrimSpace(strings.TrimPrefix(line, "return "))
			if _, ok := regIndex(reg); !ok {
				return nil, fmt.Errorf("line %d: bad return reg", ln+1)
			}
			code = append(code, map[string]any{"op": "halt", "reg": reg})
			seenReturn = true
			continue
		}
		if strings.HasPrefix(line, "if ") {
			if seenReturn {
				return nil, fmt.Errorf("line %d: if after return", ln+1)
			}
			ci := strings.Index(line, ":")
			if ci < 0 {
				return nil, fmt.Errorf("line %d: one-line if syntax: if rA op rB: stmt", ln+1)
			}
			cond := strings.Fields(strings.TrimSpace(line[3:ci]))
			rest := strings.TrimSpace(line[ci+1:])
			if len(cond) != 3 || rest == "" {
				return nil, fmt.Errorf("line %d: one-line if needs rA op rB: stmt", ln+1)
			}
			opMap := map[string]string{"==": "eq", "!=": "ne", "<": "lt", "<=": "le", ">": "gt", ">=": "ge"}
			hop, ok := opMap[cond[1]]
			if !ok {
				return nil, fmt.Errorf("line %d: bad if op", ln+1)
			}
			operand := func(x string, temp string) (string, error) {
				if _, ok := regIndex(x); ok {
					return x, nil
				}
				v, err := strconv.Atoi(x)
				if err != nil || v < 0 || v > 15 {
					return "", fmt.Errorf("line %d: bad if operand", ln+1)
				}
				code = append(code, map[string]any{"op": "const", "dst": temp, "value": int64(v)})
				return temp, nil
			}
			a, err := operand(cond[0], "r5")
			if err != nil {
				return nil, err
			}
			b, err := operand(cond[2], "r3")
			if err != nil {
				return nil, err
			}
			code = append(code, map[string]any{"op": hop, "dst": "r6", "a": a, "b": b})
			jz := len(code)
			code = append(code, map[string]any{"op": "jz", "cond": "r6", "target": int64(-1)})
			if op := firstAssignOp(rest); op != "" {
				parts := strings.SplitN(rest, op, 2)
				lhs := strings.TrimSpace(parts[0])
				rhs := strings.TrimSpace(parts[1])
				if _, ok := regIndex(lhs); !ok {
					return nil, fmt.Errorf("line %d: bad if body lhs", ln+1)
				}
				if _, ok := regIndex(rhs); !ok {
					return nil, fmt.Errorf("line %d: bad if body rhs", ln+1)
				}
				opName := "add"
				if op == "-=" {
					opName = "sub"
				} else if op == "^=" {
					opName = "xor"
				}
				code = append(code, map[string]any{"op": opName, "dst": lhs, "a": lhs, "b": rhs})
			} else {
				parts := strings.SplitN(rest, "=", 2)
				if len(parts) != 2 {
					return nil, fmt.Errorf("line %d: bad if body", ln+1)
				}
				lhs := strings.TrimSpace(parts[0])
				rhs := strings.TrimSpace(parts[1])
				if _, ok := regIndex(lhs); !ok {
					return nil, fmt.Errorf("line %d: bad if body lhs", ln+1)
				}
				if _, ok := regIndex(rhs); ok {
					code = append(code, map[string]any{"op": "copy", "dst": lhs, "src": rhs})
				} else {
					v, err := strconv.Atoi(rhs)
					if err != nil || v < 0 || v > 15 {
						return nil, fmt.Errorf("line %d: bad if body rhs", ln+1)
					}
					code = append(code, map[string]any{"op": "const", "dst": lhs, "value": int64(v)})
				}
			}
			code[jz].(map[string]any)["target"] = int64(len(code))
			continue
		}
		if strings.HasPrefix(line, "for ") {
			if seenReturn {
				return nil, fmt.Errorf("line %d: for after return", ln+1)
			}
			closeLoop()
			if !strings.HasSuffix(line, ":") {
				return nil, fmt.Errorf("line %d: for syntax: for rI in 0..rN:", ln+1)
			}
			body := strings.TrimSuffix(strings.TrimPrefix(line, "for "), ":")
			parts := strings.Split(body, " in ")
			if len(parts) != 2 {
				return nil, fmt.Errorf("line %d: bad for header", ln+1)
			}
			loopReg := strings.TrimSpace(parts[0])
			if _, ok := regIndex(loopReg); !ok {
				return nil, fmt.Errorf("line %d: bad loop reg", ln+1)
			}
			bounds := strings.Split(strings.TrimSpace(parts[1]), "..")
			if len(bounds) != 2 || strings.TrimSpace(bounds[0]) != "0" {
				return nil, fmt.Errorf("line %d: for loop must be 0..rN", ln+1)
			}
			endReg := strings.TrimSpace(bounds[1])
			if _, ok := regIndex(endReg); !ok {
				return nil, fmt.Errorf("line %d: bad loop end reg", ln+1)
			}
			if endReg == loopReg {
				return nil, fmt.Errorf("line %d: loop end cannot equal loop reg", ln+1)
			}
			lt := len(code)
			code = append(code, map[string]any{"op": "const", "dst": loopReg, "value": int64(0)}, map[string]any{"op": "const", "dst": "r7", "value": int64(1)}, map[string]any{"op": "lt", "dst": "r6", "a": loopReg, "b": endReg}, map[string]any{"op": "jz", "cond": "r6", "target": int64(-1)})
			activeLoop = loopReg
			activeLt = lt + 2
			activeJz = lt + 3
			continue
		}
		if op := firstAssignOp(line); op != "" {
			if activeLoop == "" {
				return nil, fmt.Errorf("line %d: compound assignment only supported in loop body", ln+1)
			}
			parts := strings.SplitN(line, op, 2)
			lhs := strings.TrimSpace(parts[0])
			rhs := strings.TrimSpace(parts[1])
			if _, ok := regIndex(lhs); !ok {
				return nil, fmt.Errorf("line %d: bad lhs", ln+1)
			}
			if _, ok := regIndex(rhs); !ok {
				return nil, fmt.Errorf("line %d: bad rhs reg", ln+1)
			}
			opName := "add"
			if op == "-=" {
				opName = "sub"
			} else if op == "^=" {
				opName = "xor"
			}
			code = append(code, map[string]any{"op": opName, "dst": lhs, "a": lhs, "b": rhs})
			continue
		}
		if strings.Contains(line, "=") {
			if activeLoop != "" {
				return nil, fmt.Errorf("line %d: assignment inside loop unsupported", ln+1)
			}
			parts := strings.SplitN(line, "=", 2)
			lhs := strings.TrimSpace(parts[0])
			rhs := strings.TrimSpace(parts[1])
			if _, ok := regIndex(lhs); !ok {
				return nil, fmt.Errorf("line %d: bad lhs", ln+1)
			}
			if _, ok := regIndex(rhs); ok {
				code = append(code, map[string]any{"op": "copy", "dst": lhs, "src": rhs})
				continue
			}
			v, err := strconv.Atoi(rhs)
			if err != nil || v < 0 || v > 15 {
				return nil, fmt.Errorf("line %d: rhs must be integer 0..15 or register", ln+1)
			}
			code = append(code, map[string]any{"op": "const", "dst": lhs, "value": int64(v)})
			continue
		}
		return nil, fmt.Errorf("line %d: unsupported tiny code", ln+1)
	}
	if !seenReturn {
		return nil, fmt.Errorf("missing return")
	}
	closeLoop()
	if len(loopLt) == 0 {
		return nil, fmt.Errorf("missing for-loop")
	}
	haltIdx := -1
	for i, raw := range code {
		if raw.(map[string]any)["op"] == "halt" {
			haltIdx = i
			break
		}
	}
	if haltIdx < 0 {
		return nil, fmt.Errorf("missing halt")
	}
	for i := range loopJmp {
		code[loopJmp[i]].(map[string]any)["target"] = int64(loopLt[i])
	}
	inputs := make([]any, 8)
	for i, n := range insNames {
		inputs[i] = n
	}
	p, err := h6ir.ParseProgramValue(map[string]any{"ir_version": h6ir.IRVersion, "program_id": "h6r.tiny", "module_id": "h6s", "inputs": inputs, "code": code, "metadata": map[string]any{"router": "tiny-code-v0.2"}})
	if err != nil {
		return nil, err
	}
	return p, nil
}

func firstAssignOp(line string) string {
	for _, op := range []string{"+=", "-=", "^="} {
		if strings.Contains(line, op) {
			return op
		}
	}
	return ""
}

func expandTinyFunctions(src string) (string, error) {
	lines := strings.Split(src, "\n")
	defs := map[string][]string{}
	body := []string{}
	i := 0
	for i < len(lines) {
		t := strings.TrimSpace(strings.SplitN(lines[i], "#", 2)[0])
		if strings.HasPrefix(t, "def ") {
			if !strings.HasSuffix(t, ":") {
				return "", fmt.Errorf("def syntax: def name():")
			}
			name := strings.TrimSpace(strings.TrimSuffix(strings.TrimPrefix(t, "def "), ":"))
			name = strings.TrimSuffix(name, "()")
			if name == "" || strings.ContainsAny(name, " ()") {
				return "", fmt.Errorf("bad function name %q", name)
			}
			i++
			b := []string{}
			closed := false
			for i < len(lines) {
				if strings.TrimSpace(strings.SplitN(lines[i], "#", 2)[0]) == "end" {
					closed = true
					i++
					break
				}
				if strings.HasPrefix(strings.TrimSpace(lines[i]), "def ") {
					return "", fmt.Errorf("nested def unsupported")
				}
				b = append(b, lines[i])
				i++
			}
			if !closed {
				return "", fmt.Errorf("def %s missing end", name)
			}
			if _, exists := defs[name]; exists {
				return "", fmt.Errorf("duplicate def %s", name)
			}
			defs[name] = b
			continue
		}
		if t == "end" {
			return "", fmt.Errorf("unexpected end")
		}
		body = append(body, lines[i])
		i++
	}
	var expand func(in []string, depth int) ([]string, error)
	expand = func(in []string, depth int) ([]string, error) {
		if depth > 8 {
			return nil, fmt.Errorf("function recursion too deep")
		}
		out := []string{}
		for _, raw := range in {
			t := strings.TrimSpace(strings.SplitN(raw, "#", 2)[0])
			if strings.HasPrefix(t, "call ") {
				name := strings.TrimSpace(strings.TrimPrefix(t, "call "))
				b, ok := defs[name]
				if !ok {
					return nil, fmt.Errorf("unknown function %q", name)
				}
				e, err := expand(b, depth+1)
				if err != nil {
					return nil, err
				}
				out = append(out, e...)
				continue
			}
			out = append(out, raw)
		}
		return out, nil
	}
	expanded, err := expand(body, 0)
	if err != nil {
		return "", err
	}
	return strings.Join(expanded, "\n"), nil
}

func regIndex(name string) (int, bool) {
	if len(name) != 2 || name[0] != 114 || name[1] < 48 || name[1] > 55 {
		return 0, false
	}
	return int(name[1] - 48), true
}
