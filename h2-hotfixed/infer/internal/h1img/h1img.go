// Package h1img dispatches H2 image requests to the existing H1 engine/model.
// H2 keeps H1 images: no H1 weights or image math are reimplemented here; h2cli shells out to the
// H1 runtime binary (h1cli) with the H1 model (h1_128.h1m) and reports the produced PNG.
package h1img

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"time"
)

type Options struct {
	H1CLI     string
	Model     string
	Prompt    string
	Out       string
	Seed      int64
	HasSeed   bool
	Timeout   time.Duration
	Selfcheck bool
}

type PNGInfo struct {
	Width     int    `json:"width"`
	Height    int    `json:"height"`
	BitDepth  int    `json:"bit_depth"`
	ColorType int    `json:"color_type"`
	ColorMode string `json:"color_mode"`
	IEndOK    bool   `json:"iend_ok"`
}

type Result struct {
	OK           bool           `json:"ok"`
	Engine       string         `json:"engine"`
	H1CLI        string         `json:"h1cli"`
	H1CLISHA256  string         `json:"h1cli_sha256"`
	Model        string         `json:"model"`
	ModelSHA256  string         `json:"model_sha256,omitempty"`
	ModelFileSHA string         `json:"model_file_sha256,omitempty"`
	Prompt       string         `json:"prompt"`
	PNGPath      string         `json:"png_path,omitempty"`
	PNGBytes     int64          `json:"png_bytes,omitempty"`
	PNGSHA256    string         `json:"png_sha256,omitempty"`
	PNGInfo      *PNGInfo       `json:"png_info,omitempty"`
	MsGenerate   float64        `json:"ms_generate,omitempty"`
	MsTotal      float64        `json:"ms_total"`
	MsWall       float64        `json:"ms_wall"`
	PeakRSSKB    int64          `json:"peak_rss_kb,omitempty"`
	NativeExit   int            `json:"native_exit"`
	Native       map[string]any `json:"h1,omitempty"`
	Error        string         `json:"error,omitempty"`
}

func shaFile(path string) string {
	b, err := os.ReadFile(path)
	if err != nil {
		return ""
	}
	h := sha256.Sum256(b)
	return hex.EncodeToString(h[:])
}

// FindH1CLI resolves the H1 runtime binary.
func FindH1CLI(explicit string) string {
	cands := []string{explicit, os.Getenv("H1CLI")}
	if exe, err := os.Executable(); err == nil {
		dir := filepath.Dir(exe)
		cands = append(cands, filepath.Join(dir, "h1cli-linux-amd64"), filepath.Join(dir, "h1cli"), filepath.Join(dir, "h1cli-android-x86_64"))
	}
	cands = append(cands, "h1cli-linux-amd64", "h1cli", "h1cli-android-x86_64")
	for _, c := range cands {
		if c == "" {
			continue
		}
		if p, err := exec.LookPath(c); err == nil {
			return p
		}
		if st, err := os.Stat(c); err == nil && !st.IsDir() {
			return c
		}
	}
	return ""
}

func parsePNG(path string) *PNGInfo {
	f, err := os.Open(path)
	if err != nil {
		return nil
	}
	defer f.Close()
	st, err := f.Stat()
	if err != nil || st.Size() < 45 {
		return nil
	}
	b := make([]byte, 33)
	if _, err := f.ReadAt(b, 0); err != nil {
		return nil
	}
	sig := []byte{0x89, 'P', 'N', 'G', 0x0d, 0x0a, 0x1a, 0x0a}
	for i := 0; i < 8; i++ {
		if b[i] != sig[i] {
			return nil
		}
	}
	w := int(binary.BigEndian.Uint32(b[16:20]))
	h := int(binary.BigEndian.Uint32(b[20:24]))
	bd := int(b[24])
	ct := int(b[25])
	mode := "type" + fmt.Sprint(ct)
	if ct == 2 {
		mode = "RGB"
	} else if ct == 6 {
		mode = "RGBA"
	}
	tail := make([]byte, 12)
	iend := false
	if _, err := f.ReadAt(tail, st.Size()-12); err == nil {
		iend = string(tail[4:8]) == "IEND"
	}
	return &PNGInfo{Width: w, Height: h, BitDepth: bd, ColorType: ct, ColorMode: mode, IEndOK: iend}
}

// Dispatch runs the H1 runtime to render one image and returns the parsed result.
func Dispatch(opt Options) *Result {
	t0 := time.Now()
	res := &Result{Engine: "h1cli_subprocess", Prompt: opt.Prompt}
	bin := FindH1CLI(opt.H1CLI)
	if bin == "" {
		res.Error = "h1cli binary not found (use -h1cli <path> or H1CLI env; copy h1cli-linux-amd64 next to h2cli)"
		res.MsWall = float64(time.Since(t0).Microseconds()) / 1000.0
		res.MsTotal = res.MsWall
		return res
	}
	res.H1CLI = bin
	res.H1CLISHA256 = shaFile(bin)
	if st, err := os.Stat(opt.Model); err != nil || st.IsDir() {
		res.Error = "H1 model missing: " + opt.Model
		res.MsWall = float64(time.Since(t0).Microseconds()) / 1000.0
		res.MsTotal = res.MsWall
		return res
	}
	res.Model = opt.Model
	res.ModelFileSHA = shaFile(opt.Model)
	if opt.Out == "" {
		res.Error = "missing -out <png> for image dispatch"
		res.MsWall = float64(time.Since(t0).Microseconds()) / 1000.0
		res.MsTotal = res.MsWall
		return res
	}
	if dir := filepath.Dir(opt.Out); dir != "" && dir != "." {
		_ = os.MkdirAll(dir, 0755)
	}
	_ = os.Remove(opt.Out)
	args := []string{"-model", opt.Model, "-prompt", opt.Prompt, "-out", opt.Out, "-json"}
	if opt.HasSeed {
		args = append(args, "-seed", fmt.Sprintf("%d", opt.Seed))
	}
	timeout := opt.Timeout
	if timeout <= 0 {
		timeout = 180 * time.Second
	}
	cmd := exec.Command(bin, args...)
	var stdout, stderr strings.Builder
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	if err := cmd.Start(); err != nil {
		res.Error = "start h1cli: " + err.Error()
		res.MsWall = float64(time.Since(t0).Microseconds()) / 1000.0
		res.MsTotal = res.MsWall
		return res
	}
	done := make(chan error, 1)
	go func() { done <- cmd.Wait() }()
	var waitErr error
	select {
	case waitErr = <-done:
	case <-time.After(timeout):
		_ = cmd.Process.Kill()
		waitErr = fmt.Errorf("h1cli timed out after %s", timeout)
	}
	res.MsWall = float64(time.Since(t0).Microseconds()) / 1000.0
	res.MsTotal = res.MsWall
	// parse last JSON line from stdout
	var native map[string]any
	lines := strings.Split(strings.TrimSpace(stdout.String()), "\n")
	for i := len(lines) - 1; i >= 0; i-- {
		l := strings.TrimSpace(lines[i])
		if strings.HasPrefix(l, "{") && strings.HasSuffix(l, "}") {
			if json.Unmarshal([]byte(l), &native) == nil {
				break
			}
		}
	}
	res.Native = native
	if waitErr != nil {
		if ee, ok := waitErr.(*exec.ExitError); ok {
			res.NativeExit = ee.ExitCode()
		} else {
			res.NativeExit = -1
		}
		res.Error = fmt.Sprintf("h1cli failed: %v", waitErr)
		if native != nil {
			if e, ok := native["error"].(string); ok && e != "" {
				res.Error = e
			}
		} else if s := strings.TrimSpace(stderr.String()); s != "" {
			res.Error += " stderr=" + truncate(s, 300)
		}
		return res
	}
	if native == nil {
		res.Error = "h1cli produced no JSON (stdout=" + truncate(strings.TrimSpace(stdout.String()), 200) + ")"
		return res
	}
	if ok, _ := native["ok"].(bool); !ok {
		if e, _ := native["error"].(string); e != "" {
			res.Error = e
		} else {
			res.Error = "h1cli reported ok=false"
		}
		return res
	}
	if st, err := os.Stat(opt.Out); err != nil || st.Size() == 0 {
		res.Error = "h1cli reported ok but PNG missing/empty: " + opt.Out
		return res
	}
	res.PNGPath = opt.Out
	res.PNGBytes = fileSize(opt.Out)
	res.PNGSHA256 = shaFile(opt.Out)
	res.PNGInfo = parsePNG(opt.Out)
	for _, k := range []string{"model_sha256", "model_file_sha256", "ms_generate", "ms_total", "peak_rss_kb"} {
		if v, ok := native[k]; ok {
			switch k {
			case "model_sha256":
				if s, ok := v.(string); ok {
					res.ModelSHA256 = s
				}
			case "model_file_sha256":
				if s, ok := v.(string); ok {
					res.ModelFileSHA = s
				}
			case "ms_generate":
				if f, ok := v.(float64); ok {
					res.MsGenerate = f
				}
			case "ms_total":
				if f, ok := v.(float64); ok {
					res.MsTotal = f
				}
			case "peak_rss_kb":
				if f, ok := v.(float64); ok {
					res.PeakRSSKB = int64(f)
				}
			}
		}
	}
	res.OK = true
	return res
}

// Selfcheck verifies the H1 binary and model and optionally runs H1 selfcheck.
func Selfcheck(opt Options) map[string]any {
	out := map[string]any{"ok": false, "engine": "h1cli_subprocess"}
	checks := []map[string]any{}
	add := func(name string, ok bool, detail string) {
		checks = append(checks, map[string]any{"name": name, "ok": ok, "detail": detail})
	}
	bin := FindH1CLI(opt.H1CLI)
	add("h1cli_binary_found", bin != "", bin)
	if bin == "" {
		out["checks"] = checks
		out["error"] = "h1cli binary not found"
		return out
	}
	out["h1cli"] = bin
	out["h1cli_sha256"] = shaFile(bin)
	st, err := os.Stat(opt.Model)
	modelOK := err == nil && !st.IsDir() && st.Size() > 64
	add("h1_model_exists", modelOK, opt.Model)
	modelSHA := ""
	if modelOK {
		modelSHA = shaFile(opt.Model)
		out["model_file_sha256"] = modelSHA
		b, _ := os.ReadFile(opt.Model)
		add("h1_model_magic_h1m1", len(b) >= 4 && string(b[:4]) == "H1M1", fmt.Sprintf("%q", string(b[:min(4, len(b))])))
	}
	h1sc := map[string]any{}
	if modelOK {
		args := []string{"-model", opt.Model, "-selfcheck", "-json"}
		cmd := exec.Command(bin, args...)
		var so, se strings.Builder
		cmd.Stdout = &so
		cmd.Stderr = &se
		terr := cmd.Run()
		var j map[string]any
		lines := strings.Split(strings.TrimSpace(so.String()), "\n")
		for i := len(lines) - 1; i >= 0; i-- {
			if json.Unmarshal([]byte(strings.TrimSpace(lines[i])), &j) == nil {
				break
			}
		}
		ok := terr == nil && j != nil
		if j != nil {
			if b, _ := j["ok"].(bool); !b {
				ok = false
			}
			h1sc = j
		}
		add("h1_selfcheck", ok, fmt.Sprintf("ok=%v", ok))
		if m, _ := j["model"].(map[string]any); m != nil {
			if v, ok := m["file_sha256"].(string); ok && modelSHA != "" {
				add("h1_model_file_sha_matches_selfcheck", v == modelSHA, v)
			}
			out["model_sha256"] = m["content_sha256"]
			out["model_file_sha256"] = m["file_sha256"]
			out["params"] = m["params"]
		}
		out["h1_selfcheck"] = h1sc
	}
	allOK := true
	for _, c := range checks {
		if b, _ := c["ok"].(bool); !b {
			allOK = false
		}
	}
	out["checks"] = checks
	out["checks_total"] = len(checks)
	out["ok"] = allOK
	return out
}

func fileSize(p string) int64 {
	if st, err := os.Stat(p); err == nil {
		return st.Size()
	}
	return -1
}

func truncate(s string, n int) string {
	if len(s) <= n {
		return s
	}
	return s[:n] + "…"
}

func min(a, b int) int {
	if a < b {
		return a
	}
	return b
}
