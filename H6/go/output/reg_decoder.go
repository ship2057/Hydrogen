// Package output is the deterministic H6-O baseline: state/verified result -> JSON answer.
// No free-form generation; no LLM; abstains on mismatch.
package output

import (
	"encoding/json"
	h6s "hydrogen/h6/h6s"
)

func DecodeRegResult(res *h6s.IRExecResult) map[string]any {
	if res == nil {
		return map[string]any{"status": "abstain", "reason": "no_state"}
	}
	if !res.Match {
		return map[string]any{"status": "abstain", "reason": "verifier_mismatch", "predicted": res.Predicted, "reference": res.Reference, "registers": res.Registers}
	}
	return map[string]any{"status": "ok", "answer": res.Predicted, "registers": res.Registers, "verified": true, "out_reg": res.OutReg}
}

func EncodeJSON(v any) ([]byte, error) { return json.Marshal(v) }
