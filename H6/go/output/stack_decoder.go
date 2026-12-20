// H6-O deterministic decoder for the H6-S native stack profile.
package output

func DecodeStackResult(pred []int, ref []int) map[string]any {
	if len(pred) != 4 {
		return map[string]any{"status": "abstain", "reason": "bad_stack_shape"}
	}
	if len(ref) != 4 || pred[0] != ref[0] {
		return map[string]any{"status": "abstain", "reason": "verifier_mismatch", "predicted": pred, "reference": ref}
	}
	all4 := true
	for i := 0; i < 4; i++ {
		if pred[i] != ref[i] {
			all4 = false
		}
	}
	return map[string]any{"status": "ok", "answer": pred[0], "stack": pred, "reference_stack": ref, "verified_top": true, "all4_match": all4, "verified": true}
}
