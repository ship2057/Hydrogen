# H6 Go runtime prototype (IR + state bus + Q7 topology)

No PyTorch, no Python, no transformer/attention/KV at runtime. Pure Go 1.22 prototype for H6 modules.

## Why Go (and what not to rewrite)
- **Training**: keep PyTorch offline (autograd/GPU). Do **not** rewrite training in Go now.
- **Runtime**: Go is a better fit than PyTorch for H6: static binary, low memory, goroutines/channels, no GIL, explicit state frames, edge/Win7-friendly (Go 1.20 for Win7 builds; this prototype uses 1.22 on Linux).
- **Concurrency**: H6 modules are actors; each owns its cell state; state moves only via bounded channels/StateFrame. No shared KV.
- **Not**: no attention, no transformer decoder, no LLM answer generation. H6-R may be a separate small compiler/router later.

## Files
- `ir/`: strict IR v0.1 schema, reference VM, frame checksum, state transfer.
- `bus/`: channel-based FIFO state bus; capacity; tamper rejection; concurrent producers.
- `h6s/`: true Q7 topology (128 cells, degree 7, diameter 7, XOR neighbors).
- `cmd/h6demo/`: producer -> bus -> consumer demo.

## Run
```bash
cd /home/ship-2057/项目-未知/Hydrogen/H6/go
go test ./...
go run ./cmd/h6demo
```
Expected: `producer=halted consumer=halted output=41 emitted=[41] pending=0`.

## Current limits
- H6-S *learned cell update* is still trained in PyTorch; this Go prototype has Q7 topology + IR/state bus, not yet the trained H6-S weights.
- Next: export H6-S weights/state to a Go H6-S actor; wire H6SStateAdapter; H6-R IR compiler; H6-O deterministic decoder.
- Go canonical JSON/checksum is implemented for Go; Python<->Go frame parity for float cells is a later versioned concern.

## Minimal end-to-end (added)
`H6-R (symbolic reg router) -> H6-IR -> H6-S learned reg execution -> H6-O deterministic decoder` works in `e2e_test.go`; no LLM, no attention/KV. H6-R currently accepts structured JSON, not free-form prompts. H6-S still supports a restricted reg subset only.

## Tiny code source -> H6-IR -> H6-S -> H6-O
`router.CompileTinyCode` accepts `rN = INT`, `rN += rM`, one `for rI in 0..rN:`, `return rN`; `e2e/tinycode_test.go` runs n=5 sum loop and returns 10. H6-R compiles only; H6-S executes via static loop specialization; H6-O decodes JSON. No LLM/attention/KV.

## H6-S stack (Go, pure inference)
`H6/go/h6s/stack.go` implements the H6-S native stack task in pure Go (`push/pop/add/sub/xor/dup/swap`, 4 cells, Q7 local messages). PyTorch parity: max logit diff 6.25e-6, state diff 3.90e-6. It is not yet wired into H6-IR register semantics; H6-S stack native profile is ready.
