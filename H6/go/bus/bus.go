// Package bus implements an explicit, bounded, FIFO state bus with Go channels.
// No shared hidden state; no KV; modules communicate only via framed state.
package bus

import (
	"errors"
	"fmt"
	h6ir "hydrogen/h6/ir"
	"sync"
)

type Bus struct {
	mu       sync.Mutex
	capacity int
	queues   map[string]chan h6ir.Frame
	log      []map[string]any
}

func New(capacity int) *Bus {
	if capacity <= 0 {
		capacity = 64
	}
	return &Bus{capacity: capacity, queues: map[string]chan h6ir.Frame{}}
}

func key(module, channel string) string { return module + "\x00" + channel }

func (b *Bus) Send(f h6ir.Frame) error {
	if err := h6ir.ValidateFrame(f); err != nil {
		return err
	}
	dst, _ := f["dst"].(string)
	ch, _ := f["channel"].(string)
	b.mu.Lock()
	q, ok := b.queues[key(dst, ch)]
	if !ok {
		q = make(chan h6ir.Frame, b.capacity)
		b.queues[key(dst, ch)] = q
	}
	b.mu.Unlock()
	select {
	case q <- f:
	default:
		return fmt.Errorf("queue full for %s/%s", dst, ch)
	}
	b.mu.Lock()
	b.log = append(b.log, map[string]any{"src": f["src"], "dst": f["dst"], "channel": f["channel"], "frame_id": f["frame_id"]})
	b.mu.Unlock()
	return nil
}

func (b *Bus) Recv(module, channel string) (*h6ir.Frame, bool) {
	b.mu.Lock()
	q, ok := b.queues[key(module, channel)]
	b.mu.Unlock()
	if !ok {
		return nil, false
	}
	select {
	case f := <-q:
		return &f, true
	default:
		return nil, false
	}
}

func (b *Bus) Pending(module, channel string) int {
	b.mu.Lock()
	q, ok := b.queues[key(module, channel)]
	b.mu.Unlock()
	if !ok {
		return 0
	}
	return len(q)
}

func (b *Bus) Log() []map[string]any {
	b.mu.Lock()
	defer b.mu.Unlock()
	out := make([]map[string]any, len(b.log))
	copy(out, b.log)
	return out
}

var ErrClosed = errors.New("bus closed")
