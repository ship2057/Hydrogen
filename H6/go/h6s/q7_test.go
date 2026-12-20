package h6s

import "testing"

func TestQ7(t *testing.T) {
	q := NewQ7()
	if err := q.Validate(); err != nil {
		t.Fatal(err)
	}
	if q.Degree() != 7 || q.Diameter() != 7 {
		t.Fatalf("deg=%d diam=%d", q.Degree(), q.Diameter())
	}
	for i, ns := range q.Neighbors {
		for k, v := range ns {
			if v != i^(1<<k) {
				t.Fatalf("cell %d neighbor %d", i, k)
			}
		}
	}
	ring := 0
	for i := 0; i < q.N; i++ {
		for _, v := range q.Neighbors[i] {
			if v == (i+1)%q.N || v == (i+q.N-1)%q.N {
				ring++
			}
		}
	}
	if ring != 128 {
		t.Fatalf("ring edge count %d", ring)
	}
}
