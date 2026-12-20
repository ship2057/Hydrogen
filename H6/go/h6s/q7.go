// Package h6s contains the true-hypercube topology and explicit cell state helpers.
package h6s

import "fmt"

type Q7 struct {
	N         int
	Neighbors [][]int
}

func NewQ7() *Q7 {
	n := 128
	q := &Q7{N: n, Neighbors: make([][]int, n)}
	for i := 0; i < n; i++ {
		for k := 0; k < 7; k++ {
			q.Neighbors[i] = append(q.Neighbors[i], i^(1<<k))
		}
	}
	return q
}

func (q *Q7) Degree() int { return len(q.Neighbors[0]) }

func (q *Q7) Diameter() int {
	best := 0
	for s := 0; s < q.N; s++ {
		dist := make([]int, q.N)
		for i := range dist {
			dist[i] = -1
		}
		dist[s] = 0
		queue := []int{s}
		far := 0
		for len(queue) > 0 {
			u := queue[0]
			queue = queue[1:]
			for _, v := range q.Neighbors[u] {
				if dist[v] == -1 {
					dist[v] = dist[u] + 1
					queue = append(queue, v)
					if dist[v] > far {
						far = dist[v]
					}
				}
			}
		}
		if far > best {
			best = far
		}
	}
	return best
}

func (q *Q7) Validate() error {
	if q.N != 128 {
		return fmt.Errorf("Q7 must have 128 cells")
	}
	for i, ns := range q.Neighbors {
		if len(ns) != 7 {
			return fmt.Errorf("cell %d degree %d != 7", i, len(ns))
		}
		for k, v := range ns {
			if v != i^(1<<k) {
				return fmt.Errorf("cell %d neighbor %d is not xor", i, k)
			}
			found := false
			for _, w := range q.Neighbors[v] {
				if w == i {
					found = true
				}
			}
			if !found {
				return fmt.Errorf("asymmetric edge %d-%d", i, v)
			}
		}
	}
	if q.Diameter() != 7 {
		return fmt.Errorf("diameter != 7")
	}
	return nil
}
