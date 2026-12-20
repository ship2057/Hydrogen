#!/usr/bin/env python3
"""H6-S topology verification: TRUE hypercube Q7 (N=128, degree 7, diameter 7).
Prints a report and writes results/test_topology.json. Also verifies the control graphs
(H5 sequential ring, random 7-regular) used as ablations.
"""
import argparse, json, os, sys
from collections import deque
import h6s_core as C


def bfs_dist(adj, src):
    n = len(adj); dist = [-1] * n; dist[src] = 0; dq = deque([src])
    while dq:
        u = dq.popleft()
        for v in adj[u]:
            if dist[v] < 0:
                dist[v] = dist[u] + 1; dq.append(v)
    return dist


def stats(adj):
    n = len(adj)
    # symmetry / self-loops / degree
    symmetric = all((i in adj[j]) for i in range(n) for j in adj[i])
    self_loops = sum(1 for i in range(n) if i in adj[i])
    degrees = sorted(set(len(a) for a in adj))
    ring_edges = sum(1 for i in range(n) if ((i + 1) % n) in adj[i])   # H5 sequential ring edges present
    all_d = [bfs_dist(adj, s) for s in range(n)]
    finite = all(d >= 0 for row in all_d for d in row)
    diameter = max(max(row) for row in all_d) if finite else None
    avg = sum(sum(row) for row in all_d) / (n * n) if finite else None
    return {'n': n, 'symmetric': symmetric, 'self_loops': self_loops, 'degrees': degrees,
            'min_degree': min(len(a) for a in adj), 'max_degree': max(len(a) for a in adj),
            'ring_edges_present': ring_edges, 'ring_edges_total': n,
            'diameter': diameter, 'avg_distance': avg, 'connected': finite,
            'complete': all(len(a) == n - 1 for a in adj)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', default='results/test_topology.json')
    ap.add_argument('--graph', default='hypercube'); ap.add_argument('--random_seed', type=int, default=12345)
    a = ap.parse_args()
    out = {}

    # ---------------- Q7 hypercube ----------------
    hc = C.hypercube_adjacency()
    st = stats(hc)
    checks = {}
    checks['n_128'] = (st['n'] == 128)
    checks['degree_all_7'] = (st['degrees'] == [7])
    checks['symmetric'] = bool(st['symmetric'])
    checks['no_self_loops'] = (st['self_loops'] == 0)
    checks['diameter_7'] = (st['diameter'] == 7)
    checks['avg_distance_3.5'] = (abs(st['avg_distance'] - 3.5) < 1e-9)
    checks['neighbours_exact_xor_powers_of_two'] = all(set(hc[i]) == {i ^ (1 << k) for k in range(7)} for i in range(128))
    checks['not_complete'] = (not st['complete'] and st['max_degree'] < 127)
    checks['not_ring_degree2'] = (st['min_degree'] == 7 and st['max_degree'] == 7)
    checks['ring_edges_not_all_present'] = (st['ring_edges_present'] == 64 and st['ring_edges_present'] < 128)
    # A sequential ring has BOTH i-1 and i+1 as neighbours. In Q7 each cell has exactly ONE of the two
    # sequential-ring neighbours (the XOR-1 edge) and 6 non-ring edges -> the graph is not a ring.
    checks['each_cell_has_only_one_of_two_ring_neighbours'] = all(
        sum(1 for r in ((i - 1) % 128, (i + 1) % 128) if r in hc[i]) == 1 for i in range(128))
    # active subgraphs
    def active_stats(cells):
        s = set(cells)
        deg = [sum(1 for j in hc[a] if j in s) for a in cells]
        return {'cells': cells, 'n': len(cells), 'active_degree': deg,
                'active_degree_min': min(deg), 'active_degree_max': max(deg)}
    cnt = active_stats(C.CNT_ADDRS)
    reg = active_stats(C.REG_ADDRS)
    ir = active_stats(C.IR_ADDRS)
    # Q6 / Q3 subcube checks: closed under the low bits
    cnt_closed = all((a ^ (1 << k)) in set(C.CNT_ADDRS) for a in C.CNT_ADDRS for k in range(6))
    reg_closed = all((a ^ (1 << k)) in set(C.REG_ADDRS) for a in C.REG_ADDRS for k in range(3))
    ir_internal_edges = [(C.IR_ADDRS[i], C.IR_ADDRS[j]) for i in range(4) for j in range(i + 1, 4) if C.IR_ADDRS[j] in hc[C.IR_ADDRS[i]]]
    snake_set = set(C.SNAKE33)
    snake_deg = [sum(1 for j in hc[a] if j in snake_set) for a in C.SNAKE33]
    snake_induced = all((C.SNAKE33[j] ^ C.SNAKE33[i]) not in (1, 2, 4, 8, 16, 32, 64)
                        for i in range(len(C.SNAKE33)) for j in range(i + 2, len(C.SNAKE33)))
    snake_ok = (len(C.SNAKE33) == 33 and snake_deg == [1] + [2] * 31 + [1] and snake_induced
                and len(C.SNAKE33_EDGES) == 32
                and not (snake_set & (set(C.REG_ADDRS) | set(C.IR_ADDRS) | set(C.TAPE_ADDRS_SNAKE))))
    out['hypercube'] = {'adjacency': hc, 'stats': st, 'checks': checks,
                        'active_regions': {'count_counter_Q6': cnt, 'count_tape_buffer': {'cells': C.TAPE_ADDRS, 'stepped': False},
                                           'register_Q3': reg, 'ir_stack_P4': ir},
                        'subcube_checks': {'count_Q6_closed_low6': cnt_closed, 'register_Q3_closed_low3': reg_closed,
                                           'ir_induced_P4_edges': ir_internal_edges,
                                           'ir_induced_P4': len(ir_internal_edges) == 3},
                        'counter_readout_gray': C.COUNTER_READOUT,
                        'snake33_counter': {'cells': C.SNAKE33, 'active_degree': snake_deg, 'edges': C.SNAKE33_EDGES,
                                            'induced_path': snake_induced, 'tape_addrs': C.TAPE_ADDRS_SNAKE},
                        'all_checks_pass': all(checks.values()) and cnt_closed and reg_closed and len(ir_internal_edges) == 3 and snake_ok}

    # ---------------- H5 ring control ----------------
    rg = C.ring_adjacency()
    rst = stats(rg)
    rst_checks = {'degree_all_2': rst['degrees'] == [2], 'symmetric': bool(rst['symmetric']),
                  'no_self_loops': rst['self_loops'] == 0, 'diameter_64': rst['diameter'] == 64,
                  'ring_edges_all_present': rst['ring_edges_present'] == 128,
                  'not_hypercube': not C.graph_is_hypercube(rg)}
    out['h5_ring'] = {'stats': rst, 'checks': rst_checks, 'all_checks_pass': all(rst_checks.values())}

    # ---------------- random 7-regular control ----------------
    rnd = C.random_regular_adjacency(seed=a.random_seed)
    nst = stats(rnd)
    nchecks = {'degree_all_7': nst['degrees'] == [7], 'symmetric': bool(nst['symmetric']),
               'no_self_loops': nst['self_loops'] == 0, 'connected': bool(nst['connected']),
               'not_hypercube': not C.graph_is_hypercube(rnd), 'not_ring': nst['ring_edges_present'] != 128,
               'diameter_not_7': (nst['diameter'] is not None and nst['diameter'] != 7)}
    # active-edge counts in the random graph
    def rnd_active(cells):
        s = set(cells); deg = [sum(1 for j in rnd[x] if j in s) for x in cells]
        return {'n': len(cells), 'active_degree': deg, 'active_degree_min': min(deg), 'active_degree_max': max(deg),
                'active_edges': sum(deg) // 2}
    out['random_7_regular'] = {'seed': a.random_seed, 'adjacency': rnd, 'stats': nst, 'checks': nchecks,
                               'active_regions': {'count_counter': rnd_active(C.CNT_ADDRS), 'count_snake33': rnd_active(C.SNAKE33),
                                                  'register': rnd_active(C.REG_ADDRS),
                                                  'ir_stack': rnd_active(C.IR_ADDRS)},
                               'all_checks_pass': all(nchecks.values())}

    out['pass'] = bool(out['hypercube']['all_checks_pass'] and out['h5_ring']['all_checks_pass'] and out['random_7_regular']['all_checks_pass'])
    print('=== H6-S topology verification ===')
    print('[Q7 hypercube]', {k: st[k] for k in ('n', 'degrees', 'symmetric', 'self_loops', 'diameter', 'avg_distance', 'ring_edges_present', 'complete')})
    for k, v in checks.items():
        print('  check', k, '=', v)
    print('  active regions: count Q6', cnt['n'], 'cells active-degree', sorted(set(cnt['active_degree'])),
          '| register Q3', reg['n'], 'cells active-degree', sorted(set(reg['active_degree'])),
          '| IR P4', ir['n'], 'cells active-degree', ir['active_degree'])
    print('  snake33 counter subset: 33 cells, active-degree', sorted(set(snake_deg)), 'edges', len(C.SNAKE33_EDGES), 'induced path =', snake_induced)
    print('[H5 ring]', {k: rst[k] for k in ('n', 'degrees', 'diameter', 'avg_distance', 'ring_edges_present')}, rst_checks)
    print('[random 7-regular]', {k: nst[k] for k in ('n', 'degrees', 'symmetric', 'self_loops', 'diameter', 'avg_distance', 'ring_edges_present', 'connected')})
    print('  random active-region edges:', {k: v['active_edges'] for k, v in out['random_7_regular']['active_regions'].items()},
          'vs hypercube: count(Q6) 192, count(snake33) 32, register 12, ir 3')
    print('  random checks:', nchecks)
    print('PASS' if out['pass'] else 'FAIL')
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    json.dump(out, open(a.out, 'w'), indent=1)
    print('WROTE', a.out)
    if not out['pass']:
        sys.exit(1)


if __name__ == '__main__':
    main()
