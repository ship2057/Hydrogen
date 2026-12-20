#!/usr/bin/env python3
"""H6-S v0.1 true-hypercube state core (Q7: N=128 cells, each cell has exactly 7
neighbours = address XOR 2^k, k=0..6; diameter 7; no attention, no KV, no LLM).

Reuses the H5-S v2 data generators / exact verifiers / cell update recipe, but the
adjacency is a TRUE hypercube Q7 (or a control graph: random 7-regular / H5 ring for
topology tests only). Task cells are address subsets / subcubes and every forward
pass reports the active region explicitly:

  counter (count_char): cells 0..63   = Q6 subcube (bit 6 = 0), 64 stepped cells.
                         33 readout cells are selected in Gray-code order g(k)=k^(k>>1),
                         k=0..32, so count k -> cell g(k) (consecutive counts are adjacent).
                         Per-cell learned counter_pos embedding breaks Q6 symmetry.
  tape    (count_char): cells 64..95  = 32 written char cells (pure buffer, not stepped).
  register:             cells 96..103  = Q3 subcube (8 cells, each 3 active neighbours).
  ir stack:             cells 104,105,107,111 = induced P4 inside Q3 (top..deep).
  scratch:              cells 112..127 = never stepped.

Cell update uses ONLY: own state + mean over the d=7 hypercube neighbours (inactive
neighbours contribute zero state, the mean is still over 7) + broadcast input + cell-type
embedding (+ per-cell position for counter/stack, part of cell type). Same MLP/gating as
H5-S v2. The topology is verified by test_topology.py (adjacency, degree 7, diameter 7).
"""
import argparse, json, math, os, random, string, time
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _ckpt

N = 128; DIM = 7; D = 128; HID = 256; MAXT = 32
R_REGS = 8; V = 16
# ---- address regions (disjoint per task) ------------------------------------
CNT_ADDRS = list(range(0, 64))            # 64-cell Q6 subcube (bit6=0)
TAPE_ADDRS = list(range(64, 96))          # 32 char tape cells (bit6=1, bit5=0)
REG_ADDRS = list(range(96, 104))          # 8-cell Q3 subcube (bit6=1,bit5=1,bit4=0,bit3=0)
IR_ADDRS = [104, 105, 107, 111]           # induced P4 in Q3: 104-105-107-111 (top..deep)
SCR_ADDRS = list(range(112, 128))         # 16 scratch cells (never stepped)
CNT_N = len(CNT_ADDRS); TAPE_N = len(TAPE_ADDRS); REG_N = len(REG_ADDRS); STK_N = len(IR_ADDRS)
IR_ADDR2POS = {a: i for i, a in enumerate(IR_ADDRS)}
REG_ADDRS_SET = set(REG_ADDRS); CNT_ADDRS_SET = set(CNT_ADDRS); IR_ADDRS_SET = set(IR_ADDRS)
COUNTER_READOUT = [k ^ (k >> 1) for k in range(33)]   # Gray code, 33 readout cells in 0..63
assert all(a in CNT_ADDRS_SET for a in COUNTER_READOUT)
# Alternative counter active region (counter_mode='snake33'): a 33-vertex induced path
# (snake-in-the-box) inside Q7, all addresses < 96 so disjoint from register/IR/scratch.
# Each cell still has 7 Q7 neighbours; only the 2 path neighbours are active (others zero).
SNAKE33 = [49, 33, 32, 34, 50, 54, 52, 60, 56, 24, 16, 80, 81, 65, 73, 9, 11, 43, 59, 63,
           31, 30, 14, 12, 4, 5, 7, 71, 70, 66, 74, 90, 91]
assert len(SNAKE33) == 33 and len(set(SNAKE33)) == 33
assert not (set(SNAKE33) & (set(REG_ADDRS) | set(IR_ADDRS)))
SNAKE33_EDGES = [(SNAKE33[i], SNAKE33[i + 1]) for i in range(32)]
assert all((b ^ a) in (1, 2, 4, 8, 16, 32, 64) for a, b in SNAKE33_EDGES)
assert all((SNAKE33[j] ^ SNAKE33[i]) not in (1, 2, 4, 8, 16, 32, 64)
           for i in range(len(SNAKE33)) for j in range(i + 2, len(SNAKE33)))
TAPE_ADDRS_SNAKE = [a for a in range(96) if a not in set(SNAKE33)][:TAPE_N]
assert len(TAPE_ADDRS_SNAKE) == TAPE_N and not (set(TAPE_ADDRS_SNAKE) & set(SNAKE33))
TAPE0, REG0, STK0, SCR0 = 64, 96, 104, 112
REGIONS = [(0, CNT_N, 'counter'), (64, 96, 'tape'), (96, 104, 'register'),
           (104, 112, 'ir_stack_subset'), (112, 128, 'scratch')]

ASCII = ''.join(chr(c) for c in range(32, 127))
CH2ID = {c: i for i, c in enumerate(ASCII)}
VOCAB = len(ASCII) + 1
PAD_ID = len(ASCII)
OPS = ['set', 'add', 'xor', 'sub']
OP2ID = {o: i for i, o in enumerate(OPS)}
IR_OPS = ['push', 'pop', 'add', 'sub', 'xor', 'dup', 'swap']
IR_OP2ID = {o: i for i, o in enumerate(IR_OPS)}
MAIN_CHARS = 'abcdefghijklmnopqrstuvwxyz0123456789'
MAIN_IDS = torch.tensor([CH2ID[c] for c in MAIN_CHARS], dtype=torch.long)
FULL_IDS = torch.arange(len(ASCII), dtype=torch.long)
TASK_ID = {'count_char': 0, 'register': 1, 'arith': 1, 'arithmetic': 1, 'register_exec': 1, 'ir': 2}


# ----------------------------------------------------------------------------- topology
def hypercube_adjacency(n=N, dim=DIM):
    """Exact Q_dim adjacency: cell i neighbours are i XOR 2^k for k=0..dim-1."""
    assert n == (1 << dim)
    adj = [[i ^ (1 << k) for k in range(dim)] for i in range(n)]
    return adj


def ring_adjacency(n=N):
    """H5-S style sequential ring (control/topology-test only): i+-1 mod n."""
    return [[(i - 1) % n, (i + 1) % n] for i in range(n)]


def random_regular_adjacency(n=N, dim=DIM, seed=12345, swaps=20000):
    """Random dim-regular simple graph via degree-preserving 2-edge swaps from Q_dim.
    Same N and same degree (7) as the hypercube; used as the random-graph ablation."""
    import numpy as np
    rng = np.random.default_rng(seed)
    edges = set()
    for i in range(n):
        for k in range(dim):
            j = i ^ (1 << k)
            if i < j:
                edges.add((i, j))
    edges = list(edges)
    edge_set = set(edges)
    for _ in range(swaps):
        idx = rng.choice(len(edges), size=2, replace=False)
        a, b = edges[idx[0]]; c, d = edges[idx[1]]
        if rng.random() < 0.5:
            x, y = (a, c), (b, d)
        else:
            x, y = (a, d), (b, c)
        if x[0] == x[1] or y[0] == y[1]:
            continue
        x = (min(x), max(x)); y = (min(y), max(y))
        if x in edge_set or y in edge_set:
            continue
        edge_set.discard((a, b)); edge_set.discard((c, d))
        edge_set.add(x); edge_set.add(y)
        edges[idx[0]] = x; edges[idx[1]] = y
    adj = [[] for _ in range(n)]
    for a, b in edge_set:
        adj[a].append(b); adj[b].append(a)
    for a in range(n):
        adj[a].sort()
    return adj


def build_adjacency(graph='hypercube', seed=12345):
    if graph == 'hypercube':
        return hypercube_adjacency()
    if graph == 'random':
        return random_regular_adjacency(seed=seed)
    if graph == 'ring':
        return ring_adjacency()
    raise ValueError('unknown graph: ' + str(graph))


def graph_is_hypercube(adj):
    n = len(adj)
    if n != N:
        return False
    for i in range(n):
        if set(adj[i]) != {i ^ (1 << k) for k in range(DIM)}:
            return False
        if len(adj[i]) != DIM:
            return False
    return True


# ----------------------------------------------------------------------------- simulators (identical to H5-S v2)
def simulate_reg(init, prog, lengths):
    B, T, _ = prog.shape
    reg = init.clone()
    ar = torch.arange(B, device=init.device)
    for t in range(T):
        act = t < lengths
        op = prog[:, t, 0]; tg = prog[:, t, 1]; ag = prog[:, t, 2]
        cur = reg[ar, tg]
        new = torch.where(op == 0, ag,
              torch.where(op == 1, (cur + ag) % V,
              torch.where(op == 2, cur ^ ag, (cur - ag) % V)))
        reg[ar, tg] = torch.where(act, new, cur)
    return reg


def simulate_reg_ref(init, prog):
    reg = [int(x) % V for x in init]
    for op, tg, ag in prog:
        o = OPS[op] if isinstance(op, int) else op
        tg = int(tg); ag = int(ag)
        if o == 'set': reg[tg] = ag % V
        elif o == 'add': reg[tg] = (reg[tg] + ag) % V
        elif o == 'xor': reg[tg] = (reg[tg] ^ ag) % V
        elif o == 'sub': reg[tg] = (reg[tg] - ag) % V
        else: raise ValueError(o)
    return reg


def simulate_ir_ref(prog):
    st = []
    for op, arg in prog:
        if op == 'push': st.insert(0, int(arg) % V)
        elif op == 'pop': st.pop(0) if st else None
        elif op in ('add', 'sub', 'xor'):
            if len(st) < 2:
                st.insert(0, int(arg) % V)
            else:
                a, b = st.pop(0), st.pop(0)
                st.insert(0, (a + b) % V if op == 'add' else ((a - b) % V if op == 'sub' else a ^ b))
        elif op == 'dup':
            if len(st) < 4 and st: st.insert(0, st[0])
        elif op == 'swap':
            if len(st) >= 2: st[0], st[1] = st[1], st[0]
        else: raise ValueError(op)
    st = st + [0] * (4 - len(st))
    return st[:4]


def sample_reg(B, Kmin, Kmax, device, gen=None, fixed_K=None):
    if fixed_K is not None:
        K = torch.full((B,), int(fixed_K), dtype=torch.long, device=device)
    else:
        K = torch.randint(Kmin, Kmax + 1, (B,), device=device, generator=gen)
    T = int(K.max().item())
    init = torch.randint(0, V, (B, R_REGS), device=device, generator=gen)
    op = torch.randint(0, len(OPS), (B, T), device=device, generator=gen)
    tg = torch.randint(0, R_REGS, (B, T), device=device, generator=gen)
    ag = torch.randint(0, V, (B, T), device=device, generator=gen)
    prog = torch.stack([op, tg, ag], dim=-1)
    y = simulate_reg(init, prog, K)
    return {'init': init, 'prog': prog, 'K': K, 'y': y}


def sample_ir(B, Kmin, Kmax, device, gen=None, fixed_K=None):
    if fixed_K is not None:
        K = torch.full((B,), int(fixed_K), dtype=torch.long, device=device)
    else:
        K = torch.randint(Kmin, Kmax + 1, (B,), device=device, generator=gen)
    T = int(K.max().item())
    ops = torch.randint(0, len(IR_OPS), (B, T), device=device, generator=gen)
    args = torch.randint(0, V, (B, T), device=device, generator=gen)
    dev = device
    stack = torch.zeros(B, 4, dtype=torch.long, device=dev)
    depth = torch.zeros(B, dtype=torch.long, device=dev)
    for t in range(T):
        act = t < K
        o = ops[:, t].clone()
        o = torch.where((o == 0) & (depth >= 4), torch.full_like(o, 5), o)
        o = torch.where((o == 5) & (depth == 0), torch.zeros_like(o), o)
        o = torch.where((o == 5) & (depth >= 4), torch.full_like(o, 6), o)
        o = torch.where((o == 1) & (depth == 0), torch.zeros_like(o), o)
        o = torch.where((o >= 2) & (o <= 4) & (depth < 2), torch.zeros_like(o), o)
        o = torch.where((t == K - 1) & (depth == 0), torch.zeros_like(o), o)
        ops[:, t] = o
        old = stack
        top = old[:, 0]; sec = old[:, 1]
        arg_t = args[:, t]
        new = old.clone()
        m0 = o == 0; m1 = o == 1; m2 = o == 2; m3 = o == 3; m4 = o == 4; m5 = o == 5; m6 = (o == 6) & (depth >= 2)
        if m0.any(): new[m0] = torch.cat([arg_t[m0].unsqueeze(1), old[m0, :3]], dim=1)
        if m1.any(): new[m1] = torch.cat([old[m1, 1:], torch.zeros(int(m1.sum()), 1, dtype=torch.long, device=dev)], dim=1)
        if m2.any(): new[m2] = torch.cat([((top + sec) % V)[m2].unsqueeze(1), old[m2, 2:], torch.zeros(int(m2.sum()), 1, dtype=torch.long, device=dev)], dim=1)
        if m3.any(): new[m3] = torch.cat([((top - sec) % V)[m3].unsqueeze(1), old[m3, 2:], torch.zeros(int(m3.sum()), 1, dtype=torch.long, device=dev)], dim=1)
        if m4.any(): new[m4] = torch.cat([(top ^ sec)[m4].unsqueeze(1), old[m4, 2:], torch.zeros(int(m4.sum()), 1, dtype=torch.long, device=dev)], dim=1)
        if m5.any(): new[m5] = torch.cat([old[m5, 0:1], old[m5, :3]], dim=1)
        if m6.any(): new[m6] = torch.cat([old[m6, 1:2], old[m6, 0:1], old[m6, 2:]], dim=1)
        delta = ((o == 0) | (o == 5)).long() - ((o == 1) | ((o >= 2) & (o <= 4))).long()
        nd = (depth + delta).clamp(0, 4)
        stack = torch.where(act[:, None], new, old)
        depth = torch.where(act, nd, depth)
    return {'ops': ops, 'args': args, 'K': K, 'stack': stack, 'depth': depth}


def _rand_from(tbl, shape, device, gen):
    idx = torch.randint(0, len(tbl), shape, device=device, generator=gen)
    return tbl.to(device)[idx]


def sample_char(B, Lmin, Lmax, device, gen=None, fixed_lengths=None, mode_mix=(0.40, 0.25, 0.15, 0.20)):
    """Identical to H5-S v2 sample_char (balanced/natural/low-alphabet/block strings)."""
    main = MAIN_IDS.to(device); full = FULL_IDS.to(device)
    if fixed_lengths is not None:
        L = fixed_lengths.to(device).clamp(max=MAXT).long()
        T = int(L.max().item()) if L.numel() else 1
    else:
        L = torch.randint(Lmin, Lmax + 1, (B,), device=device, generator=gen)
        T = Lmax
    pos = torch.arange(T, device=device)[None, :]
    valid = pos < L[:, None]
    use_main = (torch.rand(B, 1, device=device, generator=gen) < 0.90)
    idx = torch.randint(0, len(MAIN_CHARS), (B, T), device=device, generator=gen)
    text = torch.where(use_main, main[idx], _rand_from(full, (B, T), device, gen))
    def rand_char(shape, main_frac=0.9):
        um = torch.rand(shape, device=device, generator=gen) < main_frac
        return torch.where(um, _rand_from(main, shape, device, gen), _rand_from(full, shape, device, gen))
    m = torch.rand(B, device=device, generator=gen)
    b0, b1, b2, b3 = mode_mix[0], mode_mix[0] + mode_mix[1], mode_mix[0] + mode_mix[1] + mode_mix[2], 1.0
    is_bal = m < b0; is_nat = (m >= b0) & (m < b1); is_low = (m >= b1) & (m < b2); is_blk = m >= b2
    t_bal = rand_char((B,), 0.9)
    k = torch.floor(torch.rand(B, device=device, generator=gen) * (L + 1).float()).long()
    k = torch.minimum(k, L)
    scores = torch.rand(B, T, device=device, generator=gen)
    scores = torch.where(valid, scores, torch.full_like(scores, -1.0))
    rank = scores.argsort(dim=1, descending=True).argsort(dim=1)
    sel = (rank < k[:, None]) & valid
    fill = rand_char((B, T), 0.9)
    fill = torch.where(fill == t_bal[:, None], (fill + 1) % len(ASCII), fill)
    text_bal = torch.where(sel, t_bal[:, None], fill)
    j = torch.floor(torch.rand(B, device=device, generator=gen) * L.float()).long().clamp(0, T - 1)
    t_from_text = text.gather(1, j[:, None]).squeeze(1)
    t_nat = torch.where(torch.rand(B, device=device, generator=gen) < 0.75, t_from_text, rand_char((B,), 0.9))
    sc = torch.rand(B, len(MAIN_CHARS), device=device, generator=gen)
    order = sc.argsort(dim=1)
    kk = torch.randint(2, 6, (B,), device=device, generator=gen)
    allowed = torch.zeros(B, len(MAIN_CHARS), dtype=torch.bool, device=device)
    allowed.scatter_(1, order, torch.arange(len(MAIN_CHARS), device=device)[None, :] < kk[:, None])
    mi = torch.randint(0, len(MAIN_CHARS), (B, T), device=device, generator=gen)
    ok = allowed.gather(1, mi)
    first = order[:, 0]
    first_id = main[first]
    text_low = torch.where(ok, main[mi], first_id[:, None])
    t_low = torch.where(torch.rand(B, device=device, generator=gen) < 0.8, first_id, rand_char((B,), 0.9))
    bsz = torch.randint(1, 5, (B,), device=device, generator=gen)
    block = rand_char((B, 4), 0.9)
    bidx = (torch.arange(T, device=device)[None, :] % bsz[:, None])
    text_blk = block.gather(1, bidx)
    t_blk = torch.where(torch.rand(B, device=device, generator=gen) < 0.7, block[:, 0], rand_char((B,), 0.9))
    text = torch.where(is_bal[:, None], text_bal, torch.where(is_low[:, None], text_low, torch.where(is_blk[:, None], text_blk, text)))
    target = torch.where(is_bal, t_bal, torch.where(is_nat, t_nat, torch.where(is_low, t_low, t_blk)))
    text = torch.where(valid, text, torch.full_like(text, PAD_ID))
    counts = ((text == target[:, None]) & valid).sum(dim=1).long()
    return {'chars': text, 'target': target, 'L': L, 'y': counts, 'T': T}


# ----------------------------------------------------------------------------- model
def _local_graph(adj, active_cells):
    """Map the global adjacency onto an active address subset.
    Returns [n, deg] local indices; index n is a zero row (inactive neighbour)."""
    n = len(active_cells)
    pos = {a: i for i, a in enumerate(active_cells)}
    out = []
    for a in active_cells:
        row = [pos.get(j, n) for j in adj[a]]
        out.append(row)
    return torch.tensor(out, dtype=torch.long)


class H6S(nn.Module):
    def __init__(self, d=D, hid=HID, n_cells=N, graph='hypercube', graph_seed=12345, counter_mode='q6', counter_pos_mode='learned'):
        super().__init__()
        self.d = d; self.hid = hid; self.n_cells = n_cells
        self.graph = graph
        self.counter_mode = counter_mode
        self.counter_pos_mode = counter_pos_mode
        assert n_cells == N
        if counter_mode == 'q6':
            self.cnt_addrs = list(CNT_ADDRS); self.tape_addrs = list(TAPE_ADDRS); self.cnt_readout = list(COUNTER_READOUT)
        elif counter_mode == 'snake33':
            self.cnt_addrs = list(SNAKE33); self.tape_addrs = list(TAPE_ADDRS_SNAKE); self.cnt_readout = list(range(33))
        else:
            raise ValueError('unknown counter_mode: ' + str(counter_mode))
        self.char_emb = nn.Embedding(VOCAB, d)
        self.target_emb = nn.Embedding(VOCAB, d)
        self.task_emb = nn.Embedding(4, d)
        self.rop_emb = nn.Embedding(len(OPS), d)
        self.reg_emb = nn.Embedding(R_REGS, d)
        self.arg_emb = nn.Embedding(V, d)
        self.ir_op_emb = nn.Embedding(len(IR_OPS), d)
        self.ir_arg_emb = nn.Embedding(V, d)
        self.reg_val_emb = nn.Embedding(V, d)
        self.char_in = nn.Linear(d, d)
        self.target_in = nn.Linear(d, d)
        self.inst_in = nn.Sequential(nn.Linear(3 * d, hid), nn.GELU(), nn.Linear(hid, d))
        self.ir_in = nn.Sequential(nn.Linear(2 * d, hid), nn.GELU(), nn.Linear(hid, d))
        self.tape_in = nn.Linear(d, d)
        self.cell_type_emb = nn.Parameter(torch.randn(5, d) * 0.02)
        self.stack_pos = nn.Parameter(torch.randn(STK_N, d) * 0.02)
        self.counter_pos = nn.Parameter(torch.randn(len(self.cnt_addrs), d) * 0.02)   # breaks symmetry
        self.start_vec = nn.Parameter(torch.randn(d) * 0.02)
        in_dim = 4 * d + 4
        self.fc1 = nn.Linear(in_dim, hid)
        self.fc2 = nn.Linear(hid, hid)
        self.ln = nn.LayerNorm(hid)
        self.cand = nn.Linear(hid, d)
        self.gate = nn.Linear(hid, d)
        self.skip_h = nn.Linear(d, d)
        self.skip_m = nn.Linear(d, d)
        self.skip_u = nn.Linear(d, d)
        self.count_head = nn.Linear(d, 1)
        self.reg_head = nn.Linear(d, V)
        self.stack_head = nn.Linear(d, V)
        self.tape_head = nn.Linear(d, VOCAB)
        for emb in [self.char_emb, self.target_emb, self.task_emb, self.rop_emb, self.reg_emb, self.arg_emb,
                    self.ir_op_emb, self.ir_arg_emb, self.reg_val_emb]:
            nn.init.normal_(emb.weight, 0.0, 0.02)
        # global adjacency (true Q7 by default; ring/random only for ablations/tests)
        adj = build_adjacency(graph, seed=graph_seed)
        self.register_buffer('adj', torch.tensor(adj, dtype=torch.long))          # [N, deg]
        self.register_buffer('nbr_idx', torch.tensor(adj, dtype=torch.long))
        # per-task local graphs on the active address subsets (inactive neighbour -> zero row)
        for name, cells in [('c', self.cnt_addrs), ('r', REG_ADDRS), ('i', IR_ADDRS)]:
            self.register_buffer(name + '_nbr', _local_graph(adj, cells))
        self.register_buffer('type_idx', torch.tensor(
            [0 if a < 64 else (1 if a < 96 else (2 if a < 104 else (3 if a < 112 else 4))) for a in range(N)],
            dtype=torch.long))
        self.register_buffer('counter_readout', torch.tensor(self.cnt_readout, dtype=torch.long))
        self.register_buffer('tape_addr_idx', torch.tensor(self.tape_addrs, dtype=torch.long))
        self.register_buffer('reg_addrs', torch.tensor(REG_ADDRS, dtype=torch.long))
        self.register_buffer('ir_addrs', torch.tensor(IR_ADDRS, dtype=torch.long))

    def active_cells(self):
        return {'count_counter': self.cnt_addrs, 'count_tape': self.tape_addrs, 'register': REG_ADDRS,
                'ir_stack': IR_ADDRS, 'scratch': SCR_ADDRS}

    def cell_emb(self):
        e = self.cell_type_emb[self.type_idx].clone()
        e[REG0:REG0 + REG_N] = e[REG0:REG0 + REG_N]
        return e

    def _region_emb(self, kind):
        if kind == 'c':
            if self.counter_pos_mode == 'none':
                return self.cell_type_emb[0][None, :].expand(len(self.cnt_addrs), self.d)
            return self.cell_type_emb[0][None, :] + self.counter_pos
        if kind == 'r':
            return self.cell_type_emb[2][None, :].expand(REG_N, self.d)
        return self.cell_type_emb[3][None, :] + self.stack_pos

    def _step(self, h, u, e, flags, mode, lgraph):
        B, n, d = h.shape
        if mode == 'no_neighbor':
            msg = torch.zeros_like(h)
        else:
            h_ext = torch.cat([h, torch.zeros(B, 1, d, device=h.device, dtype=h.dtype)], dim=1)
            msg = h_ext[:, lgraph, :].mean(dim=2)     # mean over the 7 graph neighbours (zero row = inactive)
        if mode == 'input_zero':
            u = torch.zeros_like(u)
        x = torch.cat([h, msg, u[:, None, :].expand(B, n, d),
                       e[None].expand(B, n, d), flags], dim=-1)
        hidden = F.gelu(self.fc1(x))
        hidden = F.gelu(self.fc2(self.ln(hidden)))
        pre = self.cand(hidden) + self.skip_h(h) + self.skip_m(msg) + self.skip_u(u)[:, None, :]
        cand = torch.tanh(pre)
        gate = torch.sigmoid(self.gate(hidden))
        return (1.0 - gate) * h + gate * cand

    def _step_ck(self, h, u, e, flags, mode, lgraph):
        if self.training and getattr(self, 'use_ckpt', False):
            return _ckpt(self._step, h, u, e, flags, mode, lgraph, use_reentrant=False)
        return self._step(h, u, e, flags, mode, lgraph)

    def _flags(self, B, n, device, dtype):
        return torch.zeros(B, n, 4, device=device, dtype=dtype)

    def forward_char(self, chars, target, lengths, mode='full', noise=0.0, u_drop=0.0):
        # active region: counter cells (q6: 64-cell Q6 subcube; snake33: 33-cell induced path in Q7);
        # tape buffer cells are written only, never stepped.
        B, T = chars.shape; dt = self.start_vec.dtype; dev = chars.device
        n = len(self.cnt_addrs)
        h = torch.zeros(B, n, self.d, device=dev, dtype=dt)
        tape = torch.zeros(B, TAPE_N, self.d, device=dev, dtype=dt)
        if mode == 'state_zero':
            cl = self.count_head(torch.zeros(B, n, self.d, device=dev, dtype=dt)).squeeze(-1)[:, self.counter_readout]
            return {'count_logits': cl, 'tape_logits': None, 'state': torch.cat([tape, h], dim=1)}
        e = self._region_emb('c'); lgraph = self.c_nbr
        if mode != 'init_zero':
            h[:, 0, :] = self.start_vec
        flags = self._flags(B, n, dev, dt)
        for t in range(T):
            act = t < lengths
            if not bool(act.any()): break
            c = chars[:, t]
            u = self.char_in(self.char_emb(c)) + self.target_in(self.target_emb(target)) + self.task_emb.weight[0]
            if noise > 0: u = u + noise * torch.randn_like(u)
            if u_drop > 0: u = F.dropout(u, p=u_drop, training=True)
            if mode not in ('tape_zero', 'input_zero'):
                w = self.tape_in(self.char_emb(c))
                tape[:, t, :] = torch.where(act[:, None], w, tape[:, t, :])
            h_new = self._step_ck(h, u, e, flags, mode, lgraph)
            h = torch.where(act[:, None, None], h_new, h)
        if mode == 'answer_zero':
            cl = self.count_head(torch.zeros_like(h)).squeeze(-1)[:, self.counter_readout]
        else:
            cl = self.count_head(h).squeeze(-1)[:, self.counter_readout]
        tl = self.tape_head(tape[:, :T, :]) if mode != 'state_zero' else None
        return {'count_logits': cl, 'tape_logits': tl, 'state': torch.cat([tape, h], dim=1)}

    def forward_reg(self, init, prog, lengths, mode='full', noise=0.0, u_drop=0.0, mask_drop=0.0):
        # active region: 8 register cells 96..103 (Q3 subcube)
        B, T, _ = prog.shape; dt = self.start_vec.dtype; dev = init.device
        n = REG_N
        h = torch.zeros(B, n, self.d, device=dev, dtype=dt)
        if mode == 'state_zero':
            rl = self.reg_head(h)
            return {'reg_logits': rl, 'state': h, 'addr': REG_ADDRS}
        e = self._region_emb('r'); lgraph = self.r_nbr
        if mode != 'init_zero':
            h = self.reg_val_emb(init)
        ar = torch.arange(B, device=dev)
        for t in range(T):
            act = t < lengths
            if not bool(act.any()): break
            op = prog[:, t, 0]; tg = prog[:, t, 1]; ag = prog[:, t, 2]
            u = self.inst_in(torch.cat([self.rop_emb(op), self.reg_emb(tg), self.arg_emb(ag)], dim=-1)) + self.task_emb.weight[1]
            if noise > 0: u = u + noise * torch.randn_like(u)
            if u_drop > 0: u = F.dropout(u, p=u_drop, training=True)
            flags = self._flags(B, n, dev, dt)
            if mask_drop > 0:
                keep = torch.rand(B, device=dev) >= mask_drop
                flags[ar[keep], tg[keep], 0] = 1.0
            else:
                flags[ar, tg, 0] = 1.0
            h_new = self._step_ck(h, u, e, flags, mode, lgraph)
            h = torch.where(act[:, None, None], h_new, h)
        if mode == 'answer_zero':
            rl = self.reg_head(torch.zeros_like(h))
        else:
            rl = self.reg_head(h)
        return {'reg_logits': rl, 'state': h, 'addr': REG_ADDRS}

    def forward_ir(self, ops, args, lengths, mode='full', noise=0.0, u_drop=0.0):
        # active region: 4 stack cells at addresses 104,105,107,111 (induced P4, local 0 = top)
        B, T = ops.shape; dt = self.start_vec.dtype; dev = ops.device
        n = STK_N
        h = torch.zeros(B, n, self.d, device=dev, dtype=dt)
        if mode == 'state_zero':
            sl = self.stack_head(h)
            return {'stack_logits': sl, 'state': h, 'addr': IR_ADDRS}
        e = self._region_emb('i'); lgraph = self.i_nbr
        flags = self._flags(B, n, dev, dt)
        for t in range(T):
            act = t < lengths
            if not bool(act.any()): break
            o = ops[:, t]; a = args[:, t]
            u = self.ir_in(torch.cat([self.ir_op_emb(o), self.ir_arg_emb(a)], dim=-1)) + self.task_emb.weight[2]
            if noise > 0: u = u + noise * torch.randn_like(u)
            if u_drop > 0: u = F.dropout(u, p=u_drop, training=True)
            h_new = self._step_ck(h, u, e, flags, mode, lgraph)
            h = torch.where(act[:, None, None], h_new, h)
        if mode == 'answer_zero':
            sl = self.stack_head(torch.zeros_like(h))
        else:
            sl = self.stack_head(h)
        return {'stack_logits': sl, 'state': h, 'addr': IR_ADDRS}

    def num_state_bytes(self, dtype_bytes=4):
        return self.n_cells * self.d * dtype_bytes


# ----------------------------------------------------------------------------- runtime API
def load_model(path, device='cpu'):
    dev = torch.device(device)
    ck = torch.load(path, map_location=dev, weights_only=False)
    cfg = ck.get('config', {}) if isinstance(ck, dict) else {}
    m = H6S(d=cfg.get('d', D), hid=cfg.get('hid', HID), n_cells=cfg.get('n_cells', N),
            graph=cfg.get('graph', 'hypercube'), graph_seed=cfg.get('graph_seed', 12345),
            counter_mode=cfg.get('counter_mode', 'q6'), counter_pos_mode=cfg.get('counter_pos_mode', 'learned'))
    sd = ck['state_dict'] if isinstance(ck, dict) and 'state_dict' in ck else ck
    sd = {k: v.to(dev) for k, v in sd.items()}
    miss, unexp = m.load_state_dict(sd, strict=False)
    bad = [k for k in miss if not (k.startswith('adj') or k.endswith('_nbr') or k.endswith('_readout') or k.endswith('_addrs') or k == 'tape_addr_idx')]
    if bad or unexp: raise RuntimeError(f'ckpt mismatch missing={miss} unexpected={unexp}')
    m.to(dev); m.eval()
    return m


def _abstain(reason):
    return {'task': 'abstain', 'reason': str(reason), 'verified': False}


@torch.no_grad()
def _predict_count(model, text, target, device):
    chars = torch.tensor([[CH2ID[c] for c in text]], dtype=torch.long, device=device)
    tgt = torch.tensor([CH2ID[target]], dtype=torch.long, device=device)
    L = torch.tensor([len(text)], dtype=torch.long, device=device)
    out = model.forward_char(chars, tgt, L, mode='full')
    return int(out['count_logits'][0].argmax().item())


@torch.no_grad()
def _predict_reg(model, init, prog, device):
    init_t = torch.tensor([init], dtype=torch.long, device=device)
    prog_t = torch.tensor([prog], dtype=torch.long, device=device)
    L = torch.tensor([len(prog)], dtype=torch.long, device=device)
    out = model.forward_reg(init_t, prog_t, L, mode='full')
    return out['reg_logits'][0].argmax(-1).tolist()


@torch.no_grad()
def _predict_ir(model, ops, args, device):
    ops_t = torch.tensor([ops], dtype=torch.long, device=device)
    args_t = torch.tensor([args], dtype=torch.long, device=device)
    L = torch.tensor([len(ops)], dtype=torch.long, device=device)
    out = model.forward_ir(ops_t, args_t, L, mode='full')
    return out['stack_logits'][0].argmax(-1).tolist()


def _check_ascii(s):
    return isinstance(s, str) and len(s) > 0 and all(c in CH2ID for c in s)


@torch.no_grad()
def execute(model, task, device=None):
    """Runtime execute(task_dict) -> state JSON dict. Verifier is exact (Python string/VM ref)."""
    if device is None:
        device = next(model.parameters()).device
    if not isinstance(task, dict): return _abstain('invalid_args')
    tt = task.get('task')
    if tt == 'count_char':
        text = task.get('text'); target = task.get('target')
        if not _check_ascii(text): return _abstain('invalid_args')
        if not (isinstance(target, str) and len(target) == 1 and target in CH2ID): return _abstain('invalid_args')
        if len(text) > MAXT: return _abstain('out_of_range')
        ans = _predict_count(model, text, target, device)
        truth = text.count(target)
        return {'task': 'count_char', 'text': text, 'target': target, 'answer': ans, 'verified': bool(ans == truth)}
    if tt in ('register', 'arith', 'arithmetic', 'register_exec'):
        init = task.get('init'); prog = task.get('program')
        if not isinstance(init, list) or not isinstance(prog, list): return _abstain('invalid_args')
        if len(init) not in (4, 8): return _abstain('invalid_args')
        init8 = [int(x) for x in init] + [0] * (8 - len(init))
        if any((x < 0 or x >= V) for x in init8): return _abstain('out_of_range')
        if len(prog) < 1 or len(prog) > 16: return _abstain('out_of_range')
        norm = []
        for ins in prog:
            if not isinstance(ins, (list, tuple)) or len(ins) != 3: return _abstain('invalid_args')
            o, r, a = ins
            if isinstance(o, str):
                o = o.lower()
                if o not in OP2ID: return _abstain('invalid_args')
                oi = OP2ID[o]
            else:
                oi = int(o)
                if oi < 0 or oi >= len(OPS): return _abstain('invalid_args')
            r = int(r); a = int(a)
            if r < 0 or r >= R_REGS or a < 0 or a >= V: return _abstain('out_of_range')
            norm.append([OPS[oi], r, a])
        init_t = torch.tensor([init8], dtype=torch.long, device=device)
        prog_t = torch.tensor([[[OP2ID[o], r, a] for o, r, a in norm]], dtype=torch.long, device=device)
        L = torch.tensor([len(norm)], dtype=torch.long, device=device)
        out = model.forward_reg(init_t, prog_t, L, mode='full')
        pred = out['reg_logits'][0].argmax(-1).tolist()
        truth = simulate_reg_ref(init8, [(OP2ID[o], r, a) for o, r, a in norm])
        out_task = tt if tt in ('register', 'arith', 'arithmetic') else 'register'
        return {'task': out_task, 'init': init8, 'program': norm, 'registers': pred, 'answer': int(pred[0]), 'verified': bool(pred == truth)}
    if tt == 'ir':
        prog = task.get('program')
        if not isinstance(prog, list) or len(prog) < 1 or len(prog) > 16: return _abstain('invalid_args')
        norm = []
        for ins in prog:
            if isinstance(ins, str): o, a = ins, 0
            elif isinstance(ins, (list, tuple)) and len(ins) in (1, 2): o, a = ins[0], (ins[1] if len(ins) == 2 else 0)
            else: return _abstain('invalid_args')
            if not isinstance(o, str) or o not in IR_OP2ID: return _abstain('invalid_args')
            a = int(a)
            if a < 0 or a >= V: return _abstain('out_of_range')
            norm.append([o, a])
        ops = [IR_OP2ID[o] for o, a in norm]; args = [a for o, a in norm]
        st = _predict_ir(model, ops, args, device)
        truth = simulate_ir_ref([(o, a) for o, a in norm])
        return {'task': 'ir', 'program': norm, 'stack': st, 'answer': int(st[0]), 'verified': bool(st[0] == truth[0])}
    return _abstain('unsupported_task')


def parse_task_line(line):
    line = line.strip()
    if line.startswith('{'): return json.loads(line)
    parts = line.split('|')
    if parts[0] == 'count_char' and len(parts) == 3:
        return {'task': 'count_char', 'text': parts[1], 'target': parts[2]}
    if parts[0] in ('register', 'arith') and len(parts) == 3:
        init = [int(x) for x in parts[1].split(',') if x != '']
        prog = []
        for tok in parts[2].split(';'):
            if not tok: continue
            o, r, a = tok.split(':'); prog.append([o, int(r), int(a)])
        return {'task': parts[0], 'init': init, 'program': prog}
    if parts[0] == 'ir' and len(parts) == 2:
        prog = []
        for tok in parts[1].split(';'):
            if not tok: continue
            if ':' in tok: o, a = tok.split(':'); prog.append([o, int(a)])
            else: prog.append([tok, 0])
        return {'task': 'ir', 'program': prog}
    raise ValueError('bad task line: ' + line)


def execute_line(model, line, device=None):
    return execute(model, parse_task_line(line), device=device)


def state_json(state):
    return json.dumps(state, ensure_ascii=False, separators=(',', ':'))


def _selftest():
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    g = torch.Generator(device=dev); g.manual_seed(1234)
    b = sample_reg(64, 1, 16, dev, g)
    for i in range(64):
        pg = b['prog'][i, :int(b['K'][i])].tolist()
        ref = simulate_reg_ref(b['init'][i].tolist(), [(int(o), int(r), int(a)) for o, r, a in pg])
        assert ref == b['y'][i].tolist()
    q = sample_ir(200, 1, 16, dev, g)
    for i in range(200):
        k = int(q['K'][i])
        pg = [(IR_OPS[int(o)], int(a)) for o, a in zip(q['ops'][i, :k].tolist(), q['args'][i, :k].tolist())]
        assert simulate_ir_ref(pg) == q['stack'][i].tolist()
    c = sample_char(500, 4, 20, dev, g)
    for i in range(500):
        L = int(c['L'][i]); ids = c['chars'][i, :L].tolist(); tg = int(c['target'][i])
        s = ''.join(ASCII[j] for j in ids)
        assert s.count(ASCII[tg]) == int(c['y'][i])
    print('data self-test OK: reg/ir/char verifiers exact')
    adj = build_adjacency('hypercube')
    assert graph_is_hypercube(adj)
    m = H6S(graph='hypercube').to(dev)
    print('graph', m.graph, 'params', sum(p.numel() for p in m.parameters()), 'state_bytes', m.num_state_bytes())
    assert (m.nbr_idx.cpu() == torch.tensor(hypercube_adjacency())).all()
    out = m.forward_char(c['chars'], c['target'], c['L'])
    print('char logits', tuple(out['count_logits'].shape), 'tape', tuple(out['tape_logits'].shape))
    b = sample_reg(32, 1, 8, dev, g); out = m.forward_reg(b['init'], b['prog'], b['K'])
    print('reg logits', tuple(out['reg_logits'].shape))
    q = sample_ir(32, 1, 8, dev, g); out = m.forward_ir(q['ops'], q['args'], q['K'])
    print('ir logits', tuple(out['stack_logits'].shape))
    for cm, cpm in (('q6', 'learned'), ('snake33', 'learned'), ('snake33', 'none')):
        m2 = H6S(graph='hypercube', counter_mode=cm, counter_pos_mode=cpm).to(dev)
        o2 = m2.forward_char(c['chars'][:8], c['target'][:8], c['L'][:8])
        print('counter_mode', cm, 'counter_pos_mode', cpm, 'params', sum(p.numel() for p in m2.parameters()), 'active', len(m2.cnt_addrs),
              'readout', len(m2.cnt_readout), 'count_logits', tuple(o2['count_logits'].shape))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--selftest', action='store_true'); ap.add_argument('--bench', action='store_true')
    ap.add_argument('--graph', default='hypercube')
    a = ap.parse_args()
    if a.selftest or a.bench: _selftest()
