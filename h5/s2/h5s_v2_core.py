#!/usr/bin/env python3
"""H5-S v2 clean-room state core (new weights; no H3/H4).

128 cells x d=128 (state 64 KB fp32), no attention, no KV cache. Iterative local
state updates: each step every cell updates from (own state, 2 local ring-neighbors,
broadcast route/input frame, cell-type embedding, route flags).

Tasks (all verifier-exact, no LLM answers):
  count_char : text (4..32 chars), target char -> count 0..32. Tape cells hold chars,
               counter cells hold a one-hot count 0..32 (uniform cell rule -> length gen).
  register   : 8 regs mod 16, K<=16 ops (set/add/xor/sub), target register cells updated.
  ir         : 4-deep stack VM, K<=16 ops (push/pop/add/sub/xor/dup/swap), top-of-stack answer.
"""
import argparse, json, math, os, random, string, time
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _ckpt

N = 128; D = 128; HID = 256; MAXT = 32
R_REGS = 8; V = 16
TAPE0, TAPE_N = 0, 32          # cells 0..31   : char tape
CNT0, CNT_N = 32, 33           # cells 32..64  : one-hot counter 0..32
REG0, REG_N = 65, 8            # cells 65..72  : registers
STK0, STK_N = 73, 4            # cells 73..76  : stack (73 = top)
SCR0, SCR_N = 77, 51           # cells 77..127 : scratch workspace (updated, not read out)
REGIONS = [(TAPE0, TAPE0+TAPE_N), (CNT0, CNT0+CNT_N), (REG0, REG0+REG_N), (STK0, STK0+STK_N), (SCR0, SCR0+SCR_N)]

ASCII = ''.join(chr(c) for c in range(32, 127))   # 95 printable ASCII chars
CH2ID = {c: i for i, c in enumerate(ASCII)}
VOCAB = len(ASCII) + 1                             # 96 (last = PAD)
PAD_ID = len(ASCII)
OPS = ['set', 'add', 'xor', 'sub']
OP2ID = {o: i for i, o in enumerate(OPS)}
IR_OPS = ['push', 'pop', 'add', 'sub', 'xor', 'dup', 'swap']
IR_OP2ID = {o: i for i, o in enumerate(IR_OPS)}
MAIN_CHARS = 'abcdefghijklmnopqrstuvwxyz0123456789'
MAIN_IDS = torch.tensor([CH2ID[c] for c in MAIN_CHARS], dtype=torch.long)
FULL_IDS = torch.arange(len(ASCII), dtype=torch.long)
TASK_ID = {'count_char': 0, 'register': 1, 'arith': 1, 'arithmetic': 1, 'register_exec': 1, 'ir': 2}


# ----------------------------------------------------------------------------- simulators
def simulate_reg(init, prog, lengths):
    """Vectorized register machine. init [B,8], prog [B,T,3], lengths [B] -> final regs [B,8]."""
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
    """Scalar stack-VM reference. prog: list of (op, arg). Returns final stack (top first, max 4)."""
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
        # remap invalid ops to keep the VM valid without under/overflow
        o = torch.where((o == 0) & (depth >= 4), torch.full_like(o, 5), o)        # push full -> dup
        o = torch.where((o == 5) & (depth == 0), torch.zeros_like(o), o)          # dup empty -> push
        o = torch.where((o == 5) & (depth >= 4), torch.full_like(o, 6), o)        # dup full -> swap
        o = torch.where((o == 1) & (depth == 0), torch.zeros_like(o), o)          # pop empty -> push
        o = torch.where((o >= 2) & (o <= 4) & (depth < 2), torch.zeros_like(o), o)  # binary underflow -> push
        o = torch.where((t == K - 1) & (depth == 0), torch.zeros_like(o), o)      # final non-empty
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


# ----------------------------------------------------------------------------- char data
def _rand_from(tbl, shape, device, gen):
    idx = torch.randint(0, len(tbl), shape, device=device, generator=gen)
    return tbl.to(device)[idx]

def sample_char(B, Lmin, Lmax, device, gen=None, fixed_lengths=None, mode_mix=(0.40, 0.25, 0.15, 0.20)):
    """Balanced-count + natural + low-alphabet + block/repeat strings. Returns ids/pad + lengths + target + count."""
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
    # ---- balanced: exact count k ~ U[0..L], others != target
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
    # ---- natural: random text; target mostly drawn from text (or random if absent)
    j = torch.floor(torch.rand(B, device=device, generator=gen) * L.float()).long().clamp(0, T - 1)
    t_from_text = text.gather(1, j[:, None]).squeeze(1)
    t_nat = torch.where(torch.rand(B, device=device, generator=gen) < 0.75, t_from_text, rand_char((B,), 0.9))
    # ---- low alphabet: 2..5 distinct chars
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
    # ---- block/repeat: repeat a random block of length 1..4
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
class H5S2(nn.Module):
    def __init__(self, d=D, hid=HID, n_cells=N):
        super().__init__()
        self.d = d; self.hid = hid; self.n_cells = n_cells
        assert n_cells == N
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
        # fixed region ring graph (no attention)
        prev = list(range(N)); nxt = list(range(N)); pm = [0.0] * N; nm = [0.0] * N; typ = [4] * N
        for ri, (s, e) in enumerate(REGIONS):
            for i in range(s, e):
                typ[i] = ri
                if i > s: prev[i] = i - 1; pm[i] = 1.0
                if i < e - 1: nxt[i] = i + 1; nm[i] = 1.0
        self.register_buffer('prev_idx', torch.tensor(prev, dtype=torch.long))
        self.register_buffer('next_idx', torch.tensor(nxt, dtype=torch.long))
        self.register_buffer('prev_mask', torch.tensor(pm))
        self.register_buffer('next_mask', torch.tensor(nm))
        self.register_buffer('type_idx', torch.tensor(typ, dtype=torch.long))
        # task-addressed local ring graphs (char: tape+counter 65 cells; register: 8; ir: 4)
        for name, lo, hi in [('c', TAPE0, CNT0 + CNT_N), ('r', REG0, REG0 + REG_N), ('i', STK0, STK0 + STK_N)]:
            n = hi - lo
            prev = list(range(n)); nxt = list(range(n)); pm = [0.0] * n; nm = [0.0] * n
            for i in range(n):
                gi = lo + i
                in_tape = gi < CNT0
                in_cnt = CNT0 <= gi < CNT0 + CNT_N
                if in_tape:
                    if gi > TAPE0: prev[i] = i - 1; pm[i] = 1.0
                    if gi < TAPE0 + TAPE_N - 1: nxt[i] = i + 1; nm[i] = 1.0
                elif in_cnt:
                    if gi > CNT0: prev[i] = i - 1; pm[i] = 1.0
                    if gi < CNT0 + CNT_N - 1: nxt[i] = i + 1; nm[i] = 1.0
                else:
                    if i > 0: prev[i] = i - 1; pm[i] = 1.0
                    if i < n - 1: nxt[i] = i + 1; nm[i] = 1.0
            self.register_buffer(name + '_prev', torch.tensor(prev, dtype=torch.long))
            self.register_buffer(name + '_next', torch.tensor(nxt, dtype=torch.long))
            self.register_buffer(name + '_pm', torch.tensor(pm))
            self.register_buffer(name + '_nm', torch.tensor(nm))
        # counter-only ring (33 cells): tape cells are a pure written buffer, not stepped
        n = CNT_N; prev = list(range(n)); nxt = list(range(n)); pm = [0.0] * n; nm = [0.0] * n
        for i in range(n):
            if i > 0: prev[i] = i - 1; pm[i] = 1.0
            if i < n - 1: nxt[i] = i + 1; nm[i] = 1.0
        self.register_buffer('n_prev', torch.tensor(prev, dtype=torch.long))
        self.register_buffer('n_next', torch.tensor(nxt, dtype=torch.long))
        self.register_buffer('n_pm', torch.tensor(pm)); self.register_buffer('n_nm', torch.tensor(nm))
        for emb in [self.char_emb, self.target_emb, self.task_emb, self.rop_emb, self.reg_emb, self.arg_emb,
                    self.ir_op_emb, self.ir_arg_emb, self.reg_val_emb]:
            nn.init.normal_(emb.weight, 0.0, 0.02)

    def cell_emb(self):
        e = self.cell_type_emb[self.type_idx].clone()
        e[STK0:STK0 + STK_N] = e[STK0:STK0 + STK_N] + self.stack_pos
        return e

    def _region_emb(self, kind):
        if kind == 'c':
            idx = torch.cat([torch.arange(TAPE0, TAPE0 + TAPE_N), torch.arange(CNT0, CNT0 + CNT_N)])
            return self.cell_type_emb[self.type_idx[idx]]
        if kind == 'n':
            idx = torch.arange(CNT0, CNT0 + CNT_N)
            return self.cell_type_emb[self.type_idx[idx]]
        if kind == 'r':
            idx = torch.arange(REG0, REG0 + REG_N)
            return self.cell_type_emb[self.type_idx[idx]]
        idx = torch.arange(STK0, STK0 + STK_N)
        return self.cell_type_emb[self.type_idx[idx]] + self.stack_pos

    def _graph(self, kind):
        return (getattr(self, kind + '_prev'), getattr(self, kind + '_next'),
                getattr(self, kind + '_pm'), getattr(self, kind + '_nm'))

    def _step(self, h, u, e, flags, mode, g):
        B, n, d = h.shape
        prev, nxt, pm, nm = g
        if mode == 'no_neighbor':
            msg = torch.zeros_like(h)
        else:
            msg = 0.5 * (pm[None, :, None] * h[:, prev, :] + nm[None, :, None] * h[:, nxt, :])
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

    def _step_ck(self, h, u, e, flags, mode, g):
        if self.training and getattr(self, 'use_ckpt', False):
            return _ckpt(self._step, h, u, e, flags, mode, g, use_reentrant=False)
        return self._step(h, u, e, flags, mode, g)

    def _flags(self, B, n, device, dtype):
        return torch.zeros(B, n, 4, device=device, dtype=dtype)

    def forward_char(self, chars, target, lengths, mode='full', noise=0.0, u_drop=0.0):
        # tape cells 0..31 = written char buffer; counter cells 32..64 = stepped ring (33 one-hot count cells).
        # Counter cells are ring-isolated from tape cells, so stepping only the 33 counter cells is exact.
        B, T = chars.shape; dt = self.start_vec.dtype; dev = chars.device
        n = CNT_N
        h = torch.zeros(B, n, self.d, device=dev, dtype=dt)          # counter cells
        tape = torch.zeros(B, TAPE_N, self.d, device=dev, dtype=dt)  # tape cells
        if mode == 'state_zero':
            cl = self.count_head(h).squeeze(-1)
            return {'count_logits': cl, 'tape_logits': None, 'state': torch.cat([tape, h], dim=1)}
        e = self._region_emb('n'); g = self._graph('n')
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
            h_new = self._step_ck(h, u, e, flags, mode, g)
            h = torch.where(act[:, None, None], h_new, h)
        if mode == 'answer_zero':
            cl = self.count_head(torch.zeros_like(h)).squeeze(-1)
        else:
            cl = self.count_head(h).squeeze(-1)
        tl = self.tape_head(tape[:, :T, :]) if mode != 'state_zero' else None
        return {'count_logits': cl, 'tape_logits': tl, 'state': torch.cat([tape, h], dim=1)}

    def forward_reg(self, init, prog, lengths, mode='full', noise=0.0, u_drop=0.0, mask_drop=0.0):
        # active region: 8 register cells (local 0..7)
        B, T, _ = prog.shape; dt = self.start_vec.dtype; dev = init.device
        n = REG_N
        h = torch.zeros(B, n, self.d, device=dev, dtype=dt)
        if mode == 'state_zero':
            rl = self.reg_head(h)
            return {'reg_logits': rl, 'state': h}
        e = self._region_emb('r'); g = self._graph('r')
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
            h_new = self._step_ck(h, u, e, flags, mode, g)
            h = torch.where(act[:, None, None], h_new, h)
        if mode == 'answer_zero':
            rl = self.reg_head(torch.zeros_like(h))
        else:
            rl = self.reg_head(h)
        return {'reg_logits': rl, 'state': h}

    def forward_ir(self, ops, args, lengths, mode='full', noise=0.0, u_drop=0.0):
        # active region: 4 stack cells (local 0 = top .. 3 = deepest, local indices 0..3)
        B, T = ops.shape; dt = self.start_vec.dtype; dev = ops.device
        n = STK_N
        h = torch.zeros(B, n, self.d, device=dev, dtype=dt)
        if mode == 'state_zero':
            sl = self.stack_head(h)
            return {'stack_logits': sl, 'state': h}
        e = self._region_emb('i'); g = self._graph('i')
        flags = self._flags(B, n, dev, dt)
        for t in range(T):
            act = t < lengths
            if not bool(act.any()): break
            o = ops[:, t]; a = args[:, t]
            u = self.ir_in(torch.cat([self.ir_op_emb(o), self.ir_arg_emb(a)], dim=-1)) + self.task_emb.weight[2]
            if noise > 0: u = u + noise * torch.randn_like(u)
            if u_drop > 0: u = F.dropout(u, p=u_drop, training=True)
            h_new = self._step_ck(h, u, e, flags, mode, g)
            h = torch.where(act[:, None, None], h_new, h)
        if mode == 'answer_zero':
            sl = self.stack_head(torch.zeros_like(h))
        else:
            sl = self.stack_head(h)
        return {'stack_logits': sl, 'state': h}

    def num_state_bytes(self, dtype_bytes=4):
        return self.n_cells * self.d * dtype_bytes


# ----------------------------------------------------------------------------- runtime API
_MODEL_CACHE = {}

def load_model(path, device='cpu'):
    dev = torch.device(device)
    ck = torch.load(path, map_location=dev, weights_only=False)
    cfg = ck.get('config', {}) if isinstance(ck, dict) else {}
    m = H5S2(d=cfg.get('d', D), hid=cfg.get('hid', HID), n_cells=cfg.get('n_cells', N))
    sd = ck['state_dict'] if isinstance(ck, dict) and 'state_dict' in ck else ck
    sd = {k: v.to(dev) for k, v in sd.items()}
    # buffers (ring graphs) are deterministic constants; allow old ckpts that predate a graph buffer
    miss, unexp = m.load_state_dict(sd, strict=False)
    bad = [k for k in miss if not (k.endswith('_prev') or k.endswith('_next') or k.endswith('_pm') or k.endswith('_nm'))]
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
        # task answer = top of stack (stack[0]); 'stack' is the model's 4-slot cell state (top-first)
        return {'task': 'ir', 'program': norm, 'stack': st, 'answer': int(st[0]), 'verified': bool(st[0] == truth[0])}
    return _abstain('unsupported_task')

def parse_task_line(line):
    """Convenience line format: count_char|strawberry|r or register|1,2,3,4|set:0:5;add:0:3."""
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


# ----------------------------------------------------------------------------- self-test
def _selftest():
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    g = torch.Generator(device=dev); g.manual_seed(1234)
    # reg sim check
    b = sample_reg(64, 1, 16, dev, g)
    for i in range(64):
        pg = b['prog'][i, :int(b['K'][i])].tolist()
        ref = simulate_reg_ref(b['init'][i].tolist(), [(int(o), int(r), int(a)) for o, r, a in pg])
        assert ref == b['y'][i].tolist(), (i, ref, b['y'][i].tolist())
    # ir sim check
    q = sample_ir(200, 1, 16, dev, g)
    for i in range(200):
        k = int(q['K'][i])
        pg = [(IR_OPS[int(o)], int(a)) for o, a in zip(q['ops'][i, :k].tolist(), q['args'][i, :k].tolist())]
        ref = simulate_ir_ref(pg)
        assert ref == q['stack'][i].tolist(), (i, pg, ref, q['stack'][i].tolist())
    # char check
    c = sample_char(500, 4, 20, dev, g)
    for i in range(500):
        L = int(c['L'][i]); ids = c['chars'][i, :L].tolist(); tg = int(c['target'][i])
        s = ''.join(ASCII[j] for j in ids)
        assert s.count(ASCII[tg]) == int(c['y'][i]), (s, ASCII[tg], c['y'][i])
        assert int(c['y'][i]) <= L
    print('data self-test OK: reg/ir/char verifiers exact; L min/max', int(c['L'].min()), int(c['L'].max()), 'counts', int(c['y'].min()), int(c['y'].max()))
    m = H5S2().to(dev)
    print('params', sum(p.numel() for p in m.parameters()), 'state_bytes', m.num_state_bytes())
    out = m.forward_char(c['chars'], c['target'], c['L'])
    print('char logits', tuple(out['count_logits'].shape), 'tape', tuple(out['tape_logits'].shape))
    b = sample_reg(32, 1, 8, dev, g); out = m.forward_reg(b['init'], b['prog'], b['K'])
    print('reg logits', tuple(out['reg_logits'].shape))
    q = sample_ir(32, 1, 8, dev, g); out = m.forward_ir(q['ops'], q['args'], q['K'])
    print('ir logits', tuple(out['stack_logits'].shape))
    if dev.type == 'cuda':
        torch.cuda.synchronize()
        import time as _t
        for B, T in [(1024, 8), (1024, 12), (1024, 20)]:
            cc = sample_char(B, T, T, dev, g, fixed_lengths=torch.full((B,), T, dtype=torch.long))
            opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
            # warmup
            for _ in range(2):
                o = m.forward_char(cc['chars'], cc['target'], cc['L']); loss = F.cross_entropy(o['count_logits'], cc['y'])
                opt.zero_grad(); loss.backward(); opt.step()
            torch.cuda.synchronize(); t0 = _t.time()
            for _ in range(5):
                o = m.forward_char(cc['chars'], cc['target'], cc['L']); loss = F.cross_entropy(o['count_logits'], cc['y'])
                opt.zero_grad(); loss.backward(); opt.step()
            torch.cuda.synchronize()
            print(f'bench char B={B} T={T}: {(_t.time()-t0)/5*1000:.1f} ms/step')

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--selftest', action='store_true'); ap.add_argument('--bench', action='store_true')
    a = ap.parse_args()
    if a.selftest or a.bench: _selftest()
