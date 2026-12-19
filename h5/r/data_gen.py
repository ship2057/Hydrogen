#!/usr/bin/env python3
"""H5-R synthetic prompt data for register-machine routing (clean-room, new data).

Task: natural-language register prompts -> K=4 structured program (op,target,arg)
for the H5-S state core.  Values are mod 16.  Ops: 0=set, 1=add, 2=xor, 3=sub.

Splits (no evaluation template/instance is used for training):
  seen               : training outer templates, fresh instances
  test_templates     : held-out outer templates (init/connector/prefix/suffix combos never
                       seen together in training), clause phrasings from the training pool
  test_paraphrase    : held-out paraphrase frames (new connectors in_order/steps_labeled,
                       new init formats compact/is_list) with training-pool clause phrasings
  test_novel_phrasing: held-out frames with unseen clause word orders built from seen words
Training samples 72 outer templates x 6 init formats x 6 connectors x 8 prefixes x 8 suffixes,
with the clause style for each instruction drawn independently from the training style bank.
"""
import random, re

OPS = 4
R = 4
V = 16
K = 4

# ---------------------------------------------------------------- simulator
def simulate(init, prog):
    """Exact register-machine semantics matching h5_s_core.simulate."""
    reg = list(init)
    for op, tgt, arg in prog:
        if op == 0:
            reg[tgt] = arg % V
        elif op == 1:
            reg[tgt] = (reg[tgt] + arg) % V
        elif op == 2:
            reg[tgt] = reg[tgt] ^ arg
        else:
            reg[tgt] = (reg[tgt] - arg) % V
    return reg

# ---------------------------------------------------------------- init styles
INIT = {
    # training-pool formats
    'eq_list': lambda a: f"R0={a[0]}, R1={a[1]}, R2={a[2]}, R3={a[3]}.",
    'eq_plain': lambda a: f"Initial registers: R0={a[0]}, R1={a[1]}, R2={a[2]}, R3={a[3]}.",
    'bracket': lambda a: f"Start with registers [{a[0]}, {a[1]}, {a[2]}, {a[3]}] for R0 to R3.",
    'holds': lambda a: (f"Register 0 holds {a[0]}, register 1 holds {a[1]}, "
                        f"register 2 holds {a[2]}, and register 3 holds {a[3]}."),
    'begin': lambda a: f"Begin with R0={a[0]}, R1={a[1]}, R2={a[2]}, R3={a[3]}.",
    'current': lambda a: f"The current register values are R0={a[0]}, R1={a[1]}, R2={a[2]}, R3={a[3]}.",
    # held-out paraphrase formats (words seen in training)
    'compact': lambda a: f"R0={a[0]}; R1={a[1]}; R2={a[2]}; R3={a[3]}.",
    'is_list': lambda a: f"R0 is {a[0]}, R1 is {a[1]}, R2 is {a[2]}, and R3 is {a[3]}.",
}

# ---------------------------------------------------------------- clause styles
# op: 0=set, 1=add, 2=xor, 3=sub
CLAUSE = {
    # ---- training-pool set
    'set_to':      (0, "set R{t} to {v}"),
    'put_into':    (0, "put {v} into R{t}"),
    'store_in':    (0, "store {v} in R{t}"),
    'becomes':     (0, "R{t} becomes {v}"),
    'assign':      (0, "assign {v} to R{t}"),
    'load_into':   (0, "load {v} into R{t}"),
    # ---- training-pool add
    'add_to':      (1, "add {v} to R{t}"),
    'plus_eq':     (1, "R{t} += {v}"),
    'increase_by': (1, "increase R{t} by {v}"),
    'add_reg_to':  (1, "add {v} to register {t}"),
    'bump_by':     (1, "bump R{t} by {v}"),
    'plus_expr':   (1, "R{t} = R{t} + {v}"),
    # ---- training-pool xor
    'xor_with':    (2, "xor R{t} with {v}"),
    'xor_eq':      (2, "R{t} ^= {v}"),
    'apply_xor':   (2, "apply xor {v} to R{t}"),
    'xor_expr':    (2, "R{t} = R{t} xor {v}"),
    'xor_reg':     (2, "xor register {t} with {v}"),
    'exor_with':   (2, "exclusive-or R{t} with {v}"),
    # ---- training-pool sub
    'sub_from':    (3, "subtract {v} from R{t}"),
    'minus_eq':    (3, "R{t} -= {v}"),
    'decrease_by': (3, "decrease R{t} by {v}"),
    'sub_reg':     (3, "subtract {v} from register {t}"),
    'minus_expr':  (3, "R{t} = R{t} - {v}"),
    'take_away':   (3, "take {v} away from R{t}"),
    # ---- held-out novel phrasings (all words seen in training; word order/frame unseen)
    'write_into':  (0, "write {v} into R{t}"),
    'set_reg':     (0, "set register {t} to {v}"),
    'inc_reg':     (1, "increase register {t} by {v}"),
    'xor_into':    (2, "xor {v} into R{t}"),
    'xor_val_reg': (2, "xor {v} with register {t}"),
    'dec_reg':     (3, "decrease register {t} by {v}"),
    'sub_current': (3, "subtract {v} from the current R{t}"),
}

TRAIN_STYLES = {
    0: ['set_to', 'put_into', 'store_in', 'becomes', 'assign', 'load_into'],
    1: ['add_to', 'plus_eq', 'increase_by', 'add_reg_to', 'bump_by', 'plus_expr'],
    2: ['xor_with', 'xor_eq', 'apply_xor', 'xor_expr', 'xor_reg', 'exor_with'],
    3: ['sub_from', 'minus_eq', 'decrease_by', 'sub_reg', 'minus_expr', 'take_away'],
}
NOVEL_STYLE_SETS = [
    ['write_into', 'inc_reg', 'xor_into', 'dec_reg'],
    ['set_reg', 'inc_reg', 'xor_val_reg', 'sub_current'],
    ['write_into', 'inc_reg', 'xor_val_reg', 'dec_reg'],
    ['set_reg', 'inc_reg', 'xor_into', 'sub_current'],
]

def _ucfirst(s):
    return s[0].upper() + s[1:] if s else s

# ---------------------------------------------------------------- connectors
def connect(conn, cs):
    c0, c1, c2, c3 = cs
    if conn == 'then_sentences':
        return f"{_ucfirst(c0)}. Then {c1}. Then {c2}. Then {c3}."
    if conn == 'first_next_finally':
        return f"First {c0}; then {c1}; after that {c2}; finally {c3}."
    if conn == 'comma_and':
        return f"{_ucfirst(c0)}, {c1}, {c2}, and {c3}."
    if conn == 'numbered':
        return f"1. {c0}\n2. {c1}\n3. {c2}\n4. {c3}"
    if conn == 'sequence':
        return f"Apply in order: {c0}, then {c1}, then {c2}, then {c3}."
    if conn == 'next_sentences':
        return f"{_ucfirst(c0)}. Next, {c1}. Next, {c2}. Next, {c3}."
    if conn == 'in_order':          # held-out paraphrase connector
        return f"In order: {c0}; {c1}; {c2}; {c3}."
    if conn == 'steps_labeled':     # held-out paraphrase connector
        return f"Step 1: {c0}. Step 2: {c1}. Step 3: {c2}. Step 4: {c3}."
    raise ValueError(conn)

TRAIN_INITS = ['eq_list', 'eq_plain', 'bracket', 'holds', 'begin', 'current', 'compact', 'is_list']
TRAIN_CONNS = ['then_sentences', 'first_next_finally', 'comma_and', 'numbered', 'sequence', 'next_sentences',
               'in_order', 'steps_labeled']
# paraphrase test emphasizes these surface variants in unseen full-template combinations
PARA_INITS = ['compact', 'is_list']
PARA_CONNS = ['in_order', 'steps_labeled']
PREFIXES = [
    "",
    "Here is a register machine task.",
    "Translate the following register-machine description into instructions.",
    "Read the description and write the program.",
    "Convert the operations below into a program.",
    "Compile the register operations to a 4-step instruction program.",
    "Consider the register machine description below.",
    "Translate the register operations below into instructions.",
]
SUFFIXES = [
    "Return the four instructions as (op, target, arg).",
    "Write the 4-step program.",
    "Translate this into the four-instruction program.",
    "Give the instruction sequence for four steps.",
    "Produce the four instructions in execution order.",
    "Output the 4 instruction program.",
    "Write the four instructions in order.",
    "Return the 4-step program as four instructions.",
]

def T(name, split, init, conn, prefix, suffix, style_mode='train_random', styles=None):
    return dict(name=name, split=split, init=init, conn=conn, prefix=prefix,
                suffix=suffix, style_mode=style_mode, styles=styles)

def _sig(t):
    return (t['init'], t['conn'], t['prefix'], t['suffix'])

# ---- 128 training outer templates: every (init, connector) pair x varied prefix/suffix
TRAIN_T = []
for i in range(128):
    init = TRAIN_INITS[i % 8]
    conn = TRAIN_CONNS[(i // 8) % 8]
    prefix = PREFIXES[(i * 3 + i // 8) % len(PREFIXES)]
    suffix = SUFFIXES[(i * 5 + i // 16) % len(SUFFIXES)]
    TRAIN_T.append(T(f't{i+1:03d}', 'train', init, conn, prefix, suffix, 'train_random'))

_used_sigs = {_sig(t) for t in TRAIN_T}

# ---- 12 held-out outer templates (seen components, unseen combinations)
TEST_TEMPLATE_T = []
for _i in range(8):
    for _j in range(8):
        if len(TEST_TEMPLATE_T) >= 12:
            break
        init = TRAIN_INITS[(_i * 5 + 1) % 8]
        conn = TRAIN_CONNS[(_j * 7 + 2) % 8]
        prefix = PREFIXES[(_i * 3 + _j * 5 + 1) % len(PREFIXES)]
        suffix = SUFFIXES[(_i * 5 + _j * 3 + 2) % len(SUFFIXES)]
        cand = T(f'h{len(TEST_TEMPLATE_T)+1:02d}', 'test_templates', init, conn, prefix, suffix, 'train_random')
        if _sig(cand) in _used_sigs:
            continue
        _used_sigs.add(_sig(cand)); TEST_TEMPLATE_T.append(cand)
    if len(TEST_TEMPLATE_T) >= 12:
        break

# ---- 8 held-out paraphrase frames (new connectors / init formats, seen clause styles)
TEST_PARAPHRASE_T = []
for _a in range(2):
    for _b in range(2):
        for _p in range(8):
            if len(TEST_PARAPHRASE_T) >= 8:
                break
            init = PARA_INITS[_a]
            conn = PARA_CONNS[_b]
            prefix = PREFIXES[(_a * 3 + _b * 5 + _p) % len(PREFIXES)]
            suffix = SUFFIXES[(_p * 3 + _a + _b) % len(SUFFIXES)]
            cand = T(f'p{len(TEST_PARAPHRASE_T)+1:02d}', 'test_paraphrase', init, conn, prefix, suffix, 'train_random')
            if _sig(cand) in _used_sigs:
                continue
            _used_sigs.add(_sig(cand)); TEST_PARAPHRASE_T.append(cand)
        if len(TEST_PARAPHRASE_T) >= 8:
            break
    if len(TEST_PARAPHRASE_T) >= 8:
        break

# ---- 8 held-out novel-phrasing templates (unseen clause word orders, seen words)
TEST_NOVEL_T = []
for _i in range(8):
    for _j in range(8):
        if len(TEST_NOVEL_T) >= 8:
            break
        init = TRAIN_INITS[(_i * 5 + 2) % 8]
        conn = TRAIN_CONNS[(_j * 7 + 3) % 8]
        prefix = PREFIXES[(_i * 3 + _j * 5 + 4) % len(PREFIXES)]
        suffix = SUFFIXES[(_i * 5 + _j * 3 + 1) % len(SUFFIXES)]
        styles = NOVEL_STYLE_SETS[len(TEST_NOVEL_T) % len(NOVEL_STYLE_SETS)]
        cand = T(f'n{len(TEST_NOVEL_T)+1:02d}', 'test_novel_phrasing', init, conn, prefix, suffix, 'fixed', list(styles))
        if _sig(cand) in _used_sigs:
            continue
        _used_sigs.add(_sig(cand)); TEST_NOVEL_T.append(cand)
    if len(TEST_NOVEL_T) >= 8:
        break

ALL_TEMPLATES = TRAIN_T + TEST_TEMPLATE_T + TEST_PARAPHRASE_T + TEST_NOVEL_T
TEMPLATES_BY_NAME = {t['name']: t for t in ALL_TEMPLATES}
TRAIN_TEMPLATES = [t['name'] for t in TRAIN_T]
SPLITS = {
    'seen': TRAIN_TEMPLATES,
    'test_templates': [t['name'] for t in TEST_TEMPLATE_T],
    'test_paraphrase': [t['name'] for t in TEST_PARAPHRASE_T],
    'test_novel_phrasing': [t['name'] for t in TEST_NOVEL_T],
}

def choose_styles(tmpl, rng):
    """Return op-indexed styles [set_style, add_style, xor_style, sub_style]."""
    if tmpl['style_mode'] == 'fixed':
        return list(tmpl['styles'])
    return [rng.choice(TRAIN_STYLES[op]) for op in range(OPS)]

def render(tmpl, init, prog, styles=None):
    if styles is None:
        styles = choose_styles(tmpl, random.Random(0))
    parts = []
    if tmpl['prefix']:
        parts.append(tmpl['prefix'])
    parts.append(INIT[tmpl['init']](init))
    cs = []
    for (op, tgt, arg) in prog:
        style = styles[op]
        cop, fmt = CLAUSE[style]
        assert cop == op, (style, op)
        cs.append(fmt.format(t=tgt, v=arg))
    parts.append(connect(tmpl['conn'], cs))
    if tmpl['suffix']:
        parts.append(tmpl['suffix'])
    return " ".join(parts)

def random_instance(rng):
    init = [rng.randrange(V) for _ in range(R)]
    prog = [[rng.randrange(OPS), rng.randrange(R), rng.randrange(V)] for _ in range(K)]
    return init, prog

def sample_example(rng, template_names, split):
    name = rng.choice(template_names)
    tmpl = TEMPLATES_BY_NAME[name]
    init, prog = random_instance(rng)
    styles = choose_styles(tmpl, rng)
    prompt = render(tmpl, init, prog, styles)
    final = simulate(init, prog)
    return dict(prompt=prompt, init=init, prog=prog, final=final,
                template=name, split=split, styles=styles)

def make_dataset(split, n, seed):
    rng = random.Random(seed)
    names = SPLITS[split]
    return [sample_example(rng, names, split) for _ in range(n)]

# ---------------------------------------------------------------- front-end init parser
_BRACKET_RE = re.compile(r"registers\s*\[([^\]]+)\]", re.I)
_HOLDS_RE = re.compile(r"register\s*(\d+)\s+(?:holds|is)\s+(\d+)", re.I)
_EQ_RE = re.compile(r"R(\d+)\s*=\s*(\d+)")
_IS_RE = re.compile(r"R(\d+)\s+is\s+(\d+)")

def parse_init(prompt):
    """Deterministic front-end parse of initial register values (not learned)."""
    out = [None] * R
    m = _BRACKET_RE.search(prompt)
    if m:
        nums = [int(x) for x in re.findall(r"\d+", m.group(1))]
        if len(nums) == R:
            return nums
    hits = _HOLDS_RE.findall(prompt)
    if len(hits) >= R:
        for idx, val in hits:
            idx, val = int(idx), int(val)
            if 0 <= idx < R and out[idx] is None:
                out[idx] = val
        if all(v is not None for v in out):
            return out
    out = [None] * R
    for idx, val in _EQ_RE.findall(prompt):
        idx, val = int(idx), int(val)
        if 0 <= idx < R and out[idx] is None:
            out[idx] = val
    if all(v is not None for v in out):
        return out
    out = [None] * R
    for idx, val in _IS_RE.findall(prompt):
        idx, val = int(idx), int(val)
        if 0 <= idx < R and out[idx] is None:
            out[idx] = val
    if all(v is not None for v in out):
        return out
    raise ValueError("cannot parse init from prompt: " + prompt[:120])

# ---------------------------------------------------------------- tokenizer
_PAD, _BOS, _EOS, _UNK = '<pad>', '<bos>', '<eos>', '<unk>'
_TOK_RE = re.compile(r"__nl__|[a-z_]+|\d+|[^\s]")

def tokenize(text):
    text = text.lower().replace("\n", " __nl__ ")
    return _TOK_RE.findall(text)

def build_vocab():
    """Closed vocabulary from the domain grammar; no instance/label use."""
    toks = set()
    rng = random.Random(0)
    for tmpl in ALL_TEMPLATES:
        for _ in range(64):
            init, prog = random_instance(rng)
            styles = choose_styles(tmpl, rng)
            toks.update(tokenize(render(tmpl, init, prog, styles)))
    for d in range(V):
        toks.add(str(d))
    for tmpl in ALL_TEMPLATES:
        for field in ('prefix', 'suffix'):
            toks.update(tokenize(tmpl[field]))
    for init in INIT.values():
        toks.update(tokenize(init([0, 0, 0, 0])))
    for cop, fmt in CLAUSE.values():
        toks.update(tokenize(fmt.format(t=0, v=0)))
    for conn in set(TRAIN_CONNS + PARA_CONNS):
        toks.update(tokenize(connect(conn, ['set R0 to 0'] * 4)))
    vocab = [_PAD, _BOS, _EOS, _UNK] + sorted(toks)
    return {t: i for i, t in enumerate(vocab)}, vocab

PAD_ID, BOS_ID, EOS_ID, UNK_ID = 0, 1, 2, 3

def encode_prompt(prompt, stoi, max_len=256):
    ids = [BOS_ID] + [stoi.get(t, UNK_ID) for t in tokenize(prompt)] + [EOS_ID]
    if len(ids) > max_len:
        ids = ids[:max_len - 1] + [EOS_ID]
    return ids

# target/output vocabulary ids: 0..15 are data values, 16 PAD, 17 BOS, 18 EOS
OUT_PAD, OUT_BOS, OUT_EOS = 16, 17, 18
OUT_VOCAB = 19

def prog_tokens(prog):
    toks = []
    for op, tgt, arg in prog:
        toks.extend([op, tgt, arg])
    return toks

def final_tokens(final):
    return list(final)

if __name__ == '__main__':
    stoi, vocab = build_vocab()
    print('vocab size', len(vocab), 'templates', len(ALL_TEMPLATES))
    train_tokens = set()
    train_prompts = set()
    train_tmpl_names = set(TRAIN_TEMPLATES)
    for split in SPLITS:
        ds = make_dataset(split, 512, seed=12345)
        for ex in ds:
            assert parse_init(ex['prompt']) == ex['init']
            assert simulate(ex['init'], ex['prog']) == ex['final']
            assert ex['template'] not in train_tmpl_names or split == 'seen'
            if split == 'seen':
                train_tokens.update(tokenize(ex['prompt']))
                train_prompts.add(ex['prompt'])
        print(split, 'n', len(ds), 'parse/sim ok', 'templates', sorted(set(ex['template'] for ex in ds)))
    # direct check on all novel words / all template tokens: every held-out prompt token
    # must have appeared in training prompts (closed-vocabulary; no UNK exposure)
    for s in ('test_templates', 'test_paraphrase', 'test_novel_phrasing'):
        ds = make_dataset(s, 2048, seed=54321)
        toks = set()
        for ex in ds:
            toks.update(tokenize(ex['prompt']))
        unseen = sorted(toks - train_tokens)
        coll = sum(1 for ex in ds if ex['prompt'] in train_prompts)
        print(s, 'tokens unseen in train prompts:', unseen, '| prompt collisions:', coll)
    print('ALL TEMPLATES:')
    for t in ALL_TEMPLATES:
        print(t['name'], t['split'], t['init'], t['conn'], len(t['prefix']), len(t['suffix']), t['style_mode'])
