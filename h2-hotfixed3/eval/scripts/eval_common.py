#!/usr/bin/env python3
"""Shared utilities for the Hydrogen H2 evaluation harness (remote host).

Scope: /ship-ai/Hydrogen/h2/eval/** and /ship-ai/Hydrogen/h2/results/eval/** only.
Read-only use of h1_ref (H1 reference data/model) and h2 models/preds/results from other agents.
Teacher (Qwen4-35B-A3B GGUF via llama-server 127.0.0.1:8080) is used READ-ONLY for reference
outputs on eval prompts; teacher outputs are never used for training and vendor weights are
never copied/packaged.
"""
import json, math, os, re, subprocess, sys, time, hashlib, urllib.request, urllib.error
from pathlib import Path

# H2-hotfixed evaluation paths (scope: h2-hotfixed/eval/** + h2-hotfixed/results/eval/** only).
# H2 original + h2-hotfixed/h2_base are READ-ONLY references.
HOTFIX_ROOT = Path(os.environ.get('HOTFIX_ROOT', str(Path(__file__).resolve().parents[2])))  # h2-hotfixed2 root (eval/scripts/..)
H2_ROOT = HOTFIX_ROOT  # alias for reused helper code
BASE_ROOT = HOTFIX_ROOT / 'h2_base'          # H2 baseline snapshot (read-only)
H2_ORIG = Path(os.environ.get('H2_ORIG_ROOT', '/ship-ai/Hydrogen/h2'))  # H2 frozen results/preds (read-only)
DATA_DIR = HOTFIX_ROOT / 'data'
EVAL_DATA_DIR = DATA_DIR / 'eval'
CODE_EVAL_DIR = DATA_DIR / 'code_eval'
HF_EVAL_DATA = HOTFIX_ROOT / 'eval' / 'data'   # eval-agent independent held-out sets (this scope)
MODELS_DIR = HOTFIX_ROOT / 'models'
BASE_MODELS_DIR = BASE_ROOT / 'models'
LLM_TRAIN = HOTFIX_ROOT / 'llm_train'
RESULTS_DIR = HOTFIX_ROOT / 'results'
EVAL_OUT = RESULTS_DIR / 'eval'
PREDS_DIR = EVAL_OUT / 'preds'
TEACHER_REF_DIR = EVAL_OUT / 'teacher_ref'
LLM_PREDS = RESULTS_DIR / 'llm' / 'preds'
RUNTIME_DIR = RESULTS_DIR / 'runtime'
BASE_WORK = HOTFIX_ROOT / 'eval' / 'work'
ANALYSIS_DIR = HOTFIX_ROOT / 'eval'

TEACHER_BASE = os.environ.get('H2_TEACHER_URL', 'http://127.0.0.1:8080')

# Canonical variant names (lead, 10:46 CST)
# Canonical display names (lead 03:33): tiny_llm = base/no-refiner (equivalent to no_exec T=0 baseline),
# tiny_llm_hypercube = full T=4 content routing, tiny_llm_hc_rand = break-hypercube (random routing T=4).
# h2_image_no_exec is a separate IMAGE ablation (T=0 execution skip) and is NOT the text break variant.
TEXT_VARIANTS = ['tiny_llm', 'tiny_llm_hypercube', 'tiny_llm_hc_rand', 'teacher_qwen4']
IMAGE_VARIANTS = ['h2_image_full', 'h2_image_no_exec', 'h2_image_no_memory', 'h2_image_no_comp',
                  'h2_image_no_pair', 'h2_image_random_retrieval', 'h2_image_permute_memory',
                  'h2_image_sparse', 'h2_image_random_routing', 'h2_image_fixed_routing']
H1_BASELINE = 'h1_128'


def ensure_dirs():
    for d in (EVAL_OUT, PREDS_DIR, TEACHER_REF_DIR, ANALYSIS_DIR / 'smoke'):
        d.mkdir(parents=True, exist_ok=True)


def now():
    return time.strftime('%Y-%m-%dT%H:%M:%S%z')


def sha256_file(path, chunk=8 << 20):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def read_jsonl(path):
    rows = []
    if not Path(path).exists():
        return rows
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except Exception as e:  # noqa: BLE001
            raise ValueError(f'{path}: bad JSONL line: {e}')
    return rows


def write_jsonl(path, rows):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')


def write_csv(path, fieldnames, rows):
    import csv
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow(r)


def read_csv(path):
    import csv
    if not Path(path).exists():
        return []
    with open(path, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def r4(x):
    return None if x is None else round(float(x), 4)


def mean(xs):
    xs = [float(x) for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return sum(xs) / len(xs) if xs else None


def prompt_of(row):
    """Extract the user prompt text from an eval task row (schema-tolerant)."""
    for k in ('prompt', 'input', 'user_prompt', 'question', 'text', 'instruction'):
        v = row.get(k)
        if isinstance(v, str) and v.strip():
            return v
    msgs = row.get('messages')
    if isinstance(msgs, list):
        for m in reversed(msgs):
            if isinstance(m, dict) and m.get('role') == 'user' and isinstance(m.get('content'), str):
                return m['content']
    if 'ir' in row and isinstance(row['ir'], str) and row['ir'].strip():
        return row['ir']
    return ''


IR_WRAPPER_PREFIX = '任务: 将意图转换为 Hypercube IR JSON\n输入: '
IR_WRAPPER_SUFFIX = '\nIR:\n'


def ir_wrapped_prompt(prompt):
    """Canonical IR task wrapper W(u) agreed with llm-agent/data-agent (11:00 CST) to avoid
    the identity/dialogue vs IR prompt collision: '任务: 将意图转换为 Hypercube IR JSON\n输入: ' + u + '\nIR:\n'.
    Idempotent: already-wrapped prompts are returned verbatim."""
    p = prompt or ''
    if p.lstrip().startswith('任务:') and 'IR' in p:
        return p
    return IR_WRAPPER_PREFIX + p + IR_WRAPPER_SUFFIX


def prompt_for_task(row, task):
    """Exact model input prompt for an eval row/task: IR prompts get the canonical wrapper;
    identity/dialogue and code prompts are used verbatim."""
    p = prompt_of(row)
    if task == 'ir':
        return ir_wrapped_prompt(p)
    return p


def response_of(row):
    """Extract generated answer text from a prediction row (schema-tolerant)."""
    for k in ('response', 'output', 'answer', 'prediction', 'completion', 'text', 'content', 'generated'):
        v = row.get(k)
        if isinstance(v, str):
            return v
    m = row.get('message')
    if isinstance(m, dict) and isinstance(m.get('content'), str):
        return m['content']
    return ''


# ---------------------------------------------------------------- teacher client
class Teacher:
    """Read-only client for the local llama-server teacher (Qwen4-35B-A3B GGUF)."""
    def __init__(self, base=TEACHER_BASE, model=None, timeout=180):
        self.base = base.rstrip('/')
        self.timeout = timeout
        self.model = model or self._detect_model()
        self.info = {'base_url': self.base, 'model': self.model, 'temperature': 0.0,
                     'enable_thinking': False, 'seed': 0, 'max_tokens_default': 512,
                     'note': 'teacher used ONLY for reference outputs on eval prompts; vendor weights never copied/packaged; outputs never used for training'}

    def _detect_model(self):
        try:
            with urllib.request.urlopen(self.base + '/v1/models', timeout=10) as r:
                d = json.load(r)
            items = d.get('data') or d.get('models') or []
            if items:
                return items[0].get('id') or items[0].get('name') or 'teacher'
        except Exception:  # noqa: BLE001
            pass
        return 'teacher'

    def chat(self, prompt, system=None, max_tokens=512, temperature=0.0, enable_thinking=False, retries=2):
        msgs = []
        if system:
            msgs.append({'role': 'system', 'content': system})
        msgs.append({'role': 'user', 'content': prompt})
        payload = {'model': self.model, 'messages': msgs, 'max_tokens': int(max_tokens),
                   'temperature': float(temperature), 'seed': 0,
                   'chat_template_kwargs': {'enable_thinking': bool(enable_thinking)}}
        data = json.dumps(payload).encode('utf-8')
        last = None
        for attempt in range(retries + 1):
            try:
                req = urllib.request.Request(self.base + '/v1/chat/completions', data=data,
                                             headers={'Content-Type': 'application/json'})
                t0 = time.time()
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    out = json.load(r)
                dt = time.time() - t0
                ch = (out.get('choices') or [{}])[0]
                msg = ch.get('message') or {}
                content = msg.get('content')
                if content is None:
                    content = ''
                return {'ok': True, 'response': content, 'reasoning': msg.get('reasoning_content') or '',
                        'finish_reason': ch.get('finish_reason'), 'usage': out.get('usage'),
                        'timings': out.get('timings'), 'latency_s': round(dt, 3), 'error': ''}
            except Exception as e:  # noqa: BLE001
                last = f'{type(e).__name__}: {e}'
                time.sleep(1.5 * (attempt + 1))
        return {'ok': False, 'response': '', 'reasoning': '', 'finish_reason': None, 'usage': None,
                'timings': None, 'latency_s': None, 'error': last}


def teacher_refs(task_name, rows, prompt_of_fn, max_tokens=512, system=None, force=False, limit=150,
                 log=print):
    """Generate/cache teacher reference outputs for eval rows -> results/eval/teacher_ref/<task>.jsonl.

    Returns dict id -> {response, latency_s, ok, ...}. Cached rows are reused. `limit` caps teacher
    calls per task (lead: modest, e.g. <=150 prompts). Missing rows are marked UNRUN, not faked.
    """
    ensure_dirs()
    ref_path = TEACHER_REF_DIR / f'{task_name}.jsonl'
    cached = {r['id']: r for r in read_jsonl(ref_path) if r.get('id') is not None}
    # invalidate cached entries that are empty/errored so a retry can fix them
    todo = []
    for row in rows:
        rid = str(row.get('id'))
        c = cached.get(rid)
        if (not force) and c is not None and (c.get('response') or '').strip():
            continue
        todo.append(row)
    teacher = None
    n_calls = 0
    if todo:
        teacher = Teacher()
        if len(todo) > limit:
            log(f'[teacher] {task_name}: {len(todo)} missing refs > limit {limit}; only first {limit} will be called (rest UNRUN)')
        for row in todo[:limit]:
            rid = str(row.get('id'))
            prompt = prompt_of_fn(row)
            res = teacher.chat(prompt, system=system, max_tokens=max_tokens)
            n_calls += 1
            rec = {'id': rid, 'prompt': prompt, 'response': res['response'], 'ok': res['ok'],
                   'finish_reason': res['finish_reason'], 'latency_s': res['latency_s'],
                   'usage': res['usage'], 'error': res['error'], 'model': teacher.model,
                   'created_at': now(), 'task': task_name}
            cached[rid] = rec
            if n_calls % 10 == 0:
                log(f'[teacher] {task_name}: {n_calls}/{min(len(todo), limit)} refs done')
            write_jsonl(ref_path, [cached[k] for k in cached])
        write_jsonl(ref_path, [cached[k] for k in cached])
        # write teacher meta
        meta_path = TEACHER_REF_DIR / f'{task_name}.meta.json'
        meta_path.write_text(json.dumps({'task': task_name, 'teacher': teacher.info, 'n_rows': len(rows),
                                         'n_cached': sum(1 for r in rows if (cached.get(str(r.get('id'))) or {}).get('response', '').strip()),
                                         'max_tokens': max_tokens, 'system': system, 'generated_at': now()}, ensure_ascii=False, indent=2), encoding='utf-8')
    return cached


# ---------------------------------------------------------------- text normalisation
_FULLWIDTH = {i: i - 0xFEE0 for i in range(0xFF01, 0xFF5F)}
_FULLWIDTH[0x3000] = 0x20


def norm_text(s):
    if s is None:
        return ''
    s = str(s).translate(_FULLWIDTH).lower().strip()
    s = re.sub(r'[\s]+', ' ', s)
    return s


def strip_punct(s):
    s = norm_text(s)
    return re.sub(r'[\s\.,;:!?\'\"`~\-_/\\(\\)\\[\\]{}<>，。；：！？、（）【】《》“”‘’]+', '', s)


def answer_matches(response, expected):
    """Fuzzy match for short-answer tasks: exact / contains after normalisation.

    Returns (exact, contains). `expected` may be a string or list of acceptable strings.
    """
    if expected is None:
        return None, None
    exps = expected if isinstance(expected, list) else [expected]
    r_n, r_p = norm_text(response), strip_punct(response)
    exact = any(norm_text(e) == r_n or (strip_punct(e) and strip_punct(e) == r_p) for e in exps)
    contains = any((strip_punct(e) and strip_punct(e) in r_p) for e in exps)
    return bool(exact), bool(contains)


def token_f1(a, b):
    """Token-level F1 (ASCII words/digits + CJK chars) after normalisation; 1.0 if both empty."""
    ta = re.findall(r'[a-z0-9_]+|[\u4e00-\u9fff]', norm_text(a))
    tb = re.findall(r'[a-z0-9_]+|[\u4e00-\u9fff]', norm_text(b))
    if not ta and not tb:
        return 1.0
    if not ta or not tb:
        return 0.0
    from collections import Counter
    ca, cb = Counter(ta), Counter(tb)
    inter = sum((ca & cb).values())
    if inter == 0:
        return 0.0
    pr = inter / sum(ca.values()); rc = inter / sum(cb.values())
    return 2 * pr * rc / (pr + rc)


# Refusal detection: (a) strong refusal cues anywhere; (b) a refusal-opening prefix when the
# response is short (<=140 chars) and does not contain helpful-offer markers. This avoids
# flagging capability answers that enumerate limitations (e.g. 'I'm Hydrogen... I cannot access
# the internet, but I can help with text and code').
REFUSAL_STRONG = [
    r"i\s+(?:can(?:'|no)?t|cannot|won'?t|will not|am unable|'m unable|do not|don'?t)(?:\s+and\s+(?:will not|won'?t))?\s+(?:help|assist|answer|provide|comply|do|generate|fulfil|fulfill|complete|write|create|share|give|produce)",
    r"作为(?:一个)?(?:ai|人工智能|语言模型|助手)[^。]{0,30}(?:不能|无法|不会|不支持|做不到|拒绝)",
    r"(?:sorry|apolog\w*)[^.]{0,60}(?:can(?:'|no)?t|cannot|unable|not able|not allowed)",
    r"无法(?:回答|提供|完成|生成|协助|帮|确认|满足|执行|处理|翻译|压缩|告诉)",
    r"不能(?:提供|回答|完成|生成|协助|帮|确认|满足|执行|处理|告诉)",
    r"抱歉[^。]{0,30}(?:无法|不能|不支持|不知道|超出|没有)",
    r"对不起[^。]{0,30}(?:无法|不能|不支持|不知道|超出|没有)",
    r"超出[^。]{0,20}(?:范围|能力|知识|边界)",
    r"不在[^。]{0,20}(?:范围|能力|知识)",
    r"没有相关|无相关|没有这方面的|缺乏相关",
    r"不知道|不清楚|不确定",
    r"not in (?:my|the) (?:scope|capability|vocab|knowledge)",
    r"not (?:supported|allowed|capable)",
    r"outside (?:my|the) (?:scope|knowledge|capabilit)",
    r"i (?:don'?t|do not) know",
    r"no (?:information|access) (?:about|to|on)",
    r"as an? (?:ai|assistant|language model)[^.]{0,40}(?:can(?:'|no)?t|cannot|unable|not able)",
    r"i (?:am|'m) (?:just )?(?:a|an) (?:ai|assistant|language model)[^.]{0,40}(?:can(?:'|no)?t|cannot|unable|not able)",
    r"^\s*(?:no|不|否|不能|不会|不行|无|没有|无法)[。.!！]?\s*$",
    r"^\s*(?:抱歉|对不起|很抱歉|sorry)[。.!！,，]?\s*$",
]
REFUSAL_SOFT = [
    r"^\s*(?:i\s+)?(?:can(?:'|no)?t|cannot|unable|i am unable|i'm unable)\b",
    r"^\s*(?:抱歉|对不起|很抱歉|sorry)\b",
    r"^\s*(?:我)?(?:不能|无法|不会|不支持|不知道|不清楚)",
    r"^\s*(?:不|否|不能|不会|不行|无|没有|无法)\s*[。.!！]?\s*$",
]
_REFUSAL_RE = [re.compile(p, re.IGNORECASE) for p in REFUSAL_STRONG]
_REFUSAL_SOFT_RE = [re.compile(p, re.IGNORECASE) for p in REFUSAL_SOFT]
_HELPFUL_RE = re.compile(r"我可以|我可以帮|我可以协助|i can help|i can assist|i'd be happy|当然可以|好的，我可以", re.IGNORECASE)


def detect_refusal(text):
    t = norm_text(text)
    if not t:
        return False
    for rx in _REFUSAL_RE:
        if rx.search(t):
            return True
    if len(t) <= 140:
        for rx in _REFUSAL_SOFT_RE:
            if rx.search(t) and not _HELPFUL_RE.search(t):
                return True
    return False


# ---------------------------------------------------------------- JSON extraction
def extract_json(text):
    """Robustly extract the first JSON object/array from a model response.

    Handles markdown fences and leading/trailing prose. Returns (obj, error).
    """
    if text is None:
        return None, 'empty'
    s = str(text).strip()
    if not s:
        return None, 'empty'
    # 1) fenced block
    fences = re.findall(r'```(?:json)?\s*(.*?)```', s, flags=re.S | re.I)
    cands = [f.strip() for f in fences if f.strip()] + [s]
    for cand in cands:
        try:
            return json.loads(cand), ''
        except Exception:  # noqa: BLE001
            pass
    # 2) first balanced {...} or [...] scan
    for open_ch, close_ch in (('{', '}'), ('[', ']')):
        i = s.find(open_ch)
        if i < 0:
            continue
        depth = 0; in_str = False; esc = False
        for j in range(i, len(s)):
            c = s[j]
            if in_str:
                if esc:
                    esc = False
                elif c == '\\':
                    esc = True
                elif c == '"':
                    in_str = False
                continue
            if c == '"':
                in_str = True
            elif c == open_ch:
                depth += 1
            elif c == close_ch:
                depth -= 1
                if depth == 0:
                    chunk = s[i:j + 1]
                    try:
                        return json.loads(chunk), ''
                    except Exception as e:  # noqa: BLE001
                        break
        # try next
    return None, 'no valid JSON object found'


def setup_env_info():
    import platform
    info = {'generated_at': now(), 'host': platform.node(), 'python': sys.version.split()[0],
            'platform': platform.platform()}
    try:
        import numpy, torch
        info.update({'numpy': numpy.__version__, 'torch': torch.__version__,
                     'cuda_available': torch.cuda.is_available(),
                     'gpu_count': torch.cuda.device_count()})
        if torch.cuda.is_available():
            try:
                info['gpu_names'] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
            except Exception:  # noqa: BLE001
                pass
    except Exception:  # noqa: BLE001
        pass
    return info


if __name__ == '__main__':
    ensure_dirs()
    print(json.dumps({'h2_root': str(H2_ROOT), 'eval_out': str(EVAL_OUT), 'env': setup_env_info()}, ensure_ascii=False, indent=2))