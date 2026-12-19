#!/usr/bin/env python3
"""Build the blind human-review pack for Hydrogen H1 (sheets + anonymous IDs + rating templates).

IMPORTANT: human blind evaluation is UNRUN - no independent human raters are available in this
environment. This script only prepares the review material; no ratings are collected or invented.

Outputs under hydrogen_h1/results/blind_pack/:
  * sheets/full128_sheet_*.png      prompt | target | generated (full 128, 72 samples, random order, anonymous IDs)
  * sheets/full256_sheet_*.png      prompt | target | generated (full 256, 24 samples)
  * sheets/ab_sheet_*.png           prompt | target | Image A | Image B (H1-128down64 vs v4-64, random A/B)
  * sheets/overview_shared_*.png    labelled qualitative sheet: prompt | target64 | H1 down64 | v4 64
  * images/<set>/...                self-contained copies of all sheet images
  * keys/key_*.csv                  hidden mapping (sample_id -> scene/lang/method) - do NOT show raters
  * ratings_template.csv + ratings_<set>_template.csv   empty rating sheets for independent raters
  * HUMAN_EVAL_STATUS.json          status=UNRUN, ratings_collected=0
"""
import argparse, csv, json, random, shutil, sys, time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_common as C

FONT_REG = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
FONT_BOLD = '/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'
RATING_COLS = ['set', 'sample_id', 'prompt', 'target_image', 'image_a', 'image_b',
               'prompt_match_1to5', 'target_match_1to5', 'visual_quality_1to5',
               'ab_preference_A_B_tie', 'confidence_1to3', 'notes']


def font(size, bold=False):
    return ImageFont.truetype(FONT_BOLD if bold else FONT_REG, size)


def wrap_text(draw, text, fnt, max_width):
    tokens = []
    i = 0
    while i < len(text):
        ch = text[i]
        if ch.isascii() and (ch.isalnum() or ch in '-_.'):
            j = i
            while j < len(text) and text[j].isascii() and (text[j].isalnum() or text[j] in '-_.'):
                j += 1
            tokens.append(text[i:j]); i = j
        elif ch == ' ':
            tokens.append(' '); i += 1
        else:
            tokens.append(ch); i += 1
    lines, cur = [], ''
    for tok in tokens:
        cand = cur + tok
        if draw.textlength(cand, font=fnt) <= max_width or not cur:
            cur = cand
        else:
            lines.append(cur.rstrip()); cur = tok.lstrip()
    if cur.strip():
        lines.append(cur.rstrip())
    return lines or ['']


def make_sheet(rows, out_path, title, image_labels, img_disp=144, prompt_w=320):
    """rows: [{'id','prompt','images':[path, ...]}]; draws one row per sample."""
    m = 22; gap = 14; header_h = 62; title_h = 44; sep_h = 10
    width = m * 2 + prompt_w + len(image_labels) * (img_disp + gap)
    f_title = font(18, True); f_head = font(15, True); f_id = font(13, True); f_prompt = font(15); f_small = font(11)
    tmp = Image.new('RGB', (10, 10)); dtmp = ImageDraw.Draw(tmp)
    # measure row heights
    heights = []
    for r in rows:
        lines = wrap_text(dtmp, r['prompt'], f_prompt, prompt_w - 16)
        heights.append(max(img_disp + 18, len(lines) * 21 + 30))
    height = m * 2 + title_h + header_h + sum(heights) + sep_h * len(rows)
    im = Image.new('RGB', (width, height), (255, 255, 255))
    d = ImageDraw.Draw(im)
    y = m
    d.text((m, y), title, font=f_title, fill=(20, 20, 20)); y += title_h
    # header
    d.text((m, y + 8), 'ID / 提示词 Prompt', font=f_head, fill=(30, 30, 30))
    for k, lab in enumerate(image_labels):
        x = m + prompt_w + k * (img_disp + gap)
        d.text((x, y + 8), lab, font=f_head, fill=(30, 30, 30))
    y += header_h
    d.line([(m, y - 6), (width - m, y - 6)], fill=(160, 160, 160), width=2)
    for r, rh in zip(rows, heights):
        if (rows.index(r) % 2) == 1:
            d.rectangle([m - 8, y - 2, width - m + 8, y + rh - 4], fill=(247, 247, 249))
        d.text((m, y + 4), r['id'], font=f_id, fill=(120, 30, 30))
        lines = wrap_text(d, r['prompt'], f_prompt, prompt_w - 16)
        yy = y + 24
        for ln in lines:
            d.text((m + 4, yy), ln, font=f_prompt, fill=(10, 10, 10)); yy += 21
        for k, ip in enumerate(r['images']):
            x = m + prompt_w + k * (img_disp + gap)
            try:
                img = Image.open(ip).convert('RGB').resize((img_disp, img_disp), Image.LANCZOS)
                im.paste(img, (x, y + 2))
                d.rectangle([x - 1, y + 1, x + img_disp, y + img_disp + 2], outline=(140, 140, 140))
            except Exception as e:  # noqa: BLE001
                d.text((x, y + 10), f'missing: {Path(ip).name}', font=f_small, fill=(180, 0, 0))
        y += rh + sep_h
        d.line([(m, y - 6), (width - m, y - 6)], fill=(210, 210, 210), width=1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    im.save(out_path)
    return out_path


def select_samples(scenes, n, seed):
    """Stratified deterministic selection of (scene, lang, prompt) samples; one sample per scene."""
    cands = []
    for s in scenes:
        for p in s['prompts']:
            cands.append({'scene': s, 'lang': p['lang'], 'prompt': p['text'], 'pinfo': p, 'scene_id': s['id']})
    rng = random.Random(seed)
    order = list(cands); rng.shuffle(order)
    selected, used = [], set()
    lang_n = {'zh': 0, 'en': 0}
    def pick(pred, lang=None):
        desired = lang or ('zh' if lang_n['zh'] <= lang_n['en'] else 'en')
        for filt in (desired, None):
            for c in order:
                if c['scene']['id'] in used or len(selected) >= n:
                    continue
                if filt is not None and c['lang'] != filt:
                    continue
                if not pred(c):
                    continue
                selected.append(c); used.add(c['scene']['id']); lang_n[c['lang']] += 1
                return c
        return None
    def ensure(pred, target):
        tries = 0
        while sum(1 for c in selected if pred(c)) < target and len(selected) < n and tries < 2000:
            tries += 1
            if pick(pred) is None:
                break
    big = n >= 50
    # rare categories first, then broad coverage
    ensure(lambda c: c['scene'].get('color_omitted'), 8 if big else 4)
    ensure(lambda c: c['scene'].get('count', 1) == 2, 5 if big else 2)
    ensure(lambda c: c['scene'].get('size', 'normal') != 'normal', 5 if big else 2)
    ensure(lambda c: c['scene'].get('position', 'center') != 'center', 6 if big else 3)
    ensure(lambda c: c['pinfo'].get('heldout_template'), 8 if big else 3)
    ensure(lambda c: c['scene']['mode'] == 'pair', 12 if big else 4)
    ensure(lambda c: c['scene']['bg'] is not None and c['scene']['mode'] == 'single', 14 if big else 5)
    for sh in C.SHAPES:
        ensure(lambda c, sh=sh: c['scene']['objects'][0]['shape'] == sh, 2 if big else 1)
    ensure(lambda c: True, n)
    rng.shuffle(selected)
    return selected


def cover_stats(samples):
    from collections import Counter
    def cnt(fn):
        c = Counter()
        for c_ in samples:
            v = fn(c_)
            if isinstance(v, (list, tuple, set)):
                for x in v: c[str(x)] += 1
            else: c[str(v)] += 1
        return dict(c)
    out = {
        'n': len(samples),
        'lang': cnt(lambda c: c['lang']),
        'shape': cnt(lambda c: c['scene']['objects'][0]['shape']),
        'color': cnt(lambda c: c['scene']['objects'][0]['color'] or 'black'),
        'bg': cnt(lambda c: c['scene']['bg'] or 'default'),
        'mode': cnt(lambda c: c['scene']['mode']),
        'count': cnt(lambda c: c['scene'].get('count', 1)),
        'color_omitted': cnt(lambda c: c['scene'].get('color_omitted')),
        'heldout_pair': cnt(lambda c: c['scene'].get('heldout_pair')),
        'heldout_template': cnt(lambda c: c['pinfo'].get('heldout_template')),
        'size': cnt(lambda c: c['scene'].get('size', 'normal')),
        'position': cnt(lambda c: c['scene'].get('position', 'center')),
    }
    return out


def copy_img(src, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dest)
    return dest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--preds-dir', default=str(C.PREDS_DIR))
    ap.add_argument('--full-tag', default='full')
    ap.add_argument('--full256-tag', default='full_256')
    ap.add_argument('--out-dir', default=str(C.BLIND_DIR))
    ap.add_argument('--v4-gen', default=str(C.METRICS_DIR / 'v4_gen'))
    ap.add_argument('--seed', type=int, default=20261218)
    ap.add_argument('--full128-n', type=int, default=72)
    ap.add_argument('--full256-n', type=int, default=24)
    args = ap.parse_args()
    C.ensure_dirs()
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    for sub in ('sheets', 'images', 'keys'):
        (out / sub).mkdir(parents=True, exist_ok=True)
    scenes = C.load_scenes('test')
    by_id = {s['id']: s for s in scenes}
    rng = random.Random(args.seed)
    status = {'schema': 'hydrogen_h1_blind_pack_v1', 'created_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
              'human_blind_evaluation': {'status': 'UNRUN',
                                         'reason': 'no independent human raters available in this environment; no ratings were collected or invented',
                                         'ratings_collected': 0, 'rating_template': 'ratings_template.csv'}, 'sets': {}}
    index = []
    rating_rows = []

    def build_full_set(tag, n, prefix, disp_note):
        pdir = Path(args.preds_dir) / tag
        have = [s for s in scenes if any((pdir / f"{s['id']}_{lg}.png").exists() for lg in ('zh', 'en'))]
        if not have:
            print(f'[blind] {tag}: no predictions found at {pdir}; skipping set'); status["sets"][prefix] = {"status": "UNRUN", "reason": "preds missing"}
            return
        samples = select_samples(have, n, args.seed + {'F128': 0, 'F256': 1}.get(prefix, 2))
        rows, key_rows, sheet_rows = [], [], []
        for k, c in enumerate(samples):
            anon = f'{prefix}-{k+1:03d}'
            s = c['scene']; lg = c['lang']
            gen = pdir / f"{s['id']}_{lg}.png"
            if not gen.exists():
                gen = pdir / f"{s['id']}_{'en' if lg == 'zh' else 'zh'}.png"
            tgt = C.target_path(s, 256 if tag.endswith('256') else 128)
            if not tgt.exists():
                tgt = C.target_path(s, 128)
            ig = copy_img(gen, out / 'images' / prefix.lower() / f'{anon}_generated.png')
            it = copy_img(tgt, out / 'images' / prefix.lower() / f'{anon}_target.png')
            rows.append({'id': anon, 'prompt': c['prompt'], 'images': [str(it), str(ig)]})
            key_rows.append({'sample_id': anon, 'set': prefix, 'scene_id': s['id'], 'lang': lg, 'prompt': c['prompt'],
                             'shape': s['objects'][0]['shape'], 'color': s['objects'][0]['color'] or 'black',
                             'bg': s['bg'] or 'default', 'mode': s['mode'], 'count': s.get('count', 1),
                             'color_omitted': int(bool(s.get('color_omitted'))), 'size': s.get('size', 'normal'),
                             'position': s.get('position', 'center'), 'heldout_pair': int(bool(s.get('heldout_pair'))),
                             'heldout_template': int(bool(c['pinfo'].get('heldout_template'))),
                             'template': c['pinfo'].get('template', ''),
                             'target_image': C.rel_to_h1(it), 'generated_image': C.rel_to_h1(ig)})
            rating_rows.append({'set': prefix, 'sample_id': anon, 'prompt': c['prompt'],
                                'target_image': C.rel_to_h1(it), 'image_a': C.rel_to_h1(ig), 'image_b': ''})
        # random order already from select_samples; write sheets 6 rows/sheet
        per = 6
        sheet_paths = []
        for si in range(0, len(rows), per):
            chunk = rows[si:si + per]
            sp = out / 'sheets' / f"{prefix.lower()}_sheet_{si//per+1:02d}.png"
            make_sheet(chunk, sp, f'Blind review {prefix} - sheet {si//per+1}/{(len(rows)+per-1)//per} (anonymous IDs, random order; {disp_note})',
                       ['目标 Target (real)', '生成 Generated'])
            sheet_paths.append(C.rel_to_h1(sp))
            index.append({'set': prefix, 'kind': 'full', 'sheet': C.rel_to_h1(sp), 'sample_ids': [r['id'] for r in chunk]})
        C.write_csv(out / 'keys' / f'key_{prefix.lower()}.csv', list(key_rows[0].keys()), key_rows)
        C.write_csv(out / f'ratings_{prefix.lower()}_template.csv', RATING_COLS, [dict(r) for r in rating_rows])
        status['sets'][prefix] = {'status': 'sheets_ready_human_rating_UNRUN', 'n_samples': len(rows),
                                  'n_sheets': len(sheet_paths), 'sheets': sheet_paths, 'coverage': cover_stats(samples),
                                  'key': f'keys/key_{prefix.lower()}.csv', 'ratings_template': f'ratings_{prefix.lower()}_template.csv'}
        print(f'[blind] {prefix}: {len(rows)} samples, {len(sheet_paths)} sheets', flush=True)

    build_full_set(args.full_tag, args.full128_n, 'F128', 'full 128x128')
    build_full_set(args.full256_tag, args.full256_n, 'F256', 'full 256x256')

    # ---------- A/B: H1-128-down64 vs v4-64 on 24 shared canonical prompts ----------
    v4gen = Path(args.v4_gen)
    v4_shared = v4gen / 'shared'
    h1_shared = v4gen / 'h1_shared'
    real64 = v4gen / 'real64'
    co_shared = [s for s in scenes if s.get('color_omitted') and s['mode'] == 'single'
                 and s['objects'][0]['shape'] in C.V4_SHARED and not s.get('bg') and s.get('count', 1) == 1]
    target_by_shape = {}
    for s in co_shared:
        target_by_shape.setdefault(s['objects'][0]['shape'], real64 / f"{s['id']}.png")
    ab_items = []
    for shape in C.SHAPES:
        if shape not in C.V4_SHARED:
            continue
        for lang, prompt in (('zh', C.H1_SHORT_ZH[shape]), ('en', shape)):
            v4p = v4_shared / f'{shape}_{lang}_s42.png'
            h1p = h1_shared / f'{shape}_{lang}_down64.png'
            tp = target_by_shape.get(shape)
            if v4p.exists() and h1p.exists() and tp and tp.exists():
                ab_items.append({'shape': shape, 'lang': lang, 'prompt': prompt, 'v4': v4p, 'h1': h1p, 'target': tp})
    if ab_items:
        rng.shuffle(ab_items)
        ab_rows, ab_key, ab_rating = [], [], []
        for k, it in enumerate(ab_items):
            anon = f'AB-{k+1:03d}'
            swap = rng.random() < 0.5
            a_src, b_src = (it['h1'], it['v4']) if swap else (it['v4'], it['h1'])
            a_meth, b_meth = ('h1_128_down64', 'v4_64') if swap else ('v4_64', 'h1_128_down64')
            ia = copy_img(a_src, out / 'images' / 'ab' / f'{anon}_A.png')
            ib = copy_img(b_src, out / 'images' / 'ab' / f'{anon}_B.png')
            itg = copy_img(it['target'], out / 'images' / 'ab' / f'{anon}_target.png')
            ab_rows.append({'id': anon, 'prompt': it['prompt'], 'images': [str(itg), str(ia), str(ib)]})
            ab_key.append({'sample_id': anon, 'shape': it['shape'], 'lang': it['lang'], 'prompt': it['prompt'],
                           'A_method': a_meth, 'B_method': b_meth, 'A_image': C.rel_to_h1(ia), 'B_image': C.rel_to_h1(ib),
                           'target_image': C.rel_to_h1(itg), 'note': 'both images 64x64; H1 is 128 downsampled bilinear to 64; v4 is native 64 (seed 42)'})
            ab_rating.append({'set': 'AB', 'sample_id': anon, 'prompt': it['prompt'], 'target_image': C.rel_to_h1(itg),
                              'image_a': C.rel_to_h1(ia), 'image_b': C.rel_to_h1(ib)})
        for si in range(0, len(ab_rows), 6):
            chunk = ab_rows[si:si + 6]
            sp = out / 'sheets' / f'ab_sheet_{si//6+1:02d}.png'
            make_sheet(chunk, sp, f'Blind A/B review (64x64) - sheet {si//6+1}/{(len(ab_rows)+5)//6} (A/B randomized per row; anonymous IDs)',
                       ['目标 Target (real64)', 'Image A', 'Image B'])
            index.append({'set': 'AB', 'kind': 'ab', 'sheet': C.rel_to_h1(sp), 'sample_ids': [r['id'] for r in chunk]})
        C.write_csv(out / 'keys' / 'key_ab.csv', list(ab_key[0].keys()), ab_key)
        C.write_csv(out / 'ratings_ab_template.csv', RATING_COLS, ab_rating)
        rating_rows.extend(ab_rating)
        status['sets']['AB'] = {'status': 'sheets_ready_human_rating_UNRUN', 'n_samples': len(ab_rows),
                                'n_sheets': (len(ab_rows) + 5) // 6, 'key': 'keys/key_ab.csv',
                                'ratings_template': 'ratings_ab_template.csv',
                                'protocol': 'H1-128 downsampled to 64 vs v4-64 native; A/B randomized; seed 42 v4; target = real64 default-colour target of same shape' }
        print(f'[blind] AB: {len(ab_rows)} samples', flush=True)
    else:
        status['sets']['AB'] = {'status': 'UNRUN', 'reason': 'v4 shared / H1 shared images missing; run eval_v4_compare.py first'}
        print('[blind] AB: UNRUN (v4/h1 shared images missing)', flush=True)
    # unified rating template
    C.write_csv(out / 'ratings_template.csv', RATING_COLS, rating_rows)
    status['index'] = index
    status['ratings_template_rows'] = len(rating_rows)
    (out / 'HUMAN_EVAL_STATUS.json').write_text(json.dumps(status, ensure_ascii=False, indent=2))
    index_path = out / 'index.json'
    index_path.write_text(json.dumps({'sheets': index, 'sets': {k: {kk: vv for kk, vv in v.items() if kk != 'sheets'} for k, v in status['sets'].items()}}, ensure_ascii=False, indent=2))
    print(f'[blind] wrote {out} (human blind evaluation = UNRUN; sheets only)', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())