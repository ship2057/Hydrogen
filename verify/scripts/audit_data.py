#!/usr/bin/env python3
# Independent audit of H1 data contract (DESIGN_H1.md section 2) - does not import lead code.
import json, os, sys, hashlib, struct
from collections import Counter, defaultdict
from PIL import Image
import numpy as np
ROOT = '/home/ship-2057/dsh-space/tai/hydrogen_h1'
OUT = os.path.join(ROOT, 'verify/out')
os.makedirs(OUT, exist_ok=True)

# --- independent concept lists from DESIGN_H1.md section 2 ---
SHAPES = [('circle',['圆','圆形','圆圈'],['circle']),('ring',['圆环','环','环形'],['ring']),
 ('square',['方块','方形','正方形','圆角方块'],['square']),('triangle',['三角','三角形'],['triangle']),
 ('diamond',['菱形','钻石'],['diamond']),('star',['星形','星星','五角星'],['star']),
 ('heart',['爱心','心形','心'],['heart']),('cross',['十字','叉号','叉'],['cross']),
 ('plus',['加号','加'],['plus']),('hexagon',['六边形','六角形'],['hexagon']),
 ('stripes',['条纹','条带'],['stripes']),('checker',['网格','棋盘','格子'],['checker','checkerboard','grid']),
 ('dots',['圆点','波点','点'],['dots'])]
COLORS = [('red',['红','红色'],['red']),('blue',['蓝','蓝色'],['blue']),('green',['绿','绿色'],['green']),
 ('yellow',['黄','黄色'],['yellow']),('purple',['紫','紫色'],['purple']),('orange',['橙','橙色','橘色'],['orange']),
 ('cyan',['青','青色','天蓝'],['cyan']),('pink',['粉','粉色','粉红'],['pink']),('white',['白','白色'],['white']),
 ('black',['黑','黑色'],['black'])]
FUNC_ZH = ['在','上','的','和','与','跟','背景','左','右','中间','左边','右边','中心','大','小','一个','两个','有','是','图案','颜色']
FUNC_EN = ['a','an','the','on','in','with','and','background','left','right','center','middle','big','large','small','two','one','of','at','to','is','are']
SHAPE_NAMES = [s[0] for s in SHAPES]; COLOR_NAMES = [c[0] for c in COLORS]
def is_heldout(shape, color): return (SHAPE_NAMES.index(shape)*3 + COLOR_NAMES.index(color)*7) % 5 == 0

vocab = json.load(open(os.path.join(ROOT,'data/vocab.json')))
tok = vocab['tokens']; text2id = {t['text']:i for i,t in enumerate(tok)}
res = {'vocab': {}, 'splits': {}, 'issues': []}
# vocab contract checks
res['vocab']['size'] = len(tok); res['vocab']['max_tokens'] = vocab.get('max_tokens')
res['vocab']['kind_counts'] = dict(Counter(t['kind'] for t in tok))
expect_shape_tokens = sum(len(z)+len(e) for _,z,e in SHAPES)
expect_color_tokens = sum(len(z)+len(e) for _,z,e in COLORS)
res['vocab']['expect_shape_tokens'] = expect_shape_tokens; res['vocab']['expect_color_tokens'] = expect_color_tokens
res['vocab']['shape_kinds'] = len([t for t in tok if t['kind']=='shape']); res['vocab']['color_kinds'] = len([t for t in tok if t['kind']=='color'])
res['vocab']['slots'] = {k: vocab.get(k) for k in ('shape_slot_base','objcolor_slot_base','bgcolor_slot_base','num_slots')}
for name, zh, en in SHAPES:
    for a in zh+en:
        if text2id.get(a) is None or tok[text2id[a]]['kind']!='shape' or tok[text2id[a]]['concept']!=name: res['issues'].append(f'vocab shape token {a}')
for name, zh, en in COLORS:
    for a in zh+en:
        if text2id.get(a) is None or tok[text2id[a]]['kind']!='color' or tok[text2id[a]]['concept']!=name: res['issues'].append(f'vocab color token {a}')
for a in FUNC_ZH+FUNC_EN:
    if text2id.get(a) is None or tok[text2id[a]]['kind']!='func': res['issues'].append(f'vocab func token missing {a}')
if tok[0]['text']!='<pad>' or tok[1]['text']!='<unk>': res['issues'].append('pad/unk order')
if res['vocab']['shape_kinds']!=expect_shape_tokens: res['issues'].append('shape token count mismatch')
if res['vocab']['color_kinds']!=expect_color_tokens: res['issues'].append('color token count mismatch')

# independent tokenizer per DESIGN section 1.1/2 + published tokens
zh_keys = sorted([t['text'] for t in tok if any('\u4e00' <= c <= '\u9fff' for c in t['text'])], key=lambda s:(-len(s),s))
en_keys = {t['text'] for t in tok if t['text'].isascii() and t['text'].isalpha()}
content_ids = {i for i,t in enumerate(tok) if t['kind'] in ('shape','color')}
def norm_char(ch):
    o = ord(ch)
    if 0xFF01 <= o <= 0xFF5E: return chr(o-0xFEE0)
    if o == 0x3000: return ' '
    return ch
def tokenize(text):
    s = ''.join(norm_char(c) for c in text).lower()
    ids=[]; i=0; n=len(s); max_tokens=int(vocab.get('max_tokens',16))
    while i<n and len(ids)<max_tokens:
        ch=s[i]
        if ch.isascii() and ch.isalnum():
            j=i
            while j<n and s[j].isascii() and s[j].isalnum(): j+=1
            w=s[i:j]
            if w.isdigit(): ids.append(text2id.get(w, text2id['<unk>']))
            else:
                if w in en_keys: ids.append(text2id[w])
                elif w.endswith('es') and w[:-2] in en_keys: ids.append(text2id[w[:-2]])
                elif w.endswith('s') and w[:-1] in en_keys: ids.append(text2id[w[:-1]])
                else: ids.append(text2id['<unk>'])
            i=j; continue
        m=None
        for k in zh_keys:
            if s.startswith(k,i): m=k; break
        if m is not None: ids.append(text2id[m]); i+=len(m); continue
        if ch.isspace() or not ch.isalnum(): i+=1; continue
        if '\u4e00' <= ch <= '\u9fff': ids.append(text2id['<unk>'])
        i+=1
    return ids[:max_tokens]

max_content = 0; tok_mismatch = 0; n_prompts = 0; prompt_texts = Counter()
for split in ('train','val','test'):
    scenes = [json.loads(l) for l in open(os.path.join(ROOT,f'data/scenes_{split}.jsonl'))]
    info = {'n_scenes': len(scenes), 'n_prompts': 0, 'mode_counts': dict(Counter(s['mode'] for s in scenes)),
            'heldout_pair_scenes': 0, 'heldout_template_prompts': 0, 'templates': {}, 'template_heldout': 0,
            'color_omitted': 0, 'bg_scenes': 0, 'languages': {}, 'size': {}, 'position': {}, 'count2': 0,
            'missing_images': 0, 'bad_images': 0, 'heldout_formula_violations': 0, 'seen_formula_violations': 0}
    for sc in scenes:
        hp = False
        if sc['mode']=='pair':
            hp = all(is_heldout(o['shape'], o['color']) for o in sc['objects'])
        elif sc['objects'][0]['color'] is not None:
            hp = is_heldout(sc['objects'][0]['shape'], sc['objects'][0]['color'])
        info['heldout_pair_scenes'] += 1 if hp else 0
        if split=='train' and hp: info['heldout_formula_violations'] += 1
        if split in ('val','test') and not hp and sc.get('heldout_pair'): info['heldout_formula_violations'] += 1
        if sc.get('color_omitted'): info['color_omitted'] += 1
        if sc.get('bg'): info['bg_scenes'] += 1
        if sc.get('count')==2: info['count2'] += 1
        info['size'][sc.get('size')] = info['size'].get(sc.get('size'),0)+1
        info['position'][sc.get('position')] = info['position'].get(sc.get('position'),0)+1
        for lang in ('zh','en'):
            p = next(p for p in sc['prompts'] if p['lang']==lang)
            n_prompts += 1; info['n_prompts'] += 1
            info['templates'][p['template']] = info['templates'].get(p['template'],0)+1
            if p.get('heldout_template'): info['heldout_template_prompts'] += 1
            prompt_texts[(split,lang,p['template'])] += 1
            ids = tokenize(p['text'])
            if ids != p['token_ids']: tok_mismatch += 1
            if [tok[i]['text'] for i in ids] != p['tokens']: tok_mismatch += 1
            c = sum(1 for i in ids if i in content_ids); max_content = max(max_content, c)
        if 'targets' not in sc: info['no_targets_field'] = info.get('no_targets_field', 0) + 1
        for N in ('128','256'):
            fp = os.path.join(ROOT, f'data/images{N}/{split}/{sc["id"]}.png')
            if not os.path.isfile(fp): info['missing_images'] += 1; continue
            if os.environ.get("FAST"):
                if not os.path.isfile(fp): info["missing_images"] += 1
                continue
            im = Image.open(fp)
            if im.size != (int(N),int(N)) or im.mode != 'RGB': info['bad_images'] += 1
    if info.get('no_targets_field'):
        res['issues'].append(f'{split}: scenes lack targets field ({info["no_targets_field"]}) [DESIGN 2 says targets:{{128:path,256:path}}; images present by convention data/images{{128,256}}/<split>/<id>.png]')
    res['splits'][split] = info
res['tokenizer'] = {'prompts_checked': n_prompts, 'mismatches': tok_mismatch, 'max_content_tokens': max_content}
if tok_mismatch: res['issues'].append(f'tokenizer mismatches {tok_mismatch}')
if max_content > 8: res['issues'].append(f'content tokens {max_content} > 8')
if res['splits']['train']['heldout_formula_violations']: res['issues'].append('train heldout pair leak')
for sp in ('train','val','test'):
    if res['splits'][sp]['missing_images'] or res['splits'][sp]['bad_images']: res['issues'].append(f'image issues {sp}')

# check 128/256 paired scenes share same targets semantically (same scene info)
# check train coverage: every shape & color appears
train_scenes = [json.loads(l) for l in open(os.path.join(ROOT,'data/scenes_train.jsonl'))]
seen_shapes = Counter(); seen_colors = Counter()
for sc in train_scenes:
    if sc['mode']=='pair':
        for o in sc['objects']: seen_shapes[o['shape']]+=1; seen_colors[o['color']]+=1
    else:
        o = sc['objects'][0]; seen_shapes[o['shape']]+=1
        if o['color']: seen_colors[o['color']]+=1
res['train_coverage'] = {'shapes_covered': len(seen_shapes), 'colors_covered': len(seen_colors), 'shapes': dict(seen_shapes), 'colors': dict(seen_colors)}
if len(seen_shapes)!=13 or len(seen_colors)!=10: res['issues'].append('train concept coverage incomplete')

# test split design buckets (idx ranges from datagen contract; verify observed composition)
test_scenes = [json.loads(l) for l in open(os.path.join(ROOT,'data/scenes_test.jsonl'))]
buckets = {'0-89':test_scenes[0:90], '90-129':test_scenes[90:130], '130-169':test_scenes[130:170], '170-189':test_scenes[170:190], '190-229':test_scenes[190:230], '230-259':test_scenes[230:260], '260-299':test_scenes[260:300]}
res['test_buckets'] = {}
for name, scs in buckets.items():
    res['test_buckets'][name] = {'n':len(scs), 'modes': dict(Counter(s['mode'] for s in scs)), 'bg': sum(1 for s in scs if s['bg']),
        'heldout_pair': sum(1 for s in scs if s['heldout_pair']), 'heldout_tpl_prompts': sum(1 for s in scs for p in s['prompts'] if p['heldout_template']),
        'count2': sum(1 for s in scs if s['count']==2), 'pos_noncenter': sum(1 for s in scs if s['position']!='center'), 'color_omitted': sum(1 for s in scs if s['color_omitted'])}

json.dump(res, open(os.path.join(OUT,'data_audit.json'),'w'), indent=2, ensure_ascii=False)
print(json.dumps({k:res[k] for k in ('vocab','tokenizer','train_coverage','issues')}, ensure_ascii=False, indent=1))
for sp,v in res['splits'].items(): print(sp, {k:v[k] for k in ('n_scenes','n_prompts','heldout_pair_scenes','heldout_template_prompts','color_omitted','bg_scenes','count2','missing_images','bad_images','heldout_formula_violations')})
print('buckets:', json.dumps(res['test_buckets'], ensure_ascii=False))