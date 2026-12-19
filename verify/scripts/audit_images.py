#!/usr/bin/env python3
# Independent audit of generated target images: pairing, content-vs-label heuristics, dedup/leakage.
import hashlib, json, os, random
from collections import Counter
import numpy as np
from PIL import Image
ROOT = '/home/ship-2057/dsh-space/tai/hydrogen_h1'
OUT = os.path.join(ROOT, 'verify/out')
PALETTE = {'red':(216,52,48),'blue':(40,96,208),'green':(46,156,82),'yellow':(244,198,48),'purple':(132,70,188),
 'orange':(236,128,42),'cyan':(38,176,196),'pink':(236,118,168),'white':(242,242,242),'black':(30,30,34)}
DEFAULT_BG=(232,232,232); DEFAULT_OBJ=(30,30,34)
def load(p):
    return np.asarray(Image.open(p).convert('RGB'), dtype=np.float32)
def psnr(a,b):
    mse=float(np.mean((a-b)**2)); return 99.0 if mse==0 else 10*math.log10(255.0*255.0/mse)
import math
def near_palette_count(img, rgb, tol=55):
    d = np.sqrt(((img - np.array(rgb, dtype=np.float32))**2).sum(-1))
    return int((d < tol).sum())
res={'splits':{}, 'issues':[]}
hashes={}
for split in ('train','val','test'):
    scenes=[json.loads(l) for l in open(os.path.join(ROOT,f'data/scenes_{split}.jsonl'))]
    info={'n':len(scenes),'pair_psnr_mean':0.0,'pair_psnr_min':99.0,'pair_psnr_lt25':0,'missing':[], 'bad_targets':0,
          'bg_match':0,'bg_checked':0,'obj_color_match':0,'obj_color_checked':0,'color_omitted_black':0,'color_omitted_checked':0,
          'pair_both_colors':0,'pair_checked':0,'pair_same_color':0}
    psnrs=[]
    for sc in scenes:
        i128=os.path.join(ROOT,f'data/images128/{split}/{sc["id"]}.png')
        i256=os.path.join(ROOT,f'data/images256/{split}/{sc["id"]}.png')
        if not (os.path.isfile(i128) and os.path.isfile(i256)): info['missing'].append(sc['id']); continue
        a=load(i128); b=load(i256)
        if a.shape!=(128,128,3) or b.shape!=(256,256,3): info['bad_targets']+=1; continue
        # targets field agreement (if present)
        tg=sc.get('targets')
        if tg:
            if tg.get('128')!=f'data/images128/{split}/{sc["id"]}.png' or tg.get('256')!=f'data/images256/{split}/{sc["id"]}.png': info['bad_targets']+=1
        down=np.asarray(Image.fromarray(b.astype(np.uint8)).resize((128,128), Image.LANCZOS), dtype=np.float32)
        p=psnr(a,down); psnrs.append(p)
        hashes.setdefault((split,sc['id']), (hashlib.sha256(open(i128,'rb').read()).hexdigest(), hashlib.sha256(open(i256,'rb').read()).hexdigest()))
        # background: median of 4 corner patches (12x12)
        corners=np.concatenate([a[:12,:12].reshape(-1,3),a[:12,-12:].reshape(-1,3),a[-12:,:12].reshape(-1,3),a[-12:,-12:].reshape(-1,3)])
        med=np.median(corners,axis=0)
        exp_bg=PALETTE[sc['bg']] if sc['bg'] else DEFAULT_BG
        info['bg_checked']+=1
        if np.sqrt(((med-np.array(exp_bg))**2).sum()) < 90: info['bg_match']+=1
        objs=sc['objects']
        if sc.get('color_omitted'):
            info['color_omitted_checked']+=1
            if near_palette_count(a, DEFAULT_OBJ, 45) > 80: info['color_omitted_black']+=1
        elif sc['mode']=='pair':
            info['pair_checked']+=1
            c0=PALETTE[objs[0]['color']]; c1=PALETTE[objs[1]['color']]
            if objs[0]['color']==objs[1]['color']: info['pair_same_color']+=1
            if near_palette_count(a,c0)>60 and near_palette_count(a,c1)>60: info['pair_both_colors']+=1
        else:
            if objs[0]['color'] is not None:
                info['obj_color_checked']+=1
                if near_palette_count(a,PALETTE[objs[0]['color']],50)>100: info['obj_color_match']+=1
    info['pair_psnr_mean']=round(float(np.mean(psnrs)),2) if psnrs else None
    info['pair_psnr_min']=round(float(np.min(psnrs)),2) if psnrs else None
    info['pair_psnr_lt25']=int(sum(1 for p in psnrs if p<25))
    res['splits'][split]=info
# duplicates across splits (same 128 hash)
h128={}
for (split,sid),(h1,h2) in hashes.items(): h128.setdefault(h1, []).append((split,sid))
dups=[v for v in h128.values() if len(v)>1]
res['duplicate_128_hashes']=len(dups); res['duplicate_examples']=dups[:5]
# cross-split leakage: test hash also in train
train_h={h for (sp,sid),(h,_) in hashes.items() if sp=='train'}
test_h={h for (sp,sid),(h,_) in hashes.items() if sp=='test'}
res['test_128_hash_in_train']=len(test_h & train_h)
json.dump(res, open(os.path.join(OUT,'image_audit.json'),'w'), indent=2, ensure_ascii=False)
print(json.dumps(res, indent=1))