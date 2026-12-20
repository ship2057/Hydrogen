#!/usr/bin/env python3
"""Data/leakage audit for H5-R v2: train/eval collisions, no-answer-in-input, no identity/refusal, template disjointness."""
import argparse, glob, json, os, random, re
import numpy as np
import data_gen_v2 as D

def load_train_hashes(data_dir):
    hs = []
    for f in sorted(glob.glob(os.path.join(data_dir, 'shard_*.npz'))):
        hs.append(np.load(f)['hashes'])
    return set(int(x) for x in np.concatenate(hs))

BANNED = re.compile(r'as an ai|i am an ai|i cannot|i can\'t|sorry|cannot help|refuse|无法|不能|抱歉|拒绝|作为.{0,4}ai', re.I)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_dir', default='data')
    ap.add_argument('--aug_dir', default='data_aug')
    ap.add_argument('--out', default='results/leakage_audit.json')
    a = ap.parse_args()
    res = {}
    train_h = load_train_hashes(a.data_dir)
    res['train_prompt_hashes'] = len(train_h)
    # template disjointness
    tr_c = {t['id'] for t in D.COUNT_TRAIN_TEMPLATES}
    tr_r = {D._sig(t) for t in D.REG_TRAIN_TEMPLATES}
    tmpl_report = {}
    for name, ts in [('count_test_templates', D.COUNT_TEST_TEMPLATE_TEMPLATES), ('count_paraphrase', D.COUNT_PARA_TEMPLATES), ('count_novel', D.COUNT_NOVEL_TEMPLATES), ('count_distractor_heldout', D.COUNT_DISTRACTOR_HELDOUT_TEMPLATES)]:
        ids = {t['id'] for t in ts}; tmpl_report[name] = {'n': len(ids), 'overlap_with_train': len(ids & tr_c)}
    for name, ts in [('register_test_templates', D.REG_TEST_TEMPLATE_TEMPLATES), ('register_paraphrase', D.REG_PARA_TEMPLATES), ('register_novel', D.REG_NOVEL_TEMPLATES), ('register_distractor_heldout', D.REG_DISTRACTOR_HELDOUT_TEMPLATES)]:
        sigs = {D._sig(t) for t in ts}; tmpl_report[name] = {'n': len(sigs), 'overlap_with_train': len(sigs & tr_r)}
    tmpl_report['count_train'] = {'n': len(tr_c)}; tmpl_report['register_train'] = {'n': len(tr_r)}
    tmpl_report['arith_train'] = {'n': len(D.ARITH_TRAIN_T)}; tmpl_report['arith_test'] = {'n': len(D.ARITH_TEST_T)}
    res['template_disjointness'] = tmpl_report
    # eval splits: collisions, answer leak, banned, UNK
    split_report = {}
    for split in D.EVAL_SPLITS:
        p = os.path.join(a.data_dir, f'eval_{split}.json')
        if not os.path.exists(p): continue
        exs = json.load(open(p))
        coll = 0; leak = 0; banned = 0; unk = 0; reg_leak = 0; n_count = 0; n_reg = 0
        for ex in exs:
            pr = ex['prompt']; route = ex['route']
            if D._hash_prompt(pr) in train_h: coll += 1
            if BANNED.search(pr): banned += 1
            ids = D.tokenize_prompt(pr)
            if D.UNK_ID in ids: unk += 1
            if route['task'] == 'count_char':
                n_count += 1
                ans = route['text'].count(route['target'])
                if ans in D.numeric_tokens(ids): leak += 1
            else:
                n_reg += 1
                fin = D.simulate(route['init'], route['program'])
                fin_str = ', '.join(f'R{i}={v}' for i, v in enumerate(fin))
                cue = re.search(r'(?:final registers?|final state|answer is|result is|最终寄存器|最终结果|答案是|结果为)[^R]{0,20}R0=', pr, re.I)
                if cue and fin_str.lower() in pr.lower(): reg_leak += 1
        split_report[split] = {'n': len(exs), 'n_count': n_count, 'n_register_family': n_reg,
                               'prompt_collisions_with_train': coll, 'count_answer_numeric_leak': leak,
                               'register_final_list_in_prompt': reg_leak, 'banned_identity_refusal': banned,
                               'prompts_with_unk_token': unk}
    res['eval_splits'] = split_report
    # special
    sp = json.load(open(os.path.join(a.data_dir, 'eval_special.json')))
    res['special'] = [{'name': x['name'], 'collision': D._hash_prompt(x['prompt']) in train_h, 'banned': bool(BANNED.search(x['prompt']))} for x in sp]
    # random training sample audit (fresh draws using train generator, non-aug and aug)
    for label, aug in [('train_non_aug', False), ('train_aug', True)]:
        D.AUGMENT = aug
        rng = random.Random(424242)
        n = 40000; leak = 0; banned = 0; unk = 0; reg_leak = 0; coll = 0
        for _ in range(n):
            ex = D.sample_train_example(rng)
            pr = ex['prompt']; ids = D.tokenize_prompt(pr)
            if D.UNK_ID in ids: unk += 1
            if BANNED.search(pr): banned += 1
            if ex['family'] == 'count_char':
                ans = ex['route']['text'].count(ex['route']['target'])
                if ans in D.numeric_tokens(ids): leak += 1
            else:
                fin = D.simulate(ex['route']['init'], ex['route']['program'])
                fin_str = ', '.join(f'R{i}={v}' for i, v in enumerate(fin))
                cue = re.search(r'(?:final registers?|final state|answer is|result is|最终寄存器|最终结果|答案是|结果为)[^R]{0,20}R0=', pr, re.I)
                if cue and fin_str.lower() in pr.lower(): reg_leak += 1
        res[label + '_sample'] = {'n_sampled': n, 'count_answer_numeric_leak': leak, 'register_final_list_in_prompt': reg_leak, 'banned_identity_refusal': banned, 'prompts_with_unk_token': unk}
    D.AUGMENT = False
    # word-level OOV for novel/paraphrase register prompts vs train prompt words
    rng = random.Random(5); seen = set()
    for _ in range(4000):
        ex = D.sample_train_example(rng)
        for w in re.findall(r'[A-Za-z]+', ex['prompt']): seen.add(w.lower())
    oov = {}
    for split in ['test_paraphrase', 'test_novel_phrasing']:
        rng2 = random.Random(6); o = set()
        for _ in range(512):
            ex = D.sample_eval_example(rng2, split)
            if ex['family'] == 'count_char': continue
            for w in re.findall(r'[A-Za-z]+', ex['prompt']):
                if len(w) >= 2 and w.lower() not in seen: o.add(w.lower())
        oov[split] = sorted(o)
    res['register_word_level_oov'] = oov
    # training shard manifest counts
    for dlabel, ddir in [('data', a.data_dir), ('data_aug', a.aug_dir)]:
        mp = os.path.join(ddir, 'train_manifest.json')
        if os.path.exists(mp): res['manifest_' + dlabel] = json.load(open(mp))['counts'] | {'total': json.load(open(mp))['total'], 'augment': json.load(open(mp)).get('augment', False)}
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    with open(a.out, 'w') as f: json.dump(res, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k in ('eval_splits', 'train_non_aug_sample', 'train_aug_sample', 'template_disjointness', 'register_word_level_oov')}, ensure_ascii=False, indent=1))

if __name__ == '__main__':
    main()