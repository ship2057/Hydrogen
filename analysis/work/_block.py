def _recs_for_subset(recs, scenes, n):
    """Filter recs to a deterministic spread subset of scenes (n per language) for subset tags."""
    if n is None or n <= 0 or n >= len(scenes):
        return list(recs), False
    sel, _ = select_for_subset(scenes, n)
    ids = {s['id'] for s in sel}
    return [r for r in recs if r['scene']['id'] in ids], True


def run_clip(tags, scenes, info, recs_by_tag, dev, threads, out_dir, subset_others=0):
    pairs = []
    for tag in tags:
        n = None if tag in FULL_CLIP_TAGS else subset_others
        recs, is_sub = _recs_for_subset(recs_by_tag[tag], scenes, n)
        for r in recs:
            pairs.append({'tag': tag, 'scene_id': r['scene']['id'], 'lang': r['lang'], 'image': r['image'],
                          'prompt': C.prompt_map(r['scene'])[r['lang']], 'subset': int(is_sub)})
    print(f'[eval] CLIP: {len(pairs)} image-text pairs (device={dev}, threads={threads})', flush=True)
    rows = eval_clip.score_pairs(pairs, device=dev, threads=threads, batch=16)
    cols = ['tag', 'scene_id', 'lang', 'image', 'prompt', 'subset', 'status', 'cosine', 'clipscore', 'encoder', 'error']
    C.write_csv(out_dir / 'clip.csv', cols, rows)
    return rows


def run_lpips(tags, scenes, info, recs_by_tag, threads, out_dir, subset_others=0):
    pairs = []
    for tag in tags:
        n = None if tag in FULL_CLIP_TAGS else subset_others
        recs, is_sub = _recs_for_subset(recs_by_tag[tag], scenes, n)
        for r in recs:
            s = r['scene']; asz = r['size']
            tsz = 256 if asz == 256 else 128
            tgt = C.target_path(s, tsz)
            if not tgt.exists():
                tgt = C.target_path(s, 128)
            pairs.append({'tag': tag, 'scene_id': s['id'], 'lang': r['lang'], 'image': r['image'],
                          'target': str(tgt), 'target_size': tsz, 'subset': int(is_sub)})
    print(f'[eval] LPIPS-Alex: {len(pairs)} pairs (threads={threads})', flush=True)
    rows = eval_lpips.score_pairs(pairs, device='cpu', threads=threads, batch=16)
    cols = ['tag', 'scene_id', 'lang', 'image', 'target', 'target_size', 'size', 'lpips', 'subset', 'status', 'error', 'resized_gen']
    C.write_csv(out_dir / 'lpips.csv', cols, rows)
    return rows


def run_fid(tags, scenes, info, recs_by_tag, dev, out_dir, skip=False):
    cols = ['name', 'tag', 'size', 'lang', 'status', 'fid', 'n_gen', 'n_real', 'feat_dim', 'resize', 'note']
    if skip:
        rows = [{'name': 'fid_all', 'tag': 'all', 'size': '', 'lang': '', 'status': 'UNRUN', 'fid': None,
                 'n_gen': '', 'n_real': '', 'feat_dim': '', 'resize': '', 'note': '--skip-fid requested'}]
        C.write_csv(out_dir / 'fid_h1.csv', cols, rows)
        return rows
    print(f'[eval] FID: loading InceptionV3 on {dev}', flush=True)
    model = eval_fid.load_inception(dev)
    real_cache = {}

    def target_feats(tps):
        need = sorted({p for p in tps if p not in real_cache})
        if need:
            feats = eval_fid.extract_features(need, model, device=dev, batch=32, resize=299)
            for p, f in zip(need, feats):
                real_cache[p] = f
        return np.stack([real_cache[p] for p in tps], 0)

    rows = []
    for sz in (128, 256):
        tps = [str(C.target_path(s, sz)) for s in scenes if C.target_path(s, sz).exists()]
        if len(tps) >= 4:
            feats = target_feats(tps)
            ev, od = feats[0::2], feats[1::2]
            fid = eval_fid.compute_fid_from_features(ev, od)
            rows.append({'name': f'real_split_half_{sz}', 'tag': 'baseline', 'size': sz, 'lang': '', 'status': 'ok',
                         'fid': round(fid, 4), 'n_gen': len(ev), 'n_real': len(od), 'feat_dim': int(feats.shape[1]), 'resize': 299,
                         'note': f'finite-sample baseline: real test targets at {sz} split even vs odd ({len(ev)} vs {len(od)}); expected FID magnitude at n~150'})
            print(f'[eval][fid] real_split_half_{sz}: {fid:.4f}', flush=True)
    for tag in tags:
        sz = info[tag]['size']
        langs = tuple(info[tag].get('langs') or ['zh'])
        tsize = sz if sz in (128, 256) else 128
        feats_by_lang, tps_by_lang = {}, {}
        for lang in langs:
            recs = [r for r in recs_by_tag[tag] if r['lang'] == lang]
            if len(recs) < 2:
                rows.append({'name': f'{tag}_{sz}_{lang}', 'tag': tag, 'size': sz, 'lang': lang, 'status': 'UNRUN', 'fid': None,
                             'n_gen': len(recs), 'n_real': 0, 'feat_dim': '', 'resize': 299, 'note': 'insufficient generated images'})
                continue
            tps = [str(C.target_path(r['scene'], tsize)) for r in recs]
            gf = eval_fid.extract_features([r['image'] for r in recs], model, device=dev, batch=32, resize=299)
            rf = target_feats(tps)
            fid = eval_fid.compute_fid_from_features(gf, rf)
            feats_by_lang[lang] = gf; tps_by_lang[lang] = tps
            rows.append({'name': f'{tag}_{sz}_{lang}', 'tag': tag, 'size': sz, 'lang': lang, 'status': 'ok',
                         'fid': round(fid, 4), 'n_gen': len(recs), 'n_real': len(tps), 'feat_dim': int(gf.shape[1]), 'resize': 299,
                         'note': f'gen = {tag} {sz} {lang} prompts ({len(recs)} imgs) vs matched real target {tsize} images (equal n)'})
            print(f'[eval][fid] {tag}_{sz}_{lang}: {fid:.4f} (n={len(recs)} vs {len(tps)})', flush=True)
        if 'zh' in feats_by_lang and 'en' in feats_by_lang:
            gf = np.concatenate([feats_by_lang['zh'], feats_by_lang['en']], 0)
            rf = target_feats(tps_by_lang['zh'] + tps_by_lang['en'])
            fid = eval_fid.compute_fid_from_features(gf, rf)
            rows.append({'name': f'{tag}_{sz}_all', 'tag': tag, 'size': sz, 'lang': 'all', 'status': 'ok',
                         'fid': round(fid, 4), 'n_gen': int(len(gf)), 'n_real': int(len(rf)), 'feat_dim': int(gf.shape[1]), 'resize': 299,
                         'note': 'gen = zh+en concatenated; real = paired targets repeated per language (equal n; targets repeated twice) - supplementary'})
            print(f'[eval][fid] {tag}_{sz}_all: {fid:.4f} (n={len(gf)} vs {len(rf)})', flush=True)
    del model
    C.write_csv(out_dir / 'fid_h1.csv', cols, rows)
    return rows

