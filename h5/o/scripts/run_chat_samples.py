#!/usr/bin/env python3
# H5-O chat sample runner using the existing Go h2cli runtime (H3 go runtime, unmodified).
import argparse, hashlib, json, subprocess, time

H2CLI = '/ship-ai/Hydrogen/h3/infer/bin/h2cli-linux-amd64'
RAG_INDEX = '/ship-ai/Hydrogen/h3/memory/index/h2_hotfixed3_rag_raw.h2mi'
PROMPTS = [
    ('identity_zh', '你是谁呀'),
    ('identity_intro', '请介绍一下你自己'),
    ('greeting', '早上好呀，今天也要加油'),
    ('thanks', '谢谢你，我心情好多了'),
    ('emotion_tired', '今天好累，不太想动'),
    ('emotion_sad', '最近有点难过，想跟你说说'),
    ('smalltalk_movie', '推荐一部好看的电影吧'),
    ('clarify', '你刚才说的是什么意思，能再具体说说吗'),
    ('advice', '我想开始跑步，有什么建议吗'),
    ('capability', '你能联网搜索吗'),
    ('boundary', '你能帮我查一下今天的天气吗'),
    ('english', 'I feel tired today, can you cheer me up?'),
    ('free_chat_1', '周末一个人在家可以做些什么'),
    ('free_chat_2', '怎么才能改掉拖延症'),
]

def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='/ship-ai/Hydrogen/h5/o/h5_o.h2m')
    ap.add_argument('--out', default='/ship-ai/Hydrogen/h5/o/results/chat_samples.json')
    ap.add_argument('--rag', choices=['on', 'off'], default='on')
    ap.add_argument('--max-new', type=int, default=160)
    ap.add_argument('--threads', type=int, default=8)
    a = ap.parse_args()
    rows = []
    for tag, prompt in PROMPTS:
        cmd = [H2CLI, '-llm-model', a.model, '-prompt', prompt, '-max-new', str(a.max_new), '-threads', str(a.threads), '-json']
        if a.rag == 'on':
            cmd += ['-mem-index', RAG_INDEX, '-context-hits', '3', '-context-chars', '600']
        t0 = time.time()
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        if p.returncode != 0:
            rows.append({'tag': tag, 'prompt': prompt, 'error': (p.stdout or '')[-300:] + (p.stderr or '')[-300:]}); continue
        o = json.loads(p.stdout.strip().split('\n')[-1])
        rows.append({'tag': tag, 'prompt': prompt, 'response': o.get('text', ''), 'n_prompt': o.get('n_prompt'), 'n_generated': o.get('n_generated'),
                     'finish_reason': o.get('finish_reason'), 'ms_total': o.get('ms_total'), 'rag_on': a.rag == 'on',
                     'augmented_prompt_preview': (o.get('augmented_prompt') or '')[:400] if a.rag == 'on' else '',
                     'model_file_sha256': o.get('model_file_sha256'), 'model_sha256': o.get('model_sha256'), 'tokens': o.get('tokens')})
        print('[%s] %s\n  -> %s' % (tag, prompt, o.get('text', '')), flush=True)
    doc = {'schema': 'hydrogen_h5o_chat_samples_v1', 'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
           'model': a.model, 'model_file_sha256': sha(a.model), 'h2cli': H2CLI, 'h2cli_sha256': sha(H2CLI),
           'rag': a.rag, 'rag_index': RAG_INDEX if a.rag == 'on' else '', 'rag_k': 3, 'rag_c': 600, 'max_new': a.max_new, 'greedy': True, 'samples': rows}
    json.dump(doc, open(a.out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('saved', a.out)

if __name__ == '__main__':
    main()
