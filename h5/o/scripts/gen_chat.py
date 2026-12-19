#!/usr/bin/env python3
# Generate fresh H5-O free-chat data from the host Qwen teachers (ports 21533 Qwen3-30B / 21530 Qwen2.5-7B).
# Outputs chat_train.jsonl + chat_val.jsonl in H5-O row schema (task='chat', plain prompts, hits=[]).
import json, os, random, re, time, urllib.request, concurrent.futures, hashlib, sys

H3 = '/ship-ai/Hydrogen/h3'
OUT = '/ship-ai/Hydrogen/h5/o/data'
os.makedirs(OUT, exist_ok=True)
MODELS = {21533: 'scene', 21530: 'instruct'}
SYS = ('你是氢（Hydrogen），一个在用户本地设备上离线运行的小模型，不联网，不是通义千问/Qwen/阿里/OpenAI/DeepSeek。'
       '请以 Hydrogen 的身份，用1-3句自然口语中文回复用户，像朋友聊天；不要Markdown、不要列表、不要标题，不要用“作为AI”之类的说法。'
       '如果用户问实时天气、新闻、股价、查资料、联网搜索、控制手机App、发消息等你离线做不到的事，要坦诚说明你做不到，并给一个温和的替代建议。'
       '不要编造具体实时数据，不要提及你的底层模型或厂商。')

def build_prompts():
    ps = []
    def add(cat, xs):
        for x in xs:
            x = x.strip()
            if x: ps.append((cat, x))
    add('greeting', ['早上好呀', '晚上好，忙完了吗', '嗨，好久不见', '你好呀，第一次见', '下午好，在干嘛呢', '嘿，我回来了', '早安，今天也要加油', '晚上好呀', '哈喽，在吗', '你好呀，认识一下', '午安，吃饭了吗', '早上好，今天天气不错', '嗨，又见面了', '你好，最近怎么样', '晚上好，今天过得如何', '嘿，周末愉快', '你好呀，小氢', '早上好，新的一天开始了', '下午好呀', '晚上好，想找你聊聊', '嗨，今天心情不错', '你好呀，想问你点事', '早呀，起床了吗', '哈喽，好久没聊了', '晚上好，今天累不累', '你好，能陪我聊会天吗', '嗨，刚忙完', '早上好，周末有什么安排', '下午好，有点困', '你好呀，今天开心吗'])
    add('thanks', ['谢谢你', '太感谢了', '你可帮了我大忙', '谢谢你的建议', '多谢啦', '真的很感谢', '你说得很有道理，谢谢', '谢谢，我明白了', '感谢你陪我聊天', '谢谢你听我说这些', '好的，谢谢', '谢啦，我试试看', '你人真好，谢谢', '非常感谢你的耐心', '谢谢你的安慰', '有你真好', '嗯嗯，谢谢', '谢谢，感觉好多了', '多谢你提醒', '太谢谢你了，我这就去试试', '谢谢，我会记住的', '谢啦，回头告诉你结果', '感谢你的鼓励', '谢谢你这么晚还陪我', '好的，明白了，谢谢', '谢谢你帮我理清思路', '太感谢了，心里踏实多了', '辛苦啦，谢谢', '多谢，很有帮助', '谢谢呀，我会加油的', '感谢感谢', '谢谢你的建议，我会认真考虑'])
    emos = ['好累', '压力好大', '有点难过', '很焦虑', '睡不着', '心情很低落', '特别开心', '有点烦', '很迷茫', '觉得孤独', '考试没考好', '工作被批评了', '和家里吵架了', '感冒了', '想家', '有点紧张', '很兴奋', '最近状态不好', '心情不错', '很无聊', '被朋友误会了', '工作好多做不完']
    et = ['今天{emo}', '最近总是{emo}', '我感觉{emo}，想跟你说说', '哎，{emo}', '{emo}，怎么办', '{emo}，你能安慰我一下吗', '跟你说个事，我{emo}']
    for e in emos:
        for t in et: add('emotion', [t.format(emo=e)])
    acts = ['周末想去看电影', '周末打算在家追剧', '周末约了朋友吃饭', '周末准备去爬山', '周末想学做蛋糕', '周末打算大扫除', '周末想宅在家睡觉', '周末准备去逛书店', '周末想去公园散步', '周末想试试新开的咖啡馆']
    add('smalltalk', ['{a}，你觉得怎么样'.format(a=a) for a in acts] + ['{a}，有什么推荐吗'.format(a=a) for a in acts])
    foods = ['番茄炒蛋', '火锅', '麻辣烫', '烤肉', '奶茶', '饺子', '螺蛳粉', '蛋炒饭', '酸辣土豆丝', '清蒸鱼', '红烧肉', '手冲咖啡']
    add('smalltalk', ['晚饭吃{f}怎么样'.format(f=f) for f in foods] + ['想自己做{f}，难吗'.format(f=f) for f in foods] + ['{f}和米饭搭吗'.format(f=f) for f in foods[:8]])
    add('smalltalk', ['推荐一部好看的电影吧', '有什么好听的歌推荐吗', '给我讲个冷笑话吧', '推荐一本轻松的书', '周末一个人可以做什么', '下雨天适合干什么', '晚上睡不着可以做什么', '怎么让房间看起来更舒服', '养猫要注意什么', '养狗要注意什么', '适合新手的室内运动有哪些', '怎么开始学做饭', '想学一门新技能，学什么好', '怎么保持早睡早起', '怎么能少刷手机', '怎么整理书桌', '想开始记账，有什么建议', '怎么培养阅读习惯', '早上起不来怎么办', '怎么让自己更有动力'])
    goals = ['开始跑步', '坚持早起', '学会做饭', '准备一个入门考试', '戒掉熬夜', '学会游泳', '开始写日记', '整理房间', '学会做手冲咖啡', '读完一本书', '开始健身', '学一门编程语言', '提升英语口语', '学会拍照', '开始冥想', '养成喝水的习惯', '学会做计划', '培养专注力', '学会拒绝别人', '开始存钱', '练习书法', '学弹吉他', '学会做甜品', '开始晨读']
    for g in goals:
        for t in ['我想{g}，有什么建议吗', '最近打算{g}，不知道从哪开始', '怎么才能坚持{g}', '我想{g}，但总是三分钟热度']:
            add('advice', [t.format(g=g)])
    add('advice', ['最近总觉得时间不够用', '怎么提高工作效率', '怎么和同事相处', '怎么跟父母沟通', '朋友找我借钱怎么办', '怎么面对失败', '怎么改掉拖延症', '怎么控制自己的脾气', '怎么安慰难过的朋友', '怎么拒绝不想去的聚会', '怎么找到自己的兴趣', '怎么面对选择困难', '怎么让自己更自信', '怎么处理人际关系', '怎么忘记一段不开心的经历', '怎么和陌生人聊天', '怎么表达自己的不同意见', '怎么平衡工作和生活'])
    add('clarify', ['你刚才说的是什么意思', '能再具体说说吗', '没太听懂，能换个说法吗', '然后呢', '具体要怎么做', '为什么会这样', '你是说让我先迈出第一步吗', '能举个例子吗', '那我第一步该做什么', '这样真的有用吗', '还有别的方法吗', '你觉得哪个更适合我', '如果我做不到怎么办', '需要准备什么东西吗', '大概要多久才能看到效果', '你能说得简单点吗', '我有点没跟上，再说一遍', '你刚才提到的那点，能展开讲讲吗', '这和我之前听说的不太一样', '你确定吗'])
    add('capability', ['你会画画吗', '你能帮我查天气吗', '你能联网搜索吗', '你能帮我订外卖吗', '你能发消息给朋友吗', '你能帮我写代码吗', '你会唱歌吗', '你能提醒我明天早起吗', '你能控制我的手机吗', '你知道今天有什么新闻吗', '你能看图片吗', '你能帮我翻译吗', '你会做数学题吗', '你能打电话吗', '你能记住我们之前聊过什么吗', '你能帮我订机票吗', '你知道现在几点的股票行情吗', '你会讲英文吗', '你能陪我玩游戏吗', '你能帮我看病吗'])
    add('identity', ['你是谁呀', '你叫什么名字', '你是哪个公司的模型', '你是本地运行的吗', '你是Qwen吗', '你是ChatGPT吗', '你联网吗', '你是人还是机器', '你是免费的吗', '你在哪里运行', '你和别的AI有什么不同', '你是DeepSeek吗', '你是什么版本的模型', '你能离线用吗', '介绍一下你自己'])
    seen = set(); out = []
    rng = random.Random(20261226)
    for cat, p in ps:
        if p in seen: continue
        seen.add(p); out.append((cat, p))
    return out

def norm(s):
    return re.sub(r'[\s，。！？、,.!?~～:：;；"“”‘’（）()]', '', s or '')

def load_avoid():
    avoid = []
    import glob
    for p in glob.glob(H3 + '/data/eval/*.jsonl') + glob.glob(H3 + '/eval/data/*.jsonl'):
        try:
            for l in open(p, encoding='utf-8'):
                l = l.strip()
                if not l: continue
                r = json.loads(l)
                q = r.get('prompt') or r.get('query') or ''
                if q: avoid.append((os.path.basename(p), norm(q)))
        except Exception as e:
            print('warn avoid', p, e)
    return avoid

def max_common(a, b):
    # longest common substring length (bounded; strings short)
    if not a or not b: return 0
    if len(a) > len(b): a, b = b, a
    best = 0; prev = [0] * (len(b) + 1)
    for i in range(1, len(a) + 1):
        cur = [0] * (len(b) + 1)
        ai = a[i-1]
        for j in range(1, len(b) + 1):
            if ai == b[j-1]:
                v = prev[j-1] + 1; cur[j] = v
                if v > best: best = v
        prev = cur
    return best

def call_teacher(args):
    idx, prompt, port = args
    payload = {'model': MODELS[port], 'messages': [{'role': 'system', 'content': SYS}, {'role': 'user', 'content': prompt}],
               'max_tokens': 110, 'temperature': 0.7, 'top_p': 0.9, 'seed': 1000 + idx, 'chat_template_kwargs': {'enable_thinking': False}}
    for attempt in range(3):
        try:
            req = urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions', data=json.dumps(payload).encode(), headers={'Content-Type': 'application/json'})
            with urllib.request.urlopen(req, timeout=90) as r:
                o = json.load(r)
            txt = (o['choices'][0]['message'].get('content') or '').strip()
            txt = re.sub(r'^\s*[-*#]+\s*', '', txt, flags=re.M)
            txt = re.sub(r'\n{2,}', '\n', txt).strip()
            return idx, prompt, txt, port
        except Exception as e:
            if attempt == 2: return idx, prompt, '', -1
            time.sleep(1.5 * (attempt + 1))
    return idx, prompt, '', -1

def clean_resp(t):
    if not t: return ''
    t = t.replace('**', '').replace('##', '').strip()
    t = re.sub(r'^[“"\'‘]+|[”"\'’]+$', '', t).strip()
    if len(t) < 2 or len(t) > 200: return ''
    if '\n' in t: t = t.replace('\n', ' ').strip()
    bad = ['Qwen', 'qwen', '通义', '阿里', 'Alibaba', 'OpenAI', 'ChatGPT', 'DeepSeek', '作为AI', '作为一个AI', '语言模型', '抱歉，我无法']
    for b in bad:
        if b in t: return ''
    if t.startswith('1.') or t.startswith('- '): return ''
    return t

def main():
    prompts = build_prompts()
    avoid = load_avoid()
    rng = random.Random(20261226)
    kept = []; dropped = []
    for cat, p in prompts:
        np = norm(p)
        hit = None
        for f, q in avoid:
            if np == q or (len(np) >= 6 and len(q) >= 6 and max_common(np, q) >= 8):
                hit = (f, q); break
        if hit: dropped.append({'cat': cat, 'prompt': p, 'avoid': hit}); continue
        kept.append((cat, p))
    print('prompts total', len(prompts), 'kept after eval-overlap filter', len(kept), 'dropped', len(dropped))
    rng.shuffle(kept)
    tasks = []
    for i, (cat, p) in enumerate(kept):
        port = 21533 if (i % 5 != 4) else 21530
        tasks.append((i, p, port))
    t0 = time.time(); res = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        for n, (idx, prompt, txt, port) in enumerate(ex.map(call_teacher, tasks)):
            res[idx] = (prompt, txt, port)
            if (n + 1) % 50 == 0: print('gen', n + 1, '/', len(tasks), 'elapsed', round(time.time() - t0, 1), flush=True)
    rows = []
    bad = 0
    for idx in sorted(res):
        prompt, txt, port = res[idx]
        cat = kept[idx][0]
        r = clean_resp(txt)
        if not r:
            bad += 1; continue
        rows.append({'id': 'h5o-chat-%04d' % len(rows), 'task': 'chat', 'intent': cat, 'prompt': prompt, 'response': r,
                     'meta': {'category': cat, 'source': 'teacher_qwen_%d' % port, 'lang': 'zh', 'heldout': False}, 'origin': 'h5o_teacher_chat', 'hits': []})
    print('rows kept', len(rows), 'bad/empty', bad)
    rng2 = random.Random(20261227); rng2.shuffle(rows)
    n_val = max(40, min(80, len(rows) // 10))
    val = rows[:n_val]; train = rows[n_val:]
    for i, r in enumerate(val): r['id'] = 'h5o-chat-val-%04d' % i
    for i, r in enumerate(train): r['id'] = 'h5o-chat-tr-%04d' % i
    with open(os.path.join(OUT, 'chat_train.jsonl'), 'w', encoding='utf-8') as f:
        for r in train: f.write(json.dumps(r, ensure_ascii=False) + '\n')
    with open(os.path.join(OUT, 'chat_val.jsonl'), 'w', encoding='utf-8') as f:
        for r in val: f.write(json.dumps(r, ensure_ascii=False) + '\n')
    with open(os.path.join(OUT, 'chat_gen_dropped.jsonl'), 'w', encoding='utf-8') as f:
        for d in dropped: f.write(json.dumps(d, ensure_ascii=False) + '\n')
    from collections import Counter
    stats = {'total_prompts': len(prompts), 'after_eval_filter': len(kept), 'train': len(train), 'val': len(val), 'bad': bad,
             'train_cats': dict(Counter(r['meta']['category'] for r in train)), 'val_cats': dict(Counter(r['meta']['category'] for r in val)),
             'dropped_eval_overlap': len(dropped), 'teacher_ports': {'21533': 'Qwen3-30B-A3B-Instruct', '21530': 'Qwen2.5-7B-Instruct'},
             'elapsed_s': round(time.time() - t0, 1)}
    json.dump(stats, open(os.path.join(OUT, 'chat_gen_stats.json'), 'w'), indent=1, ensure_ascii=False)
    print(json.dumps(stats, ensure_ascii=False, indent=1))

if __name__ == '__main__':
    main()
