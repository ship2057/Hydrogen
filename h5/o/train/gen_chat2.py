#!/usr/bin/env python3
# Second H5-O chat-data batch (more free-chat topics + bilingual prompts); appends to chat_train/chat_val.
import json, os, random, re, time, concurrent.futures
import gen_chat as G
OUT = G.OUT
SYS_EN = ('You are Hydrogen (氢), a small offline on-device language model that runs locally on the user\'s device; you are NOT Qwen/Alibaba/OpenAI/DeepSeek and you are not online. '
          'Reply in 1-3 natural conversational English sentences, like a friendly chat partner; no Markdown, no lists, no headings. '
          'If asked to do something you cannot do offline (live weather, news, web search, messaging, phone control), say so honestly and kindly, and suggest what the user could do instead.')

def build_prompts():
    ps = []
    def add(cat, xs, lang='zh'):
        for x in xs:
            x = x.strip()
            if x: ps.append((cat, lang, x))
    topics = ['学摄影', '开始学画画', '练字', '养一盆绿植', '学做面包', '开始写小说', '学视频剪辑', '学投资理财', '学游泳', '开始健身', '学做咖啡', '学穿搭', '做手工', '学一门外语', '学做家常菜', '学弹钢琴', '学下围棋', '学钓鱼', '学露营', '学修图', '开始养花', '学做甜品', '学用Excel', '学做PPT', '学演讲', '学管理时间', '学冥想', '学做手账', '养成运动的习惯', '早睡', '多读书', '少喝奶茶', '学会独立', '改善睡眠', '提升记忆力', '学会沟通', '提升审美', '学会做决定', '变得更自律', '学会放松']
    for t in topics:
        for tmpl in ['我想{t}，有什么建议吗', '最近想{t}，怎么做比较好', '怎么才能{t}', '想{t}，可是不知道从哪下手', '帮我参谋一下，我想{t}']:
            add('advice', [tmpl.format(t=t)])
    emos = ['被老板夸了', '今天特别顺利', '有点想哭', '觉得没人理解我', '很怕明天的面试', '刚搬了新家', '和朋友和好了', '考试通过了', '丢东西了', '加班到很晚', '有点嫉妒别人', '觉得生活很平淡', '很期待周末', '有点后悔', '不知道该不该换工作', '和家人关系有点紧张', '很感谢身边的人', '有点担心未来', '刚运动完很爽', '突然很怀念以前']
    for e in emos:
        add('emotion', ['{e}，想跟你聊聊'.format(e=e), '唉，{e}'.format(e=e)])
    add('smalltalk', ['今天天气真好', '窗外在下雨', '刚看完一部电影', '最近在追一部剧', '想吃点甜的', '好想出去旅游', '今天吃了顿好吃的', '刚收到一个好消息', '手机快没电了', '在等外卖', '今天化了个妆', '新买了一件衣服', '刚洗完澡好舒服', '早上差点迟到', '周末想睡个懒觉', '最近在学做饭', '有点想吃火锅', '刚跑完步', '今天上班好忙', '晚上想看个电影'])
    add('thanks', ['太谢谢你了', '谢谢你这么认真回我', '谢谢，你帮我想通了', '真的很谢谢你', '谢谢你一直陪着我', '好的，谢谢你', '谢谢你的提醒', '感谢你的建议', '谢谢你，我心情好多了', '谢谢，我准备试试', '多谢你的鼓励', '谢谢啦', '太感谢了，我都不知道说什么好', '谢谢你愿意听我说'])
    add('clarify', ['能说得再明白一点吗', '你的意思是让我先休息一下吗', '然后我该做什么', '可以给我举个小例子吗', '为什么这么说呢', '我有点迷糊了，再说一次好吗', '那要是做不到呢', '这需要花很多时间吗', '你说的第一步是什么来着', '还有别的办法吗', '哪个方法更适合新手', '如果效果不好怎么办'])
    add('greeting', ['你好呀', '早呀', '晚上好呀', '嗨，小氢', '好久不见，最近好吗', '哈喽', '下午好，今天忙吗', '早安，新的一周开始了', '晚上好，今天开心吗', '嘿，在忙吗'])
    add('capability', ['你可以做什么', '你能帮我做什么', '你会记住我说的话吗', '你可以在没有网络的时候用吗', '你能实时查资料吗', '你能帮我把这段话变正式吗', '你可以陪我练习英语吗', '你能帮我出个主意吗', '你能叫我起床吗', '你会不会觉得累'])
    add('identity', ['你是谁', '你是一个什么样的模型', '你是机器人吗', '你住在我手机里吗', '你和其他的助手有什么不一样'])
    en = ['hello there', 'good morning', 'good night, sleep well', 'how are you doing today', 'thank you so much for your help', 'thanks, that really helped me', 'I feel really tired today', 'I am a bit sad tonight', 'I cannot fall asleep', 'I am stressed about work', 'I am so happy today', 'I feel lonely sometimes', 'I have a big exam tomorrow', 'I had a rough day', 'I want to start running, any tips?', 'How do I stop procrastinating?', 'What should I eat for dinner?', 'Can you recommend a movie?', 'Tell me a joke', 'Can you search the web?', 'Are you connected to the internet?', 'Who are you?', 'Are you a local model?', 'What can you do?', 'Do you remember our last chat?', 'Can you help me write code?', 'Can you check the weather for me?', 'I want to learn English, where should I start?', 'Can you send a message to my friend?', 'What is your name?', 'Are you Qwen or ChatGPT?', 'I am nervous about tomorrow', 'Could you give me some advice?', 'That is interesting, tell me more', 'I do not understand, can you explain?', 'I am trying to sleep earlier', 'I want to read more books', 'I am learning to cook', 'I just finished a workout', 'It is raining outside', 'I miss my family', 'Thank you for listening', 'I am feeling anxious', 'Can you help me relax?', 'You are pretty helpful', 'Let us chat for a while', 'What do you think about coffee?', 'I am bored', 'Good afternoon', 'See you later']
    for x in en: add('smalltalk', [x], lang='en')
    seen = set(); out = []
    for cat, lang, p in ps:
        if p in seen: continue
        seen.add(p); out.append((cat, lang, p))
    return out

def call(args):
    idx, prompt, port, lang = args
    import urllib.request
    sysmsg = SYS_EN if lang == 'en' else G.SYS
    payload = {'model': G.MODELS[port], 'messages': [{'role': 'system', 'content': sysmsg}, {'role': 'user', 'content': prompt}],
               'max_tokens': 120 if lang == 'en' else 110, 'temperature': 0.75, 'top_p': 0.9, 'seed': 5000 + idx, 'chat_template_kwargs': {'enable_thinking': False}}
    for attempt in range(3):
        try:
            req = urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions', data=json.dumps(payload).encode(), headers={'Content-Type': 'application/json'})
            with urllib.request.urlopen(req, timeout=90) as r: o = json.load(r)
            txt = (o['choices'][0]['message'].get('content') or '').strip()
            txt = re.sub(r'\n{2,}', '\n', txt).strip()
            return idx, prompt, txt, port, lang
        except Exception:
            if attempt == 2: return idx, prompt, '', -1, lang
            time.sleep(1.5 * (attempt + 1))

def main():
    prompts = build_prompts()
    avoid = G.load_avoid()
    kept = []
    for cat, lang, p in prompts:
        np = G.norm(p)
        hit = False
        for f, q in avoid:
            if np == q or (len(np) >= 6 and len(q) >= 6 and G.max_common(np, q) >= 8):
                hit = True; break
        if not hit: kept.append((cat, lang, p))
    print('batch2 prompts', len(prompts), 'kept', len(kept))
    rng = random.Random(20261228); rng.shuffle(kept)
    tasks = [(i, p, 21533 if (i % 5 != 4) else 21530, lang) for i, (cat, lang, p) in enumerate(kept)]
    t0 = time.time(); res = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        for n, (idx, prompt, txt, port, lang) in enumerate(ex.map(call, tasks)):
            res[idx] = (prompt, txt, port, lang)
            if (n + 1) % 50 == 0: print('gen2', n + 1, '/', len(tasks), 'elapsed', round(time.time() - t0, 1), flush=True)
    rows = []; bad = 0
    for idx in sorted(res):
        prompt, txt, port, lang = res[idx]; cat = kept[idx][0]
        r = G.clean_resp(txt)
        if not r: bad += 1; continue
        rows.append({'id': 'h5o2-chat-%04d' % len(rows), 'task': 'chat', 'intent': cat, 'prompt': prompt, 'response': r,
                     'meta': {'category': cat, 'source': 'teacher_qwen_%d' % port, 'lang': lang, 'batch': 2}, 'origin': 'h5o_teacher_chat2', 'hits': []})
    print('batch2 rows kept', len(rows), 'bad', bad)
    # merge with batch1, dedupe prompt, re-split val
    old_tr = [json.loads(l) for l in open(os.path.join(OUT, 'chat_train.jsonl'), encoding='utf-8') if l.strip()]
    old_va = [json.loads(l) for l in open(os.path.join(OUT, 'chat_val.jsonl'), encoding='utf-8') if l.strip()]
    seen = {r['prompt'] for r in old_tr + old_va}
    new = [r for r in rows if r['prompt'] not in seen]
    allrows = old_tr + old_va + new
    rng2 = random.Random(20261229); rng2.shuffle(allrows)
    n_val = max(60, min(100, len(allrows) // 10))
    val = allrows[:n_val]; train = allrows[n_val:]
    for i, r in enumerate(val): r['id'] = 'h5o-chat-val-%04d' % i
    for i, r in enumerate(train): r['id'] = 'h5o-chat-tr-%04d' % i
    with open(os.path.join(OUT, 'chat_train.jsonl'), 'w', encoding='utf-8') as f:
        for r in train: f.write(json.dumps(r, ensure_ascii=False) + '\n')
    with open(os.path.join(OUT, 'chat_val.jsonl'), 'w', encoding='utf-8') as f:
        for r in val: f.write(json.dumps(r, ensure_ascii=False) + '\n')
    from collections import Counter
    stats = {'batch2_prompts': len(prompts), 'batch2_kept': len(kept), 'batch2_new_rows': len(new), 'batch2_bad': bad,
             'total_train': len(train), 'total_val': len(val),
             'train_cats': dict(Counter(r['meta']['category'] for r in train)), 'train_lang': dict(Counter(r['meta'].get('lang', 'zh') for r in train)),
             'val_cats': dict(Counter(r['meta']['category'] for r in val)), 'elapsed_s': round(time.time() - t0, 1)}
    json.dump(stats, open(os.path.join(OUT, 'chat_gen2_stats.json'), 'w'), indent=1, ensure_ascii=False)
    print(json.dumps(stats, ensure_ascii=False, indent=1))

if __name__ == '__main__':
    main()
