import json, time, urllib.request
BASE='http://127.0.0.1:21650/v1'
def chat(messages, max_tokens=600, temperature=0.3):
    body=json.dumps({'model':'teacher','messages':messages,'temperature':temperature,'max_tokens':max_tokens}).encode()
    req=urllib.request.Request(BASE+'/chat/completions', data=body, headers={'Content-Type':'application/json'})
    t=time.time()
    with urllib.request.urlopen(req, timeout=300) as r:
        d=json.loads(r.read())
    return d, time.time()-t
sysp='You are a Python coding teacher. Solve the task. Output ONLY a JSON object with keys: reasoning (<=60 words, plain English), code (complete Python function as a string, no markdown fences), tests (list of assert strings).'
user='''Task: Write a function count_vowels(s: str) -> int that returns the number of vowels (a, e, i, o, u, case-insensitive) in s.\nExamples: count_vowels("hello") == 2; count_vowels("AEIOU") == 5; count_vowels("rhythm") == 0.\nRequirements: handle empty string; ignore non-letter characters.\nReturn JSON as specified.'''
d, el = chat([{'role':'system','content':sysp},{'role':'user','content':user}])
print('elapsed', round(el,2))
print('usage', d.get('usage'))
print(d['choices'][0]['message']['content'][:2000])
