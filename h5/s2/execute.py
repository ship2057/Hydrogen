#!/usr/bin/env python3
"""H5-S v2 runtime CLI: execute(task)->state JSON. Model computes the answer; verifier is exact."""
import argparse, json, sys
import torch
import h5s_v2_core as C

EXAMPLES = [
    {'task': 'count_char', 'text': 'strawberry', 'target': 'r'},
    {'task': 'register', 'init': [0, 0, 0, 0, 0, 0, 0, 0], 'program': [['set', 0, 7], ['add', 0, 5], ['xor', 0, 2]]},
    {'task': 'ir', 'program': [['push', 7], ['dup'], ['add']]},
]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True); ap.add_argument('--task', default=None, help='JSON task dict')
    ap.add_argument('--task_line', default=None, help="e.g. 'count_char|strawberry|r'")
    ap.add_argument('--tasks_file', default=None, help='JSONL file of task dicts')
    ap.add_argument('--example', action='store_true', help='run built-in examples incl. strawberry/r')
    ap.add_argument('--cpu', action='store_true'); ap.add_argument('--out', default=None)
    a = ap.parse_args()
    dev = 'cpu' if a.cpu or not torch.cuda.is_available() else 'cuda'
    model = C.load_model(a.ckpt, dev)
    tasks = []
    if a.example: tasks += EXAMPLES
    if a.task is not None: tasks.append(json.loads(a.task))
    if a.task_line is not None: tasks.append(C.parse_task_line(a.task_line))
    if a.tasks_file is not None:
        for line in open(a.tasks_file):
            if line.strip(): tasks.append(json.loads(line))
    if not tasks:
        ap.error('give --task/--task_line/--tasks_file/--example')
    results = [C.execute(model, t, torch.device(dev)) for t in tasks]
    for r in results: print(C.state_json(r))
    if a.out:
        with open(a.out, 'w') as f:
            for r in results: f.write(C.state_json(r) + '\n')

if __name__ == '__main__':
    main()