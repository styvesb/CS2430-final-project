#!/usr/bin/env python3
"""Combine frozen public and custom prompt manifests without changing their records."""
import argparse, collections, hashlib, json
from pathlib import Path

parser=argparse.ArgumentParser()
parser.add_argument('--public',type=Path,default=Path('prompts/public_workload_v1.jsonl'))
parser.add_argument('--custom',type=Path,default=Path('prompts/custom_workload_v1.jsonl'))
parser.add_argument('--output',type=Path,default=Path('prompts/workload_v1.jsonl'))
args=parser.parse_args()
if args.output.exists():
    raise SystemExit(f'Refusing to overwrite existing frozen workload: {args.output}')
def load(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
public=load(args.public); custom=load(args.custom)
assert len(public)==400 and len(custom)==100
rows=public+custom
assert len({r['id'] for r in rows})==500
assert all(r['prompt'].strip() and r['split'] in {'train','validation','test'} for r in rows)
assert collections.Counter(r['split'] for r in rows)=={'train':350,'validation':75,'test':75}
# No topic family of custom prompts may appear across different splits.
families=collections.defaultdict(set)
for r in custom: families[(r['category'],r['topic_family'])].add(r['split'])
assert all(len(s)==1 for s in families.values())
args.output.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
print('Saved:',args.output)
print('Split counts:',dict(collections.Counter(r['split'] for r in rows)))
print('Category counts:',dict(collections.Counter(r['category'] for r in rows)))
print('SHA256:',hashlib.sha256(args.output.read_bytes()).hexdigest())
