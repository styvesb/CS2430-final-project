"""Conservative second-stage held-out family screening; preserves initial candidates."""
import json
from pathlib import Path
import re
from validate_workload import load_rows, normalize, sha256
ROOT=Path(__file__).resolve().parent.parent
source=ROOT/'prompts/workload_v3_overnight.jsonl';old=load_rows(ROOT/'prompts/workload_v2.jsonl');rows=load_rows(source)
# Exclude recognizable shared task families found during nearest-heldout review.
families={
 'voice_transform':r'\b(passive|active) voice\b',
 'jokes_puns':r'\b(joke|jokes|pun|puns|funny)\b',
 'energy_conversion':r'\b(energy|kinetic|potential)\b',
 'summarization':r'\b(summarize|summarise|summary)\b',
 'translation':r'\b(translate|translation)\b',
 'palindrome':r'\bpalindrom',
}
held=[r for r in old if r['split']!='train'];active={k:v for k,v in families.items() if any(re.search(v,normalize(r['prompt'])) for r in held)}
kept=[];excluded=[]
for r in rows:
 reasons=[k for k,v in active.items() if re.search(v,normalize(r['prompt']))]
 if r['screening']['max_heldout_word_cosine']>=.25:reasons.append('heldout_cosine_ge_0.25')
 if reasons:excluded.append(dict(id=r['id'],reasons=reasons));continue
 kept.append(r)
out=ROOT/'prompts/workload_v4_overnight.jsonl';report=ROOT/'experiments/vpr_overnight_20261106/review.json';freeze=ROOT/'prompts/workload_v4_overnight.provenance.json'
for p in (out,report,freeze):
 if p.exists():raise FileExistsError(p)
out.write_text(''.join(json.dumps(r,sort_keys=True,ensure_ascii=False)+'\n' for r in kept))
report.write_text(json.dumps(dict(input_sha256=sha256(source),output_sha256=sha256(out),kept=len(kept),excluded=excluded,heldout_family_exclusions=active,
 rationale='Human review of nearest-heldout examples identified voice transformation, jokes, summarization and energy-conversion task overlap; conservatively exclude matching families and higher heldout similarity. No semantic independence guarantee.'),indent=2)+'\n')
base=json.loads((ROOT/'prompts/workload_v3_overnight.provenance.json').read_text())
hashes={k:v for k,v in base['sha256'].items() if k!='prompts/prepare_overnight.py'}
hashes.update({str(p.relative_to(ROOT)):sha256(p) for p in (out,report,Path(__file__))})
freeze.write_text(json.dumps(dict(extension_schema=1,count=len(kept),parent_workload_sha256=sha256(ROOT/'prompts/workload_v2.jsonl'),sha256=hashes),indent=2)+'\n')
from collections import Counter
print(len(kept),Counter(r['category'] for r in kept))
