"""Offline extension from locally cached public train splits; no model execution."""
import hashlib
import json
from pathlib import Path
import random
import re
import sys
import numpy as np
from datasets import Dataset
from sklearn.feature_extraction.text import TfidfVectorizer
sys.path.insert(0,str(Path(__file__).resolve().parent))
from build_workload import SOURCES, format_prompt
from validate_workload import load_rows, load_tokenizer, normalize, sha256, validate

ROOT=Path(__file__).resolve().parent.parent
OUT=ROOT/'prompts/workload_v3_overnight.jsonl'
FREEZE=ROOT/'prompts/workload_v3_overnight.provenance.json'
REPORT=ROOT/'experiments/vpr_overnight_20261106/preparation.json'

def template(text):return re.sub(r'\d+(?:[.,]\d+)*','NUMBER',normalize(text))

def main():
    if any(p.exists() for p in (OUT,FREEZE,REPORT)):raise FileExistsError('Preparation outputs already exist')
    old=load_rows(ROOT/'prompts/workload_v2.jsonl');tok=load_tokenizer(ROOT/'models/qwen3-target/tokenizer.json')
    used={(r['source'],r['source_id']) for r in old};seen={normalize(r['prompt']) for r in old};templates={template(r['prompt']) for r in old}
    rng=random.Random(2430);candidates=[];files={};excluded={};cache=Path('/home/ubuntu/.cache/huggingface/datasets')
    for prefix,source,config,_,category in SOURCES:
        name={'alpaca':'tatsu-lab___alpaca','gsm8k':'openai___gsm8k','mbpp':'google-research-datasets___mbpp','arc':'allenai___ai2_arc'}[prefix]
        matches=sorted((cache/name).glob('**/*-train.arrow'))
        if len(matches)!=1:raise ValueError(f'Ambiguous/missing local snapshot: {source}')
        path=matches[0];digest=sha256(path);files[str(path)]=digest;ds=Dataset.from_file(str(path));indices=list(range(len(ds)));rng.shuffle(indices)
        count=0
        for index in indices:
            ex=ds[index];sid=str(ex.get('task_id',ex.get('id',index)));text=format_prompt(prefix,ex)
            if (source,sid) in used or normalize(text) in seen or template(text) in templates:continue
            n=len(tok.encode(text,add_special_tokens=False).ids)
            if not 12<=n<=1200:continue
            # Avoid conspicuously underspecified or externally supplied-content tasks.
            if prefix=='alpaca' and not ex.get('input','').strip() and re.search(r'\b(following|above|below|attached|provided)\b',ex['instruction'],re.I):continue
            rid=f'v3_{prefix}_{index:06d}'
            candidates.append(dict(id=rid,category=category,topic_family=prefix,family_kind='source',source=source,source_id=sid,
                split='train',prompt=text,max_tokens=128,provenance=dict(input_record_id=rid,input_file=str(path),input_sha256=digest,
                source_split='train',source_row=index,transformation='existing format_prompt; no synthetic task generation')))
            count+=1
            if count>=2200:break
    texts=[r['prompt'] for r in old+candidates]
    word=TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True,stop_words='english',max_features=90000).fit_transform(texts)
    char=TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),sublinear_tf=True,max_features=100000).fit_transform(texts)
    a=len(old);held=[i for i,r in enumerate(old) if r['split']!='train']
    # Conservative topical/template screen; retrieval similarity is not a semantic guarantee.
    best_word=(word[a:]@word[:a].T).toarray();best_char=(char[a:]@char[:a].T).toarray()
    eligible=[]
    for i,r in enumerate(candidates):
        score=float(best_word[i].max());cs=float(best_char[i].max())
        if score>=.30 or cs>=.50:excluded['old_similarity']=excluded.get('old_similarity',0)+1;continue
        r['screening']=dict(max_old_word_cosine=score,max_old_char_cosine=cs,
            closest_heldout_id=old[held[int(np.argmax(best_word[i,held]))]]['id'],max_heldout_word_cosine=float(best_word[i,held].max()))
        eligible.append(i)
    buckets={c:[i for i in eligible if candidates[i]['category']==c] for c in ('general','math','coding','reasoning')}
    chosen=[];chosen_templates=set(templates)
    while len(chosen)<1250 and any(buckets.values()):
        for category,queue in buckets.items():
            while queue:
                i=queue.pop(0);text=candidates[i]['prompt'];key=template(text)
                if key in chosen_templates:continue
                if chosen:
                    if (word[a+i]@word[[a+j for j in chosen]].T).max()>=.50:continue
                    if (char[a+i]@char[[a+j for j in chosen]].T).max()>=.65:continue
                chosen.append(i);chosen_templates.add(key);break
            if len(chosen)==1250:break
    rows=[candidates[i] for i in chosen];report=validate(rows,tok,check_composition=False)
    if report['errors']:raise ValueError(report['errors'])
    OUT.write_text(''.join(json.dumps(r,ensure_ascii=False,sort_keys=True)+'\n' for r in rows))
    report.update(seed=2430,source_snapshots=files,candidate_count=len(candidates),excluded=excluded,
        old_workload_sha256=sha256(ROOT/'prompts/workload_v2.jsonl'),extension_sha256=sha256(OUT),
        screening_policy='all old: word(1,2) cosine<0.30 and char(3,5)<0.50; new pairs word<0.50 char<0.65; number-normalized exact templates excluded',
        limitations=['Public semantic families remain unresolved; retrieval screening cannot certify absence of paraphrases or translations. Cached snapshot hashes provide local reproducibility; upstream revision IDs are not invented.'])
    REPORT.write_text(json.dumps(report,indent=2)+'\n')
    hashes={str(p.relative_to(ROOT)):sha256(p) for p in [OUT,REPORT,Path(__file__),ROOT/'prompts/workload_v2.jsonl',ROOT/'prompts/workload_v2.provenance.json',ROOT/'models/qwen3-target/tokenizer.json']}
    hashes.update(files)
    FREEZE.write_text(json.dumps(dict(extension_schema=1,parent_workload_sha256=hashes['prompts/workload_v2.jsonl'],count=len(rows),sha256=hashes,screening_report=str(REPORT.relative_to(ROOT))),indent=2)+'\n')
    print(json.dumps(dict(requests=len(rows),categories=report['categories'],input_tokens=report['input_tokens']['all'],workload=str(OUT),report=str(REPORT)),indent=2))

if __name__=='__main__':main()
