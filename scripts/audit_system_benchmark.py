"""Recheck saved GPU system evidence on CPU; never initialize a GPU/model."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
from residency.system_benchmark import validate,sha,write,MODES
from residency.oracle_benchmark import oracle_expectations


def audit(root,slots):
    folder=root/f'slots{slots}';m=json.loads((root/'manifest.json').read_text())
    assert json.loads((folder/'complete.json').read_text())['measured']==180
    rows=[json.loads(x) for x in (folder/'requests.jsonl').read_text().splitlines()]
    measured=[r for r in rows if r['kind']=='measured']
    assert len(measured)==180
    references={r['prompt_id']:r for r in rows if r['mode']=='record'}
    assert len(references)==10
    expectations={pid:oracle_expectations(row,folder/'oracle_references'/(pid+'.jsonl')) for pid,row in references.items()}
    pointer_sets=set();checkpoint_matches=Counter()
    for row in rows:
        validate(row,references[row['prompt_id']],expectations[row['prompt_id']])
        e=row['diagnostics']['measurement']['execution']
        pointers=tuple(e['cache_pointers']);pointer_sets.add(pointers)
        assert pointers==tuple(row['start']['setup']['pointers'])
        if row['mode'] in m['artifacts']:
            assert row['diagnostics']['measurement']['prediction']['artifact_sha256']==m['artifacts'][row['mode']]['sha256']
            expected=expectations[row['prompt_id']]
            assert e['lifecycle']['guided_passes']==expected['supported']
            assert e['fallback_reasons']==expected['fallbacks']
            assert e['load_lifecycle']['counts']['completed_passes']==expected['forwards']
            assert row['diagnostics']['measurement']['prediction']['stats']['matching_verifications']==expected['supported']
            checkpoint_matches[row['mode']]+=1
        if row['mode']=='belady' and row['kind']=='correctness':
            assert row['start']['belady_index_capacity']==slots
            a=row['victim_audit'];assert a['belady_checks']>0
            assert a['passes']==list(range(expectations[row['prompt_id']]['supported']))
    assert len(pointer_sets)==1,'Cache store was replaced within a startup'
    counts=Counter((r['mode'],r['prompt_id'],r['repeat']) for r in measured)
    assert len(counts)==180 and set(counts.values())=={1}
    assert {k for k in counts}=={(mode,p['id'],repeat) for mode in MODES for p in m['prompts'] for repeat in range(3)}
    if slots==8:
        # Also bind both capacity workloads to identical output/speculation work.
        from residency.async_benchmark import work
        other=[json.loads(x) for x in (root/'slots64/measured.jsonl').read_text().splitlines()]
        by_prompt={r['prompt_id']:r for r in other if r['mode']=='demand'}
        for r in measured:
            assert r['token_ids']==by_prompt[r['prompt_id']]['token_ids']
            assert work(r)==work(by_prompt[r['prompt_id']])
    write(folder/'independent_audit.json',dict(passed=True,slots=slots,raw_requests=len(rows),measured=180,
        unique_prompt_policy_repeat_cells=180,one_cache_allocation=True,checkpoint_matches=dict(checkpoint_matches),
        live_belady_correctness_prompts=10,output_and_speculation_equivalent=True,
        source_requests_sha256=sha(folder/'requests.jsonl'),source_manifest_sha256=sha(root/'manifest.json')))
    print(f'{slots}-slot saved-evidence audit passed: 180 unique measured cells, 10 live Belady audits')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('--slots',type=int,choices=(8,64),required=True);a=p.parse_args();audit(a.root,a.slots)
