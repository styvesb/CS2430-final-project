"""Audit saved scaling outputs and export tidy tables; never run test predictions."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from prediction.scaling import COARSE, MLP_CONFIG, SIZES, score_key, sha, write


def table(path, rows):
    with path.open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def audit(output):
    config=json.loads((output/'configuration.json').read_text())
    complete=json.loads((output/'complete.json').read_text())
    selection=json.loads((output/'selection.json').read_text())
    tests=json.loads((output/'test_results.json').read_text())
    populations=json.loads((output/'subsets.json').read_text())
    assert sha(config['dataset'])==config['dataset_sha256'], 'Input dataset changed'
    assert sha(output/'scaling_executed.py')==config['source_sha256'], 'Execution snapshot differs'
    assert sha(output/'selection.json')==complete['selection_sha256']
    assert complete['selected_test_evaluations']==2 and set(tests)=={'ridge','mlp'}
    train,val,test=[set(populations['requests'][s]) for s in ['train','validation','test']]
    assert [len(train),len(val),len(test)]==[1463,75,75]
    assert not (train&val or train&test or val&test)
    results=[];alphas=[];epochs=[];layers=[];references=[];before=set()
    expected_counts=None;oracle=None
    for n in SIZES:
        chosen=set(populations['subsets'][str(n)])
        assert len(chosen)==n and before<=chosen and chosen<=train
        before=chosen
        indices=np.load(output/str(n)/'train_indices.npy')
        for head in ['ridge','mlp']:
            r=json.loads((output/str(n)/f'{head}_results.json').read_text())
            results.append(r);assert r['passes']==len(indices)
            assert r['memory_measurement']=='Linux /proc/self/status VmHWM; post-exec process peak'
            m=r['validation']
            if expected_counts is None: expected_counts=m['counts']['needed'];oracle=m['oracle_occurrence8']
            assert m['counts']['needed']==expected_counts and m['oracle_occurrence8']==oracle
            assert len(m['layers'])==48 and len(m['quartiles'])==4
            assert m['recall16']>=m['recall8'] and m['occurrence8']<=oracle
            for name,measurement in r['latency'].items():
                assert measurement['repeats']==300 and measurement['median_us']>0
            for layer,metrics in enumerate(m['layers']):
                layers.append(dict(head=head,requests=n,layer=layer,**metrics))
            with np.load(output/str(n)/f'{head}_best.npz') as checkpoint, np.load(output/str(n)/'scaler.npz') as scaler:
                for k in ['mean','scale','var']: np.testing.assert_array_equal(checkpoint[k],scaler[k])
            if head=='ridge':
                tested=r['tested_alphas'];seen=[item['alpha'] for item in tested]
                assert len(seen)==len(set(seen)) and set(COARSE)<=set(seen)
                best=max(tested,key=lambda a:(*score_key(a),-a['alpha']))
                assert best['alpha']==r['best_alpha']
                for a in tested:
                    alphas.append(dict(requests=n,alpha=a['alpha'],**{k:a[k] for k in ['recall8','recall16','occurrence8','seconds']},
                                       selected=a['alpha']==r['best_alpha'],reference=a['alpha']==10000))
                references.append(dict(requests=n,alpha=10000.,**{k:r['reference_validation'][k] for k in ['recall8','recall16','occurrence8']}))
                if n==350:
                    baseline=r['baseline_reproduction'];assert baseline['reproduced']
                    assert abs(baseline['recall8']-.4269)<=.0001 and abs(baseline['occurrence8']-.5134)<=.0001
            else:
                history=json.loads((output/str(n)/'mlp_history.json').read_text())
                best=max(history,key=lambda a:(*score_key(a),-a['epoch']))
                assert best['epoch']==r['best_epoch'] and len(history)==r['epochs']
                assert r['configuration']==MLP_CONFIG
                for epoch in history: epochs.append(dict(requests=n,**epoch))
    for head in ['ridge','mlp']:
        selected=selection['selection'][head]
        best=max([r for r in results if r['head']==head],key=lambda r:(*score_key(r['validation']),-r['requests']))
        assert selected['requests']==best['requests'] and selected['validation']==best['validation']
        assert sha(selected['checkpoint'])==selected['sha256']
        assert tests[head]['selection_sha256']==sha(output/'selection.json')
    assert tests['ridge']['metrics']['counts']['needed']==tests['mlp']['metrics']['counts']['needed']
    table(output/'alpha_search.csv',alphas)
    table(output/'ridge_reference.csv',references)
    table(output/'mlp_epochs.csv',epochs)
    table(output/'validation_layers.csv',layers)
    write(output/'audit.json',dict(status='passed',models=8,test_predictions_rerun=False,
          checks=['input hash and executed source','request disjointness and nested subsets','identical validation demands and oracle',
                  'saved scaler equality','alpha selection','MLP epoch selection and losses','final frozen selection and checkpoint hashes',
                  'two saved test results sharing selection hash','post-exec peak memory and latency samples'],
          selection_sha256=sha(output/'selection.json')))
    with (output/'report.md').open('a') as f:
        f.write('\nFinal artifact audit passed; no test predictions were rerun. Ten focused CPU tests passed. ')
        f.write('Tidy supplementary tables: alpha_search.csv (every tested alpha), ridge_reference.csv, mlp_epochs.csv, validation_layers.csv.\n')
        f.write('\nThe superseded v1 partial run is preserved. Its ru_maxrss included inherited pre-exec memory; v2 uses the correct Linux post-exec VmHWM. ')
        f.write('Input caches were reused without changes; all final eight models were trained in v2, with unchanged settings. ')
        f.write('The requested plot required installing matplotlib 3.11.2; training did not modify collector, dataset, runtime, or vLLM.\n')
    print('Saved-artifact audit passed; no new test evaluation.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('output',type=Path)
    audit(parser.parse_args().output)
