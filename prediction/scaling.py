"""Reproducible CPU-only Ridge/MLP request-scaling study; no model/runtime imports.

Ridge: train-only StandardScaler, float32 inputs/targets, fit_intercept=True,
unnormalized SSE + alpha ||W||^2. Reuse centered sufficient statistics and an
eigendecomposition across alphas; verify against sklearn's Cholesky solver.
"""
import argparse
import csv
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time

import numpy as np
from scipy import linalg
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from dataset_utils import load_dataset, save_npz

SEED = 2430
SIZES = (350, 500, 1000, 1463)
COARSE = (1., 10., 100., 1000., 10000., 100000., 1000000.)
MLP_CONFIG = dict(hidden=256, activation='ReLU', loss='unweighted BCEWithLogitsLoss, mean over all layer/expert outputs',
                  optimizer='AdamW', learning_rate=.001, weight_decay=.0001, batch_size=256,
                  max_epochs=40, patience=6, seed=SEED,
                  early_stopping='validation Recall@8, then occurrence coverage@8; earliest epoch on exact tie')


def write(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    os.replace(temporary, path)


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(2**20), b''): h.update(b)
    return h.hexdigest()


def peak_rss_bytes():
    # Linux getrusage.ru_maxrss can retain the parent's pre-exec high-water
    # mark. VmHWM belongs to this executable's address space after exec.
    for line in Path('/proc/self/status').read_text().splitlines():
        if line.startswith('VmHWM:'):
            return int(line.split()[1])*1024
    raise RuntimeError('Linux post-exec VmHWM unavailable')


def topk(scores, k):
    """Scores descending, expert ID ascending on ties, shared by both heads."""
    if not np.isfinite(scores).all(): raise ValueError('Nonfinite predictions')
    return np.argsort(-scores, axis=-1, kind='stable')[..., :k]


def occurrence_counts(routing):
    n = len(routing)
    counts = np.zeros((n, 48, 128), np.uint8)
    first = np.full(counts.shape, 3, np.uint8)
    for p in range(3):
        ids = routing[:, p].astype(np.intp)
        # Eight unique experts per token are required by the existing oracle.
        if (np.diff(np.sort(ids, axis=-1), axis=-1) == 0).any():
            raise ValueError('Duplicate top-8 routed experts within one token')
        values = np.take_along_axis(counts, ids, axis=2)
        np.put_along_axis(counts, ids, values + 1, axis=2)
        old = np.take_along_axis(first, ids, axis=2)
        np.put_along_axis(first, ids, np.minimum(old, p), axis=2)
    return counts, first


class Metrics:
    def __init__(self):
        self.h8 = np.zeros(48, np.int64); self.h16 = self.h8.copy()
        self.needed = self.h8.copy(); self.occ = self.h8.copy(); self.total = self.h8.copy()
        self.oracle = self.h8.copy()

    def add(self, scores, labels, routing):
        counts, first = occurrence_counts(routing)
        if not np.array_equal(counts > 0, labels.astype(bool)):
            raise ValueError('Union labels/routing mismatch')
        order = topk(scores, 16)
        for k, target in [(8, self.h8), (16, self.h16)]:
            target += np.take_along_axis(labels, order[..., :k], axis=2).sum(axis=(0, 2), dtype=np.int64)
        self.needed += labels.sum(axis=(0, 2), dtype=np.int64)
        self.occ += np.take_along_axis(counts, order[..., :8], axis=2).sum(axis=(0, 2), dtype=np.int64)
        self.total += counts.sum(axis=(0, 2), dtype=np.int64)
        experts = np.broadcast_to(np.arange(128), counts.shape)
        oracle_ids = np.lexsort((experts, first, -counts.astype(np.int16)), axis=-1)[..., :8]
        self.oracle += np.take_along_axis(counts, oracle_ids, axis=2).sum(axis=(0, 2), dtype=np.int64)

    def result(self):
        def group(indices):
            return dict(recall8=float(self.h8[indices].sum()/self.needed[indices].sum()),
                        recall16=float(self.h16[indices].sum()/self.needed[indices].sum()),
                        occurrence8=float(self.occ[indices].sum()/self.total[indices].sum()),
                        oracle_occurrence8=float(self.oracle[indices].sum()/self.total[indices].sum()))
        result = group(slice(None))
        result['layers'] = [group([i]) for i in range(48)]
        result['quartiles'] = [group(slice(i, i+12)) for i in range(0, 48, 12)]
        result['counts'] = {k: getattr(self, k).tolist() for k in ['h8','h16','needed','occ','total','oracle']}
        return result


def score_key(result):
    return result['recall8'], result['occurrence8']


def evaluate(predict, x, y, routing, batch=256):
    metrics = Metrics()
    for i in range(0, len(x), batch):
        s = predict(np.asarray(x[i:i+batch])).reshape(-1, 48, 128)
        metrics.add(s, np.asarray(y[i:i+batch]), np.asarray(routing[i:i+batch]))
    return metrics.result()


def ridge_statistics(x, y):
    # Match sklearn float32 centering; accumulate batch GEMMs in float64.
    xmean = np.asarray(x).mean(axis=0, dtype=np.float32)
    ymean = np.asarray(y).reshape(len(y), -1).mean(axis=0, dtype=np.float32)
    gram = np.zeros((x.shape[1], x.shape[1]), np.float64)
    cross = np.zeros((x.shape[1], ymean.size), np.float64)
    for i in range(0, len(x), 2048):
        xb = np.asarray(x[i:i+2048]) - xmean
        yb = np.asarray(y[i:i+2048], np.float32).reshape(len(xb), -1) - ymean
        # Double-precision accumulation avoids corrupting weak eigenvalues at
        # the smallest searched alphas; stored features/centering stay float32.
        xd, yd = xb.astype(np.float64), yb.astype(np.float64)
        gram += xd.T @ xd; cross += xd.T @ yd
    return gram, cross, xmean, ymean


class RidgePath:
    def __init__(self, gram, cross, xmean, ymean, validation):
        self.values, self.vectors = linalg.eigh(gram, check_finite=False)
        if self.values.min() < -max(self.values.max(), 1)*1e-5:
            raise ValueError('Gram is unexpectedly indefinite')
        self.values = np.maximum(self.values, 0)
        self.cross = self.vectors.T @ cross
        self.validation = (validation.astype(np.float64) - xmean) @ self.vectors
        self.xmean, self.ymean = xmean, ymean

    def scores(self, alpha):
        return ((self.validation / (self.values + alpha)) @ self.cross + self.ymean).astype(np.float32)

    def coefficients(self, alpha):
        coef = (self.vectors @ (self.cross / (self.values[:, None] + alpha))).T.astype(np.float32)
        intercept = (self.ymean - self.xmean @ coef.T).astype(np.float32)
        return coef, intercept


def alpha_search(evaluate_alpha):
    tested = {}
    def test(alpha):
        alpha = float(alpha)
        if alpha not in tested: tested[alpha] = evaluate_alpha(alpha)
    for alpha in COARSE: test(alpha)
    coarse = list(COARSE)
    # Deterministic tertiary tie: smaller alpha, after both requested metrics.
    best = lambda: max(tested, key=lambda a: (*score_key(tested[a]), -a))
    boundary = best()
    if boundary == coarse[0]: coarse.insert(0, coarse[0]/10); test(coarse[0])
    elif boundary == coarse[-1]: coarse.append(coarse[-1]*10); test(coarse[-1])
    center = max(coarse, key=lambda a: (*score_key(tested[a]), -a))
    index = coarse.index(center)
    lo = coarse[max(0, index-1)]; hi = coarse[min(len(coarse)-1, index+1)]
    for alpha in np.geomspace(lo, hi, 5): test(alpha)
    return best(), tested


def preprocess(raw, scaler):
    x = np.asarray(raw).astype(np.float32).reshape(-1, 4096)
    return scaler.transform(x)


def predictor_from_checkpoint(path):
    with np.load(path, allow_pickle=False) as data:
        d = {k:data[k] for k in data.files}
    if 'coef' in d:
        fn = lambda x: x @ d['coef'].T + d['intercept']
    else:
        fn = lambda x: np.maximum(x @ d['w1'].T + d['b1'], 0) @ d['w2'].T + d['b2']
    scaler = StandardScaler(); scaler.mean_ = d['mean']; scaler.scale_ = d['scale']
    scaler.var_ = d['var']; scaler.n_features_in_ = 4096
    return fn, scaler


def latency(path, raw, repeats=300):
    fn, scaler = predictor_from_checkpoint(path)
    times = {k:[] for k in ['preprocessing','prediction','ranking8']}
    for i in range(repeats + 30):
        row = raw[(i*37) % len(raw)]
        t = time.perf_counter_ns(); x = preprocess(row, scaler); a = time.perf_counter_ns()
        scores = fn(x).reshape(48,128); b = time.perf_counter_ns()
        topk(scores,8); c = time.perf_counter_ns()
        if i >= 30:
            for key, value in zip(times, [a-t,b-a,c-b]): times[key].append(value/1000)
    return {k:dict(median_us=float(np.median(v)),p95_us=float(np.percentile(v,95)),
                   mean_us=float(np.mean(v)), repeats=repeats) for k,v in times.items()}


def subset_ids(original, train_ids, seed=SEED):
    original = sorted(original)
    additions = np.random.default_rng(seed).permutation(sorted(set(train_ids)-set(original))).tolist()
    return {n: original+additions[:n-len(original)] for n in SIZES}


def prepare(output, dataset):
    data = load_dataset(dataset)
    ids = data['prompt_ids']; splits = data['splits']
    if len(ids) != 114172: raise ValueError('Unexpected pass count')
    requests = {s:sorted(set(ids[splits==s])) for s in ['train','validation','test']}
    if [len(requests[s]) for s in ['train','validation','test']] != [1463,75,75]: raise ValueError('Split mismatch')
    # Population identities come from the saved NPZ's versioned workload,
    # rather than a second dataset or raw collection artifacts.
    workload_rows=[json.loads(line) for line in str(data['workload_rows_json']).splitlines()]
    original = [r['id'] for r in workload_rows[:500] if r['split']=='train']
    if len(original)!=350: raise ValueError('Original training population mismatch')
    subsets = subset_ids(original, requests['train'])
    cache = output/'data'; cache.mkdir()
    for k in ['X','Y','routing']:
        np.save(cache/(k+'.npy'), data[k], allow_pickle=False)
    for split in ['validation','test']:
        np.save(cache/(split+'_indices.npy'), np.flatnonzero(splits==split))
    write(output/'subsets.json', dict(seed=SEED, requests=requests, subsets=subsets))
    config = dict(dataset=str(dataset.resolve()),dataset_sha256=sha(dataset),
                  workload_sha256=str(data['workload_sha256']), seed=SEED, threads=4, sizes=SIZES,
                  ridge=dict(alpha_reference=10000, coarse_alphas=COARSE,
                             objective='unnormalized sum squared error + alpha*L2; unpenalized intercept',
                             solver='cached sufficient statistics/eigendecomposition; checked against sklearn Cholesky'),
                  preprocessing='float16 stored -> float32 flattened draft-step,hidden-dimension; train-only StandardScaler',
                  mlp=MLP_CONFIG, ranking='descending score, ascending expert ID on ties',
                  oracle='occurrence frequency descending, first token position ascending, expert ID ascending',
                  selection='for each head choose validation Recall@8, then occurrence8, then smaller request count',
                  test_policy='two selected checkpoints evaluated once only after selection.json is frozen',
                  versions=dict(python=platform.python_version(),numpy=np.__version__),
                  source_sha256=sha(__file__))
    config['versions'].update({k:importlib.metadata.version(k) for k in ['scipy','scikit-learn','torch']})
    config['cpu_platform']=platform.platform()
    config['started_unix']=time.time()
    write(output/'configuration.json', config)
    (output/'scaling_executed.py').write_bytes(Path(__file__).read_bytes())
    for size in SIZES:
        start = time.perf_counter(); directory=output/str(size); directory.mkdir()
        selected = set(subsets[size]); indices = np.flatnonzero(np.isin(ids,list(selected)))
        if set(ids[indices]) != selected or not (splits[indices]=='train').all(): raise ValueError('Subset leakage')
        if size==350 and len(indices)!=25297: raise ValueError('Original training pass count mismatch')
        np.save(directory/'train_indices.npy', indices)
        x = np.lib.format.open_memmap(directory/'xtrain.npy',mode='w+',dtype=np.float32,shape=(len(indices),4096))
        for i in range(0,len(indices),2048): x[i:i+2048] = data['X'][indices[i:i+2048]].reshape(-1,4096)
        scaler=StandardScaler().fit(x)
        for i in range(0,len(x),2048): x[i:i+2048] = scaler.transform(x[i:i+2048])
        x.flush()
        val = np.flatnonzero(splits=='validation')
        np.save(directory/'xvalidation.npy',preprocess(data['X'][val],scaler))
        save_npz(directory/'scaler.npz',mean=scaler.mean_,scale=scaler.scale_,var=scaler.var_)
        write(directory/'subset.json',dict(requests=size,passes=len(indices),prompt_ids=subsets[size],
                                         preparation_seconds=time.perf_counter()-start))
        print(f'Prepared {size} requests / {len(indices)} training passes',flush=True)
    del data; gc.collect()


def training_data(output,size):
    directory=output/str(size); cache=output/'data'
    x=np.load(directory/'xtrain.npy',mmap_mode='r'); xv=np.load(directory/'xvalidation.npy',mmap_mode='r')
    idx=np.load(directory/'train_indices.npy'); val=np.load(cache/'validation_indices.npy')
    labels=np.load(cache/'Y.npy',mmap_mode='r'); routing=np.load(cache/'routing.npy',mmap_mode='r')
    # Labels are small integer arrays; no float32 full target copy outside the
    # original baseline reproduction. Test labels are not indexed here.
    y=labels[idx]; yv=labels[val]; rv=routing[val]
    with np.load(directory/'scaler.npz') as d: scaler={k:d[k] for k in d.files}
    return directory,x,y,xv,yv,rv,scaler


def train_ridge(output,size):
    directory,x,y,xv,yv,rv,scaler=training_data(output,size)
    started=time.perf_counter()
    reproduction=None
    if size==350:
        t=time.perf_counter(); model=Ridge(alpha=10000,solver='cholesky')
        model.fit(x,np.asarray(y,np.float32).reshape(len(y),-1))
        reproduction=evaluate(model.predict,xv,yv,rv)
        reproduction['fit_seconds']=time.perf_counter()-t
        reproduction['reproduced']=abs(reproduction['recall8']-.4269)<=.0001 and abs(reproduction['occurrence8']-.5134)<=.0001
        write(directory/'baseline_reproduction.json',reproduction)
        if not reproduction['reproduced']: raise ValueError('Historical Ridge baseline did not reproduce; stop before scaling interpretation')
        baseline_scores=model.predict(xv[:64]); del model;gc.collect()
        print('Original sklearn Cholesky baseline reproduced',flush=True)
    t=time.perf_counter(); gram,cross,xmean,ymean=ridge_statistics(x,y)
    path=RidgePath(gram,cross,xmean,ymean,xv)
    stats_seconds=time.perf_counter()-t
    if size==350:
        np.testing.assert_allclose(path.scores(10000)[:64],baseline_scores,rtol=5e-4,atol=5e-5)
    def candidate(alpha):
        t=time.perf_counter(); scores=path.scores(alpha).reshape(-1,48,128)
        metric=Metrics()
        for i in range(0,len(scores),256): metric.add(scores[i:i+256],yv[i:i+256],rv[i:i+256])
        r=metric.result();r['seconds']=time.perf_counter()-t
        print(f'Ridge n={size} alpha={alpha:g} val R8={r["recall8"]:.6f} coverage={r["occurrence8"]:.6f}',flush=True)
        return r
    best,tested=alpha_search(candidate)
    for label,alpha in [('best',best),('reference',10000.)]:
        coef,intercept=path.coefficients(alpha)
        save_npz(directory/f'ridge_{label}.npz',coef=coef,intercept=intercept,**scaler,
                 metadata_json=np.asarray(json.dumps(dict(schema_version=1,alpha=alpha,seed=SEED,
                     feature_order='draft_step,hidden_dimension',output_order='layer,expert',
                     preprocessing='float16,float32,standard_scaler'))))
        # Re-evaluate persisted float32 coefficients, not an alternate path's
        # scores, to bind the selected checkpoint to reported quality.
        fn,_=predictor_from_checkpoint(directory/f'ridge_{label}.npz')
        persisted=evaluate(fn,xv,yv,rv)
        if abs(persisted['recall8']-tested[alpha]['recall8'])>1e-5: raise ValueError('Checkpoint/path ranking differs materially')
        tested[alpha]['checkpoint_metrics']=persisted
    result=dict(head='ridge',requests=size,passes=len(x),best_alpha=best,validation=tested[best]['checkpoint_metrics'],
                reference_alpha=10000.,reference_validation=tested[10000.]['checkpoint_metrics'],
                tested_alphas=[dict(alpha=a,**tested[a]) for a in sorted(tested)],
                statistics_eigendecomposition_seconds=stats_seconds,
                tuning_seconds=time.perf_counter()-started,training_seconds=time.perf_counter()-started,
                baseline_reproduction=reproduction)
    result['peak_rss_bytes']=peak_rss_bytes()
    result['memory_measurement']='Linux /proc/self/status VmHWM; post-exec process peak'
    result['latency']=latency(directory/'ridge_best.npz',np.load(output/'data/X.npy',mmap_mode='r')[np.load(output/'data/validation_indices.npy')])
    write(directory/'ridge_results.json',result)


def train_mlp(output,size):
    import torch
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    torch.manual_seed(SEED); torch.use_deterministic_algorithms(True)
    directory,x,y,xv,yv,rv,scaler=training_data(output,size)
    model=torch.nn.Sequential(torch.nn.Linear(4096,256),torch.nn.ReLU(),torch.nn.Linear(256,6144)).cpu()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    lossfn=torch.nn.BCEWithLogitsLoss()
    best=None; best_state=None; stale=0; history=[]; started=time.perf_counter()
    for epoch in range(1,MLP_CONFIG['max_epochs']+1):
        t=time.perf_counter();model.train();total=0.;order=torch.randperm(len(x)).numpy()
        for i in range(0,len(x),256):
            ids=order[i:i+256]
            xb=torch.from_numpy(np.array(x[ids],copy=True));yb=torch.from_numpy(y[ids].astype(np.float32).reshape(len(ids),-1))
            optimizer.zero_grad(set_to_none=True); logits=model(xb);loss=lossfn(logits,yb)
            if not torch.isfinite(loss): raise ValueError('Nonfinite MLP loss')
            loss.backward();optimizer.step();total+=float(loss.detach())*len(ids)
        model.eval(); metric=Metrics();val_loss=0.
        with torch.inference_mode():
            for i in range(0,len(xv),256):
                logits=model(torch.from_numpy(np.array(xv[i:i+256],copy=True)))
                target=torch.from_numpy(yv[i:i+256].astype(np.float32).reshape(len(logits),-1))
                val_loss+=float(lossfn(logits,target))*len(logits)
                metric.add(logits.numpy().reshape(-1,48,128),yv[i:i+256],rv[i:i+256])
        result=metric.result()
        row=dict(epoch=epoch,train_loss=total/len(x),validation_loss=val_loss/len(xv),
                 **{k:result[k] for k in ['recall8','recall16','occurrence8']},seconds=time.perf_counter()-t)
        history.append(row);write(directory/'mlp_history.json',history)
        print(f'MLP n={size} epoch={epoch} trainBCE={row["train_loss"]:.5f} valBCE={row["validation_loss"]:.5f} R8={row["recall8"]:.6f}',flush=True)
        if best is None or score_key(result)>score_key(best):
            best=result;best_epoch=epoch;stale=0
            best_state={k:v.detach().clone() for k,v in model.state_dict().items()}
            arrays={key:best_state[name].numpy() for key,name in [('w1','0.weight'),('b1','0.bias'),('w2','2.weight'),('b2','2.bias')]}
            # This private worker alone writes its best checkpoint atomically.
            temporary=directory/'mlp_best.next.npz'
            if temporary.exists(): raise FileExistsError(temporary)
            save_npz(temporary,**arrays,**scaler,configuration_json=np.asarray(json.dumps(MLP_CONFIG)))
            os.replace(temporary,directory/'mlp_best.npz')
        else: stale+=1
        if stale>=MLP_CONFIG['patience']: break
    model.load_state_dict(best_state);model.eval()
    fn,_=predictor_from_checkpoint(directory/'mlp_best.npz')
    with torch.inference_mode(): reference=model(torch.from_numpy(np.array(xv[:64],copy=True))).numpy()
    np.testing.assert_allclose(fn(xv[:64]),reference,rtol=1e-4,atol=2e-5)
    persisted=evaluate(fn,xv,yv,rv)
    if abs(persisted['recall8']-best['recall8'])>1e-5: raise ValueError('Torch/NumPy checkpoint ranking differs')
    result=dict(head='mlp',requests=size,passes=len(x),validation=persisted,best_epoch=best_epoch,
                epochs=len(history),training_seconds=time.perf_counter()-started,configuration=MLP_CONFIG,
                peak_rss_bytes=peak_rss_bytes(),memory_measurement='Linux /proc/self/status VmHWM; post-exec process peak')
    result['latency']=latency(directory/'mlp_best.npz',np.load(output/'data/X.npy',mmap_mode='r')[np.load(output/'data/validation_indices.npy')])
    write(directory/'mlp_results.json',result)


def finish(output):
    results=[json.loads((output/str(n)/f'{head}_results.json').read_text()) for n in SIZES for head in ['ridge','mlp']]
    selection={}
    for head in ['ridge','mlp']:
        winner=max([r for r in results if r['head']==head],key=lambda r:(*score_key(r['validation']),-r['requests']))
        checkpoint=output/str(winner['requests'])/f'{head}_best.npz'
        selection[head]=dict(requests=winner['requests'],checkpoint=str(checkpoint),sha256=sha(checkpoint),
                             validation=winner['validation'],alpha=winner.get('best_alpha'),epoch=winner.get('best_epoch'))
    freeze=dict(selection=selection,criteria=json.loads((output/'configuration.json').read_text())['selection'],
                test_not_evaluated=True,created_unix=time.time())
    # This file is exclusively created before test labels/features are indexed.
    with (output/'selection.json').open('x') as f: json.dump(freeze,f,indent=2)
    freeze_hash=sha(output/'selection.json')
    idx=np.load(output/'data/test_indices.npy'); raw=np.load(output/'data/X.npy',mmap_mode='r')
    labels=np.load(output/'data/Y.npy',mmap_mode='r')[idx]; routes=np.load(output/'data/routing.npy',mmap_mode='r')[idx]
    test={}
    for head,s in selection.items():
        if sha(s['checkpoint'])!=s['sha256']: raise ValueError('Frozen checkpoint changed')
        fn,scaler=predictor_from_checkpoint(s['checkpoint'])
        features=preprocess(raw[idx],scaler)
        test[head]=dict(requests=s['requests'],metrics=evaluate(fn,features,labels,routes),selection_sha256=freeze_hash)
    write(output/'test_results.json',test)
    csv_rows=[]
    for r in results:
        row={k:r[k] for k in ['head','requests','passes','training_seconds','peak_rss_bytes']}
        row.update({k:r['validation'][k] for k in ['recall8','recall16','occurrence8','oracle_occurrence8']})
        row.update(best_alpha=r.get('best_alpha',''),best_epoch=r.get('best_epoch',''),epochs=r.get('epochs',''),
                   tuning_seconds=r.get('tuning_seconds',''),
                   **{f'{k}_median_us':v['median_us'] for k,v in r['latency'].items()})
        csv_rows.append(row)
    with (output/'comparison.csv').open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(csv_rows[0]));writer.writeheader();writer.writerows(csv_rows)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for ax,metric,title in zip(axes,['recall8','occurrence8'],['Validation unique-demand Recall@8','Validation routed-occurrence coverage@8']):
        for head in ['ridge','mlp']:
            rows=[r for r in results if r['head']==head]
            ax.plot([r['requests'] for r in rows],[100*r['validation'][metric] for r in rows],marker='o',label=head)
        reference=[r for r in results if r['head']=='ridge']
        ax.plot([r['requests'] for r in reference],[100*r['reference_validation'][metric] for r in reference],linestyle='--',label='Ridge alpha=10,000')
        ax.set(xlabel='Training requests',ylabel='Percent',title=title);ax.grid(alpha=.3);ax.legend()
    fig.tight_layout();fig.savefig(output/'scaling.png',dpi=180);plt.close(fig)
    report(output,results,selection,test)
    write(output/'complete.json',dict(completed_unix=time.time(),experiments=8,selected_test_evaluations=2,
                                     selection_sha256=freeze_hash,source_sha256=sha(__file__)))


def report(output,results,selection,test):
    lines=['CPU Ridge/MLP scaling study','',
           'Validation selected every alpha, MLP epoch, and final subset. Test was evaluated only after selection.json was frozen.',
           '', '| Head | Requests | Passes | Alpha/epoch | R@8 | R@16 | Occ@8 | Oracle Occ@8 | Train/tune s | Peak RSS GiB |',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in results:
        m=r['validation'];lines.append(f'| {r["head"]} | {r["requests"]} | {r["passes"]} | {r.get("best_alpha",r.get("best_epoch"))} | {m["recall8"]:.4%} | {m["recall16"]:.4%} | {m["occurrence8"]:.4%} | {m["oracle_occurrence8"]:.4%} | {r["training_seconds"]:.1f} | {r["peak_rss_bytes"]/2**30:.2f} |')
    lines += ['', 'Data-scaling findings:', '']
    for head in ['ridge','mlp']:
        rows=[r for r in results if r['head']==head]
        first,last=rows[0]['validation'],rows[-1]['validation']
        winner=selection[head]
        lines.append(f'- {head}: full-minus-original validation Recall@8 {100*(last["recall8"]-first["recall8"]):+.3f} percentage points; occurrence@8 {100*(last["occurrence8"]-first["occurrence8"]):+.3f} points. Validation-selected size: {winner["requests"]}.')
    winner=max(results,key=lambda r:(*score_key(r['validation']),-r['requests']))
    lines.append(f'- Best validation head/subset: {winner["head"]}, {winner["requests"]} requests. Compare the fixed-alpha reference table below to distinguish additional-data gains from alpha-selection gains.')
    lines+=['','Final test (one selected checkpoint per head):','']
    for head,r in test.items(): lines.append(f'- {head}, {r["requests"]} requests: '+', '.join(f'{k}={v:.4%}' for k,v in r['metrics'].items() if k in ['recall8','recall16','occurrence8','oracle_occurrence8']))
    base=next(r for r in results if r['head']=='ridge' and r['requests']==350)['baseline_reproduction']
    lines+=['',f'Original sklearn Cholesky baseline reproduced: {base["reproduced"]}; Recall@8={base["recall8"]:.4%}, occurrence@8={base["occurrence8"]:.4%}.',
            '', 'Ridge reference alpha=10,000 (validation):','', '| Requests | R@8 | R@16 | Occ@8 | Best alpha | Total tuning s |','|---|---:|---:|---:|---:|---:|']
    for r in results:
        if r['head']=='ridge':
            m=r['reference_validation'];lines.append(f'| {r["requests"]} | {m["recall8"]:.4%} | {m["recall16"]:.4%} | {m["occurrence8"]:.4%} | {r["best_alpha"]:g} | {r["tuning_seconds"]:.1f} |')
    lines+=['', 'Batch-one CPU latency medians (microseconds; four threads):', '',
            '| Head | Requests | Preprocessing | Prediction | Top-8 ranking |',
            '|---|---:|---:|---:|---:|']
    for r in results:
        t=r['latency'];lines.append(f'| {r["head"]} | {r["requests"]} | {t["preprocessing"]["median_us"]:.2f} | {t["prediction"]["median_us"]:.2f} | {t["ranking8"]["median_us"]:.2f} |')
    lines+=['', 'Validation Recall@8 by layer quartile (layers 0–11, 12–23, 24–35, 36–47):', '',
            '| Head | Requests | Q1 | Q2 | Q3 | Q4 |','|---|---:|---:|---:|---:|---:|']
    for r in results:
        lines.append(f'| {r["head"]} | {r["requests"]} | '+' | '.join(f'{q["recall8"]:.3%}' for q in r['validation']['quartiles'])+' |')
    lines+=['', 'See comparison.csv for all eight experiments and separated preprocessing/prediction/ranking latency medians; per-subset *_results.json includes latency distributions, all tested alpha metrics, per-layer and quartile quality, training time, and process peak RSS (Linux post-exec VmHWM converted from KiB; avoids inherited pre-exec ru_maxrss).',
            '', 'Method: deterministic nested request subsets retain all original 350 training requests and add a seed-2430 shuffled prefix of new training requests. Both heads share exactly the same per-subset StandardScaler and pass indices. Validation/test remain the original 75 requests each. Ridge uses unnormalized SSE + alpha L2 and an unpenalized intercept. Cached centered Gram/cross products and eigendecomposition avoid repeated sufficient-statistic construction or redundant fits; numerical equivalence is tested against sklearn Cholesky. MLP: 4096 -> 256 ReLU -> 6144 logits, AdamW(lr=.001, weight_decay=.0001), unweighted binary cross-entropy, batches of 256, at most 40 epochs and patience 6 on validation Recall@8 then occurrence@8. Training shuffle/initialization seed is 2430. MLP BCE treats the targets as independent multi-label events; logits are ranked directly because sigmoid is monotonic.',
            '', 'Tie rules: predicted score descending then expert ID ascending for both heads. Oracle ranks occurrence frequency descending, first token position ascending, then expert ID ascending, matching residency.oracle.ranked_scores. Unique-demand recall divides total selected union-label hits by total union demands, not by pass count. Occurrence coverage divides selected routed occurrences by 24 occurrences per layer/pass. Oracle is a ground-truth upper bound on occurrence coverage, not a deployable predictor.',
            '', 'Limits: one seed and one held-out workload; multiple alpha/epoch/subset selections can overfit validation. New requests are screened public-source training data and differ in composition from the original set; size and composition effects cannot be separated. Existing unresolved source-family and multilingual semantic-leakage risks remain. Passes within a request are correlated; pass micro metrics are not independent samples. MLP uses the same epoch cap rather than identical optimizer-update counts across sizes; report achieved epochs/updates before attributing differences only to data. CPU training includes validation/early stopping or tuning; shared preprocessing is separately recorded in subset.json. Peak RSS is per fresh worker and includes mapped training data, validation, libraries and workspaces; it is not parameter memory. CPU latency uses 4 threads, 30 warmups, 300 batch-one repetitions on validation features; preprocessing, dense prediction and stable top-k are timed separately. It does not measure Qwen/EAGLE execution, expert transfers, or end-to-end inference speedup. The test set is used for two final frozen checkpoints only.',
            '', 'Artifacts: configuration.json, subsets.json, each subset/scaler.npz, ridge_best.npz, ridge_reference.npz, mlp_best.npz, mlp_history.json, ridge_results.json, mlp_results.json, baseline_reproduction.json, selection.json, test_results.json, comparison.csv, scaling.png. Checkpoints are NumPy NPZ arrays with saved preprocessing; no model weights or runtime are loaded. Original input artifacts are read-only.',
            '', 'Reproduce: OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 .venv/bin/python -m prediction.scaling --dataset experiments/vpr_merged_20261106_v1/eagle3_expert_demand_v3.npz --output experiments/vpr_prediction_scaling_reproduced_v1. Use a fresh output directory. Run focused tests first with .venv/bin/python -m unittest discover -s tests -p test_prediction_scaling.py -v.']
    (output/'report.md').write_text('\n'.join(lines)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,default=Path('experiments/vpr_merged_20261106_v1/eagle3_expert_demand_v3.npz'))
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--worker',choices=['ridge','mlp'])
    parser.add_argument('--size',type=int,choices=SIZES)
    parser.add_argument('--prepared-from',type=Path,help='Reuse immutable prepared input caches from a prior run')
    args=parser.parse_args()
    with threadpool_limits(limits=4):
        if args.worker:
            if (args.output/'superseded.json').exists(): raise RuntimeError('Run superseded; do not start another worker')
            {'ridge':train_ridge,'mlp':train_mlp}[args.worker](args.output,args.size);return
        args.output.mkdir(parents=True,exist_ok=False)
        if args.prepared_from:
            prior=args.prepared_from.resolve()
            configuration=json.loads((prior/'configuration.json').read_text())
            if configuration['dataset_sha256']!=sha(args.dataset): raise ValueError('Prepared dataset changed')
            configuration.update(source_sha256=sha(__file__),started_unix=time.time(),prepared_from=str(prior),
                                 memory_measurement='Linux post-exec VmHWM')
            write(args.output/'configuration.json',configuration)
            (args.output/'scaling_executed.py').write_bytes(Path(__file__).read_bytes())
            (args.output/'subsets.json').write_bytes((prior/'subsets.json').read_bytes())
            (args.output/'data').symlink_to(prior/'data',target_is_directory=True)
            for size in SIZES:
                directory=args.output/str(size);directory.mkdir()
                for name in ['train_indices.npy','xtrain.npy','xvalidation.npy','scaler.npz','subset.json']:
                    (directory/name).symlink_to(prior/str(size)/name)
        else:
            prepare(args.output,args.dataset)
        environment={**os.environ,'OPENBLAS_NUM_THREADS':'4','OMP_NUM_THREADS':'4','VECLIB_MAXIMUM_THREADS':'4'}
        for size in SIZES:
            for head in ['ridge','mlp']:
                log=args.output/str(size)/f'{head}.log'
                print(f'Starting {head} / {size}; log={log}',flush=True)
                with log.open('x') as f:
                    subprocess.run([sys.executable,'-u','-m','prediction.scaling','--output',str(args.output),
                                    '--worker',head,'--size',str(size)],env=environment,stdout=f,stderr=subprocess.STDOUT,check=True)
        finish(args.output)
        print(f'Complete: {args.output}/report.md',flush=True)


if __name__=='__main__': main()
