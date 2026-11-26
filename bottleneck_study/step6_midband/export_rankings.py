"""Export, for the validation and test splits, each head's ranked top-32 experts per layer and pass
(using the runtime's own artifact classes and tie rule: score descending, expert ID ascending),
together with the recorded routing. Small file for offline policy simulation. CPU only.
usage: script OUT.npz"""
import sys, json, hashlib
import numpy as np
from residency.artifact import RidgeArtifact, MLPArtifact
from residency.system_benchmark import HEADS
TOP = 32
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
with np.load('experiments/vpr_merged_20261106_v1/eagle3_expert_demand_v3.npz', allow_pickle=False) as d:
    splits = d['splits']; keep = np.flatnonzero((splits == 'validation') | (splits == 'test'))
    X = d['X'][keep]; routing = d['routing'][keep]; Y = d['Y'][keep]
    meta = {k: d[k][keep] for k in ('prompt_ids', 'splits', 'request_ids', 'pass_indices', 'target_positions', 'categories')}
out = dict(routing=routing, Y=Y, **meta)
for name, path in HEADS.items():
    head = (MLPArtifact if name == 'new_mlp' else RidgeArtifact)(path)
    ranks = np.empty((len(keep), 48, TOP), dtype=np.uint8)
    for i in range(len(keep)):
        scores = head.predict(X[i])
        ranks[i] = np.argsort(-scores, axis=1, kind='stable')[:, :TOP]
    out['rank_' + name] = ranks
    out['sha_' + name] = sha(path)
    print(name, 'done', flush=True)
np.savez_compressed(sys.argv[1], **out)
print('passes', len(keep), {s: int((meta['splits'] == s).sum()) for s in ('validation', 'test')})
