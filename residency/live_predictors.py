"""Saved GPU readouts and causal draft-time callbacks; no native routing changes."""
from collections import Counter
from copy import deepcopy
from time import perf_counter_ns
import hashlib
import json
import numpy as np
import torch
from torch import nn

from prediction.alternatives import make_model


class SavedReadout(nn.Module):
    def __init__(self, artifact):
        super().__init__()
        path = artifact['path']
        if hashlib.sha256(open(path,'rb').read()).hexdigest() != artifact['sha256']:
            raise ValueError('Checkpoint checksum mismatch')
        self.kind = artifact['kind']
        if self.kind in ('ridge','mlp'):
            with np.load(path, allow_pickle=False) as d:
                for key in ('mean','scale','coef','intercept','w1','b1','w2','b2'):
                    if key in d:
                        self.register_buffer(key,torch.tensor(d[key].astype(np.float32)))
        else:
            saved = torch.load(path,weights_only=True,map_location='cpu')
            self.register_buffer('mean',saved['mean'].float())
            self.register_buffer('scale',saved['scale'].float())
            self.model = make_model(saved['config']['kind'])
            self.model.load_state_dict(saved['state'])
        self.cuda().eval()
        if hasattr(self,'model'):
            self.model.bfloat16()
        else:
            for key in ('coef','intercept','w1','b1','w2','b2'):
                if hasattr(self,key):setattr(self,key,getattr(self,key).bfloat16())

    def forward(self,raw):
        # Training traces were stored in float16; preserve that rounding boundary.
        x = raw.half().float()
        if self.kind in ('ridge','mlp'):
            x = ((x.flatten(1)-self.mean)/self.scale).bfloat16()
            if self.kind == 'ridge':
                return nn.functional.linear(x,self.coef,self.intercept).unflatten(-1,(48,128))
            x = nn.functional.linear(x,self.w1,self.b1).relu()
            return nn.functional.linear(x,self.w2,self.b2).unflatten(-1,(48,128))
        x = ((x-self.mean)/self.scale).bfloat16()
        if self.kind == 'union_residual':x=x.flatten(1)
        return self.model(x)


class GraphReadout:
    def __init__(self,artifact,positions):
        self.model = SavedReadout(artifact)
        self.raw = torch.zeros(1,positions,2048,device='cuda',dtype=torch.bfloat16)
        with torch.inference_mode():
            side = torch.cuda.Stream();side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(3):self.model(self.raw)
            torch.cuda.current_stream().wait_stream(side)
            torch.cuda.synchronize()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.output = self.model(self.raw).float()
            self.graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(self.output,self.model(self.raw).float(),atol=0,rtol=0)

    @torch.inference_mode()
    def __call__(self,features):
        self.raw.copy_(features)
        self.graph.replay()
        # Clone: a second position's replay must not overwrite the first result.
        return self.output.clone()


class LiveObserver:
    def __init__(self,policy,readouts,execution):
        self.policy,self.readouts,self.execution=policy,readouts,execution
        self.artifact_load_count=1
        self.artifact_sha256='see frozen manifest'
        self.enabled=self.guided=True
        self.reset()

    def reset(self):
        self.stats=dict(captured_proposals=0,predictions=0,matching_verifications=0,
            feature_copy_ns=0,preprocessing_ns=0,projection_ns=0,capture_enqueue_ns=0,
            early_predictions=0,early_scheduling_ns=0,score_readback_ns=0,
            early1_loads=0,early2_loads=0,p6_extra_loads=0)
        self.rejected={};self.samples=[];self.pending=None;self.active=False
        self.mailbox=self
        self.steps=[];self.scores=None;self.stage=None
        self.gpu_events=[]

    def discard(self,reason=None,request_id=None):
        if request_id is None or (self.pending and self.pending[0]['request_id']==request_id):
            self.pending=None

    def retain(self,identities):
        if self.pending is not None and self.pending[0] not in identities:self.pending=None

    def start_draft(self,batch,unsupported):
        self.active=(self.enabled and not unsupported and batch.num_reqs==1
                     and not bool(batch.is_prefilling_np[0]))
        self.steps=[];self.token_prob=[];self.scores=None
        self.extra_requested=set()

    def _run(self,key,features):
        start=perf_counter_ns()
        a=b=None
        if getattr(self.execution.scheduler,'route_audit',None) is not None:
            a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            a.record()
        result=self.readouts[key](features)
        if b is not None:
            b.record();self.gpu_events.append((a,b,key))
        self.stats['projection_ns']+=perf_counter_ns()-start
        return result

    def _cpu(self,scores):
        start=perf_counter_ns()
        result=scores.float().cpu().numpy().copy()
        self.stats['score_readback_ns']+=perf_counter_ns()-start
        return result

    def _prefetch(self,scores,stage):
        self.stage=stage
        start=perf_counter_ns();before=self.execution.scheduler.metrics['speculative_loads']
        try:self.execution.scheduler.prefetch_before_pass(scores)
        finally:
            self.stage=None
            self.stats['early_scheduling_ns']+=perf_counter_ns()-start
        added=self.execution.scheduler.metrics['speculative_loads']-before
        self.stats[stage+'_loads' if stage!='p6' else 'p6_extra_loads']+=added

    @torch.inference_mode()
    def draft_state(self,position,state):
        if not self.active or self.policy not in ('p1','p2','p2_p6'):return
        if state.shape!=(1,2048) or position!=len(self.steps):
            raise RuntimeError('Unsupported draft callback shape/order')
        self.steps.append(state.detach().clone())
        key='p1' if self.policy=='p1' else 'p2'
        probability=self._run(key,state[:,None]).sigmoid()[0,0]
        self.token_prob.append(probability)
        q=1.-torch.stack([1.-p for p in self.token_prob]).prod(0)
        self.scores=self._cpu(q)
        self.stats['early_predictions']+=1
        self._prefetch(self.scores,'early1' if position==0 else 'early2')
        if self.policy=='p2_p6' and position==1:
            late=self._run('p6',torch.stack(self.steps,1)).sigmoid()[0]
            # Refine candidate one with the state that consumed it. Retain P2's
            # stronger candidate-two head. No extra draft forward is executed.
            q=1.-(1.-late[0])*(1.-self.token_prob[1])
            refined=self._cpu(q)
            audit=getattr(self.execution.scheduler,'route_audit',None)
            if audit is not None:
                previous={(l,int(e)) for l in range(48) for e in np.argsort(-self.scores[l],kind='stable')[:8]}
                following={(l,int(e)) for l in range(48) for e in np.argsort(-refined[l],kind='stable')[:8]}
                audit.refinements.append(dict(extra_requested=sorted(following-previous)))
                self.extra_requested=following-previous
            self.scores=refined
            self._prefetch(self.scores,'p6')

    @torch.inference_mode()
    def publish_gpu(self,identity,steps):
        self.pending=None
        if not self.enabled:return
        self.stats['captured_proposals']+=1
        if self.policy in ('p1','p2','p2_p6'):
            if not self.active or self.scores is None:raise RuntimeError('Missing early scores')
            scores=self.scores
        else:
            features=torch.stack(steps,1)
            scores=self._cpu(self._run(self.policy,features)[0])
        if scores.shape!=(48,128) or not np.isfinite(scores).all():raise ValueError('Invalid live scores')
        self.pending=(deepcopy(identity),scores)
        self.stats['predictions']+=1

    def consume(self,identity):
        pending,self.pending=self.pending,None
        if pending is None or pending[0]!=identity:
            self.rejected['missing_or_mismatched']=self.rejected.get('missing_or_mismatched',0)+1
            return None
        self.stats['matching_verifications']+=1
        return pending[1]

    def diagnostics(self):
        times=Counter()
        for a,b,key in self.gpu_events:
            if not b.query():raise RuntimeError('Predictor event incomplete at drained diagnostics')
            times[key]+=a.elapsed_time(b)*1e6
        return dict(stats=dict(self.stats),rejected=dict(self.rejected),samples=[],
            pending=self.pending is not None,artifact_load_count=1,
            artifact_sha256=self.artifact_sha256,gpu_diagnostic_ns=dict(times))


class CorrectnessAudit:
    def __init__(self):
        self.blocks=[];self.accepted=[];self.loads=[];self.first_use={};self.refinements=[]

    def routes(self,layer,rows):
        self.blocks.append([layer,rows])

    def accept(self,drafts,rejected,sampled):
        # Rejection sampling writes only accepted-prefix + replacement/bonus.
        # Trailing columns retain buffer contents from earlier forwards.
        # Preserve raw storage for auditing, but never compare it as emitted IDs.
        valid=[row[:int(d)-int(r)+1] for row,d,r in zip(sampled,drafts,rejected)]
        self.accepted.append(dict(drafts=[int(x) for x in drafts],rejected=rejected,
                                 sampled=valid,sampled_raw=sampled))

    def snapshot(self):
        payload=json.dumps(self.blocks,separators=(',',':')).encode()
        return dict(native_routes_sha256=hashlib.sha256(payload).hexdigest(),route_blocks=self.blocks,
                    accepted=self.accepted,loads=self.loads,first_use=list(self.first_use.values()),refinements=self.refinements,
                    readiness_instrumentation=getattr(self,'readiness_instrumentation','event_only_v1_invalid'))


def valid_decisions(records):
    return [dict(drafts=r['drafts'],rejected=r['rejected'],
        sampled=[row[:int(d)-int(j)+1] for row,d,j in zip(r['sampled'],r['drafts'],r['rejected'])])
        for r in records]


def copy_ready(slot):
    from .transfer_lifecycle import State
    return slot.state==State.READY or (slot.event is not None and slot.event.query())
