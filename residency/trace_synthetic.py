"""CPU-only 48-layer illustrative fixture. These are NOT model/GPU results."""
import argparse
from pathlib import Path
import numpy as np
from . import execution_trace as xt
from .transfer_lifecycle import TransferLifecycle, Attribution, ManualEvent
from .trace_report import finalize


def generate(directory):
    directory=Path(directory); directory.mkdir(parents=True,exist_ok=False)
    sink=xt.configure(directory,'synthetic',max_events=100000,max_bytes=256*1024**2,record_text=True)
    xt.select('synthetic')
    xt.emit('run.metadata',__name__,payload={'synthetic':True,'warning':'CPU fixture; not measured GPU/model results',
        'cache_slots':64,'gamma':2,'target':'synthetic Qwen-shaped routing','draft':'synthetic',
        'prompt':'Synthetic public debug prompt','seed':2430,'max_new_tokens':5})
    xt.emit('request.submitted',__name__)
    life=TransferLifecycle(64); xt.transition(life,'initial')
    identity=dict(worker='fixture',generation=1,sequence=1,request_id='synthetic',tokens=[10,11],target_start=1,positions=[2,3])
    handles={}; next_slot=0
    def load(layer,expert,origin,late=False):
        nonlocal next_slot
        if len(life.resident)==64:
            victim=next(h for key,h in life.resident.items() if key!=(0,0)); life.evict(victim)
        h=life.reserve((layer,expert),origin,Attribution('synthetic',0,1)); ev=ManualEvent()
        life.submit(h,ev); handles[(layer,expert)]=(h,ev)
        xt.emit('transfer.enqueue',__name__,layer_id=layer,expert_id=expert,cache_slot_id=h.slot,
            transfer_id=f'load{h.load_id}',payload={'reason':origin,'bytes':9437184,'source':'synthetic pinned_cpu','destination':'synthetic slot'})
        if not late: ev.complete(); life.poll()
        return h,ev
    scores=np.tile(np.arange(128,dtype=np.float32)[::-1],(48,1))
    xt.begin_pass('synthetic',[9],[1],prefill=True)
    xt.emit('draft.proposed',__name__,payload={'token_ids':[90,91], 'prefill':True, 'excluded_from_ridge':True})
    xt.begin_pass('synthetic',[9],[1])  # ordinary decode bootstrap after excluded prefill proposal
    for passnum in range(2):
        identity['sequence']=passnum+1
        identity['tokens']=[10+passnum*2,11+passnum*2]
        proposal=xt.proposal_key(identity)
        xt._sink.context['proposal_id']=proposal
        with xt.scope('draft.generation',__name__):
            xt.emit('draft.proposed',__name__,payload={'token_ids':identity['tokens'],'prefill':False})
        xt.emit('proposal.publish',__name__,proposal_id=proposal,payload={'identity':dict(identity)})
        with xt.scope('ridge.preprocess',__name__): pass
        with xt.scope('ridge.project',__name__): pass
        xt.emit('prediction.publish',__name__,proposal_id=proposal,payload={'rankings':xt.rankings(scores)})
        xt.begin_pass('synthetic',[9,*identity['tokens']],[1,2,3],proposal=identity)
        xt.emit('prediction.consume',__name__,proposal_id=proposal)
        for layer in range(48):
            actual=list(range(8)) if layer%2==0 else list(range(4,12))
            xt.emit('moe.layer.start',__name__,layer_id=layer)
            xt.transition(life,'moe.entry')
            for expert in range(8):
                xt.emit('prefetch.candidate',__name__,layer_id=layer,expert_id=expert,payload={'score':float(scores[layer,expert])})
                if (layer,expert) not in life.resident: load(layer,expert,'speculative',late=expert==0 and layer==0)
                else: xt.emit('prefetch.skipped',__name__,layer_id=layer,expert_id=expert,payload={'reason':'resident'})
            xt.routing(layer,[actual,actual,list(reversed(actual))])
            for expert in actual:
                key=(layer,expert); h=life.resident.get(key)
                state=life.state(h).value if h else 'ABSENT'
                xt.emit('cache.demand',__name__,layer_id=layer,expert_id=expert,
                        payload={'hit':h is not None,'state':state})
                if h is None: h,ev=load(layer,expert,'mandatory')
                else: _,ev=handles[key]
                with xt.scope('demand.acquire',__name__,layer_id=layer):
                    reader=life.acquire(h,establish_dependency=lambda event:xt.emit('transfer.wait_dependency',__name__,layer_id=layer,expert_id=expert,transfer_id=f'load{h.load_id}',payload={'synthetic':True}))
                if not ev.done: ev.complete(); life.poll()
                done=ManualEvent(); done.complete(); life.release(h,reader,done); life.poll()
            with xt.scope('expert.execute',__name__,layer_id=layer): pass
            xt.emit('moe.layer.end',__name__,layer_id=layer)
        accepted=0 if passnum==0 else 2; sampled=identity['tokens'][:accepted]+[20+passnum]
        xt.emit('tokens.decision',__name__,payload={'proposals':identity['tokens'],'accepted_prefix':identity['tokens'][:accepted],
            'accepted_length':accepted,'first_rejected_position':accepted if accepted<2 else None,'discarded_suffix':identity['tokens'][accepted+1:] if accepted<2 else [],
            'replacement':20 if accepted<2 else None,'bonus':21 if accepted==2 else None,'sampled_tokens':sampled})
        xt.emit('tokens.emitted',__name__,payload={'token_ids':sampled,'stopped':passnum==1})
    unused=dict(identity,sequence=3,tokens=[14,15])
    proposal=xt.proposal_key(unused)
    xt._sink.context['proposal_id']=proposal
    xt.emit('proposal.publish',__name__,proposal_id=proposal,payload={'identity':unused})
    xt.emit('prediction.publish',__name__,proposal_id=proposal,payload={'rankings':xt.rankings(scores)})
    xt.emit('prediction.unused',__name__,proposal_id=proposal)
    xt.transition(life,'final')
    xt.emit('request.completed',__name__,payload={'token_ids':[20,12,13,21],'text':'synthetic tokens'})
    xt.flush()
    return finalize(directory,lambda token:f'fixture-token-{token}')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',type=Path,required=True)
    events,issues=generate(p.parse_args().output_dir)
    print(f'{len(events)} events; findings: {issues}')
