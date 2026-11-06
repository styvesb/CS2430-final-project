#!/usr/bin/env python3
"""Single-collector launcher with persistent attempt bounds and absolute deadline.

Only invokes the lightweight collector. Never trains or constructs a dataset.
"""
import argparse
from datetime import datetime,timezone
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent.parent
CONTROL=ROOT/'experiments/vpr_overnight_20261106'
RUN=CONTROL/'collection'
BUDGET=CONTROL/'budget.json'
WORKLOAD=ROOT/'prompts/workload_v4_overnight.jsonl'
PROVENANCE=ROOT/'prompts/workload_v4_overnight.provenance.json'


def write(path,value):
    tmp=path.with_suffix('.tmp')
    with tmp.open('w') as f:json.dump(value,f,indent=2);f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)


def checkpoint():
    p=RUN/'checkpoint.json'
    return json.loads(p.read_text())['payload']['completed'] if p.exists() else {}


def request_times():
    durations=[]
    for pointer in checkpoint().values():
        result=json.loads((RUN/pointer['path']).with_name('result.json').read_text())
        durations.append(result['elapsed_seconds'])
    return durations


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--smoke',action='store_true');args=parser.parse_args()
    budget=json.loads(BUDGET.read_text())
    stop=datetime.fromisoformat(budget['stop_utc']).timestamp();last=datetime.fromisoformat(budget['last_request_utc']).timestamp()
    lock=(CONTROL/'launcher.lock').open('a')
    try:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if time.time()>=last:raise SystemExit('Expired fixed budget: refusing launch')
        if not args.smoke:
            gate=json.loads((CONTROL/'smoke_passed.json').read_text())
            if gate['validated_requests']!=5:raise SystemExit('Smoke gate not passed')
        env=os.environ.copy();env.update(OPENBLAS_NUM_THREADS='4',OMP_NUM_THREADS='4',VECLIB_MAXIMUM_THREADS='4',VPR_TRACE_EXECUTION='0',PYTHONUNBUFFERED='1')
        # Reject residency/oracle switches rather than silently changing the collection path.
        if any(v not in ('','0') for k,v in env.items() if k.startswith(('VLLM_RESIDENCY_','VLLM_CPU_BACKED_EXPERTS','VLLM_CPU_EXPERT_CACHE_'))):raise SystemExit('Residency environment active')
        state_path=CONTROL/'launcher_state.json'
        state=json.loads(state_path.read_text()) if state_path.exists() else {'process_starts':0}
        total=len(WORKLOAD.read_text().splitlines());done=len(checkpoint());times=request_times()
        rate=sum(times)/len(times) if times else 39.53
        # Include validation/archive overhead conservatively plus model startup reserve.
        queued=min(total,done+max(0,math.floor((last-time.time()-900)/max(45.,rate*1.10))))
        if args.smoke:queued=5
        write(CONTROL/'queue_plan.json',dict(target_total_new_requests=queued,validated_prompts=total,already_complete=done,measured_request_seconds=rate,planned_at=datetime.now(timezone.utc).isoformat(),last_request_utc=budget['last_request_utc'],stop_utc=budget['stop_utc']))
        while len(checkpoint())<queued and state['process_starts']<budget['max_process_starts']:
            if time.time()+900>=last:break
            state['process_starts']+=1;write(state_path,state)
            remaining=queued-len(checkpoint())
            command=[str(ROOT/'.venv/bin/python'),'-u',str(ROOT/'collect_workload.py'),'--workload',str(WORKLOAD),'--provenance',str(PROVENANCE),'--run-dir',str(RUN),'--budget',str(BUDGET),'--limit',str(remaining)]
            if RUN.exists():command.append('--resume')
            log=CONTROL/('smoke.log' if args.smoke else 'collection.log')
            with log.open('a',buffering=1) as stream:
                stream.write('\nLAUNCH '+datetime.now(timezone.utc).isoformat()+' '+repr(command)+'\n')
                process=subprocess.Popen(command,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
                write(CONTROL/'running.json',dict(launcher_pid=os.getpid(),collector_pid=process.pid,log=str(log),stop_utc=budget['stop_utc']))
                try:
                    code=process.wait(timeout=max(1,stop-time.time()))
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid,signal.SIGTERM)
                    try:code=process.wait(timeout=60)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid,signal.SIGKILL);code=process.wait()
                    write(CONTROL/'deadline_stop.json',dict(time_utc=datetime.now(timezone.utc).isoformat(),exit_code=code))
                    break
            if args.smoke:
                if code!=0 or len(checkpoint())!=5:raise SystemExit('Five-request smoke failed; overnight gate remains closed')
                validated=[]
                for pointer in checkpoint().values():
                    completion=json.loads((RUN/pointer['path']).read_text())['payload']
                    if completion['trace_validation']['full_verifications']<1:raise SystemExit('Smoke has no full verification')
                    validated.append(completion['trace_validation'])
                write(CONTROL/'smoke_passed.json',dict(validated_requests=5,trace_validation=validated,request_seconds=request_times(),completed_at=datetime.now(timezone.utc).isoformat(),note='Collector validated (1,2,2048) capture features, three-position routing, candidates and every completion. No dataset built.'))
                return
            if code==0:break  # completion, disk reserve or deadline stop: never relaunch
            if state['process_starts']>=budget['max_process_starts']:break
            time.sleep(10)
        write(CONTROL/'launcher_finished.json',dict(completed=len(checkpoint()),target=queued,process_starts=state['process_starts'],finished_at=datetime.now(timezone.utc).isoformat()))
    finally:
        lock.close()


if __name__=='__main__':main()
