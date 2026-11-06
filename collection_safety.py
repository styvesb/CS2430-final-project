"""CPU-only extension validation and fixed-budget request guards."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import signal
import time

class StopCollection(RuntimeError):pass


def validate_extension(workload, provenance, tokenizer):
    from prompts.validate_workload import load_rows, validate, verify_freeze, sha256, normalize
    root=Path(__file__).resolve().parent
    if provenance is None:raise ValueError('Extended workload requires --provenance')
    provenance=Path(provenance).resolve();freeze=json.loads(provenance.read_text())
    if freeze.get('extension_schema')!=1 or verify_freeze(provenance):raise ValueError('Extension provenance verification failed')
    parent=root/'prompts/workload_v2.jsonl'
    if freeze['parent_workload_sha256']!=sha256(parent):raise ValueError('Parent workload changed')
    expected=freeze['sha256'].get(str(Path(workload).resolve().relative_to(root)))
    if expected!=sha256(workload):raise ValueError('Extension workload hash mismatch')
    rows=load_rows(workload);old=load_rows(parent)
    if not 1<=len(rows)<=1250 or len(rows)!=freeze['count'] or any(r['split']!='train' for r in rows):raise ValueError('Extension must be bounded and training-only')
    if {r['id'] for r in rows}&{r['id'] for r in old}:raise ValueError('Old prompt ID reused')
    if {(r['source'],r['source_id']) for r in rows}&{(r['source'],r['source_id']) for r in old}:raise ValueError('Old source identity reused')
    if {normalize(r['prompt']) for r in rows}&{normalize(r['prompt']) for r in old}:raise ValueError('Old prompt repeated')
    report=validate(rows,tokenizer,check_composition=False)
    if report['errors']:raise ValueError(report['errors'])
    # Every record must point to one of the hashed local source snapshots.
    for r in rows:
        p=r['provenance']
        if freeze['sha256'].get(p['input_file'])!=p['input_sha256']:raise ValueError('Unsealed source snapshot')
    return rows,freeze,report


class BudgetGuard:
    def __init__(self,path,directory):
        self.path=Path(path);self.data=json.loads(self.path.read_text());self.directory=Path(directory)
        self.last_request=datetime.fromisoformat(self.data['last_request_utc']).timestamp()
        self.stop=datetime.fromisoformat(self.data['stop_utc']).timestamp()
        self.signal_received=False;self.last_disk=0
        if not self.last_request<self.stop<datetime.fromisoformat(self.data['budget_end_utc']).timestamp():raise ValueError('Invalid budget deadlines')
    def install_signals(self):
        def stop(signum,frame):self.signal_received=True
        signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    def check(self, *, in_request=False, minimum_seconds=0):
        now=time.time()
        if self.signal_received or now>=self.stop or (not in_request and now+minimum_seconds>=self.last_request):
            raise StopCollection('Fixed wall-clock deadline reached; no further request submitted')
        if now-self.last_disk>2:
            self.last_disk=now
            root=self.directory
            while not root.exists():root=root.parent
            if shutil.disk_usage(root).free<self.data['min_free_gib']*1024**3:raise StopCollection('Free disk below safety reserve')
