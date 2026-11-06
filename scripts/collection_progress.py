"""Read-only progress for the fixed-budget overnight collection; no model imports."""
from datetime import datetime,timedelta,timezone
import json
from pathlib import Path
from overnight_collection import CONTROL,RUN,BUDGET,checkpoint,request_times
now=datetime.now(timezone.utc)
plan=json.loads((CONTROL/'queue_plan.json').read_text()) if (CONTROL/'queue_plan.json').exists() else {}
times=request_times();mean=sum(times)/len(times) if times else None
completed=len(checkpoint());remaining=max(0,plan.get('target_total_new_requests',0)-completed)
print(json.dumps(dict(now=now.isoformat(),completed=completed,target=plan.get('target_total_new_requests'),remaining=remaining,
 seconds_per_request=mean,eta_excluding_startup_and_validation=(now+timedelta(seconds=remaining*mean)).isoformat() if mean else None,
 failed_attempts=len(list((RUN/'attempts').glob('*/*/error.json'))),budget=json.loads(BUDGET.read_text())),indent=2))
