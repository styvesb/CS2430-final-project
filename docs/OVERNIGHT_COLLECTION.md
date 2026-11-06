# Fixed-budget collection: 2026-11-06

Budget starts 03:59:41 UTC; 15-hour limit ends 18:59:41 UTC. No new request
starts after 18:19:41 UTC. Shutdown enforcement begins at 18:29:41 UTC and
SIGKILL escalation is limited to the owned collector process group after 60 s.
No instance termination or data deletion is configured.

The collector uses .venv's unchanged lightweight capture hooks, Qwen3-30B-A3B,
EAGLE-3 gamma=2, BF16 and the historical 30-GB CPU-offload settings. Execution
tracing is explicitly disabled. Original collection and split artifacts remain
unchanged. No training, prediction evaluation, or merged dataset build occurs.

The new v4 extension has 1175 training-only prompts from hashed local cached
public train splits: Alpaca, GSM8K, MBPP and ARC. v3 preparation and v4 review
files are retained. Public source revisions are not invented. Normalized exact,
source-ID, number-normalized template and conservative word/character cosine
screens cover all original 500 prompts and new duplicates; a subsequent review
excludes recognized shared held-out task families. This reduces overlap risk
but does not establish semantic independence. New coding representation is
limited by the conservative screening. No generated filler is used.

Paths:
- prompts/workload_v4_overnight.jsonl
- prompts/workload_v4_overnight.provenance.json
- experiments/vpr_overnight_20261106/preparation.json and review.json
- experiments/vpr_overnight_20261106/budget.json (immutable fixed deadlines)
- experiments/vpr_overnight_20261106/collection/ (sealed run/completions)
- experiments/vpr_overnight_20261106/smoke.log and smoke_passed.json
- experiments/vpr_overnight_20261106/collection.log and launcher.log

The first five successful requests are retained in the same collection as the
overnight data, never recollected. After a successful smoke gate, the launcher
caps the target using remaining time, measured throughput with 10% margin, a
45-second/request floor and a 15-minute startup allowance. All actual elapsed
preparation/smoke time counts against the same original deadline. The collector
checks time and disk before each request and during engine stepping. It stops
below 10 GiB free space. Completed requests are skipped only after full recovery
validation of sealed completion and trace hashes. A running model is reused
across normal requests. Failure closes that engine; the launcher allows at most
three collector processes in total (smoke plus overnight plus one restart),
and at most two attempts per prompt. A zero exit from deadline/disk stopping
never triggers a new process. The launcher lock prevents concurrent launches;
the run lock protects collection writes.

Monitor from the repository root:

```bash
.venv/bin/python scripts/collection_progress.py
watch -n 60 '.venv/bin/python scripts/collection_progress.py'
tail -f experiments/vpr_overnight_20261106/collection.log
tmux attach -t vpr-overnight-20261106
```

Detach from tmux with Ctrl-b then d. The window remains available after job exit.

To resume only after the current collector has stopped, reuse the same launcher
and budget. It refuses an expired budget or exhausted process-start allowance;
never change budget.json or launcher_state.json to extend this authorization.
If the existing tmux session is still active, inspect it instead of launching a
second session. If the session is gone:

```bash
tmux new-session -d -s vpr-overnight-20261106 \
 'cd /home/ubuntu/cs2430-project && exec .venv/bin/python -u scripts/overnight_collection.py >> experiments/vpr_overnight_20261106/launcher.log 2>&1'
```

Changes to collector/safety code, frozen inputs, environment, source hooks or
models can make resume incompatible. Do not rewrite old provenance to force it.
Only the new collection uses the extended-workload path. Legacy v2 preflight
checks remain strict; original completion validation stays unchanged.

If the tmux pane is retained after exit (`pane_dead=1`), resume in that pane:

```bash
tmux respawn-pane -t vpr-overnight-20261106 \
 'cd /home/ubuntu/cs2430-project && exec .venv/bin/python -u scripts/overnight_collection.py >> experiments/vpr_overnight_20261106/launcher.log 2>&1'
```

Do not add `-k`: an active pane should be refused, not killed. The launcher
also enforces its lock, immutable deadlines and persistent restart allowance.

Launch verification: five smoke requests passed, with 359 full verification
passes, feature shape (2,2048), routing shape (3,48,8) and candidate alignment.
Mean request time was 39.349823364 seconds. The overnight launcher capped the
new-request total at 1113, including the five smoke requests, leaving 1108 queued
in this invocation. It started in tmux vpr-overnight-20261106 at 04:13:30 UTC;
model initialization was observed with exactly one collector process. Estimated
completion is around 16:45–17:00 UTC if smoke throughput holds, subject to
prompt variation. The absolute deadlines override this estimate. All 34 CPU
collector/safety/launcher tests passed. No final dataset was constructed.
