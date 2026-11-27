"""Writes the queue job scripts for the step26 sweeps (one process per configuration; all on worktree 6)."""
import os
out = os.path.dirname(os.path.abspath(__file__))
HEAD = """source /home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/queue/common.sh
T=/home/ubuntu/cs2430-bottleneck6; cd $T; export PYTHONPATH=$T
# {why}
{env}$PY $B/step24_prefetch/capacity_experiment.py --out $B/step26_sweeps/{name} --slots {slots}{pool} {flags} --tokens 96 --repeats 1 --prompts 10 --modes {modes}
"""
def pool(slots):
    if slots <= 992: return ''
    page = {1488: 744, 1984: 992, 2976: 992, 3968: 992}[slots]
    return f" --page-slots {page} --gpu-memory-utilization {0.92 if slots == 3968 else 0.9}"
FIX = '--group-fastpath --async-remap --plan-fast'
jobs = []
def job(prefix, name, slots, flags, modes, why, env=''):
    jobs.append((f"{prefix}_{name}", HEAD.format(why=why, env=env, name=name, slots=slots, pool=pool(slots), flags=flags, modes=modes)))
STACK = 'demand,next_ridge,new_mlp,new_mlp:16:0.85:1::200,dual:16:0.85:1::200'
# 1. ladder at 768 slots
job('70', 'stack_slots768', 768, f'--eviction-rule enu_next {FIX}', 'demand,next_ridge,new_mlp,new_mlp:16:0.85:1,new_mlp:16:0.85:1::200,dual:16:0.85:1,dual:16:0.85:1::200,oraclex',
    'Full stack at 768 slots on all ten prompts: demand, next-pass eviction head, default prefetch, rate-limited prefetch (with and without gate), both heads, exact oracle.')
job('71', 'orig_slots768', 768, '--eviction-rule lru', 'demand,new_mlp', 'Original configuration (LRU, host fixes off) at 768 slots: demand and default MLP prefetch.')
job('72', 'enu_nofix_slots768', 768, '--eviction-rule enu', 'demand', 'Ladder: expected-next-use eviction alone, host fixes off.')
job('73', 'enu_fast_slots768', 768, '--eviction-rule enu --group-fastpath', 'demand', 'Ladder: eviction rule + group fast path only.')
job('74', 'enu_async_slots768', 768, '--eviction-rule enu --async-remap', 'demand', 'Ladder: eviction rule + asynchronous index copy only.')
job('75', 'lru_fix_slots768', 768, f'--eviction-rule lru {FIX}', 'demand', 'Ladder: host fixes without the eviction rule (LRU).')
# 2. prefetch hyperparameters at 768 slots (expected-next-use eviction, host fixes, cheap planning)
B768 = f'--eviction-rule enu {FIX}'
job('76', 'threshold_slots768', 768, B768, 'demand,' + ','.join(f'new_mlp:16:{t}:1' for t in ('2.944', '2.197', '1.386', '0.85', '0.405', '0', '-0.847', '-2.197')),
    'Prefetch probability threshold sweep (0.95, 0.9, 0.8, 0.7, 0.6, 0.5, 0.3, 0.1) at one prefetch per layer step.')
job('77', 'rate_slots768', 768, B768, 'demand,new_mlp:16:0.85:1,new_mlp:16:0.85:2,new_mlp:16:0.85:3,new_mlp:16:0.85:4,new_mlp:16:0.85:8,new_mlp:16:0.85,oraclex:32:0.5:1,oraclex:32:0.5:2,oraclex:32:0.5:4,oraclex',
    'Prefetch rate sweep (1, 2, 3, 4, 8 per layer step, unlimited) at probability >= 0.7, and the exact oracle at rates 1, 2, 4, unlimited.')
job('78', 'budget_slots768', 768, B768, 'demand,' + ','.join(f'{h}:{b}' for h in ('new_mlp', 'oracle') for b in (1, 2, 4, 8, 12, 16)),
    'Per-layer prefetch budget sweep (1 to 16) with cheap planning, MLP head and oracle ranking.')
# 3. cache size sweep
order = [2976, 64, 1984, 256, 512, 992, 1488, 3968]
for i, s in enumerate(order):
    job(f'80{chr(97 + i)}', f'stack_slots{s}', s, f'--eviction-rule enu_next {FIX}', STACK, f'Cache size sweep, all fixes: demand, next-pass eviction head, default prefetch, gated rate-limited prefetch, both heads ({s} slots).')
for i, s in enumerate(order):
    job(f'82{chr(97 + i)}', f'orig_slots{s}', s, '--eviction-rule lru', 'demand,new_mlp', f'Cache size sweep, original configuration (LRU, host fixes off): demand and default MLP prefetch ({s} slots).')
# 4. ladder at 2,976 slots
job('84a', 'enu_nofix_slots2976', 2976, '--eviction-rule enu', 'demand', 'Ladder at 2,976 slots: eviction rule alone.')
job('84b', 'enu_fast_slots2976', 2976, '--eviction-rule enu --group-fastpath', 'demand', 'Ladder at 2,976 slots: eviction rule + group fast path.')
job('84c', 'lru_fix_slots2976', 2976, f'--eviction-rule lru {FIX}', 'demand', 'Ladder at 2,976 slots: host fixes without the eviction rule.')
# 5. speculation depth at two more cache sizes (768 and 2,976 exist in step21_gamma)
for i, (s, g) in enumerate([(s, g) for s in (1984, 992) for g in (1, 3, 0)]):
    job(f'86{chr(97 + i)}', f'gamma{g}_slots{s}', s, f'--eviction-rule enu {FIX} --gamma {g}', 'demand', f'Speculation depth {g} at {s} slots (demand, all fixes); the two-token check is relaxed at runtime in the runner only.',
        env='export VPR_RELAX_SPECULATION_CHECK=1\n')
# 6. eviction decay and prefetch lookahead at 768 slots
for i, d in enumerate(('0.5', '0.7', '0.8', '0.95', '1.0')):
    job(f'88{chr(97 + i)}', f'decay{d}_slots768', 768, f'--eviction-rule enu {FIX} --eviction-decay {d}', 'demand', f'Use-rate decay {d} of the expected-next-use eviction rule (0.9 is the setting used elsewhere).')
for i, k in enumerate((1, 2, 8)):
    job(f'89{chr(97 + i)}', f'lookahead{k}_slots768', 768, f'{B768} --lookahead {k}', 'demand,new_mlp:16:0.85:1,new_mlp', f'Prefetch lookahead of {k} layers (default 4): rate-limited prefetch and the default budget of 8.')
for name, text in jobs:
    open(os.path.join(out, name + '.sh'), 'w').write(text)
print(len(jobs), 'jobs'); print('\n'.join(n for n, _ in jobs))
