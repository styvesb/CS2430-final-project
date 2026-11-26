"""Summarise anatomy runs: where host wall-clock time goes per verification pass.
usage: script DIR [DIR ...]   (each DIR holds anatomy.jsonl)"""
import json, sys, statistics as st
from pathlib import Path
ORDER = ['step.execute_model', '  routed', '    x.route_sync', '    s.prepare_layer', '    s.ensure_experts', '      s._victim', '      s._admit',
         '        b.make_reusable', '        b.evict', '        b.load', '          copy_call', '      c.acquire_group', '        b.demand', '        b.acquire', '        b.acquire_group',
         '    x.remap', '    kernel', '    x.clone', '    s.release_experts', '      c.release_group', '        b.release', '        b.release_group', '        b.poll', '      c.touch',
         '    s.finish_layer', '  s.begin_pass', '  s._advance', 'step.sample_tokens', 'step.take_draft_token_ids', 'b._check', 'lc.poll', 'lc.reserve_ordered', 'lc.reserve']
out = {}
for d in sys.argv[1:]:
    rows = [json.loads(l) for l in open(Path(d) / 'anatomy.jsonl')]
    cfg = json.load(open(Path(d) / 'config.json'))
    label = f"{Path(d).name} (slots {cfg['slots']}, fastpath {cfg.get('group_fastpath', False)}, eviction {cfg.get('eviction_rule', 'lru')})"
    print('=' * 110); print(label)
    for mode in cfg['modes']:
        plain = [r for r in rows if r['mode'] == mode and r['kind'] == 'plain']; timed = [r for r in rows if r['mode'] == mode and r['kind'] == 'timers']
        if not timed: continue
        ex = lambda r: r['diagnostics']['measurement']['execution']
        passes = st.mean(ex(r)['load_lifecycle']['counts']['completed_passes'] for r in timed)
        lat_p = st.mean(r['timing']['request_latency_ms'] for r in plain); lat_t = st.mean(r['timing']['request_latency_ms'] for r in timed)
        loads = st.mean(ex(r)['cache_loads'] for r in timed); uses = st.mean(r['anatomy']['calls'].get('x.uses', 0) for r in timed)
        ms = lambda k: st.mean(r['anatomy']['ms'].get(k, 0.0) for r in timed); calls = lambda k: st.mean(r['anatomy']['calls'].get(k, 0) for r in timed)
        steps = sum(ms(k) for k in ('step.execute_model', 'step.sample_tokens', 'step.take_draft_token_ids'))
        print(f"\n[{mode}] plain {lat_p:.0f} ms, with timers {lat_t:.0f} ms (+{100*(lat_t/lat_p-1):.1f}%), passes {passes:.1f}, loads {loads:.0f} ({loads*0.7045:.0f} ms of raw copy), uses {uses:.0f}")
        print(f"  request {lat_t:.0f} = steps {steps:.0f} + gaps between steps {st.mean(r['anatomy']['step_gaps_ms'] for r in timed):.0f} + outside engine span {lat_t - st.mean(r['anatomy']['span_ms'] for r in timed):.0f}")
        print(f"  {'component (inclusive)':34s} {'ms/request':>10s} {'%':>6s} {'ms/pass':>8s} {'calls/pass':>10s} {'us/call':>8s}")
        seen = set()
        for name in ORDER:
            k = name.strip(); seen.add(k)
            if calls(k) == 0: continue
            print(f"  {name:34s} {ms(k):10.1f} {100*ms(k)/lat_t:6.1f} {ms(k)/passes:8.2f} {calls(k)/passes:10.1f} {1e3*ms(k)/calls(k):8.1f}")
        cuda = sorted((k for r in timed[:1] for k in r['anatomy']['ms'] if k.startswith('cuda:') or k.startswith('observer.')), key=lambda k: -ms(k))
        for k in cuda:
            print(f"  {k:34s} {ms(k):10.1f} {100*ms(k)/lat_t:6.1f} {ms(k)/passes:8.2f} {calls(k)/passes:10.1f} {1e3*ms(k)/max(calls(k),1):8.1f}")
        out[f'{label} | {mode}'] = dict(plain_ms=lat_p, timers_ms=lat_t, passes=passes, loads=loads, uses=uses,
                                        ms={k: ms(k) for r in timed[:1] for k in r['anatomy']['ms']}, calls={k: calls(k) for r in timed[:1] for k in r['anatomy']['calls']})
json.dump(out, open('anatomy_summary.json', 'w'), indent=1)
