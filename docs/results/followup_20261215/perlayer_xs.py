"""Per-layer pools (48 pages) against the single pool with the same number of slots: cross-session ratios on the same
prompts, team bootstrap (analyze_followup.ratio).  python perlayer_xs.py PERLAYER_DIR FLAT_DIR [PERLAYER_DIR FLAT_DIR ...]"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_followup as A
a = sys.argv[1:]
for pd, fd in zip(a[0::2], a[1::2]):
    for dec in (False, True):
        A.DECODE = dec
        pl, fl = A.load(pd), A.load(fd); assert pl['prompts'] == fl['prompts']
        print(f"== per-layer {pd} ({pl['slots']} slots) vs single pool {fd} ({fl['slots']} slots), {len(pl['prompts'])} prompts, "
              f"{'time after the first token' if dec else 'whole request'}; token mismatches {pl['mismatch']}/{fl['mismatch']}")
        for n, s in (('per-layer', pl), ('single pool', fl)):
            for m in s['modes']:
                print(f"  {n:11s} {m:8s} {s['L'][m].mean() / 1e3:6.2f} s  (first token {s['T'][m].mean() / 1e3:5.2f} s)  copies/request {s['C'][m].mean():9.1f}")
        for m in pl['modes'][1:]:
            print(f"  within per-layer: {m} / default %.3f [%.3f, %.3f]" % A.ratio(pl['L'][m], pl['L']['default']))
        for m in fl['modes']:
            print(f"  per-layer default / single-pool {m} %.3f [%.3f, %.3f]" % A.ratio(pl['L']['default'], fl['L'][m]))
