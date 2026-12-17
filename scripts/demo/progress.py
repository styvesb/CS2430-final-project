"""Readable live progress for the demo: reads capacity_experiment.py's output on stdin and prints what is happening.

  ... capacity_experiment.py ... | python scripts/demo/progress.py <number of prompts> [--wait]

The runner prints one line per finished request. The request order is fixed (a reference run per prompt, one warm-up per
policy, then the measured requests in the runner's interleaved order for one repetition), so the next request is announced
before it starts. A dot is printed every second while a request runs, and a clock while the model loads.
"""
import re
import sys
import threading
import time

N = int(sys.argv[1])
WAIT = '--wait' in sys.argv[2:]
MODES = ['demand@lru', 'demand@enu', 'new_resid@resid_cal_enu_la1+lrn']    # same order as run_demo.sh
NAMES = {'demand': 'Demand loading (untimed)', 'demand@lru': 'Default (LRU)', 'demand@enu': 'ENU eviction only',
         'new_resid@resid_cal_enu_la1+lrn': 'Ours (admission + learned eviction)'}
plan = [('reference', 'demand', p) for p in range(N)] + [('warmup', m, 0) for m in MODES]
for p in range(N):                     # capacity_experiment.py, measured loop, repeat 0
    off = p % len(MODES)
    plan += [('measured', m, p) for m in MODES[off:] + MODES[:off]]
PHASE = {'reference': 'Reference run (records the output every policy must reproduce)',
         'warmup': 'Warm-up (one untimed request per policy)',
         'measured': 'Measured requests (cold expert cache each time)'}
LINE = re.compile(r'^\d+ (\S+) (reference|warmup|measured) \d+ \S+ -?\d+ ([\d.]+) ms loads (\d+) hits (\d+)')

lock = threading.Lock()
state = {'mode': 'load', 'start': time.time()}
done = 0


def out(s, end='\n'):
    with lock:
        sys.stdout.write(s + end)
        sys.stdout.flush()


def ticker():
    while True:
        time.sleep(1)
        with lock:
            if state['mode'] == 'load':
                t = int(time.time() - state['start'])
                sys.stdout.write(f"\r  Loading model and draft into GPU memory ... {t // 60}:{t % 60:02d} elapsed")
            elif state['mode'] == 'request':
                sys.stdout.write('.')
            sys.stdout.flush()


def announce():
    if done >= len(plan):
        state['mode'] = 'idle'
        return
    kind, mode, p = plan[done]
    if done == 0 or plan[done - 1][0] != kind:
        out(f"\n--- {PHASE[kind]} ---")
    what = 'the warm-up prompt' if kind == 'warmup' else f"prompt {p + 1}/{N}"
    out(f"[{done + 1:2d}/{len(plan)}] Running {NAMES[mode]:36s} on {what} ", end='')
    state['mode'] = 'request'


threading.Thread(target=ticker, daemon=True).start()
for raw in sys.stdin:
    line = raw.rstrip('\n')
    m = LINE.match(line)
    if line.startswith('STARTUP_SECONDS'):
        t = int(float(line.split()[1]))
        state['mode'] = 'idle'
        out(f"\r  Model loaded in {t // 60}:{t % 60:02d}.{' ' * 40}")
        if not WAIT:
            announce()
    elif line.startswith('REQUESTS_START'):
        announce()
    elif m:
        state['mode'] = 'idle'
        out(f" done: {float(m.group(3)) / 1000:5.2f} s, {int(m.group(4)):,} expert copies")
        done += 1
        announce()
    elif line.startswith('COMPLETE'):
        state['mode'] = 'idle'
        out(f"\nAll {done} requests finished.")
    elif line.strip():                 # prompts, warnings and errors pass through unchanged
        if state['mode'] in ('load', 'request'):
            out('')
        out(line)
