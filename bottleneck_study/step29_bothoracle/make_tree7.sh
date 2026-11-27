#!/usr/bin/env bash
# Prototype worktree 7 = worktree 6 (same commit, same uncommitted prototype diff) + one opt-in scheduler attribute,
# evict_pass_scores. With the attribute at None (the default) the code path is the one of worktree 6.
set -euo pipefail
P=$HOME/cs2430-project; T6=$HOME/cs2430-bottleneck6; T7=$HOME/cs2430-bottleneck7
B=$P/experiments/bottleneck_20261123T011513Z
[ -e "$T7" ] && { echo "worktree 7 already exists"; exit 1; }
git -C "$P" worktree add --detach "$T7" 600cea3c8d3c277ffcf010a18406b0fe00a2de5a
git -C "$T6" diff -- residency > /tmp/tree6_residency.patch
git -C "$T7" apply /tmp/tree6_residency.patch
cd "$T6"
find . -maxdepth 2 -type l | while read -r l; do
  mkdir -p "$T7/$(dirname "$l")"
  if [ -d "$T7/$l" ] && [ ! -L "$T7/$l" ]; then rmdir "$T7/$l"; fi
  if [ ! -e "$T7/$l" ] && [ ! -L "$T7/$l" ]; then cp -a "$l" "$T7/$l"; fi
done
python3 - "$T7/residency/scheduler.py" <<'PY'
import sys
from pathlib import Path
p = Path(sys.argv[1]); t = p.read_text()
a = "        self.prefetch_combiner = None\n"
assert t.count(a) == 1
t = t.replace(a, a + """        # evict_pass_scores (set by the runner; needs enu_next with next-pass scores given beside the pass scores): how the
        # eviction estimate reads the CURRENT-pass scores for layers that have not run yet in this pass. None keeps the
        # use rate as the chance that an expert is used in this pass (worktree 6 behaviour); 'sigmoid' reads the pass
        # scores as logits; 'positive' reads them as an exact oracle (score > 0 = used in this pass).
        self.evict_pass_scores = None
""")
a = "                    self._next_term = self.layers * (1.0 - self._rate) * (1.0 + (1.0 - self._next_q0) / self._rate)\n"
assert t.count(a) == 1
t = t.replace(a, """                    unused_now = 1.0 - self._rate
                    if self.evict_pass_scores is not None and scores is not None and self.dual_next_scores is not None:
                        now = scores.reshape(-1)
                        if self.evict_pass_scores == 'sigmoid':
                            unused_now = 1.0 - 1.0 / (1.0 + np.exp(-now))
                        elif self.evict_pass_scores == 'positive':
                            unused_now = (now <= 0).astype(np.float64)
                        else:
                            raise ValueError('evict_pass_scores must be None, sigmoid or positive')
                    self._next_term = self.layers * unused_now * (1.0 + (1.0 - self._next_q0) / self._rate)
""")
p.write_text(t)
PY
git -C "$T7" diff -- residency > "$B/step29_bothoracle/tree7_cumulative.patch"
echo "difference to worktree 6:"; diff <(git -C "$T6" diff -- residency) <(git -C "$T7" diff -- residency) | grep '^[<>]' | cut -c1-150
ls -ld "$T7/models" "$T7/runtime/vllm"; ls "$T7/experiments" | wc -l; ls "$T6/experiments" | wc -l
