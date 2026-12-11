"""Write the adaptive-policy artifact the live runner loads (--adaptive-file). CPU only.

Calibrator: Ridge head scores of ALL validation passes (the benchmark prompts are outside every dataset split, so
there is no overlap). Reuse table: training requests only.

  .venv/bin/python -m baselines.policy.export --output experiments/policy_artifacts_v1.json \
      --policies '{"cal": {"margin": 0.0, "victim_weight": 1.0}, "cal_la2": {"margin": 0.0, "lookahead": 2}}'
"""
import argparse
import json
from pathlib import Path

import numpy as np

from baselines.spice.evaluate import CHECKPOINTS, DATASET, draft_scores, evaluation_rows, sha256
from dataset_utils import load_dataset, request_segments, split_masks
from residency.adaptive import AdaptiveConfig

from .fit import fit_calibrator, fit_reuse_table, reliability


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', type=Path, default=Path(DATASET))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--policies', required=True, help='JSON {name: {margin, victim_weight, lookahead, controller, cost_ratio}}')
    args = p.parse_args(argv)
    if args.output.exists():
        raise SystemExit(f'Refusing to overwrite {args.output}')
    data = load_dataset(args.dataset)
    train, evaluation = split_masks(data, 'validation')
    rows, _ = evaluation_rows(data, evaluation, 0)
    scores = draft_scores(CHECKPOINTS['ridge'], data['X'][rows])
    labels = data['Y'][rows].astype(bool)
    calibrator = fit_calibrator(scores, labels)
    train_rows = np.flatnonzero(train); local = {int(g): i for i, g in enumerate(train_rows)}
    reuse, _ = fit_reuse_table(data['routing'][train_rows],
                               [[local[int(g)] for g in s] for s in request_segments(data, train)])
    policies = {name: AdaptiveConfig(calibrator, reuse, name=name, **spec).to_json()
                for name, spec in json.loads(args.policies).items()}
    args.output.write_text(json.dumps(dict(
        policies=policies, head=CHECKPOINTS['ridge'], head_sha256=sha256(CHECKPOINTS['ridge']),
        dataset_sha256=sha256(args.dataset), calibration_passes=len(rows),
        in_sample_ece=reliability(calibrator, scores, labels)[0], reuse_table=list(reuse)), indent=1) + '\n')
    print('Wrote', args.output, 'policies:', list(policies))


if __name__ == '__main__':
    main()
