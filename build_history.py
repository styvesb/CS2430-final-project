import argparse
from pathlib import Path
import numpy as np
from dataset_utils import history_links, load_dataset, save_npz


def add_history(data):
    links, gaps = history_links(data)
    history = np.zeros_like(data['Y'])
    available = links >= 0
    history[available] = data['Y'][links[available]]
    return {**data, 'history': history, 'history_available': available, 'history_gap': gaps}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=Path, default=Path('datasets/eagle3_expert_demand_v2.npz'))
    parser.add_argument('--output', type=Path, default=Path('datasets/eagle3_expert_demand_with_history.npz'))
    parser.add_argument('--strict-families', action='store_true')
    args = parser.parse_args()
    data = add_history(load_dataset(args.dataset, strict_families=args.strict_families))
    save_npz(args.output, **data)
    print('Saved:', args.output)
    print('History available:', int(data['history_available'].sum()), 'Gap resets:', int(data['history_gap'].sum()))


if __name__ == '__main__':
    main()
