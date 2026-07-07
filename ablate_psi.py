# -*- coding: utf-8 -*-
"""
Ablation study: try every 2^5 = 32 combination of Psi's five surcharges,
solve the reference puzzles with each combination, record results.
"""
import itertools
import time
from final_code_optimized import solve, fill_puzzle, extract_vehicles

# Reference puzzles with known BFS-optimal lengths
PUZZLES = [
    ('AA.O.BP..OQBPRROQGPXXXQGD...EED...FF',  9, 'Puzzle 1 (9)'),
    ('..OOOP..ABBP..ARRP..CDEE..CDFF..QQQ.', 29, 'Puzzle 2 (29)'),
]

SURCHARGE_NAMES = ['novelty', 'tabu', 'blacklist', 'neutral', 'overmove']


def run_one(puzzle_str, surcharges, max_seeds=3):
    grid     = fill_puzzle(puzzle_str)
    vehicles = extract_vehicles(grid)
    start    = {l: vehicles[l]['pos'] for l in vehicles}
    path = solve(vehicles, start, 'R', 5,
                 max_seeds=max_seeds, steps_per_seed=80000,
                 verbose=False, surcharges=surcharges)
    return len(path) - 1 if path else None


def main():
    results = []
    total_start = time.time()
    for i, combo in enumerate(itertools.product([True, False], repeat=5)):
        config = dict(zip(SURCHARGE_NAMES, combo))
        on_set = tuple(name for name in SURCHARGE_NAMES if config[name])

        config_start = time.time()
        lengths = []
        for puz, opt, name in PUZZLES:
            length = run_one(puz, config, max_seeds=3)
            lengths.append((name, opt, length))
        config_time = time.time() - config_start

        # Compute mean suboptimality ratio (skip failures)
        ratios = [length / opt for _, opt, length in lengths if length is not None]
        mean_ratio = sum(ratios) / len(ratios) if ratios else float('inf')
        failures   = sum(1 for _, _, length in lengths if length is None)

        results.append({
            'on_set':     on_set,
            'on_count':   sum(config.values()),
            'lengths':    lengths,
            'mean_ratio': mean_ratio,
            'failures':   failures,
            'time':       config_time,
        })
        print(f"[{i+1:>2}/32] on={on_set}: lengths={[l for _,_,l in lengths]}  "
              f"ratio={mean_ratio:.3f}  fails={failures}  time={config_time:.1f}s")

    total_time = time.time() - total_start
    print(f"\n=== Total wall-clock: {total_time:.1f}s ===\n")

    # Sort by mean ratio (ascending = better)
    results.sort(key=lambda r: (r['mean_ratio'], r['on_count']))

    print("=" * 80)
    print(f"{'rank':>4} {'on_count':>8} {'ratio':>7} {'fails':>6}  surcharges_on")
    print("=" * 80)
    for rank, r in enumerate(results, 1):
        on_str = ', '.join(r['on_set']) if r['on_set'] else '(none)'
        print(f"{rank:>4} {r['on_count']:>8} {r['mean_ratio']:>7.3f} "
              f"{r['failures']:>6}  {on_str}")


if __name__ == '__main__':
    main()
