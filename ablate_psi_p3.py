# -*- coding: utf-8 -*-
"""
Ablation on the hard puzzle (Puzzle 3, 52-move).  32 surcharge combinations.
Uses max_seeds=2 to keep runtime tractable.
"""
import itertools
import time
from final_code_optimized import solve, fill_puzzle, extract_vehicles

PUZZLE_STR  = '..AOOO..AB..RRCB.XDDCEEXFGHH.XFGII..'
PUZZLE_OPT  = 52
SURCHARGE_NAMES = ['novelty', 'tabu', 'blacklist', 'neutral', 'overmove']


def run_one(puzzle_str, surcharges, max_seeds=2):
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

        cstart = time.time()
        length = run_one(PUZZLE_STR, config, max_seeds=2)
        ctime  = time.time() - cstart

        ratio  = length / PUZZLE_OPT if length is not None else float('inf')
        results.append({
            'on_set':   on_set,
            'on_count': sum(config.values()),
            'length':   length,
            'ratio':    ratio,
            'time':     ctime,
        })
        print(f"[{i+1:>2}/32] on={on_set}: len={length}  "
              f"ratio={ratio:.3f}  time={ctime:.1f}s")

    total = time.time() - total_start
    print(f"\n=== Total: {total:.1f}s ({total/60:.1f} min) ===\n")

    # Sort by ratio
    results.sort(key=lambda r: (r['ratio'], r['on_count']))

    print("=" * 80)
    print(f"{'rank':>4} {'on_count':>8} {'len':>5} {'ratio':>7}  surcharges_on")
    print("=" * 80)
    for rank, r in enumerate(results, 1):
        on_str = ', '.join(r['on_set']) if r['on_set'] else '(none)'
        len_str = str(r['length']) if r['length'] is not None else 'FAIL'
        print(f"{rank:>4} {r['on_count']:>8} {len_str:>5} {r['ratio']:>7.3f}  "
              f"{on_str}")


if __name__ == '__main__':
    main()
