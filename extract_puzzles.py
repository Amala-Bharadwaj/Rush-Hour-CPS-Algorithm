# -*- coding: utf-8 -*-
"""
extract_puzzles.py
==================

Pull puzzles from the rushcards database, convert them to our solver's
format, and write a puzzles.txt file ready for build_dataset.py.

Conversion from rushcards format to our format:
    - 'o' (empty)   →  '.'
    - 'A' (primary piece, "escape car") ↔ 'R' (swap with R so primary
      lands on the label our solver expects)
    - 'x' (wall)    →  rejected — we filter out any puzzle containing 'x'

The rushcards database stores each puzzle as a string
    "<optimal_length> <board_def> <state_count>"
so the BFS-optimal solution length is already attached.

Usage:
    python extract_puzzles.py [output_file] [--seed N]
                              [--easy N] [--medium N]
                              [--hard N] [--very-hard N]
"""
import pickle
import random
import sys
from pathlib import Path

import rushcards


# Default difficulty bands (lower inclusive, upper exclusive)
BANDS = {
    'easy':      ( 5, 15),
    'medium':    (15, 30),
    'hard':      (30, 45),     # 30–44
    'very_hard': (45, 999),    # 45+  (rushcards tops out at 51)
}


def convert_board(board_def):
    """Convert a rushcards board_def into our solver's puzzle string format."""
    out = []
    for ch in board_def:
        if ch == 'o':
            out.append('.')
        elif ch == 'A':
            out.append('R')   # primary piece becomes red car
        elif ch == 'R':
            out.append('A')   # swap so any existing R doesn't collide
        else:
            out.append(ch)
    return ''.join(out)


def classify(optimal):
    for name, (lo, hi) in BANDS.items():
        if lo <= optimal < hi:
            return name
    return None


def parse_args():
    args    = sys.argv[1:]
    output  = 'puzzles.txt'
    seed    = 42
    targets = {'easy': 40, 'medium': 40, 'hard': 40, 'very_hard': 30}

    i = 0
    while i < len(args):
        a = args[i]
        if a.startswith('--'):
            key = a[2:].replace('-', '_')
            if key == 'seed':
                seed = int(args[i + 1]); i += 2
            elif key in targets:
                targets[key] = int(args[i + 1]); i += 2
            else:
                print(f'Unknown flag: {a}'); sys.exit(1)
        else:
            output = a; i += 1
    return output, seed, targets


def main():
    output, seed, targets = parse_args()
    rng = random.Random(seed)

    print(f'Targets: {targets}')
    print(f'Seed: {seed}')
    print()

    # Load the rushcards database
    db_path = Path(rushcards.__file__).parent / 'puzzles.pickle'
    with open(db_path, 'rb') as fh:
        all_puzzles = pickle.load(fh)

    # Group all (no-wall) puzzles by our difficulty band
    by_band = {b: [] for b in targets}
    skipped_walls = 0
    for diff in all_puzzles:
        for entry in all_puzzles[diff]:
            opt_str, board, _ = entry.split()
            if 'x' in board:
                skipped_walls += 1
                continue
            opt = int(opt_str)
            band = classify(opt)
            if band is None:
                continue
            by_band[band].append((opt, board, diff))

    print(f'Filtered {skipped_walls:,} puzzles with walls.')
    print('Pool size per band:')
    for band in targets:
        print(f'  {band:>10}: {len(by_band[band]):,}')
    print()

    # Sample target count per band (or take all if fewer available)
    chosen = {}
    for band, target in targets.items():
        pool = by_band[band]
        if len(pool) <= target:
            chosen[band] = list(pool)
            print(f'{band:>10}: pool has only {len(pool):,} — taking all')
        else:
            chosen[band] = rng.sample(pool, target)
            print(f'{band:>10}: sampled {target:,} from {len(pool):,}')

    # Convert + write
    with open(output, 'w') as fh:
        fh.write('# Rush Hour puzzles extracted from the rushcards database\n')
        fh.write(f'# Seed: {seed}\n')
        fh.write(f'# Total: {sum(len(v) for v in chosen.values())}\n')
        for band in ['easy', 'medium', 'hard', 'very_hard']:
            puzzles = chosen[band]
            fh.write(f'\n# === {band} ({len(puzzles)} puzzles) ===\n')
            for opt, board, diff in sorted(puzzles, key=lambda x: x[0]):
                converted = convert_board(board)
                fh.write(f'{converted}  # optimal={opt}, '
                         f'rushcards_diff={diff}\n')

    total = sum(len(v) for v in chosen.values())
    print()
    print(f'Wrote {total} puzzles to {output}')


if __name__ == '__main__':
    main()
