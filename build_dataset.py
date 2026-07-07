# -*- coding: utf-8 -*-
"""
build_dataset.py
================

Run BFS on a list of Rush Hour puzzles and produce the training dataset.

Usage:
    python build_dataset.py <puzzles.txt> <output_dir>

The input file holds one puzzle string per line (blank lines and
'#'-prefixed lines are ignored).  For each puzzle we compute:

  - the distance map (every reachable state -> true distance to goal)
  - the flashcards (states whose neighbours include both 'good' and 'bad' moves)

and write the result as a pickle file at <output_dir>/puzzle_NNNN.pkl.

A corpus index is written as <output_dir>/../puzzles_index.json with the
high-level metadata for each puzzle (no state lists, just counts).
"""
import json
import pickle
import sys
import time
from collections import deque
from pathlib import Path

from final_code_optimized import (
    fill_puzzle,
    extract_vehicles,
    generate_moves,
    state_key,
    is_goal,
)

RED_LABEL = 'R'
EXIT_COL  = 5


# ─────────────────────────────────────────────────────────────────────────────
# Core BFS: distance-to-goal for every reachable state
# ─────────────────────────────────────────────────────────────────────────────
def build_distance_map(puzzle_string):
    """
    Returns:
        distance_map     : dict {state_key -> int distance to nearest goal}
        positions_by_key : dict {state_key -> {label: position}}
        optimal_length   : int (distance from start state to nearest goal)
        vehicles         : dict of vehicle metadata
    """
    grid     = fill_puzzle(puzzle_string)
    vehicles = extract_vehicles(grid)
    start    = {l: vehicles[l]['pos'] for l in vehicles}
    start_key = state_key(start)

    # ── Phase 1: forward BFS from start ──────────────────────────────────────
    # Discover every reachable state; record their positions so we can
    # reconstruct moves during phase 2.  Tag the ones that satisfy the goal
    # condition.
    positions_by_key = {start_key: dict(start)}
    discovered       = {start_key}
    goal_keys        = set()

    queue = deque([start])
    while queue:
        pos = queue.popleft()
        if is_goal(vehicles, pos, RED_LABEL, EXIT_COL):
            goal_keys.add(state_key(pos))
        for _, _, new_pos in generate_moves(vehicles, pos):
            nk = state_key(new_pos)
            if nk not in discovered:
                discovered.add(nk)
                positions_by_key[nk] = dict(new_pos)
                queue.append(new_pos)

    # ── Phase 2: multi-source BFS from every goal state ──────────────────────
    # Distance recorded here is distance to the nearest goal.  Because moves
    # are reversible, this BFS uses the same generate_moves edges.
    distance_map = {gk: 0 for gk in goal_keys}
    queue = deque(goal_keys)
    while queue:
        sk = queue.popleft()
        d  = distance_map[sk]
        for _, _, new_pos in generate_moves(vehicles, positions_by_key[sk]):
            nk = state_key(new_pos)
            if nk not in distance_map:
                distance_map[nk] = d + 1
                queue.append(nk)

    optimal_length = distance_map.get(start_key)
    return distance_map, positions_by_key, optimal_length, vehicles


# ─────────────────────────────────────────────────────────────────────────────
# Flashcard construction
# ─────────────────────────────────────────────────────────────────────────────
def build_flashcards(distance_map, positions_by_key, vehicles):
    """
    Iterate every non-goal state; classify each next-state as good (distance
    decreases by 1) or bad (anything else).  Keep states with at least one
    good and at least one bad — those are the useful training flashcards.
    """
    flashcards = []
    for sk, d in distance_map.items():
        if d == 0:
            continue  # goal states have no useful "next moves" to score
        pos    = positions_by_key[sk]
        goods  = []
        bads   = []
        for _, _, new_pos in generate_moves(vehicles, pos):
            nk = state_key(new_pos)
            nd = distance_map.get(nk)
            if nd is None:
                continue  # should not happen for reachable states
            if nd == d - 1:
                goods.append(nk)
            else:
                bads.append(nk)
        if goods and bads:
            flashcards.append({
                'state_key': sk,
                'good_keys': goods,
                'bad_keys':  bads,
            })
    return flashcards


# ─────────────────────────────────────────────────────────────────────────────
# Single-puzzle pipeline
# ─────────────────────────────────────────────────────────────────────────────
def process_puzzle(puzzle_id, puzzle_string):
    distance_map, positions_by_key, optimal, vehicles = \
        build_distance_map(puzzle_string)
    labels     = sorted(vehicles.keys())
    flashcards = build_flashcards(distance_map, positions_by_key, vehicles)

    data = {
        'puzzle_id':      puzzle_id,
        'puzzle_string':  puzzle_string,
        'optimal_length': optimal,
        'vehicle_labels': labels,
        'distance_map':   distance_map,
        'flashcards':     flashcards,
    }
    summary = {
        'puzzle_id':      puzzle_id,
        'puzzle_string':  puzzle_string,
        'optimal_length': optimal,
        'vehicle_count':  len(labels),
        'num_states':     len(distance_map),
        'num_flashcards': len(flashcards),
    }
    return data, summary


# ─────────────────────────────────────────────────────────────────────────────
# Driver
# ─────────────────────────────────────────────────────────────────────────────
def main():
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(1)

    puzzles_file = Path(sys.argv[1])
    output_dir   = Path(sys.argv[2])
    output_dir.mkdir(parents=True, exist_ok=True)

    puzzle_strings = []
    with puzzles_file.open() as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            puzzle_strings.append(line.split()[0])

    print(f'Processing {len(puzzle_strings)} puzzles from {puzzles_file}')
    print(f'Writing to {output_dir}')
    print()

    index = {}
    total_start = time.time()
    for i, puz in enumerate(puzzle_strings, 1):
        t0 = time.time()
        try:
            data, summary = process_puzzle(i, puz)
        except Exception as e:
            print(f'[{i:>4}/{len(puzzle_strings)}] FAILED on {puz!r}: {e}')
            continue
        out_path = output_dir / f'puzzle_{i:04d}.pkl'
        with out_path.open('wb') as fh:
            pickle.dump(data, fh)
        index[f'{i:04d}'] = summary
        dt = time.time() - t0
        print(f'[{i:>4}/{len(puzzle_strings)}] opt={summary["optimal_length"]:>3} '
              f'states={summary["num_states"]:>5} '
              f'flashcards={summary["num_flashcards"]:>5} '
              f'({dt:.1f}s)')

    index_path = output_dir.parent / 'puzzles_index.json'
    with index_path.open('w') as fh:
        json.dump(index, fh, indent=2)

    elapsed = time.time() - total_start
    print()
    print(f'Done. {len(index)} puzzles processed in {elapsed:.1f}s.')
    print(f'Index: {index_path}')


if __name__ == '__main__':
    main()
