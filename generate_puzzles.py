import random
import sys
import time
from collections import deque

from final_code_optimized import (
    fill_puzzle,
    extract_vehicles,
    generate_moves,
    state_key,
    is_goal,
)

BOARD_SIZE = 6
EXIT_COL   = 5
RED_LABEL  = 'R'
RED_ROW    = 2
LABELS     = 'ABCDEFGHIJKLMNOPQSTUVWXYZ'

BANDS = {
    'easy':      ( 5, 15),
    'medium':    (15, 30),
    'hard':      (30, 50),
    'very_hard': (50, 999),
}


# Board helpers
def positions_to_string(vehicles, positions):
    grid = [['.' for _ in range(BOARD_SIZE)] for _ in range(BOARD_SIZE)]
    for label, pos in positions.items():
        info = vehicles[label]
        if info['orientation'] == 'H':
            row = info['fixed']
            for i in range(info['size']):
                grid[row][pos + i] = label
        else:
            col = info['fixed']
            for i in range(info['size']):
                grid[pos + i][col] = label
    return ''.join(grid[r][c] for r in range(BOARD_SIZE)
                              for c in range(BOARD_SIZE))


def classify(optimal):
    if optimal is None:
        return None
    for name, (lo, hi) in BANDS.items():
        if lo <= optimal < hi:
            return name
    return None


def random_goal_board(num_vehicles, rng):
    grid = [['.' for _ in range(BOARD_SIZE)] for _ in range(BOARD_SIZE)]
    grid[RED_ROW][EXIT_COL - 1] = RED_LABEL
    grid[RED_ROW][EXIT_COL]     = RED_LABEL

    placed    = 1
    label_idx = 0
    retries   = 300
    while placed < num_vehicles and retries > 0 and label_idx < len(LABELS):
        label  = LABELS[label_idx]
        length = rng.choices([2, 3], weights=[0.65, 0.35])[0]
        orient = rng.choice(['H', 'V'])
        if orient == 'H':
            row = rng.randint(0, BOARD_SIZE - 1)
            col = rng.randint(0, BOARD_SIZE - length)
            cells = [(row, col + i) for i in range(length)]
        else:
            row = rng.randint(0, BOARD_SIZE - length)
            col = rng.randint(0, BOARD_SIZE - 1)
            cells = [(row + i, col) for i in range(length)]
        if all(grid[r][c] == '.' for r, c in cells):
            for r, c in cells:
                grid[r][c] = label
            placed   += 1
            label_idx += 1
        else:
            retries -= 1
    if placed < num_vehicles:
        return None
    return ''.join(grid[r][c] for r in range(BOARD_SIZE)
                              for c in range(BOARD_SIZE))


# BFS variants
def bfs_from_goal(puzzle_string, max_depth=100):
    try:
        grid     = fill_puzzle(puzzle_string)
        vehicles = extract_vehicles(grid)
    except Exception:
        return None
    start_pos = {l: vehicles[l]['pos'] for l in vehicles}
    if not is_goal(vehicles, start_pos, RED_LABEL, EXIT_COL):
        return None  # not actually a goal state

    # Phase 1: discover all reachable states + record goal states
    positions_by_key = {state_key(start_pos): start_pos}
    queue            = deque([start_pos])
    goal_keys        = set()
    while queue:
        pos = queue.popleft()
        if is_goal(vehicles, pos, RED_LABEL, EXIT_COL):
            goal_keys.add(state_key(pos))
        for _, _, new_pos in generate_moves(vehicles, pos):
            sk = state_key(new_pos)
            if sk not in positions_by_key:
                positions_by_key[sk] = new_pos
                queue.append(new_pos)

    # Phase 2: multi-source BFS from goals → exact distance-to-nearest-goal
    distance = {gk: 0 for gk in goal_keys}
    queue    = deque(goal_keys)
    while queue:
        sk = queue.popleft()
        d  = distance[sk]
        if d >= max_depth:
            continue
        for _, _, new_pos in generate_moves(vehicles, positions_by_key[sk]):
            nk = state_key(new_pos)
            if nk not in distance:
                distance[nk] = d + 1
                queue.append(nk)

    states_by_depth = {}
    for sk, d in distance.items():
        states_by_depth.setdefault(d, []).append(sk)
    return vehicles, positions_by_key, states_by_depth


def bfs_optimal(puzzle_string, depth_cap=120):
    try:
        grid     = fill_puzzle(puzzle_string)
        vehicles = extract_vehicles(grid)
    except Exception:
        return None
    if RED_LABEL not in vehicles:
        return None
    start = {l: vehicles[l]['pos'] for l in vehicles}
    if is_goal(vehicles, start, RED_LABEL, EXIT_COL):
        return 0  # already at goal — reject

    visited = {state_key(start)}
    queue = deque([(start, 0)])
    while queue:
        pos, d = queue.popleft()
        if is_goal(vehicles, pos, RED_LABEL, EXIT_COL):
            return d
        if d >= depth_cap:
            continue
        for _, _, new_pos in generate_moves(vehicles, pos):
            sk = state_key(new_pos)
            if sk not in visited:
                visited.add(sk)
                queue.append((new_pos, d + 1))
    return None


# Per-goal sampling
def sample_candidates_from_goal(num_vehicles, rng, max_depth, candidates_per_depth=3):
    goal_str = random_goal_board(num_vehicles, rng)
    if goal_str is None:
        return []
    bfs_result = bfs_from_goal(goal_str, max_depth=max_depth)
    if bfs_result is None:
        return []
    vehicles, positions_by_key, states_by_depth = bfs_result

    candidates = []
    target_depths = sorted(states_by_depth.keys())
    for d in target_depths:
        if d < 5:
            continue  # too easy / start state itself
        depth_states = states_by_depth[d]
        n_sample = min(candidates_per_depth, len(depth_states))
        for sk in rng.sample(depth_states, n_sample):
            puz_str = positions_to_string(vehicles, positions_by_key[sk])
            candidates.append((puz_str, d))
    return candidates


# Driver
def parse_args():
    args    = sys.argv[1:]
    output  = 'puzzles.txt'
    seed    = 42
    max_goals = 500
    targets = {'easy': 40, 'medium': 40, 'hard': 40, 'very_hard': 40}

    i = 0
    while i < len(args):
        a = args[i]
        if a.startswith('--'):
            key = a[2:].replace('-', '_')
            if key == 'seed':
                seed = int(args[i + 1]); i += 2
            elif key == 'max_goal_states':
                max_goals = int(args[i + 1]); i += 2
            elif key in targets:
                targets[key] = int(args[i + 1]); i += 2
            else:
                print(f'Unknown flag: {a}')
                sys.exit(1)
        else:
            output = a
            i += 1
    return output, seed, max_goals, targets


def main():
    output, seed, max_goals, targets = parse_args()
    rng = random.Random(seed)

    found = {b: [] for b in targets}
    accepted_keys = set()  # de-dup
    goal_count = 0
    candidate_count = 0
    verify_count = 0
    start_time = time.time()

    print(f'Targets: {targets}')
    print(f'Seed: {seed}')
    print(f'Max goal states: {max_goals}')
    print()

    while any(len(found[b]) < targets[b] for b in targets):
        if goal_count >= max_goals:
            print(f'\nGiving up after {max_goals} goal states.')
            break

        num_vehicles = rng.choices(
            [8, 9, 10, 11, 12], weights=[0.05, 0.15, 0.30, 0.30, 0.20]
        )[0]
        candidates = sample_candidates_from_goal(
            num_vehicles, rng, max_depth=80, candidates_per_depth=2
        )
        goal_count += 1
        candidate_count += len(candidates)
        if not candidates:
            continue

        # The multi-source BFS gave us EXACT distances, so depth_bound
        # is the true optimal — no separate verification needed.
        rng.shuffle(candidates)
        for puz_str, exact_optimal in candidates:
            if puz_str in accepted_keys:
                continue
            band = classify(exact_optimal)
            if band is None or len(found[band]) >= targets[band]:
                continue
            if all(len(found[b]) >= targets[b] for b in targets):
                break

            found[band].append((puz_str, exact_optimal, num_vehicles))
            accepted_keys.add(puz_str)
            verify_count += 1
            total = sum(len(v) for v in found.values())
            target_total = sum(targets.values())
            elapsed = time.time() - start_time
            print(f'[goals {goal_count:>4}, accepted {verify_count:>4}, '
                  f'{elapsed:>5.0f}s] '
                  f'+{band:>10}  opt={exact_optimal:>3}  veh={num_vehicles:>2}  '
                  f'({total}/{target_total})')

    # Write output
    with open(output, 'w') as fh:
        fh.write('# Generated Rush Hour puzzles (no walls)\n')
        fh.write(f'# Seed: {seed}\n')
        fh.write(f'# Goal states explored: {goal_count}\n')
        fh.write(f'# Candidates verified: {verify_count}\n')
        fh.write(f'# Total puzzles: {sum(len(v) for v in found.values())}\n')
        for band in ['easy', 'medium', 'hard', 'very_hard']:
            fh.write(f'\n# === {band} ({len(found[band])} puzzles) ===\n')
            for puz, opt, veh in sorted(found[band], key=lambda x: x[1]):
                fh.write(f'{puz}  # optimal={opt}, vehicles={veh}\n')

    elapsed = time.time() - start_time
    print()
    print(f'Wrote {sum(len(v) for v in found.values())} puzzles to {output}')
    print(f'Total time: {elapsed:.1f}s, goal states: {goal_count}, '
          f'verifications: {verify_count}')


if __name__ == '__main__':
    main()
