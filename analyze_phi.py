# -*- coding: utf-8 -*-
"""Find the ACTUAL solution depth via full BFS."""
import sys, time
sys.stdout.reconfigure(encoding='utf-8')

import importlib.util
spec = importlib.util.spec_from_file_location(
    "fc", r"c:\Users\amala\OneDrive\Documents\Rush Hour\final code.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

puz = 'ABB.C.ADE.CFADERRFGGGH.F..IHJJKKILL.'
g = mod.fill_puzzle(puz)
v = mod.extract_vehicles(g)
start = {l: v[l]['pos'] for l in v}

from collections import deque

visited = {}  # state_key -> (depth, parent_key, move_info)
queue = deque()
sk0 = mod.state_key(start)
visited[sk0] = (0, None, None)
queue.append((start, 0))

start_time = time.time()

print("Full BFS to find minimum solution depth...")
print()

while queue:
    pos, depth = queue.popleft()

    moves = mod.generate_moves(v, pos)
    for lbl, delta, new_pos in moves:
        sk = mod.state_key(new_pos)
        if sk in visited:
            continue
        visited[sk] = (depth + 1, mod.state_key(pos), (lbl, delta))

        # Check if solved
        if mod.is_goal(v, new_pos, 'R', 5):
            elapsed = time.time() - start_time
            print(f"SOLUTION FOUND!")
            print(f"  Minimum moves: {depth + 1}")
            print(f"  States explored: {len(visited)}")
            print(f"  Time: {elapsed:.1f}s")

            # Reconstruct path
            path_moves = []
            key = sk
            while visited[key][1] is not None:
                d, parent, move = visited[key]
                path_moves.append(move)
                key = parent
            path_moves.reverse()
            print(f"\n  Move sequence:")
            for i, (lbl, delta) in enumerate(path_moves):
                veh = v[lbl]
                dirn = ('right' if delta > 0 else 'left') if veh['orientation'] == 'H' else ('down' if delta > 0 else 'up')
                print(f"    {i+1:>3}. {lbl} {dirn} x{abs(delta)}")
            sys.exit(0)

        queue.append((new_pos, depth + 1))

    if len(visited) % 50000 == 0:
        elapsed = time.time() - start_time
        print(f"  {len(visited)} states, depth={depth}, "
              f"queue={len(queue)}, time={elapsed:.1f}s")

elapsed = time.time() - start_time
print(f"NO SOLUTION FOUND.  States: {len(visited)}, Time: {elapsed:.1f}s")
