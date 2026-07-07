# -*- coding: utf-8 -*-
"""
cps_features.py
===============

Compute the 10-feature vector for any Rush Hour state.

This is the "feature extraction" half of the existing compute_phi() in
final_code_optimized.py — same math, same helpers — but it returns the
features themselves (as a 10-dimensional numpy array) instead of summing
them with weights.  Training code multiplies these features by the
weights it's learning; evaluation code can multiply by the final learned
weights.

Feature order (matches §3.1 of ALGORITHM.md and §3.2 weights order):

    [ d_R, κ, B, C, E, M, D, T, G, ℓ ]

At a goal state (d_R == 0) every feature is 0 by construction.
"""
import numpy as np
from final_code_optimized import (
    BOARD_SIZE,
    build_grid,
    get_cells,
    _best_clearing_path,
    _has_any_move,
    _deps_closure,
)

FEATURE_NAMES = ['d_R', 'kappa', 'B', 'C', 'E', 'M', 'D', 'T', 'G', 'ell']
NUM_FEATURES  = len(FEATURE_NAMES)


def compute_features(vehicles, positions, red_label, exit_col):
    """
    Return the 10-feature vector at this state as a numpy array.
    Matches compute_phi()'s computation term-by-term.
    """
    red       = vehicles[red_label]
    pos_r     = positions[red_label]
    red_front = pos_r + red['size'] - 1

    d_R = max(0, exit_col - red_front)
    if d_R == 0:
        return np.zeros(NUM_FEATURES, dtype=np.float64)

    grid           = build_grid(vehicles, positions)
    fixed_row      = red['fixed']
    corridor_cells = [(fixed_row, c)
                      for c in range(pos_r + red['size'], exit_col + 1)]
    corridor_set   = set(corridor_cells)

    # κ — corridor cells occupied by non-red
    kappa = sum(1 for cell in corridor_cells
                if cell in grid and grid[cell] != red_label)

    # Corridor blockers (order-preserving unique)
    blockers = []
    seen_b   = set()
    for cell in corridor_cells:
        if cell in grid:
            lbl = grid[cell]
            if lbl != red_label and lbl not in seen_b:
                seen_b.add(lbl)
                blockers.append(lbl)
    B_term = len(blockers)

    # Best clearing path per blocker
    best_paths = {lbl: _best_clearing_path(
                      vehicles[lbl], positions[lbl], corridor_set, grid)
                  for lbl in blockers}

    # C — sum of minimum clearing distances (BOARD_SIZE penalty if none)
    C_term = sum(p[1] if p is not None else BOARD_SIZE
                 for p in best_paths.values())

    # E — occupied cells along blockers' best clearing paths
    E_term = sum(p[3] for p in best_paths.values() if p is not None)

    # M — blockers with no legal single-cell move
    M_term = sum(1 for lbl in blockers
                 if not _has_any_move(vehicles[lbl], positions[lbl], grid))

    # D — transitive dependency closure size
    closure = set()
    for lbl in blockers:
        closure |= _deps_closure(lbl, vehicles, positions, corridor_set, grid)
    D_term = len(closure)

    # T — mutual-blocking pairs among corridor blockers
    T_term = 0
    for i, a in enumerate(blockers):
        pa = best_paths.get(a)
        if pa is None:
            continue
        a_cells = set(get_cells(vehicles[a], positions[a]))
        for b in blockers[i + 1:]:
            pb = best_paths.get(b)
            if pb is None:
                continue
            b_cells = set(get_cells(vehicles[b], positions[b]))
            a_in_b = any(cell in a_cells for cell in pb[2])
            b_in_a = any(cell in b_cells for cell in pa[2])
            if a_in_b and b_in_a:
                T_term += 1

    # G — blockers with no empty adjacent cell in either direction
    G_term = 0
    for lbl in blockers:
        v       = vehicles[lbl]
        pos     = positions[lbl]
        has_gap = False
        for direction in (+1, -1):
            new_pos = pos + direction
            if new_pos < 0 or new_pos + v['size'] - 1 >= BOARD_SIZE:
                continue
            if direction == +1:
                first = (v['fixed'], new_pos + v['size'] - 1) \
                        if v['orientation'] == 'H' \
                        else (new_pos + v['size'] - 1, v['fixed'])
            else:
                first = (v['fixed'], new_pos) if v['orientation'] == 'H' \
                        else (new_pos, v['fixed'])
            if first not in grid or grid[first] == lbl:
                has_gap = True
                break
        if not has_gap:
            G_term += 1

    # ℓ — occupied cells in corridor ∪ blockers' clearing channels
    useful_region = set(corridor_set)
    for p in best_paths.values():
        if p is not None:
            useful_region |= p[2]
    ell_term = sum(1 for cell in useful_region
                   if cell in grid and grid[cell] != red_label)

    return np.array(
        [d_R, kappa, B_term, C_term, E_term, M_term,
         D_term, T_term, G_term, ell_term],
        dtype=np.float64,
    )


# Hand-tuned weights from §3.2 of ALGORITHM.md, used as:
#   (a) the baseline to compare learned weights against in evaluation,
#   (b) a fixed reference for computing T_b at training start (if that
#       per-puzzle temperature scheme is chosen — currently unused
#       because train_phi.py uses a single T in standardized space).
HAND_TUNED_WEIGHTS = np.array(
    [1.0,   # d_R    (implicit weight)
     1.0,   # κ      (implicit weight)
     1.0,   # B      W_B
     1.0,   # C      W_C
     0.3,   # E      W_E
     3.0,   # M      W_M
     2.0,   # D      W_D
     5.0,   # T      W_T
     2.0,   # G      W_G
     0.1],  # ℓ      W_L
    dtype=np.float64,
)


def verify_against_compute_phi():
    """
    Sanity check: feature_vector · hand_tuned_weights should match
    compute_phi() exactly on the same state.  Used for testing only.
    """
    import random
    from final_code_optimized import (
        fill_puzzle, extract_vehicles, compute_phi,
    )
    puzzle = 'AA.O.BP..OQBPRROQGPXXXQGD...EED...FF'
    grid     = fill_puzzle(puzzle)
    vehicles = extract_vehicles(grid)
    start    = {l: vehicles[l]['pos'] for l in vehicles}
    f        = compute_features(vehicles, start, 'R', 5)
    phi_via_features = float(f @ HAND_TUNED_WEIGHTS)
    phi_existing     = compute_phi(vehicles, start, 'R', 5)
    return phi_via_features, phi_existing


if __name__ == '__main__':
    a, b = verify_against_compute_phi()
    print(f'feature_vector @ hand_tuned: {a}')
    print(f'existing compute_phi:        {b}')
    print(f'agreement: {abs(a - b) < 1e-9}')
