"""
Rush Hour - Congestion Potential Search (CPS)
=============================================
Algorithm:  Gibbs-sampled Markov chain on the Rush Hour state space,
            guided by a congestion-game potential function Phi derived
            from Rosenthal (1973) and Monderer & Shapley (1996).

Two-layer optimisation:

  LAYER 1 - In-search (inside CPS):

    1. Move-efficiency potential  Psi(s,t) = Phi(s) - alpha*Delta_best(s) + beta*t
       The -alpha*Delta_best term rewards states from which a large Phi
       improvement is available next step, while beta*t penalises long
       paths.

    2. Online loop elimination
       Maintains a full-state hash of every accepted board position.
       When the algorithm returns to a previously seen state, the
       entire segment between the two visits is excised immediately.

    3. Blocking-change filter
       Structurally neutral moves are deprioritised.

    4. Minimum sufficient move filter
       Over-movement receives a surcharge.

  LAYER 2 - Post-search (after CPS returns a path):

    Local compression: merge consecutive same-vehicle moves, cancel
    inverse pairs, and replay windows to find shorter sub-sequences.
"""

import math
import random
from collections import deque
from itertools import permutations

# ==============================================================================
#  GLOBAL CONSTANTS & HYPERPARAMETERS
# ==============================================================================
BOARD_SIZE = 6
LARGE_M    = 1000
MAX_DEPTH  = 6

# ==============================================================================
#  PARSING AND UTILITIES
# ==============================================================================
def fill_puzzle(puzzle_str):
    s = ''.join(c for c in puzzle_str if c not in ';, ')
    return [[s[r * BOARD_SIZE + c] for c in range(BOARD_SIZE)]
            for r in range(BOARD_SIZE)]

def extract_vehicles(grid):
    raw = {}
    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            ch = grid[r][c]
            if ch not in {'.', 'o', '*', ' '}:
                raw.setdefault(ch, []).append((r, c))
    vehicles = {}
    for label, cells in raw.items():
        cells.sort()
        rows = [c[0] for c in cells]
        cols = [c[1] for c in cells]
        if len(set(rows)) == 1:
            vehicles[label] = {
                'label': label, 'orientation': 'H',
                'fixed': rows[0], 'pos': min(cols), 'size': len(cells)
            }
        else:
            vehicles[label] = {
                'label': label, 'orientation': 'V',
                'fixed': cols[0], 'pos': min(rows), 'size': len(cells)
            }
    return vehicles

def get_cells(v, pos):
    if v['orientation'] == 'H':
        return [(v['fixed'], pos + i) for i in range(v['size'])]
    return [(pos + i, v['fixed']) for i in range(v['size'])]

def build_grid(vehicles, positions):
    grid = {}
    for lbl, v in vehicles.items():
        for cell in get_cells(v, positions[lbl]):
            grid[cell] = lbl
    return grid

def state_key(positions):
    return tuple(positions[k] for k in sorted(positions))

def print_board(vehicles, positions):
    board = [['.' for _ in range(BOARD_SIZE)] for _ in range(BOARD_SIZE)]
    for lbl, v in vehicles.items():
        for cell in get_cells(v, positions[lbl]):
            board[cell[0]][cell[1]] = lbl
    red = vehicles.get('R')
    for r in range(BOARD_SIZE):
        row_str = ' '.join(board[r])
        if red and r == red['fixed']:
            row_str += '  -> EXIT'
        print(f"  {row_str}")

# ==============================================================================
#  MOVE GENERATION
# ==============================================================================
def generate_moves(vehicles, positions):
    """Generate all legal single-vehicle slides from the current position."""
    grid = build_grid(vehicles, positions)
    moves = []
    for label, v in vehicles.items():
        pos = positions[label]
        for direction in (+1, -1):
            for step in range(1, BOARD_SIZE):
                new_pos = pos + direction * step
                if new_pos < 0 or new_pos + v['size'] - 1 >= BOARD_SIZE:
                    break
                # Check the leading edge for collision
                if v['orientation'] == 'H':
                    lead = (v['fixed'], new_pos + v['size'] - 1) if direction == 1 \
                           else (v['fixed'], new_pos)
                else:
                    lead = (new_pos + v['size'] - 1, v['fixed']) if direction == 1 \
                           else (new_pos, v['fixed'])
                if lead in grid and grid[lead] != label:
                    break
                new_p = dict(positions)
                new_p[label] = new_pos
                moves.append((label, direction * step, new_p))
    return moves


# ==============================================================================
#  CORE POTENTIAL FUNCTION (Phi)
# ==============================================================================
def exit_corridor(red, pos_r, exit_col):
    return frozenset(
        (red['fixed'], col) for col in range(pos_r + red['size'], exit_col + 1)
    )

def in_corridor(v, pos, corridor):
    return any(cell in corridor for cell in get_cells(v, pos))

def steps_to_clear_corridor(v_j, pos_j, corridor):
    best = LARGE_M
    for direction in (+1, -1):
        for delta in range(1, BOARD_SIZE):
            np = pos_j + direction * delta
            if np < 0 or np + v_j['size'] - 1 >= BOARD_SIZE:
                break
            if not in_corridor(v_j, np, corridor):
                best = min(best, delta)
                break
    return best

def steps_to_clear_vehicle(v_j, pos_j, v_i, pos_i):
    cells_i = set(get_cells(v_i, pos_i))
    best = LARGE_M
    for direction in (+1, -1):
        for delta in range(1, BOARD_SIZE):
            np = pos_j + direction * delta
            if np < 0 or np + v_j['size'] - 1 >= BOARD_SIZE:
                break
            if not set(get_cells(v_j, np)) & cells_i:
                best = min(best, delta)
                break
    return best

# ──────────────────────────────────────────────────────────────────────────────
#  HELPERS FOR RICH Φ
# ──────────────────────────────────────────────────────────────────────────────

def _best_clearing_path(v, pos, corridor_set, grid):
    """
    For vehicle v at pos, find the min-delta direction in which v can
    geometrically clear the corridor.  Returns
        (direction, delta, entered_cells_set, occupied_count)
    or None if there is no in-bounds clearing path.
    occupied_count = cells in entered_cells currently held by non-v vehicles.
    """
    label       = v['label']
    current_set = set(get_cells(v, pos))
    best        = None
    for direction in (+1, -1):
        for delta in range(1, BOARD_SIZE):
            new_pos = pos + direction * delta
            if new_pos < 0 or new_pos + v['size'] - 1 >= BOARD_SIZE:
                break
            new_set = set(get_cells(v, new_pos))
            if not (new_set & corridor_set):
                entered  = new_set - current_set
                occupied = sum(1 for cell in entered
                               if cell in grid and grid[cell] != label)
                cand = (direction, delta, entered, occupied)
                if best is None or (delta, occupied) < (best[1], best[3]):
                    best = cand
                break
    return best


def _has_any_move(v, pos, grid):
    """True iff v can slide at least one cell in either direction."""
    label = v['label']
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
        if first not in grid or grid[first] == label:
            return True
    return False


def _deps_closure(j_label, vehicles, positions, corridor_set, grid,
                  seen=None, depth=0, max_depth=4):
    """
    Transitive set of vehicles (including j) that must move for j to
    clear its best clearing path.  Depth-bounded.
    """
    if seen is None:
        seen = set()
    if j_label in seen or depth > max_depth:
        return set()
    seen   = seen | {j_label}
    result = {j_label}
    v_j    = vehicles[j_label]
    pos_j  = positions[j_label]
    path   = _best_clearing_path(v_j, pos_j, corridor_set, grid)
    if path is None:
        return result
    _, _, entered, _ = path
    for cell in entered:
        if cell in grid and grid[cell] != j_label:
            k = grid[cell]
            if k not in seen:
                result |= _deps_closure(k, vehicles, positions,
                                        corridor_set, grid,
                                        seen, depth + 1, max_depth)
    return result


# ──────────────────────────────────────────────────────────────────────────────
#  RICH Φ POTENTIAL
# ──────────────────────────────────────────────────────────────────────────────

# Weights for the ten Φ terms.  Starting points from the design doc.
W_B, W_C, W_E, W_M, W_D, W_T, W_G, W_L = 1.0, 1.0, 0.3, 3.0, 2.0, 5.0, 2.0, 0.1


def compute_phi(vehicles, positions, red_label, exit_col):
    """
    Rich congestion potential

        Φ = d_R + κ + W_B·B + W_C·C + W_E·E + W_M·M + W_D·D
                    + W_T·T + W_G·G + W_L·ℓ

    Terms
        d_R : red distance to exit
        κ   : corridor cells occupied by non-red vehicles
        B   : number of distinct corridor blockers
        C   : sum of min clearing distances over blockers
              (BOARD_SIZE penalty if a blocker has no clearing path)
        E   : occupied cells along blockers' best clearing paths
        M   : corridor blockers with zero legal single-cell moves
        D   : size of the transitive dependency closure (depth-bounded)
        T   : mutual-blocking pairs among corridor blockers
        G   : corridor blockers with no empty adjacent cell in either
              direction (zero adjacent-gap)
        ℓ   : occupied cells in corridor ∪ blockers' clearing channels

    Φ(s) = 0  ⟺  the red car has exited.
    """
    red       = vehicles[red_label]
    pos_r     = positions[red_label]
    red_front = pos_r + red['size'] - 1

    d_R = max(0, exit_col - red_front)
    if d_R == 0:
        return 0.0

    grid           = build_grid(vehicles, positions)
    fixed_row      = red['fixed']
    corridor_cells = [(fixed_row, c)
                      for c in range(pos_r + red['size'], exit_col + 1)]
    corridor_set   = set(corridor_cells)

    # κ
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

    # C
    C_term = sum(p[1] if p is not None else BOARD_SIZE
                 for p in best_paths.values())

    # E
    E_term = sum(p[3] for p in best_paths.values() if p is not None)

    # M
    M_term = sum(1 for lbl in blockers
                 if not _has_any_move(vehicles[lbl], positions[lbl], grid))

    # D
    closure = set()
    for lbl in blockers:
        closure |= _deps_closure(lbl, vehicles, positions, corridor_set, grid)
    D_term = len(closure)

    # T: mutual-blocking pairs among corridor blockers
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

    # G: blockers with no empty adjacent cell in either direction
    G_term = 0
    for lbl in blockers:
        v   = vehicles[lbl]
        pos = positions[lbl]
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

    # ℓ: occupied cells in corridor ∪ blocker channels
    useful_region = set(corridor_set)
    for p in best_paths.values():
        if p is not None:
            useful_region |= p[2]
    ell_term = sum(1 for cell in useful_region
                   if cell in grid and grid[cell] != red_label)

    return float(
        d_R + kappa
        + W_B * B_term
        + W_C * C_term
        + W_E * E_term
        + W_M * M_term
        + W_D * D_term
        + W_T * T_term
        + W_G * G_term
        + W_L * ell_term
    )


# ==============================================================================
#  PHI CACHE - avoids recomputing Phi for states we've already scored
# ==============================================================================
class PhiCache:
    """LRU-style cache for Phi values keyed by state_key."""
    def __init__(self, vehicles, red_label, exit_col, maxsize=100000):
        self.vehicles  = vehicles
        self.red_label = red_label
        self.exit_col  = exit_col
        self.cache     = {}
        self.maxsize   = maxsize

    def get(self, positions):
        key = state_key(positions)
        if key in self.cache:
            return self.cache[key]
        val = compute_phi(self.vehicles, positions,
                          self.red_label, self.exit_col)
        if len(self.cache) >= self.maxsize:
            # evict oldest quarter
            keys = list(self.cache.keys())
            for k in keys[:len(keys)//4]:
                del self.cache[k]
        self.cache[key] = val
        return val


# ==============================================================================
#  SURCHARGES
# ==============================================================================
def is_neutral(label, new_pos, vehicles, positions, red_label, exit_col):
    """Return True if moving `label` changes no blocking relationship."""
    red  = vehicles[red_label]
    corr = exit_corridor(red, positions[red_label], exit_col)
    v    = vehicles[label]

    if in_corridor(v, positions[label], corr) or \
       in_corridor(v, new_pos[label], corr):
        return False

    for bl_label, bl_v in vehicles.items():
        if bl_label == red_label:
            continue
        if not in_corridor(bl_v, positions[bl_label], corr):
            continue
        pos_b = positions[bl_label]
        for direction in (+1, -1):
            for delta in range(1, BOARD_SIZE):
                np = pos_b + direction * delta
                if np < 0 or np + bl_v['size'] - 1 >= BOARD_SIZE:
                    break
                if not in_corridor(bl_v, np, corr):
                    entering = set(get_cells(bl_v, np)) - set(get_cells(bl_v, pos_b))
                    if any(cell in get_cells(v, positions[label])
                           for cell in entering):
                        return False
                    break
    return True

def over_move_surcharge(label, delta, new_pos, vehicles, current,
                        red_label, exit_col, lam, phi_cache):
    """Penalise sliding further than necessary."""
    OVER_MOVE_FACTOR = 3
    abs_delta = abs(delta)
    if abs_delta <= 1:
        return 0.0
    direction = 1 if delta > 0 else -1
    target_phi = phi_cache.get(new_pos)

    min_sufficient = abs_delta
    for smaller in range(1, abs_delta):
        trial = dict(current)
        trial[label] = current[label] + direction * smaller
        if trial[label] < 0 or \
           trial[label] + vehicles[label]['size'] - 1 >= BOARD_SIZE:
            break
        if phi_cache.get(trial) <= target_phi:
            min_sufficient = smaller
            break
    return lam * (abs_delta - min_sufficient) * OVER_MOVE_FACTOR


# ==============================================================================
#  GOAL TEST
# ==============================================================================
def is_goal(vehicles, positions, red_label, exit_col):
    red = vehicles[red_label]
    return positions[red_label] + red['size'] - 1 >= exit_col


# ==============================================================================
#  CPS SOLVER - Gibbs + M-H + Loop Excision + Restarts
# ==============================================================================
def solve_cps(vehicles, start_pos, red_label, exit_col,
              max_steps=80000, seed=42, verbose=True,
              global_blacklist=None, tabu_window=60,
              surcharges=None):
    """
    Congestion Potential Search with:
      - Psi(s,t) potential with CLAMPED step penalty
      - Gibbs sampling with log-sum-exp numerical stability
      - Metropolis-Hastings acceptance (disabled on plateaus)
      - Online loop elimination + temperature reheat on loop detection
      - Tabu filter to prevent immediate reversal ping-pong
      - Aggressive plateau exploration mode

    `surcharges` (dict or None): which Ψ surcharges to apply. Keys are
    'novelty', 'tabu', 'blacklist', 'neutral', 'overmove'; values are
    bools. None (default) enables all of them — original behavior.
    """
    # Default: all surcharges enabled (matches original behavior).
    if surcharges is None:
        surcharges = {'novelty':   True,
                      'tabu':      True,
                      'blacklist': True,
                      'neutral':   True,
                      'overmove':  True}
    phi_cache = PhiCache(vehicles, red_label, exit_col)

    # ── Hyperparameters ────────────────────────────────────────────────
    alpha      = 0.5      # Reward weight for Delta_best
    beta_scale = 0.05     # Very soft step penalty — exploration first

    # ── Compute initial calibration ────────────────────────────────────
    phi_0 = phi_cache.get(start_pos)
    MAX_EXPECTED = max(300, phi_0 * 3)
    lam   = phi_0 / MAX_EXPECTED if phi_0 > 0 else 0.01
    beta  = beta_scale * lam

    # Clamp the step penalty so it never exceeds half phi_0
    max_step_penalty = phi_0 * 0.5

    # ── Calibrate T0 from uphill moves ─────────────────────────────────
    moves0 = generate_moves(vehicles, start_pos)
    phis0  = [phi_cache.get(np) for _, _, np in moves0]
    uphill = [p - phi_0 for p in phis0 if p > phi_0]
    # Calibrate T0 from the *median* uphill ΔΦ at p=0.8.  Using max()
    # was letting a single pathological neighbour (e.g. a move into a
    # deeply blocked corridor) inflate T0 by orders of magnitude, which
    # made the Gibbs distribution nearly uniform and prevented any
    # directional progress.  Median is robust to those outliers.
    if uphill:
        uphill_sorted = sorted(uphill)
        median_uphill = uphill_sorted[len(uphill_sorted) // 2]
        T0 = median_uphill / abs(math.log(0.8))
    else:
        T0 = max(phi_0 * 2.0, 20.0)
    T0 = max(T0, 20.0)   # high floor for dense boards

    if verbose:
        print(f"\n  Phi(s0)  = {phi_0:.1f}")
        print(f"  lambda   = {lam:.4f}")
        print(f"  beta     = {beta:.4f}")
        print(f"  T0       = {T0:.2f}")
        print(f"  vehicles = {len(vehicles)}")
        print()

    # ── Solver state ───────────────────────────────────────────────────
    random.seed(seed)
    current   = dict(start_pos)
    cur_phi   = phi_0
    path      = [dict(current)]
    seen      = {state_key(current): 0}
    last_move = None
    t_reheat  = 0
    loops_removed   = 0
    stall_counter   = 0
    best_phi_seen   = phi_0
    steps_since_progress = 0

    # Short-term tabu of recently visited state keys.  Distinct from the
    # `seen` dict (which tracks the full accepted path for loop elision)
    # — the tabu is a rolling window that surcharges moves back into
    # very recently visited states, breaking medium-length oscillations
    # (e.g. A→B→C→A) that loop elision catches exactly but the sampler
    # keeps recreating at low temperature.
    recent_tabu = deque(maxlen=tabu_window)
    recent_tabu.append(state_key(current))

    # Cross-seed blacklist: states that previous seeds fully explored
    # without reaching the goal.  Used as a weak surcharge so later
    # seeds are nudged away from regions that have already been
    # unproductive, without being forbidden outright.
    blacklist = global_blacklist if global_blacklist is not None else set()
    local_blacklist = set()   # this seed's contribution to the next one

    for t in range(1, max_steps + 1):
        # ── Temperature with reheat (moderate cooling: t/10 divisor) ───
        dt = t - t_reheat
        T  = T0 / math.log(1 + max(dt, 1) / 10.0)

        # ── Goal check ─────────────────────────────────────────────────
        if is_goal(vehicles, current, red_label, exit_col):
            if verbose:
                print(f"  [step {t}] SOLVED in {len(path)-1} move(s)  "
                      f"({loops_removed} loops eliminated)")
            return path

        # ── Generate moves ─────────────────────────────────────────────
        moves = generate_moves(vehicles, current)
        if not moves:
            if verbose:
                print("  No legal moves.")
            return None

        # ── Tabu: block immediate reversal ─────────────────────────────
        if last_move is not None:
            last_lbl, last_d = last_move
            filtered = [(lbl, d, np) for lbl, d, np in moves
                        if not (lbl == last_lbl and d == -last_d)]
            if filtered:
                moves = filtered

        # ── Score all neighbours ───────────────────────────────────────
        phis    = [phi_cache.get(np) for _, _, np in moves]
        phi_min = min(phis)
        d_best  = max(0.0, cur_phi - phi_min)

        # PLATEAU DETECTION: a state counts as "on a plateau" when the
        # best available Φ drop is small relative to cur_phi (not just
        # strictly zero).  The asymmetric case — state A (Φ=144) has
        # no drop (plateau) but neighbouring state B (Φ=157) has a drop
        # of 13 to A and is therefore NOT detected as plateau, so the
        # sampler greedily goes B→A and oscillates — is fixed by
        # treating any drop smaller than 2% of cur_phi as a plateau.
        plateau_threshold = max(1.0, cur_phi * 0.02)
        on_plateau = (d_best <= plateau_threshold)

        if on_plateau:
            step_penalty = 0.0
            T_eff = max(T, T0 * 0.8)  # keep temperature high
        else:
            step_penalty = min(beta * len(path), max_step_penalty)
            T_eff = T

        cur_lam = max(cur_phi / MAX_EXPECTED, lam * 0.1)
        NEUTRAL_SURCHARGE = cur_lam * 2 if not on_plateau else 0.0

        # Tabu / blacklist surcharges scale with λ so they remain
        # meaningful relative to Φ changes.  TABU_SURCHARGE is strong
        # (breaks medium cycles); BLACKLIST_SURCHARGE is weak (a nudge
        # away from dead regions, not a ban).
        TABU_SURCHARGE      = cur_lam * 5
        BLACKLIST_SURCHARGE = cur_lam * 1

        # Novelty bonus (R6: decay near the goal).
        # Strong early when Φ is near Φ₀ (chain is on the opening
        # plateau and needs to be pushed outward).  Decays toward 0
        # as cur_phi drops, so the end-game can freely retract
        # vehicles if that shortens the path — exactly the scenario
        # the static novelty bias was distorting before.
        phi_ratio = min(1.0, cur_phi / max(phi_0, 1e-9))
        NOVELTY_WEIGHT = max(0.5, cur_lam * 8) * phi_ratio

        raw_scored = []
        for (label, delta, new_pos), nphi in zip(moves, phis):
            psi  = nphi - alpha * d_best + step_penalty
            nsk  = state_key(new_pos)

            # Novelty: subtract a bonus proportional to total
            # displacement from the initial configuration.
            if surcharges['novelty']:
                disp = sum(abs(new_pos[lbl] - start_pos[lbl]) for lbl in new_pos)
                psi -= NOVELTY_WEIGHT * disp

            # Always-on surcharges: these fight revisitation regardless
            # of plateau status, which is the entire point — plateau
            # mode alone was not stopping A→B→A style reversion.
            if surcharges['tabu'] and nsk in recent_tabu:
                psi += TABU_SURCHARGE
            if surcharges['blacklist'] and nsk in blacklist:
                psi += BLACKLIST_SURCHARGE

            # Surcharges only when NOT on a plateau
            if not on_plateau:
                if surcharges['neutral']:
                    if is_neutral(label, new_pos, vehicles, current,
                                  red_label, exit_col):
                        psi += NEUTRAL_SURCHARGE
                if surcharges['overmove']:
                    psi += over_move_surcharge(label, delta, new_pos, vehicles,
                                               current, red_label, exit_col,
                                               cur_lam, phi_cache)

            raw_scored.append((nphi, psi, label, delta, new_pos))

        # ── Gibbs sampling (log-sum-exp stable) ────────────────────────
        min_psi = min(s[1] for s in raw_scored)
        scored  = []
        for nphi, psi, label, delta, new_pos in raw_scored:
            w = math.exp(-(psi - min_psi) / max(T_eff, 1e-9))
            scored.append((w, nphi, psi, label, delta, new_pos))

        Z     = sum(s[0] for s in scored)
        probs = [(s[0] / Z,) + s[1:] for s in scored]

        # Sample
        r_val  = random.random()
        cum    = 0.0
        chosen = probs[-1]
        for entry in probs:
            cum += entry[0]
            if r_val <= cum:
                chosen = entry
                break

        _, new_phi, new_psi, label, delta, new_pos = chosen

        # ── Metropolis-Hastings acceptance ─────────────────────────────
        # On plateaus: ALWAYS accept (the Gibbs distribution already
        # handles the weighting, and rejecting on flat terrain causes
        # the solver to freeze).
        if on_plateau:
            accept = True
        else:
            cur_psi_eval = cur_phi - alpha * d_best + step_penalty
            delta_psi    = new_psi - cur_psi_eval
            if delta_psi <= 0:
                accept = True
            else:
                accept = random.random() < math.exp(
                    -delta_psi / max(T_eff, 1e-9))

        if not accept:
            stall_counter += 1
            # Aggressive reheat if stalled (pure rejection loop)
            if stall_counter > 1000:
                t_reheat = t
                stall_counter = 0
            continue

        stall_counter = 0
        # steps_since_progress counts ACCEPTED moves that did not
        # improve best_phi_seen — it fires on plateau oscillation where
        # every move gets accepted but Φ never actually drops.  The
        # previous version only incremented it on rejections, which
        # meant plateau oscillation (all-accept) never triggered it.
        steps_since_progress += 1

        # ── Loop elimination (SHORT LOOPS ONLY) ─────────────────────────
        # On dense boards, the solver MUST traverse long winding paths
        # through states it has visited before.  Excising 20+ move
        # segments destroys the exploration.  Only remove SHORT loops
        # (<=10 moves) which are genuine ping-pong oscillations.
        sk = state_key(new_pos)
        MAX_LOOP_EXCISE = 10  # only cut loops shorter than this

        if sk in seen:
            loop_start = seen[sk]
            loop_len   = len(path) - loop_start

            if loop_len <= MAX_LOOP_EXCISE:
                # Short loop — excise it
                path = path[:loop_start + 1]
                seen = {state_key(path[i]): i for i in range(len(path))}
                loops_removed += 1
                t_reheat  = t
                last_move = None
            else:
                # Long "loop" — this is actually exploration through
                # a revisited state.  Keep the path, just update the
                # seen index to point to the new occurrence.
                path.append(new_pos)
                seen[sk] = len(path) - 1
                last_move = (label, delta)
        else:
            path.append(new_pos)
            seen[sk] = len(path) - 1
            last_move = (label, delta)

        # Path trimming removed: with the richer Φ converging quickly,
        # paths stay manageable, and trimming from the front destroys
        # the record of the early solve moves — which is exactly what
        # the post-search compression step needs.  Memory is negligible
        # for paths under a few tens of thousands of states.

        current = new_pos
        cur_phi = new_phi
        recent_tabu.append(state_key(current))
        local_blacklist.add(state_key(current))

        # Track best phi for stall detection.  When we have been
        # accepting moves for a long time without beating best_phi_seen,
        # perturb: reheat, clear tabu/last_move, and take a short random
        # walk (kick) to physically displace from the current basin.
        # Just reheating was not enough because the blacklist/tabu keeps
        # drawing the sampler back to nearby low-Φ states that are
        # themselves part of the stuck region.
        if cur_phi < best_phi_seen:
            best_phi_seen = cur_phi
            steps_since_progress = 0
        elif steps_since_progress > 600:
            # Stagnation: reheat, clear tabu, and take a kick-walk of
            # legal single-cell moves from the current state.  Every
            # step appends one (label, delta) transition so the path
            # remains a legal move sequence, which is essential for
            # post-search compression to work.  (An earlier version
            # warped to an elite state, but that inserted a non-
            # neighbour into the path — invalidating compression.)
            t_reheat  = t
            last_move = None
            steps_since_progress = 0

            # R7: adaptive kick length.  Use long kicks only when we are
            # still near Φ₀ (still struggling on the opening plateau);
            # use short kicks once real progress has been made, so the
            # cleanup phase is not polluted with 30 random moves per
            # stagnation.
            progress_ratio = 1.0 - best_phi_seen / max(phi_0, 1e-9)
            if progress_ratio < 0.3:
                kick_lo, kick_hi = 15, 30    # deep plateau — long kick
            elif progress_ratio < 0.7:
                kick_lo, kick_hi = 6, 14     # some progress — medium
            else:
                kick_lo, kick_hi = 2, 5      # near goal — short kick

            for _ in range(random.randint(kick_lo, kick_hi)):
                kick_moves = generate_moves(vehicles, current)
                if not kick_moves:
                    break
                # Prefer moves to non-tabu states, biased outward from start
                fresh = [m for m in kick_moves
                         if state_key(m[2]) not in recent_tabu]
                pool = fresh if fresh else kick_moves
                cur_disp = sum(abs(current[lbl] - start_pos[lbl])
                               for lbl in current)
                outward = [m for m in pool
                           if sum(abs(m[2][lbl] - start_pos[lbl])
                                  for lbl in m[2]) >= cur_disp]
                pool = outward if outward else pool
                _, _, np_move = random.choice(pool)
                current = np_move
                cur_phi = phi_cache.get(current)
                recent_tabu.append(state_key(current))
                local_blacklist.add(state_key(current))
                path.append(dict(current))
                seen[state_key(current)] = len(path) - 1

        # Progress reporting
        if verbose and t % 5000 == 0:
            print(f"  [step {t}] path={len(path)-1}  "
                  f"Phi={cur_phi:.0f}  best={best_phi_seen:.0f}  "
                  f"T={T_eff:.1f}  loops={loops_removed}"
                  f"{'  PLATEAU' if on_plateau else ''}")

    if verbose:
        print(f"  Max steps ({max_steps}) reached.  "
              f"path={len(path)-1}  Phi={cur_phi:.0f}")
    # Fold this seed's visited states into the blacklist so the
    # caller can pass them to the next seed.  We mutate the set
    # the caller gave us (if any) so the accumulation is automatic.
    if global_blacklist is not None:
        global_blacklist.update(local_blacklist)
    return None


# ==============================================================================
#  MULTI-SEED WRAPPER
# ==============================================================================
def solve(vehicles, start_pos, red_label, exit_col,
          max_seeds=10, steps_per_seed=80000, verbose=True,
          best_of_n=None, surcharges=None):
    """
    Run CPS with multiple seeds.

    R1 (best-of-N seeds): instead of returning the first raw solution,
    collect solutions from multiple successful seeds, compress each,
    and return the shortest compressed path.  `best_of_n` controls how
    many *successful* seeds to collect before stopping (default: all
    seeds up to max_seeds).  A larger value gives a higher-quality
    solution at linear compute cost.
    """
    if best_of_n is None:
        best_of_n = max_seeds

    shared_blacklist = set()
    candidates = []                 # list of (compressed_len, compressed_path, raw_len, seed)

    # Run each seed quietly (verbose=False for solve_cps), print a
    # single compact line per seed showing the result.  Before this,
    # each seed dumped its own header + progress lines, which created
    # the "jumbled" wall of output the user was seeing.
    for seed in range(max_seeds):
        result = solve_cps(vehicles, start_pos, red_label, exit_col,
                           max_steps=steps_per_seed, seed=seed,
                           verbose=False,
                           global_blacklist=shared_blacklist,
                           surcharges=surcharges)
        if result is None:
            if verbose:
                print(f"  seed {seed:>2}: FAILED within "
                      f"{steps_per_seed} steps")
            continue
        compressed = compress_path(vehicles, result, verbose=False)
        if verbose:
            print(f"  seed {seed:>2}: raw {len(result)-1:>5}  →  "
                  f"compressed {len(compressed)-1:>3}")
        candidates.append((len(compressed) - 1, compressed,
                           len(result) - 1, seed))
        if len(candidates) >= best_of_n:
            break

    if not candidates:
        return None

    candidates.sort(key=lambda x: x[0])
    best_len, best_path, best_raw, best_seed = candidates[0]
    if verbose:
        print(f"\n=== Best of {len(candidates)} solutions: seed {best_seed} "
              f"with {best_len} moves (raw {best_raw}) ===")
    return best_path


# ==============================================================================
#  POST-SEARCH COMPRESSION
# ==============================================================================
def _diff_moves(pos_a, pos_b):
    return [(lbl, pos_b[lbl] - pos_a[lbl])
            for lbl in sorted(pos_a) if pos_b[lbl] != pos_a[lbl]]

def _apply_move(vehicles, positions, label, delta):
    v       = vehicles[label]
    pos     = positions[label]
    new_pos = pos + delta
    if new_pos < 0 or new_pos + v['size'] - 1 >= BOARD_SIZE:
        return None
    # Build grid excluding the moving vehicle
    grid = {}
    for lbl, veh in vehicles.items():
        if lbl == label:
            continue
        for cell in get_cells(veh, positions[lbl]):
            grid[cell] = lbl
    # Sweep through intermediate positions
    direction = 1 if delta > 0 else -1
    for step in range(1, abs(delta) + 1):
        mid = pos + direction * step
        if v['orientation'] == 'H':
            lead = (v['fixed'], mid + v['size'] - 1) if direction == 1 \
                   else (v['fixed'], mid)
        else:
            lead = (mid + v['size'] - 1, v['fixed']) if direction == 1 \
                   else (mid, v['fixed'])
        if lead in grid:
            return None
    result = dict(positions)
    result[label] = new_pos
    return result

def _replay(vehicles, move_list, start_positions):
    states  = [dict(start_positions)]
    current = dict(start_positions)
    for label, delta in move_list:
        result = _apply_move(vehicles, current, label, delta)
        if result is None:
            return None
        current = result
        states.append(dict(current))
    return states

def compress_path(vehicles, path, verbose=True):
    """Apply merge, cancel, and window-replay compression strategies."""

    def _merge_consecutive(p):
        changed = False
        i = 0
        while i < len(p) - 2:
            da_list = _diff_moves(p[i], p[i + 1])
            db_list = _diff_moves(p[i + 1], p[i + 2])
            if len(da_list) == 1 and len(db_list) == 1:
                lbl_a, da = da_list[0]
                lbl_b, db = db_list[0]
                if lbl_a == lbl_b and (da > 0) == (db > 0):
                    trial = _apply_move(vehicles, p[i], lbl_a, da + db)
                    if trial is not None and \
                       state_key(trial) == state_key(p[i + 2]):
                        p.pop(i + 1)
                        changed = True
                        continue
            i += 1
        return changed

    def _cancel_inverse(p):
        """
        Cancel a pair +d / −d on the same vehicle with no intermediate
        moves of that vehicle between them.  Correctness: replay the
        intermediate moves from p[i] (skipping the cancelled pair) and
        splice ONLY if the replay succeeds AND lands on p[j+1].  This
        catches cases where an intermediate move relied on the vehicle
        being temporarily out of the way; if we put it back, that move
        may become illegal and the cancellation must be rejected.
        """
        changed = False
        i = 0
        while i < len(p) - 2:
            da_list = _diff_moves(p[i], p[i + 1])
            if len(da_list) != 1:
                i += 1
                continue
            lbl, d_i = da_list[0]
            for j in range(i + 1, min(i + 50, len(p) - 1)):
                db_list = _diff_moves(p[j], p[j + 1])
                if len(db_list) != 1:
                    continue
                lbl_j, d_j = db_list[0]
                if lbl_j == lbl and d_j == -d_i:
                    # Any intermediate move of lbl blocks cancellation
                    touches = any(
                        lbl in [l for l, _ in _diff_moves(p[k], p[k + 1])]
                        for k in range(i + 1, j)
                    )
                    if touches:
                        break
                    # Collect the single-move transitions between i+1 and j
                    moves_between = []
                    bad_transition = False
                    for k in range(i + 1, j):
                        dd = _diff_moves(p[k], p[k + 1])
                        if len(dd) != 1:
                            bad_transition = True
                            break
                        moves_between.append(dd[0])
                    if bad_transition:
                        break
                    # Replay from p[i] and require it lands at p[j+1]
                    replayed = _replay(vehicles, moves_between, p[i])
                    if replayed is None:
                        break
                    if state_key(replayed[-1]) != state_key(p[j + 1]):
                        break
                    p[:] = p[:i + 1] + replayed[1:] + p[j + 2:]
                    changed = True
                    break
                elif lbl_j == lbl:
                    break
            i += 1
        return changed

    def _window(p, max_window=8):    # R2: modestly deeper window
        changed = False
        window_size = 3
        while window_size <= max_window:
            improved = False
            i = 0
            while i + window_size < len(p):
                j     = i + window_size
                s_in  = p[i]
                s_out = p[j]
                net   = {lbl: s_out[lbl] - s_in[lbl]
                         for lbl in s_in if s_out[lbl] != s_in[lbl]}
                if not net or len(net) >= window_size:
                    i += 1
                    continue
                best_seq = None
                for perm in permutations(net.items()):
                    states = _replay(vehicles, list(perm), s_in)
                    if states is not None and \
                       state_key(states[-1]) == state_key(s_out):
                        if best_seq is None or len(perm) < len(best_seq):
                            best_seq = list(perm)
                if best_seq is not None and len(best_seq) < (j - i):
                    new_states = _replay(vehicles, best_seq, s_in)
                    if new_states is not None:
                        p[i:j + 1] = new_states
                        changed  = True
                        improved = True
                        continue
                i += 1
            if not improved:
                window_size += 1
        return changed

    def _greedy_prune(p):
        """
        R4: Greedy move-pruning.  For each position i, try removing
        move i and replaying moves i+1..end from p[i-1].  If the replay
        is legal and ends at p[-1] (same goal state), the move at i is
        redundant and can be deleted.  Runs until no move is removable.
        This directly targets kick-walk residue and any move that
        turned out to be unnecessary for the final solution.

        Skipped on very long paths (> 300 moves) — at that scale the
        cheap passes haven't converged yet and O(n²·n) pruning would
        cost minutes.  After merge/cancel/window finish, paths are
        typically well under this threshold.
        """
        if len(p) > 300:
            return False
        changed = False
        i = 1
        while i < len(p) - 1:
            # Build the move sequence after position i
            later_moves = []
            bad = False
            for k in range(i, len(p) - 1):
                dd = _diff_moves(p[k], p[k + 1])
                if len(dd) != 1:
                    bad = True
                    break
                later_moves.append(dd[0])
            if bad or not later_moves:
                i += 1
                continue
            # Drop the move that WOULD have happened at p[i-1]→p[i]
            # by replaying p[i]→p[i+1], p[i+1]→p[i+2], ... from p[i-1].
            # In other words: move at index i-1..i is being skipped;
            # moves starting from later_moves[1:] are the rest.
            skipped_moves = later_moves[1:]   # skip the move INTO p[i]
            if not skipped_moves:
                i += 1
                continue
            replayed = _replay(vehicles, skipped_moves, p[i - 1])
            if replayed is not None and \
               state_key(replayed[-1]) == state_key(p[-1]):
                # The move at i-1..i was unnecessary: prune it
                p[:] = p[:i - 1 + 1] + replayed[1:]
                changed = True
                # do not advance i; re-check the new index
                continue
            i += 1
        return changed

    raw_len    = len(path) - 1
    compressed = [dict(s) for s in path]

    # Two-level loop: first run the cheap passes (merge / cancel /
    # window) to fixed point — these shrink a 2000-move raw path to
    # typically <100 moves very quickly.  Only THEN run the O(n²)
    # greedy prune.  If the prune finds anything, the cheap passes
    # may unlock further improvements, so we loop outside.
    while True:
        # Inner fixed point over cheap passes
        while True:
            if _merge_consecutive(compressed):
                continue
            if _cancel_inverse(compressed):
                continue
            if _window(compressed):
                continue
            break
        # Now run the expensive O(n²) R4 pass on the already-short path
        if not _greedy_prune(compressed):
            break

    final_len = len(compressed) - 1
    if verbose:
        print(f"\n  Compression: {raw_len} -> {final_len} moves "
              f"(saved {raw_len - final_len})")
    return compressed


# ==============================================================================
#  MAIN
# ==============================================================================
if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding='utf-8')

    print("Rush Hour — Congestion Potential Search")
    print("Enter a 36-character puzzle string  ('.' for empty, 'R' for red car).")
    print("Rows are read left-to-right, top-to-bottom.")
    puzzle_str = input("Puzzle: ").strip()

    # Accept optional row separators for readability; strip whitespace/commas/semicolons
    cleaned = ''.join(c for c in puzzle_str if c not in ' ,;\n\r\t')
    if len(cleaned) != 36:
        print(f"ERROR: expected 36 characters after stripping separators, got {len(cleaned)}.")
        sys.exit(1)

    g = fill_puzzle(cleaned)
    v = extract_vehicles(g)
    if 'R' not in v:
        print("ERROR: no red car 'R' found in the puzzle.")
        sys.exit(1)

    p = {l: v[l]['pos'] for l in v}

    print("\n" + "=" * 60)
    print("  INITIAL STATE")
    print("=" * 60)
    print(f"  Vehicles: {sorted(v.keys())}")
    print(f"  Red car row: {v['R']['fixed'] + 1}")
    print_board(v, p)

    # solve() already returns the best *compressed* path across seeds
    # (R1 orchestration compresses each successful seed and picks the
    # shortest), so we do NOT compress again here — double compression
    # was producing redundant output and, in rare cases, corrupting
    # transitions that then printed with repeated step numbers.
    compressed = solve(v, p, 'R', 5, max_seeds=10, steps_per_seed=80000)

    if compressed is None:
        print("  FAILED to solve puzzle.")
        sys.exit(1)

    # Validate the returned path BEFORE printing it — any multi-vehicle
    # transition is a bug, and should be flagged rather than silently
    # printed with repeated step numbers.
    total_moves   = 0
    bad_steps     = []
    for step in range(len(compressed) - 1):
        diffs = _diff_moves(compressed[step], compressed[step + 1])
        if len(diffs) == 0:
            bad_steps.append((step, 'no-op transition'))
        elif len(diffs) > 1:
            bad_steps.append((step, f'{len(diffs)}-vehicle transition'))
        else:
            total_moves += 1

    print("\n" + "=" * 60)
    print(f"  FINAL SOLUTION: {total_moves} moves")
    print("=" * 60)

    if bad_steps:
        print(f"  WARNING: {len(bad_steps)} invalid transition(s) detected:")
        for step, reason in bad_steps[:5]:
            print(f"    step {step}: {reason}")
        print("  (This indicates a bug in the compression pipeline.)")

    print("\n  Move sequence:")
    move_idx = 0
    for step in range(len(compressed) - 1):
        diffs = _diff_moves(compressed[step], compressed[step + 1])
        if len(diffs) != 1:
            continue   # already flagged above
        lbl, d = diffs[0]
        veh    = v[lbl]
        dirn   = ("right" if d > 0 else "left") if veh['orientation'] == 'H' \
                 else ("down" if d > 0 else "up")
        move_idx += 1
        print(f"    {move_idx:>3}. {lbl} {dirn} x{abs(d)}")

    print("\n" + "=" * 60)
    print("  FINAL STATE")
    print("=" * 60)
    print_board(v, compressed[-1])