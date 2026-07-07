# -*- coding: utf-8 -*-
"""
train_phi.py
============

Method 2 training: learn the 10 Φ weights from BFS-labelled flashcards
using cross-entropy loss against the Boltzmann distribution over
candidate next states.

Implements the procedure spec'd in `first draft-optimizing weights algorithm.md`:

    forward pass  : Φ(c) = w · f_standardized(c)
                    p(c) = exp(-Φ(c)/T) / Σ exp(-Φ(c')/T)
                    P_good = Σ_{g ∈ G} p(g)
                    L = -log(P_good), averaged across flashcards

    closed-form gradient:
        ∂L/∂w_i = (1/N) · Σ_flashcards (1/T) · (E_q[f_i] - E_p[f_i])
                  + γ · w_i

    update        : w ← w - η · g           (vanilla gradient descent)

Standardisation is computed once over the training corpus's reachable
states.  Temperature T is the natural unit (1.0) in standardised space.

Outputs:
    learned_phi.npz        — learned standardised weights + stats
        w_std              : (10,) learned weights, in standardised feature space
        w_raw              : (10,) equivalent weights for raw features
                              (apply directly inside compute_phi)
        mu                 : (10,) feature means used for standardisation
        sigma              : (10,) feature stds used for standardisation
        loss_history       : per-epoch training loss
        test_loss_history  : per-epoch held-out loss
        config             : training settings as a JSON string

    data/corpus_split.json — train/test puzzle ids (reproducible)

Usage:
    python train_phi.py [--lr 0.01] [--gamma 0.0] [--epochs 200]
                        [--tolerance 1e-5] [--seed 42]
                        [--puzzles-dir data/puzzles]
                        [--output learned_phi.npz]
"""
import argparse
import json
import pickle
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from cps_features import compute_features, NUM_FEATURES, FEATURE_NAMES
from final_code_optimized import fill_puzzle, extract_vehicles


RED_LABEL = 'R'
EXIT_COL  = 5
T_DEFAULT = 1.0   # constant temperature in standardised feature space


# ─────────────────────────────────────────────────────────────────────────────
# Loading + train/test split
# ─────────────────────────────────────────────────────────────────────────────
def load_puzzles(puzzles_dir):
    """Load every puzzle pickle file from a directory."""
    files = sorted(Path(puzzles_dir).glob('puzzle_*.pkl'))
    puzzles = []
    for f in files:
        with f.open('rb') as fh:
            puzzles.append(pickle.load(fh))
    return puzzles


def split_corpus(puzzles, test_fraction=0.2, seed=42, save_path=None):
    """Return (train_puzzles, test_puzzles); optionally save split to JSON."""
    rng = np.random.default_rng(seed)
    n = len(puzzles)
    indices = np.arange(n)
    rng.shuffle(indices)
    n_test = max(1, int(round(n * test_fraction)))
    test_idx = set(int(i) for i in indices[:n_test])
    train = [p for i, p in enumerate(puzzles) if i not in test_idx]
    test  = [p for i, p in enumerate(puzzles) if i in test_idx]
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, 'w') as fh:
            json.dump({
                'seed':       seed,
                'test_fraction': test_fraction,
                'train_ids':  [p['puzzle_id'] for p in train],
                'test_ids':   [p['puzzle_id'] for p in test],
            }, fh, indent=2)
    return train, test


# ─────────────────────────────────────────────────────────────────────────────
# Feature precomputation
# ─────────────────────────────────────────────────────────────────────────────
def precompute_features_for_puzzles(puzzles, verbose=True):
    """
    Compute the 10-feature vector for every state in every puzzle's
    distance_map.  Returns:
        features_array : (N_total_states, 10) numpy array (raw features)
        index_lookup   : dict mapping (puzzle_id, state_key) → row index
    """
    if verbose:
        total_states = sum(len(p['distance_map']) for p in puzzles)
        print(f'Precomputing features for {total_states:,} states '
              f'across {len(puzzles)} puzzles...')

    rows = []
    index_lookup = {}
    t0 = time.time()
    for i_puzzle, puzzle in enumerate(puzzles):
        grid     = fill_puzzle(puzzle['puzzle_string'])
        vehicles = extract_vehicles(grid)
        labels   = puzzle['vehicle_labels']
        pid      = puzzle['puzzle_id']

        for state_key in puzzle['distance_map']:
            positions = dict(zip(labels, state_key))
            feats = compute_features(vehicles, positions, RED_LABEL, EXIT_COL)
            index_lookup[(pid, state_key)] = len(rows)
            rows.append(feats)

        if verbose and (i_puzzle + 1) % 20 == 0:
            dt = time.time() - t0
            print(f'  {i_puzzle + 1:>3}/{len(puzzles)} puzzles, '
                  f'{len(rows):>7,} states, {dt:.1f}s')

    features_array = np.array(rows, dtype=np.float64)
    if verbose:
        dt = time.time() - t0
        print(f'  Done in {dt:.1f}s. Feature array shape: {features_array.shape}')
    return features_array, index_lookup


# ─────────────────────────────────────────────────────────────────────────────
# Build flashcard index lists
# ─────────────────────────────────────────────────────────────────────────────
def build_flashcard_indices(puzzles, index_lookup):
    """
    Convert each puzzle's flashcards into pairs of numpy arrays:
        (good_indices, bad_indices)
    where each index points into the standardised features array.
    """
    flashcards = []
    for puzzle in puzzles:
        pid = puzzle['puzzle_id']
        for fc in puzzle['flashcards']:
            good_idx = np.array(
                [index_lookup[(pid, gk)] for gk in fc['good_keys']],
                dtype=np.int64,
            )
            bad_idx = np.array(
                [index_lookup[(pid, bk)] for bk in fc['bad_keys']],
                dtype=np.int64,
            )
            flashcards.append((good_idx, bad_idx))
    return flashcards


# ─────────────────────────────────────────────────────────────────────────────
# Per-flashcard loss + gradient (vectorised inside one flashcard)
# ─────────────────────────────────────────────────────────────────────────────
def flashcard_loss_and_grad(good_idx, bad_idx, F, w, T):
    """
    Compute per-flashcard loss and gradient contribution.

    Args:
        good_idx : indices of good candidates into F (1D int array)
        bad_idx  : indices of bad candidates into F (1D int array)
        F        : (N_states, 10) standardised feature matrix
        w        : (10,) current weights
        T        : float temperature
    Returns:
        loss (float), grad (10,)
    """
    good_feats = F[good_idx]   # (n_good, 10)
    bad_feats  = F[bad_idx]    # (n_bad, 10)
    all_feats  = np.vstack([good_feats, bad_feats])  # (k, 10)
    n_good     = good_feats.shape[0]

    phi    = all_feats @ w
    scores = -phi / T
    scores = scores - scores.max()       # numerical stability
    unnorm = np.exp(scores)
    Z      = unnorm.sum()
    p      = unnorm / Z

    P_good = p[:n_good].sum()
    # Defend against P_good == 0 (would be -inf log)
    P_good_safe = max(P_good, 1e-15)
    q      = p[:n_good] / P_good_safe

    E_p = p @ all_feats         # (10,)
    E_q = q @ good_feats        # (10,)

    grad = (1.0 / T) * (E_q - E_p)
    loss = -np.log(P_good_safe)
    return loss, grad


def total_loss_and_grad(flashcards, F, w, T, gamma):
    """Average loss + gradient across all flashcards + regularisation."""
    total_loss = 0.0
    total_grad = np.zeros(NUM_FEATURES, dtype=np.float64)
    n = len(flashcards)
    for good_idx, bad_idx in flashcards:
        loss, grad = flashcard_loss_and_grad(good_idx, bad_idx, F, w, T)
        total_loss += loss
        total_grad += grad
    total_loss /= n
    total_grad /= n
    total_loss += 0.5 * gamma * (w @ w)
    total_grad += gamma * w
    return total_loss, total_grad


def evaluate_loss(flashcards, F, w, T):
    """Compute loss only (no gradient) — used on held-out test set."""
    total = 0.0
    for good_idx, bad_idx in flashcards:
        loss, _ = flashcard_loss_and_grad(good_idx, bad_idx, F, w, T)
        total += loss
    return total / len(flashcards)


# ─────────────────────────────────────────────────────────────────────────────
# Driver
# ─────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--lr',           type=float, default=0.01)
    parser.add_argument('--gamma',        type=float, default=0.0)
    parser.add_argument('--epochs',       type=int,   default=200)
    parser.add_argument('--tolerance',    type=float, default=1e-5)
    parser.add_argument('--patience',     type=int,   default=10)
    parser.add_argument('--seed',         type=int,   default=42)
    parser.add_argument('--temperature',  type=float, default=T_DEFAULT)
    parser.add_argument('--puzzles-dir',  default='data/puzzles')
    parser.add_argument('--output',       default='learned_phi.npz')
    parser.add_argument('--split-file',   default='data/corpus_split.json')
    args = parser.parse_args()

    config = vars(args)
    print('Training configuration:')
    for k, v in config.items():
        print(f'  {k}: {v}')
    print()

    # ── Load corpus + split ──────────────────────────────────────────────
    puzzles = load_puzzles(args.puzzles_dir)
    print(f'Loaded {len(puzzles)} puzzles from {args.puzzles_dir}.')
    train, test = split_corpus(puzzles, seed=args.seed,
                                save_path=args.split_file)
    print(f'Split: {len(train)} train / {len(test)} test '
          f'(saved to {args.split_file}).')
    print()

    # ── Feature precomputation (train + test together so indexing aligns) ─
    all_puzzles_used = train + test
    F_raw, index_lookup = precompute_features_for_puzzles(all_puzzles_used)
    print()

    # ── Build flashcard index lists ───────────────────────────────────────
    print('Building flashcard index lists...')
    fc_train = build_flashcard_indices(train, index_lookup)
    fc_test  = build_flashcard_indices(test,  index_lookup)
    print(f'  Train flashcards: {len(fc_train):,}')
    print(f'  Test flashcards:  {len(fc_test):,}')
    print()

    # ── Standardise features using TRAIN-set states only ──────────────────
    # Build a mask of training-set rows in F_raw.
    train_pids = {p['puzzle_id'] for p in train}
    train_rows = [idx for (pid, _), idx in index_lookup.items()
                       if pid in train_pids]
    train_rows = np.array(train_rows, dtype=np.int64)
    F_train_only = F_raw[train_rows]
    mu    = F_train_only.mean(axis=0)
    sigma = F_train_only.std(axis=0)
    sigma = np.where(sigma < 1e-9, 1.0, sigma)   # avoid divide-by-zero
    F = (F_raw - mu) / sigma
    print('Standardisation stats (computed over training-set states):')
    for i, name in enumerate(FEATURE_NAMES):
        print(f'  {name:>6}: mean={mu[i]:>8.4f}  std={sigma[i]:>8.4f}')
    print()

    # ── Training loop ─────────────────────────────────────────────────────
    w = np.zeros(NUM_FEATURES, dtype=np.float64)
    T = args.temperature

    train_history = []
    test_history  = []
    stalled       = 0
    prev_train    = None

    print('Starting training...')
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        train_loss, grad = total_loss_and_grad(fc_train, F, w, T, args.gamma)
        w = w - args.lr * grad
        test_loss = evaluate_loss(fc_test, F, w, T)

        train_history.append(train_loss)
        test_history.append(test_loss)

        if prev_train is not None and abs(prev_train - train_loss) < args.tolerance:
            stalled += 1
        else:
            stalled = 0
        prev_train = train_loss

        dt = time.time() - t0
        if epoch <= 5 or epoch % 10 == 0 or stalled >= args.patience:
            print(f'  epoch {epoch:>4} | train_loss={train_loss:.6f}  '
                  f'test_loss={test_loss:.6f}  '
                  f'grad_norm={np.linalg.norm(grad):.4f}  '
                  f'({dt:.0f}s)')
        if stalled >= args.patience:
            print(f'  Converged: train loss has changed by less than '
                  f'{args.tolerance} for {args.patience} epochs.')
            break

    # ── Convert to raw-feature weights for use in the solver ──────────────
    w_raw = w / sigma
    # offset is constant w_std @ (mu/sigma); it doesn't affect rankings or
    # Boltzmann probabilities, so we drop it.

    print()
    print('Learned weights:')
    print(f"  {'feature':>6}   {'w_std':>10}   {'w_raw':>10}   "
          f"{'hand-tuned':>10}")
    from cps_features import HAND_TUNED_WEIGHTS
    for i, name in enumerate(FEATURE_NAMES):
        print(f'  {name:>6}   {w[i]:>10.4f}   {w_raw[i]:>10.4f}   '
              f'{HAND_TUNED_WEIGHTS[i]:>10.4f}')
    print()

    # ── Save ──────────────────────────────────────────────────────────────
    np.savez(
        args.output,
        w_std=w,
        w_raw=w_raw,
        mu=mu,
        sigma=sigma,
        loss_history=np.array(train_history),
        test_loss_history=np.array(test_history),
        feature_names=np.array(FEATURE_NAMES),
        config=json.dumps(config),
    )
    print(f'Saved learned weights to {args.output}.')


if __name__ == '__main__':
    main()
