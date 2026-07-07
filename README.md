# Congestion Potential Search (CPS)

A probabilistic, potential-guided local search that solves Rush Hour puzzles —
**provably distinct from BFS, A\*, and Dijkstra**. Instead of an open set and
level-order expansion, CPS samples moves from a Boltzmann distribution over a
game-theoretic congestion potential, and walks the board toward a solution.

## Idea

Every board state is scored by a **congestion potential** Φ(s) — a measure of how
"stuck" the red car is, built from ten interpretable terms (corridor blockers,
clearing distances, blocking dependencies, mutual blocking, and more). At each
step the solver samples its next move from a Gibbs distribution proportional to
`exp(-(Φ + Ψ)/T)`, where Ψ is a set of move-efficiency surcharges, and accepts it
with a Metropolis–Hastings rule. There is no priority queue, no admissible
heuristic, and no optimality guarantee — the search is a guided stochastic walk,
motivated by potential-game theory (Rosenthal; Monderer–Shapley).

## Architecture — three layers

1. **Base CPS** — the per-move core: Φ + Ψ + five surcharges, Gibbs sampling, and
   Metropolis–Hastings acceptance. Theoretically motivated. (`ALGORITHM.md`)
2. **In-search enhancements** — condition-triggered, not per-move: plateau
   detection, loop excision, stall/reheat, kick-walks, temperature calibration,
   and multi-seed restarts. Empirical fixes for observed failure modes.
   (`search_enhancements.md`)
3. **Post-search compression** — deterministic rewriters (merge, cancel,
   window-replay, greedy-prune) that shorten the found path toward optimal.
   (`post_compression.md`)

## Learning the potential's weights

The ten Φ terms are combined with weights, and those weights are **learned from
data**. A two-phase BFS builds per-puzzle datasets (`build_dataset.py`), and
`train_phi.py` fits the weights by gradient descent — cross-entropy of a Boltzmann
policy against BFS-optimal moves — with the closed-form gradient
`g_i = (1/T)(E_q[f_i] - E_p[f_i]) + γ·w_i`.

## Run it

```bash
python final_code_optimized.py     # prompts for a 36-char puzzle string, solves it

python extract_puzzles.py          # pull puzzles from the rushcards database
python build_dataset.py            # two-phase BFS -> per-puzzle datasets
python train_phi.py                # learn the ten Φ weights
python ablate_psi.py               # 32-combo ablation of the five Ψ surcharges
```

## Reference puzzles

| puzzle string | BFS-optimal |
|---|---|
| `AA.O.BP..OQBPRROQGPXXXQGD...EED...FF` | 9 |
| `..OOOP..ABBP..ARRP..CDEE..CDFF..QQQ.` | 29 |
| `..AOOO..AB..RRCB.XDDCEEXFGHH.XFGII..` | 52 |

## Puzzle format

36 characters read row-major over the 6×6 board: `R` = the red car (on the exit
row), `.` = empty, any other letter = a vehicle (2 or 3 cells).

## Files

| file | role |
|---|---|
| `final_code_optimized.py` | the solver: Φ, Ψ, Gibbs sampling, M–H, enhancements, compression |
| `build_dataset.py` | two-phase BFS → training datasets |
| `train_phi.py` | learns the ten Φ weights |
| `extract_puzzles.py` / `generate_puzzles.py` | build a puzzle corpus |
| `ablate_psi.py` | ablation of the Ψ surcharges |
| `cps_features.py` | feature extraction matching Φ |
| `view_puzzle.py` | markdown viewer for the pickled puzzles |
| `ALGORITHM.md`, `search_enhancements.md`, `post_compression.md`, `PROJECT_CONTEXT.md` | reference docs |
