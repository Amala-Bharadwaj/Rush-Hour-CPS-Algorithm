# -*- coding: utf-8 -*-
"""
view_puzzle.py
==============

Inspect a puzzle pickle file as markdown tables.

Usage:
    python view_puzzle.py <puzzle.pkl>                  → summary
    python view_puzzle.py <puzzle.pkl> --full           → everything
    python view_puzzle.py <puzzle.pkl> --flashcards     → all flashcards (summary)
    python view_puzzle.py <puzzle.pkl> --flashcard N    → detail of flashcard #N
    python view_puzzle.py <puzzle.pkl> --distance-map   → full distance map
    python view_puzzle.py <puzzle.pkl> --verify         → sanity-check the data
"""
import pickle
import sys
from pathlib import Path

DEFAULT_DISTANCE_MAP_PREVIEW = 10
DEFAULT_FLASHCARDS_PREVIEW   = 10


# ─────────────────────────────────────────────────────────────────────────────
# Output helpers
# ─────────────────────────────────────────────────────────────────────────────
def fmt_key(k):
    """Render a state_key tuple as a clean parenthesised list."""
    return '(' + ', '.join(str(x) for x in k) + ')'


def print_header(data):
    p = data
    print(f"# Puzzle {p['puzzle_id']:04d}")
    print()
    print('**Metadata**')
    print()
    print('| Field | Value |')
    print('|---|---|')
    print(f"| Puzzle string | `{p['puzzle_string']}` |")
    print(f"| Optimal length | {p['optimal_length']} |")
    print(f"| Vehicle count | {len(p['vehicle_labels'])} |")
    print(f"| Vehicle labels | {', '.join(p['vehicle_labels'])} |")
    print(f"| Position list length | {len(p['vehicle_labels'])} |")
    print(f"| Total reachable states | {len(p['distance_map']):,} |")
    print(f"| Total flashcards | {len(p['flashcards']):,} |")
    print()


def print_distance_map(data, limit=None):
    items = list(data['distance_map'].items())
    if limit is not None:
        shown = items[:limit]
        truncated = max(0, len(items) - limit)
    else:
        shown = items
        truncated = 0

    print(f"**Distance map ({len(items):,} entries"
          + (f", showing first {limit}" if truncated else "")
          + ")**")
    print()
    print('| Position list | Distance |')
    print('|---|---|')
    for sk, d in shown:
        annotation = ''
        if d == data['optimal_length']:
            annotation = ' (start state)'
        elif d == 0:
            annotation = ' (goal state)'
        print(f'| {fmt_key(sk)} | {d}{annotation} |')
    if truncated:
        print(f'| ... {truncated:,} more entries (use --full to see all) | |')
    print()


def print_flashcards_summary(data, limit=None):
    cards = data['flashcards']
    if limit is not None:
        shown = cards[:limit]
        truncated = max(0, len(cards) - limit)
    else:
        shown = cards
        truncated = 0

    print(f"**Flashcards ({len(cards):,} total"
          + (f", showing first {limit}" if truncated else "")
          + ")**")
    print()
    print('| # | Current state | Current distance | # goods | # bads |')
    print('|---|---|---|---|---|')
    for i, fc in enumerate(shown):
        d = data['distance_map'][fc['state_key']]
        print(f"| {i} | {fmt_key(fc['state_key'])} | {d} | "
              f"{len(fc['good_keys'])} | {len(fc['bad_keys'])} |")
    if truncated:
        print(f'| ... {truncated:,} more flashcards | | | | |')
    print()


def print_flashcard_detail(data, index):
    if index < 0 or index >= len(data['flashcards']):
        print(f"flashcard index {index} out of range "
              f"(0..{len(data['flashcards']) - 1})")
        return
    fc = data['flashcards'][index]
    d  = data['distance_map'][fc['state_key']]

    print(f"**Flashcard #{index} detail**")
    print()
    print(f"Current state: `{fmt_key(fc['state_key'])}`, distance = **{d}**")
    print()
    print('| Next state | Next distance | Label |')
    print('|---|---|---|')
    for gk in fc['good_keys']:
        nd = data['distance_map'].get(gk, '?')
        print(f'| {fmt_key(gk)} | {nd} | **good** |')
    for bk in fc['bad_keys']:
        nd = data['distance_map'].get(bk, '?')
        print(f'| {fmt_key(bk)} | {nd} | bad |')
    print()


def verify(data):
    """Check internal consistency of the puzzle data."""
    print('**Verification report**')
    print()
    issues = []

    dm  = data['distance_map']
    opt = data['optimal_length']

    # Check: at least one state has distance = optimal_length (the start state)
    if not any(d == opt for d in dm.values()):
        issues.append(f'no state has distance equal to optimal_length ({opt})')

    # Check: at least one goal state (distance = 0)
    if not any(d == 0 for d in dm.values()):
        issues.append('no goal state (distance = 0) found in distance map')

    # Check: every flashcard's good_keys lead to distance-1 states
    misclassified_goods = 0
    for fc in data['flashcards']:
        d = dm[fc['state_key']]
        for gk in fc['good_keys']:
            if dm.get(gk) != d - 1:
                misclassified_goods += 1
    if misclassified_goods:
        issues.append(f'{misclassified_goods} good_keys with wrong distance')

    # Check: every flashcard's bad_keys do NOT lead to distance-1 states
    misclassified_bads = 0
    for fc in data['flashcards']:
        d = dm[fc['state_key']]
        for bk in fc['bad_keys']:
            nd = dm.get(bk)
            if nd is not None and nd == d - 1:
                misclassified_bads += 1
    if misclassified_bads:
        issues.append(f'{misclassified_bads} bad_keys that are actually good')

    # Check: every flashcard has at least one good and one bad
    empty_cards = sum(1 for fc in data['flashcards']
                      if not fc['good_keys'] or not fc['bad_keys'])
    if empty_cards:
        issues.append(f'{empty_cards} flashcards missing goods or bads')

    print('| Check | Result |')
    print('|---|---|')
    print(f'| Distance map entries | {len(dm):,} |')
    print(f'| Flashcard count | {len(data["flashcards"]):,} |')
    print(f'| Misclassified goods | {misclassified_goods} |')
    print(f'| Misclassified bads | {misclassified_bads} |')
    print(f'| Empty flashcards (no goods or no bads) | {empty_cards} |')
    print()
    if issues:
        print('**Issues found:**')
        for issue in issues:
            print(f'- {issue}')
    else:
        print('All checks passed.')
    print()


# ─────────────────────────────────────────────────────────────────────────────
# Driver
# ─────────────────────────────────────────────────────────────────────────────
def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    path = Path(sys.argv[1])
    if not path.exists():
        print(f'File not found: {path}')
        sys.exit(1)

    with path.open('rb') as fh:
        data = pickle.load(fh)

    args = sys.argv[2:]

    if '--verify' in args:
        print_header(data)
        verify(data)
        return

    if '--full' in args:
        print_header(data)
        print_distance_map(data, limit=None)
        print_flashcards_summary(data, limit=None)
        return

    if '--distance-map' in args:
        print_header(data)
        print_distance_map(data, limit=None)
        return

    if '--flashcards' in args:
        print_header(data)
        print_flashcards_summary(data, limit=None)
        return

    for i, arg in enumerate(args):
        if arg == '--flashcard':
            if i + 1 >= len(args):
                print('Usage: --flashcard <index>')
                return
            print_header(data)
            print_flashcard_detail(data, int(args[i + 1]))
            return

    # Default: summary view
    print_header(data)
    print_distance_map(data, limit=DEFAULT_DISTANCE_MAP_PREVIEW)
    print_flashcards_summary(data, limit=DEFAULT_FLASHCARDS_PREVIEW)
    if data['flashcards']:
        print_flashcard_detail(data, 0)


if __name__ == '__main__':
    main()
