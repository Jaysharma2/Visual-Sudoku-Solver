"""Command line interface.

    python -m sudoku photo.jpg [--out solved.png]          # read a grid from an image, solve, overlay
    python -m sudoku --puzzle <81 chars> [--animate]       # solve a puzzle string ('0' or '.' = empty)

Exit codes: 0 solved, 1 invalid/unsatisfiable puzzle (or misread grid), 2 usage error,
3 image unreadable or no grid found.
"""

from __future__ import annotations

import argparse
import sys
import time

from .naive import solve_naive
from .render import ConsoleAnimator
from .solver import InvalidPuzzleError, SearchLimitExceeded, find_conflicts, format_grid, parse_puzzle, solve


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m sudoku", description=__doc__.split("\n\n")[0])
    p.add_argument("image", nargs="?", help="photo or scan of a Sudoku grid (vision pipeline)")
    p.add_argument("--puzzle", help="81-character puzzle string instead of an image")
    p.add_argument("--out", help="where to write the solved overlay (default: <image>.solved.png)")
    p.add_argument("--debug-dir", help="write the rectified grid and per-cell crops here")
    p.add_argument("--model", help="digit model .npz (default: bundled sudoku/models/digits.npz)")
    p.add_argument("--animate", action="store_true", help="animate the search in the terminal (--puzzle mode)")
    p.add_argument("--interval", type=float, default=0.05, help="min seconds between animation frames")
    p.add_argument("--delay", type=float, default=0.0, help="extra sleep per drawn frame")
    p.add_argument("--naive", action="store_true", help="use the original first-empty-cell algorithm")
    p.add_argument("--max-nodes", type=int, default=None, help="abort the search after this many nodes")
    return p


def _solve_puzzle(args: argparse.Namespace) -> int:
    try:
        cells = parse_puzzle(args.puzzle)
    except InvalidPuzzleError as exc:
        print(f"invalid puzzle: {exc}", file=sys.stderr)
        return 1
    print(f"Puzzle:\n{format_grid(cells)}\n")
    animator = ConsoleAnimator(min_interval=args.interval, delay=args.delay) if args.animate else None
    start = time.perf_counter()
    try:
        if args.naive:
            # The original algorithm does not validate givens; we still refuse contradictory input here.
            if find_conflicts(cells):
                solve(cells)  # raises InvalidPuzzleError with a readable message
            nres = solve_naive(cells, on_step=animator, max_nodes=args.max_nodes)
            solution, status, stats = nres.solution, "solved" if nres.solved else "unsatisfiable", nres.calls
        else:
            res = solve(cells, on_step=animator, max_nodes=args.max_nodes)
            solution, status, stats = res.solution, res.status, res.nodes
    except InvalidPuzzleError as exc:
        print(f"invalid puzzle: {exc}", file=sys.stderr)
        return 1
    except SearchLimitExceeded as exc:
        print(str(exc), file=sys.stderr)
        return 1
    elapsed = time.perf_counter() - start
    if animator is not None and solution is not None:
        animator.finish(parse_puzzle(solution))
    algo = "naive backtracking" if args.naive else "MRV + bitmask"
    print(f"\n{algo}: {status}, {stats} search nodes, {elapsed * 1000:.2f} ms")
    if solution is None:
        print("No solution exists for these givens.", file=sys.stderr)
        return 1
    if status == "multiple":
        print("Warning: the puzzle has more than one solution; showing the first one found.", file=sys.stderr)
    print(f"\nSolution:\n{format_grid(solution)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if (args.image is None) == (args.puzzle is None):
        parser.error("give exactly one of IMAGE or --puzzle")
    if args.puzzle is not None:
        return _solve_puzzle(args)
    parser.error("image input is not implemented yet")
    return 2


if __name__ == "__main__":
    sys.exit(main())
