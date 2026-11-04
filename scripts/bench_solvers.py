"""Compare the original first-empty-cell backtracking with the MRV + bitmask solver.

    python scripts/bench_solvers.py [--repeat 5]

Node counts are deterministic; wall-clock times depend on the machine and its load (best of N runs).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import puzzles  # noqa: E402
import solutions  # noqa: E402
from sudoku.naive import solve_naive  # noqa: E402
from sudoku.solver import InvalidPuzzleError, SearchLimitExceeded, solve  # noqa: E402

DEAD_LAST_CELL = "000000001000000002000000003000000004000000005000000006000000007000000008900000000"


def best_time(fn, repeat: int) -> tuple[float, object]:
    best, out = float("inf"), None
    for _ in range(repeat):
        t = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - t)
    return best, out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--naive-budget", type=int, default=1_000_000, help="node budget for the unsatisfiable cases")
    args = ap.parse_args()
    print(f"Python {sys.version.split()[0]}; best of {args.repeat} runs\n")
    print("| puzzle | blanks | naive calls | naive ms | MRV nodes (first solution) | MRV ms | MRV + uniqueness nodes |")
    print("|---|---|---|---|---|---|---|")
    for k in range(10):
        p, s = getattr(puzzles, f"puzzle{k}"), getattr(solutions, f"solution{k}")
        tn, rn = best_time(lambda p=p: solve_naive(p), args.repeat)
        tm, rm = best_time(lambda p=p: solve(p, check_unique=False), args.repeat)
        ru = solve(p)
        assert rn.solution == s and rm.solution == s and ru.status == "unique"
        print(
            f"| puzzle{k} | {p.count('0')} | {rn.calls} | {tn * 1e3:.2f} | {rm.nodes} | {tm * 1e3:.2f} | {ru.nodes} |"
        )
    print("\nInvalid / unsatisfiable inputs:")
    t = time.perf_counter()
    try:
        solve("55" + "0" * 79)
    except InvalidPuzzleError as exc:
        print(f"- '55'+'0'*79 (MRV): InvalidPuzzleError '{exc}' after {(time.perf_counter() - t) * 1e3:.3f} ms")
    t = time.perf_counter()
    r = solve(DEAD_LAST_CELL)
    print(f"- dead last cell (MRV): {r.status}, {r.nodes} node(s), {(time.perf_counter() - t) * 1e3:.3f} ms")
    for name, puzzle in (("'55'+'0'*79", "55" + "0" * 79), ("dead last cell", DEAD_LAST_CELL)):
        t = time.perf_counter()
        try:
            res = solve_naive(puzzle, max_nodes=args.naive_budget)
            print(f"- {name} (naive): solved={res.solved} after {res.calls} calls")
        except SearchLimitExceeded:
            print(f"- {name} (naive): no answer after {args.naive_budget:,} calls ({time.perf_counter() - t:.1f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
