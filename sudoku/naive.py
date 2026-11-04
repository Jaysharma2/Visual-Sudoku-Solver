"""The original 2024 algorithm (``solve.py``), kept as a library function for comparison and benchmarks.

Plain backtracking: take the *first* empty cell in row-major order, try digits 1..9, check the row,
column and box by scanning (``is_valid``), recurse, undo on failure. It does not validate the givens
(a board with duplicate givens can be "solved") and has no pruning, so some unsatisfiable inputs take
practically forever; ``max_nodes`` exists so benchmarks and tests can bound that.

The ``solve``/``is_valid``/``is_empty`` structure follows the widely shared "Python Sudoku
backtracking" tutorial pattern.
"""

from __future__ import annotations

from dataclasses import dataclass

from .solver import SearchLimitExceeded, StepCallback, parse_puzzle, to_string


@dataclass(frozen=True)
class NaiveResult:
    solved: bool
    solution: str | None
    calls: int  # recursive calls of solve()
    placements: int  # digits written (each one was an animation frame in the original script)


def is_valid(board: list[list[int]], num: int, pos: tuple[int, int]) -> bool:
    row, col = pos
    for i in range(9):
        if board[row][i] == num and col != i:
            return False
    for i in range(9):
        if board[i][col] == num and row != i:
            return False
    box_r, box_c = (row // 3) * 3, (col // 3) * 3
    for i in range(box_r, box_r + 3):
        for j in range(box_c, box_c + 3):
            if board[i][j] == num and (i, j) != pos:
                return False
    return True


def is_empty(board: list[list[int]]) -> tuple[int, int] | None:
    for i in range(9):
        for j in range(9):
            if board[i][j] == 0:
                return i, j
    return None


def solve_naive(
    puzzle: str | list[int],
    *,
    on_step: StepCallback | None = None,
    max_nodes: int | None = None,
) -> NaiveResult:
    """Run the original algorithm. Parses the input (so ``.`` works) but deliberately does NOT check givens."""
    flat = parse_puzzle(puzzle) if isinstance(puzzle, str) else list(puzzle)
    board = [flat[r * 9 : r * 9 + 9] for r in range(9)]
    calls = placements = 0

    def emit(r: int, c: int, digit: int) -> None:
        if on_step is not None:
            on_step([v for row in board for v in row], r * 9 + c, digit)

    def rec() -> bool:
        nonlocal calls, placements
        calls += 1
        if max_nodes is not None and calls > max_nodes:
            raise SearchLimitExceeded(calls)
        find = is_empty(board)
        if find is None:
            return True
        r, c = find
        for digit in range(1, 10):
            if is_valid(board, digit, (r, c)):
                board[r][c] = digit
                placements += 1
                emit(r, c, digit)
                if rec():
                    return True
                board[r][c] = 0
                emit(r, c, 0)
        return False

    ok = rec()
    solution = to_string(v for row in board for v in row) if ok else None
    return NaiveResult(ok, solution, calls, placements)
