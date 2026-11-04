import time

import pytest

import puzzles
import solutions
from sudoku.naive import solve_naive
from sudoku.solver import (
    InvalidPuzzleError,
    SearchLimitExceeded,
    count_solutions,
    find_conflicts,
    format_grid,
    is_complete_solution,
    parse_puzzle,
    solve,
    to_string,
)

BUNDLED = [(getattr(puzzles, f"puzzle{k}"), getattr(solutions, f"solution{k}")) for k in range(10)]

# A full grid whose 4 "rectangle" cells r1c2, r1c6, r2c2, r2c6 hold a/b/b/a inside two boxes:
# blanking them leaves exactly two solutions (the digits can be swapped).
TWO_SOLUTIONS = "807130952201590783395872614978625431456318279123947865534769128619283547782451396"

# Consistent givens (no duplicates) but r9c9 has no candidate: column 9 holds 1..8 and row 9 holds a 9.
DEAD_LAST_CELL = "000000001000000002000000003000000004000000005000000006000000007000000008900000000"


@pytest.mark.parametrize(("puzzle", "expected"), BUNDLED)
def test_bundled_puzzles_have_unique_solution(puzzle, expected):
    result = solve(puzzle)
    assert result.status == "unique"
    assert result.solution == expected
    assert is_complete_solution(result.solution, puzzle)


@pytest.mark.parametrize(("puzzle", "expected"), BUNDLED)
def test_mrv_needs_no_backtracking_on_bundled_puzzles(puzzle, expected):
    result = solve(puzzle, check_unique=False)
    assert result.status == "solved"
    assert result.solution == expected
    assert result.dead_ends == 0
    assert result.nodes == puzzle.count("0") + 1


@pytest.mark.parametrize(("puzzle", "expected"), BUNDLED)
def test_naive_solver_agrees_with_stored_solutions(puzzle, expected):
    result = solve_naive(puzzle)
    assert result.solved and result.solution == expected


def test_naive_call_counts_match_original_measurement():
    # Recursive-call counts of the original algorithm (deterministic, machine independent).
    calls = [solve_naive(p).calls for p, _ in BUNDLED]
    assert calls == [323, 280, 829, 134, 2966, 58, 127, 128, 195, 1620]


def test_parse_accepts_dots_zeros_and_whitespace():
    p = puzzles.puzzle0
    assert parse_puzzle(p.replace("0", ".")) == parse_puzzle(p)
    multiline = "\n".join(p[i : i + 9] for i in range(0, 81, 9))
    assert parse_puzzle(multiline) == parse_puzzle(p)
    assert to_string(parse_puzzle(p)) == p


@pytest.mark.parametrize("bad", ["0" * 80, "0" * 82, "", "x" + "0" * 80, "0" * 40 + "-" + "0" * 40])
def test_parse_rejects_wrong_length_or_characters(bad):
    with pytest.raises(InvalidPuzzleError):
        parse_puzzle(bad)


def test_duplicate_given_in_nearly_full_board_raises_before_search():
    # Regression: the original solver returned True for this board and produced an invalid grid.
    s = list(solutions.solution0)
    s[1] = s[0]  # r1c2 duplicates r1c1
    for k in (40, 50, 60):
        s[k] = "0"
    board = "".join(s)
    assert solve_naive(board).solved  # original behaviour, kept for comparison
    with pytest.raises(InvalidPuzzleError, match="duplicate givens"):
        solve(board)
    with pytest.raises(InvalidPuzzleError):
        count_solutions(board)


def test_two_fives_in_first_row_is_rejected_fast():
    # Regression: the original solver was still searching after 20 s / ~5 M placements.
    start = time.perf_counter()
    with pytest.raises(InvalidPuzzleError, match="r1c1=5/r1c2"):
        solve("55" + "0" * 79)
    assert time.perf_counter() - start < 1.0


def test_unsatisfiable_with_consistent_givens_is_detected_fast():
    assert find_conflicts(parse_puzzle(DEAD_LAST_CELL)) == []
    start = time.perf_counter()
    result = solve(DEAD_LAST_CELL)
    assert time.perf_counter() - start < 1.0
    assert result.status == "unsatisfiable" and result.solution is None
    assert result.nodes == 1
    # The original first-empty-cell order only reaches r9c9 after filling 71 cells.
    with pytest.raises(SearchLimitExceeded):
        solve_naive(DEAD_LAST_CELL, max_nodes=20_000)


@pytest.mark.parametrize(("puzzle", "expected"), BUNDLED)
def test_wrong_extra_given_makes_unique_puzzle_unsatisfiable(puzzle, expected):
    # Fix a blank to a digit that is legal locally but differs from the unique solution:
    # any solution of the new puzzle would also solve the original one, so none can exist.
    cells = parse_puzzle(puzzle)
    trial = next(
        t
        for i in range(81)
        if cells[i] == 0
        for d in range(1, 10)
        if d != int(expected[i]) and not find_conflicts(t := cells[:i] + [d] + cells[i + 1 :])
    )
    start = time.perf_counter()
    assert solve(trial).status == "unsatisfiable"
    assert count_solutions(trial) == 0
    assert time.perf_counter() - start < 1.0


def test_multiple_solutions_detected():
    result = solve(TWO_SOLUTIONS)
    assert result.status == "multiple"
    assert is_complete_solution(result.solution, TWO_SOLUTIONS)
    assert count_solutions(TWO_SOLUTIONS, limit=5) == 2
    assert count_solutions("0" * 81) == 2  # stops at the limit
    assert solve("." * 81).status == "multiple"


def test_solved_board_is_unique_and_takes_one_node():
    result = solve(solutions.solution3)
    assert result.status == "unique" and result.nodes == 1


def test_max_nodes_limit():
    with pytest.raises(SearchLimitExceeded):
        solve("0" * 81, max_nodes=10)


def test_is_complete_solution_rejects_bad_grids():
    good = solutions.solution1
    assert is_complete_solution(good)
    assert not is_complete_solution(good[:-1] + "0")
    assert not is_complete_solution(good[1:] + good[0])
    assert not is_complete_solution(good, puzzles.puzzle0)  # does not match those givens
    assert not is_complete_solution("not a grid")


def test_on_step_reports_placements_until_first_solution():
    steps = []
    result = solve(puzzles.puzzle2, on_step=lambda board, i, d: steps.append((i, d, board[i])))
    assert result.status == "unique"
    assert len(steps) == puzzles.puzzle2.count("0")
    assert all(d == v and d > 0 for _, d, v in steps)


def test_format_grid_layout():
    text = format_grid(puzzles.puzzle0)
    lines = text.splitlines()
    assert len(lines) == 11
    assert lines[0] == "8 . . | 1 3 4 | 9 . 2"
    assert lines[3] == "------+-------+------"
