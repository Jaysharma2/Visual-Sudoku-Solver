import io

import pytest

import puzzles
import solutions
from sudoku.__main__ import main
from sudoku.naive import solve_naive
from sudoku.render import ANSI_CLEAR, ConsoleAnimator, clear_screen
from sudoku.solver import format_grid, solve


class FakeClock:
    def __init__(self, step: float):
        self.t, self.step = 0.0, step

    def __call__(self) -> float:
        self.t += self.step
        return self.t


def test_clear_screen_uses_ansi_for_non_tty_streams():
    buf = io.StringIO()
    clear_screen(buf)
    assert buf.getvalue() == ANSI_CLEAR


def test_animator_draws_every_step_without_throttle_and_shows_working_board():
    buf = io.StringIO()
    anim = ConsoleAnimator(buf, min_interval=0.0, clock=FakeClock(1.0))
    result = solve_naive(puzzles.puzzle5, on_step=anim)
    undos = result.placements - puzzles.puzzle5.count("0")  # every placement not in the final grid was undone
    assert anim.frames == anim.steps == result.placements + undos
    out = buf.getvalue()
    assert out.count(ANSI_CLEAR) == anim.frames
    # last drawn frame is the solved board passed in by the solver
    assert out.rsplit(ANSI_CLEAR, 1)[1].endswith(solve(puzzles.puzzle5).solution[-1] + "\n")


def test_animator_throttles_frames():
    buf = io.StringIO()
    # each clock read advances 10 ms; at most one frame per 100 ms
    anim = ConsoleAnimator(buf, min_interval=0.1, clock=FakeClock(0.01))
    result = solve_naive(puzzles.puzzle4, on_step=anim)
    assert anim.steps > 5000  # 2,965 placements + undos
    assert anim.frames <= anim.steps // 10 + 1
    anim.finish([int(c) for c in result.solution])
    assert buf.getvalue().endswith(format_grid(solutions.solution4) + "\n")


def test_cli_solves_puzzle_string(capsys):
    assert main(["--puzzle", puzzles.puzzle0.replace("0", ".")]) == 0
    out = capsys.readouterr().out
    assert "MRV + bitmask: unique" in out
    assert "8 6 7 | 1 3 4 | 9 5 2" in out


def test_cli_naive_and_animation(capsys):
    assert main(["--puzzle", puzzles.puzzle3, "--naive", "--animate", "--interval", "0"]) == 0
    out = capsys.readouterr().out
    assert "naive backtracking: solved, 134 search nodes" in out
    assert ANSI_CLEAR in out


@pytest.mark.parametrize(
    ("puzzle", "message"),
    [("55" + "0" * 79, "duplicate givens"), ("0" * 80, "expected 81 cells"), ("1" * 81, "duplicate givens")],
)
def test_cli_rejects_invalid_puzzles(capsys, puzzle, message):
    assert main(["--puzzle", puzzle]) == 1
    assert message in capsys.readouterr().err


def test_cli_naive_mode_also_rejects_duplicate_givens(capsys):
    assert main(["--puzzle", "55" + "0" * 79, "--naive"]) == 1
    assert "duplicate givens" in capsys.readouterr().err


def test_cli_reports_unsatisfiable(capsys):
    dead = "000000001000000002000000003000000004000000005000000006000000007000000008900000000"
    assert main(["--puzzle", dead]) == 1
    assert "No solution exists" in capsys.readouterr().err


def test_cli_requires_exactly_one_input():
    with pytest.raises(SystemExit) as exc:
        main([])
    assert exc.value.code == 2
