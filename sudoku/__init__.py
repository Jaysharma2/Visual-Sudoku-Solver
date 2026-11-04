"""Sudoku solver with a console visualiser and an OpenCV photo-to-solution pipeline.

The solver (``sudoku.solver``) depends only on the standard library; the vision modules need
NumPy and OpenCV.
"""

from .solver import (
    InvalidPuzzleError,
    SearchLimitExceeded,
    SolveResult,
    count_solutions,
    find_conflicts,
    format_grid,
    is_complete_solution,
    parse_puzzle,
    solve,
)

__all__ = [
    "InvalidPuzzleError",
    "SearchLimitExceeded",
    "SolveResult",
    "count_solutions",
    "find_conflicts",
    "format_grid",
    "is_complete_solution",
    "parse_puzzle",
    "solve",
]
__version__ = "0.2.0"
