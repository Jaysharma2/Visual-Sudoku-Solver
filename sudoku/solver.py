"""Sudoku parsing, validation and an MRV + bitmask backtracking solver.

A puzzle is an 81-character string read row by row; ``1``-``9`` are givens and ``0`` or ``.`` mark empty
cells. Internally a board is a flat ``list[int]`` of length 81 with ``0`` for empty.

Search: depth-first backtracking that always branches on the empty cell with the fewest candidates
(MRV, "minimum remaining values"). Candidates are kept as 9-bit masks per row, column and box, so a
candidate test is a couple of OR/AND operations instead of a 27-cell scan. A cell with zero candidates
ends the branch immediately, which is what makes unsatisfiable inputs fail fast. Givens are validated
*before* any search (duplicate givens raise :class:`InvalidPuzzleError`).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

N = 9
SIZE = N * N
ALL_DIGITS = 0b1111111110  # bit d set <=> digit d (1..9) is available

ROW_OF = [i // N for i in range(SIZE)]
COL_OF = [i % N for i in range(SIZE)]
BOX_OF = [(i // N // 3) * 3 + (i % N) // 3 for i in range(SIZE)]


class InvalidPuzzleError(ValueError):
    """Raised for malformed input or contradictory givens (detected before any search)."""


class SearchLimitExceeded(RuntimeError):
    """Raised when ``max_nodes`` is exceeded."""

    def __init__(self, nodes: int):
        super().__init__(f"search aborted after {nodes} nodes")
        self.nodes = nodes


StepCallback = Callable[[list[int], int, int], None]
"""``on_step(board, index, digit)``: called after each placement (``digit > 0``) or undo (``digit == 0``)."""


@dataclass(frozen=True)
class SolveResult:
    status: str  # "unique" | "multiple" | "unsatisfiable" | "solved" (uniqueness not checked)
    solution: str | None  # first solution found (81 digits) or None
    nodes: int  # search nodes visited (recursive calls)
    dead_ends: int  # nodes where some empty cell had no candidate left

    @property
    def solved(self) -> bool:
        return self.solution is not None


def parse_puzzle(text: str) -> list[int]:
    """Parse an 81-character puzzle string. Whitespace is ignored; ``.`` and ``0`` mean empty.

    Raises :class:`InvalidPuzzleError` for a wrong length or an unexpected character.
    """
    chars = [ch for ch in text if not ch.isspace()]
    if len(chars) != SIZE:
        raise InvalidPuzzleError(f"expected {SIZE} cells, got {len(chars)}")
    cells = []
    for pos, ch in enumerate(chars):
        if ch in "0.":
            cells.append(0)
        elif ch in "123456789":
            cells.append(int(ch))
        else:
            raise InvalidPuzzleError(f"invalid character {ch!r} at cell {pos} (row {pos // N + 1}, col {pos % N + 1})")
    return cells


def to_string(cells: Iterable[int]) -> str:
    return "".join(str(v) for v in cells)


def find_conflicts(cells: list[int]) -> list[tuple[int, int]]:
    """Return index pairs ``(i, j)`` (``i < j``) of non-empty cells that share a unit and a digit."""
    conflicts = []
    for i in range(SIZE):
        if not cells[i]:
            continue
        for j in range(i + 1, SIZE):
            if cells[j] == cells[i] and (ROW_OF[i] == ROW_OF[j] or COL_OF[i] == COL_OF[j] or BOX_OF[i] == BOX_OF[j]):
                conflicts.append((i, j))
    return conflicts


def _cell_name(i: int) -> str:
    return f"r{ROW_OF[i] + 1}c{COL_OF[i] + 1}"


def check_givens(cells: list[int]) -> None:
    """Raise :class:`InvalidPuzzleError` if two givens with the same digit share a row, column or box."""
    if len(cells) != SIZE or any(not 0 <= v <= N for v in cells):
        raise InvalidPuzzleError("board must contain 81 integers in 0..9")
    conflicts = find_conflicts(cells)
    if conflicts:
        shown = ", ".join(f"{_cell_name(i)}={cells[i]}/{_cell_name(j)}" for i, j in conflicts[:5])
        more = f" (+{len(conflicts) - 5} more)" if len(conflicts) > 5 else ""
        raise InvalidPuzzleError(f"duplicate givens: {shown}{more}")


def _as_cells(puzzle: str | list[int]) -> list[int]:
    cells = parse_puzzle(puzzle) if isinstance(puzzle, str) else list(puzzle)
    check_givens(cells)
    return cells


class _Search:
    """Backtracking state: board plus row/column/box bitmasks of used digits."""

    def __init__(self, cells: list[int], on_step: StepCallback | None, max_nodes: int | None):
        self.cells = cells
        self.rows = [0] * N
        self.cols = [0] * N
        self.boxes = [0] * N
        for i, v in enumerate(cells):
            if v:
                bit = 1 << v
                self.rows[ROW_OF[i]] |= bit
                self.cols[COL_OF[i]] |= bit
                self.boxes[BOX_OF[i]] |= bit
        self.on_step = on_step
        self.max_nodes = max_nodes
        self.nodes = 0
        self.dead_ends = 0
        self.solutions: list[str] = []

    def _pick_cell(self) -> tuple[int, int]:
        """Return ``(index, candidate_mask)`` of the most constrained empty cell; index -1 if the board is full.

        A returned mask of 0 means a dead end (an empty cell with no candidate).
        """
        best, best_mask, best_count = -1, 0, 10
        cells, rows, cols, boxes = self.cells, self.rows, self.cols, self.boxes
        for i in range(SIZE):
            if cells[i]:
                continue
            mask = ALL_DIGITS & ~(rows[ROW_OF[i]] | cols[COL_OF[i]] | boxes[BOX_OF[i]])
            count = mask.bit_count()
            if count < best_count:
                best, best_mask, best_count = i, mask, count
                if count <= 1:  # cannot do better than a dead end or a forced cell
                    break
        return best, best_mask

    def run(self, limit: int) -> None:
        self.nodes += 1
        if self.max_nodes is not None and self.nodes > self.max_nodes:
            raise SearchLimitExceeded(self.nodes)
        i, mask = self._pick_cell()
        if i < 0:
            self.solutions.append(to_string(self.cells))
            return
        if not mask:
            self.dead_ends += 1
            return
        r, c, b = ROW_OF[i], COL_OF[i], BOX_OF[i]
        while mask:
            bit = mask & -mask  # lowest set bit
            mask ^= bit
            digit = bit.bit_length() - 1
            self.cells[i] = digit
            self.rows[r] |= bit
            self.cols[c] |= bit
            self.boxes[b] |= bit
            if self.on_step is not None and not self.solutions:
                self.on_step(self.cells, i, digit)
            self.run(limit)
            if len(self.solutions) >= limit:
                return
            self.cells[i] = 0
            self.rows[r] ^= bit
            self.cols[c] ^= bit
            self.boxes[b] ^= bit
            if self.on_step is not None and not self.solutions:
                self.on_step(self.cells, i, 0)


def solve(
    puzzle: str | list[int],
    *,
    check_unique: bool = True,
    on_step: StepCallback | None = None,
    max_nodes: int | None = None,
) -> SolveResult:
    """Solve ``puzzle`` (string or 81-int list).

    With ``check_unique`` (default) the search continues until a second solution is found or the space
    is exhausted, so ``status`` is ``"unique"``, ``"multiple"`` or ``"unsatisfiable"``. Without it the
    search stops at the first solution (``status == "solved"``). ``on_step`` is only called until the
    first solution is found. Raises :class:`InvalidPuzzleError` before searching if the input is
    malformed or the givens conflict, and :class:`SearchLimitExceeded` if ``max_nodes`` is exceeded.
    """
    search = _Search(_as_cells(puzzle), on_step, max_nodes)
    search.run(limit=2 if check_unique else 1)
    found = search.solutions
    if not found:
        status = "unsatisfiable"
    elif not check_unique:
        status = "solved"
    else:
        status = "unique" if len(found) == 1 else "multiple"
    return SolveResult(status, found[0] if found else None, search.nodes, search.dead_ends)


def count_solutions(puzzle: str | list[int], limit: int = 2, max_nodes: int | None = None) -> int:
    """Count solutions, stopping once ``limit`` are found (``limit=2`` is enough to test uniqueness)."""
    search = _Search(_as_cells(puzzle), None, max_nodes)
    search.run(limit=limit)
    return len(search.solutions)


def is_complete_solution(solution: str | list[int], puzzle: str | list[int] | None = None) -> bool:
    """Check that ``solution`` is a full valid grid and (optionally) agrees with every given of ``puzzle``."""
    try:
        cells = parse_puzzle(solution) if isinstance(solution, str) else list(solution)
    except InvalidPuzzleError:
        return False
    if len(cells) != SIZE or 0 in cells or find_conflicts(cells):
        return False
    if puzzle is not None:
        givens = parse_puzzle(puzzle) if isinstance(puzzle, str) else list(puzzle)
        if any(g and g != v for g, v in zip(givens, cells, strict=True)):
            return False
    return True


def format_grid(cells: str | list[int], empty: str = ".") -> str:
    """Pretty-print a board as a 9x9 grid with box separators."""
    values = parse_puzzle(cells) if isinstance(cells, str) else list(cells)
    lines = []
    for r in range(N):
        if r and r % 3 == 0:
            lines.append("------+-------+------")
        parts = []
        for c in range(N):
            if c and c % 3 == 0:
                parts.append("|")
            v = values[r * N + c]
            parts.append(str(v) if v else empty)
        lines.append(" ".join(parts))
    return "\n".join(lines)
