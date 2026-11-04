"""Console visualisation of the search (the original project's "visual" part), now portable and throttled.

The original script spawned a shell (``os.system('cls')``) and reprinted the board after *every*
placement, which failed on Linux/macOS and dominated the run time. Here the screen is cleared with an
ANSI escape sequence (``cls`` only on Windows), frames are throttled to at most one per
``min_interval`` seconds, and the board that is drawn is the one the solver passes in.
"""

from __future__ import annotations

import os
import sys
import time
from collections.abc import Callable
from typing import TextIO

from .solver import format_grid

ANSI_CLEAR = "\x1b[2J\x1b[H"  # erase display, cursor home


def clear_screen(stream: TextIO | None = None) -> None:
    """Clear the terminal: ``cls`` on Windows consoles, an ANSI escape sequence everywhere else."""
    stream = stream or sys.stdout
    if os.name == "nt" and stream is sys.stdout and stream.isatty():
        os.system("cls")  # classic Windows consoles may not interpret ANSI sequences
    else:
        stream.write(ANSI_CLEAR)


class ConsoleAnimator:
    """``on_step`` callback that redraws the working board at most once per ``min_interval`` seconds.

    ``delay`` sleeps after each drawn frame (to slow the animation down for watching). ``clock``/``sleep``
    are injectable for tests.
    """

    def __init__(
        self,
        stream: TextIO | None = None,
        *,
        min_interval: float = 0.05,
        delay: float = 0.0,
        clear: bool = True,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.stream = stream or sys.stdout
        self.min_interval = min_interval
        self.delay = delay
        self.clear = clear
        self.clock = clock
        self.sleep = sleep
        self.steps = 0
        self.frames = 0
        self._last_frame: float | None = None

    def __call__(self, board: list[int], index: int, digit: int) -> None:
        self.steps += 1
        now = self.clock()
        if self._last_frame is not None and now - self._last_frame < self.min_interval:
            return
        self._last_frame = now
        action = f"placed {digit}" if digit else "removed"
        self.draw(board, f"step {self.steps}: {action} at r{index // 9 + 1}c{index % 9 + 1}")

    def draw(self, board: list[int], caption: str) -> None:
        if self.clear:
            clear_screen(self.stream)
        self.stream.write(f"{caption}\n\n{format_grid(board)}\n")
        self.stream.flush()
        self.frames += 1
        if self.delay:
            self.sleep(self.delay)

    def finish(self, board: list[int], caption: str = "solved") -> None:
        """Always draw the final board, regardless of throttling."""
        self.draw(board, f"{caption} after {self.steps} steps ({self.frames + 1} frames drawn)")
