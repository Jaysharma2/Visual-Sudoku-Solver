# Visual Sudoku Solver

> **Decision for the owner.** The repository name promised a *visual* (photo-to-solution) solver, but the
> 2024 code only animated a backtracking search in the console. This branch implements the vision
> pipeline (default). If you prefer renaming to `Sudoku-Backtracking-Visualizer` instead: TODO(you).

## What it is

1. **A Sudoku solver** (`sudoku/solver.py`): validates the input (81 cells, `1`-`9` plus `0`/`.` for
   blanks, no duplicate givens), solves with MRV + bitmask backtracking, and reports whether the solution
   is **unique**, **multiple** or the puzzle is **unsatisfiable**. The original 2024 algorithm is kept in
   `sudoku/naive.py` (and the original script in `solve.py`) for comparison.
2. **A console visualiser** of the search (`--animate`): the "visual" part of the original project, now
   portable (ANSI clear screen; `cls` only on Windows) and throttled.
3. **A photo-to-solution pipeline** (`sudoku/vision.py`, `sudoku/digits.py`): OpenCV grid detection,
   perspective rectification, empty-cell detection, a small digit classifier trained on **synthetic
   printed digits**, and the solution drawn back onto the photo through the inverse homography.

![Synthetic input and solved overlay](docs/example_synthetic_7_2_solved.jpg)

*A synthetic test image (`docs/example_synthetic_7_2.jpg` = `outputs/synthetic/synthetic_7_2.jpg` from
`python -m sudoku.synth --n 3 --seed 7`) after
`python -m sudoku docs/example_synthetic_7_2.jpg --out docs/example_synthetic_7_2_solved.jpg`.
Green digits are the solver's output. It is a rendered image, not a photograph.*

## What it is NOT

- **Not evaluated on real photographs.** All accuracy numbers below are on synthetic images rendered by
  `sudoku/synth.py`. Real-photo accuracy is **unmeasured** (TODO(you): collect and label real photos).
- Not a handwriting reader: the classifier was trained on printed fonts only.
- Not AR/live video and no curved-page dewarping (the grid is assumed to be flat).
- Not a benchmark on hard puzzle collections: the 10 bundled puzzles are easy (see below).

## Quick start

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e .            # runtime: numpy + opencv-python-headless
pip install -e ".[dev]"     # + scikit-learn, Pillow, pytest, ruff (training, synthetic data, tests)

# solve a puzzle string ('0' or '.' = empty)
python -m sudoku --puzzle 800134902041096080005070010008605000406310009023040860500709000010080040000401006
# watch the search; --naive uses the original first-empty-cell algorithm
python -m sudoku --puzzle 005346170000000050000800009502930741070000003000700020090050632207600400600420007 --animate --naive
# slow motion: draw every step and pause 20 ms per frame
python -m sudoku --puzzle 005346170000000050000800009502930741070000003000700020090050632207600400600420007 --animate --interval 0 --delay 0.02

# photo -> solution overlay (writes <image>.solved.png unless --out is given)
python -m sudoku docs/example_synthetic_7_2.jpg --out outputs/solved.png --debug-dir outputs/debug

# the original 2024 script (animated, solves puzzle0)
python solve.py
```

Exit codes of `python -m sudoku`: 0 solved, 1 invalid/contradictory/unsatisfiable puzzle (for images:
most likely a misread digit), 2 usage error, 3 unreadable image or no grid found.

## Layout

| Path | Purpose |
|---|---|
| `sudoku/solver.py` | parsing, validation, MRV + bitmask search, uniqueness check, `format_grid` |
| `sudoku/naive.py` | the original algorithm as a function (call/placement counters, node budget) |
| `sudoku/render.py` | throttled console animation, cross-platform clear screen |
| `sudoku/vision.py` | grid detection, homography, cell extraction, overlay |
| `sudoku/digits.py` | empty-cell test, digit normalisation, features, MLP inference; `train`/`evaluate` CLI |
| `sudoku/synth.py` | synthetic printed cells and photographed-style grids |
| `sudoku/evaluate.py` | end-to-end evaluation on synthetic grids |
| `sudoku/models/digits.npz` | trained digit model (132 KB) |
| `scripts/bench_solvers.py` | naive vs MRV comparison on the bundled puzzles |
| `solve.py`, `puzzles.py`, `solutions.py` | original 2024 script and its 10 puzzles/solutions (kept) |

## Solver

**Input.** Exactly 81 cells after removing whitespace; `1`-`9` are givens, `0` or `.` are blanks. Anything
else, or two equal givens in a row/column/box, raises `InvalidPuzzleError` **before** any search.

**Algorithm.** Depth-first search that always branches on the empty cell with the fewest candidates
(MRV). Candidates are 9-bit masks (`~(row | col | box)`), so testing a digit is O(1). A cell with no
candidate ends the branch immediately. `solve()` looks for up to two solutions to report uniqueness;
`count_solutions(puzzle, limit)` is also available.

**Measured on the 10 bundled puzzles** (`python scripts/bench_solvers.py --repeat 5`, CPython 3.14.4,
WSL2 machine shared with other heavy jobs, load average about 20-40 during the run, best of 5 runs).
Node counts are deterministic; the millisecond columns are only indicative (they were 2-3x lower in
lighter-load smoke runs during development):

| puzzle | blanks | naive calls | naive ms | MRV nodes (first solution) | MRV ms | MRV + uniqueness nodes |
|---|---|---|---|---|---|---|
| puzzle0 | 45 | 323 | 3.50 | 46 | 0.42 | 46 |
| puzzle1 | 43 | 280 | 3.22 | 44 | 0.44 | 44 |
| puzzle2 | 49 | 829 | 10.64 | 50 | 0.63 | 50 |
| puzzle3 | 42 | 134 | 1.68 | 43 | 0.38 | 43 |
| puzzle4 | 48 | 2966 | 32.36 | 49 | 0.28 | 49 |
| puzzle5 | 40 | 58 | 0.42 | 41 | 0.23 | 41 |
| puzzle6 | 42 | 127 | 1.15 | 43 | 0.27 | 43 |
| puzzle7 | 37 | 128 | 1.27 | 38 | 0.30 | 38 |
| puzzle8 | 43 | 195 | 1.99 | 44 | 0.40 | 44 |
| puzzle9 | 50 | 1620 | 22.16 | 51 | 0.48 | 53 |

The bundled puzzles never require a guess under MRV (nodes = blanks + 1). That says more about the
puzzles than about the solver: they are easy.

**Invalid and unsatisfiable inputs** (same script; `DEAD_LAST_CELL` has consistent givens, column 9 =
1..8 and r9c1 = 9, so r9c9 has no candidate):

| input | MRV + bitmask (`sudoku.solver`) | original algorithm (`sudoku.naive`) |
|---|---|---|
| `'55' + '0'*79` (two 5s in row 1) | `InvalidPuzzleError: duplicate givens: r1c1=5/r1c2` after 0.077 ms | no answer after 1,000,000 calls (19.5 s); the original script was still searching after 20 s / 4.9 M placements in an earlier check |
| `DEAD_LAST_CELL` | `unsatisfiable` after 1 node (0.100 ms) | no answer after 1,000,000 calls (20.8 s) |

## Vision pipeline

1. grayscale -> Gaussian blur -> adaptive threshold (inverted);
2. contours -> 4-vertex convex approximations; every candidate is rectified and scored by how strongly
   lines appear at the 8 expected inner grid positions in both directions; the best score wins (so the
   outline of the sheet is not mistaken for the grid) and a minimum score rejects images without a grid;
3. corners ordered TL, TR, BR, BL (angle around the centroid) -> `cv2.getPerspectiveTransform` ->
   `cv2.warpPerspective` to 450x450;
4. 81 cells of 50x50 px; per cell: 12 % margin crop, contrast gate, Otsu threshold, removal of
   grid-line remnants, centred connected component -> empty or a 28x28 MNIST-style digit image;
5. HOG-style + thumbnail features (NumPy) -> one-hidden-layer MLP (64 units) -> digit 1-9 + probability;
6. orientation: the classifier's mean log-probability is compared for the 4 quarter turns of the
   rectified grid; if another turn is clearly better (> 0.05), the corners are shifted cyclically and the
   grid is read again (this handles grids photographed sideways or upside down);
7. validate givens and solve; draw the missing digits on a 450x450 canvas, warp it back with the inverse
   homography and alpha-blend it onto the photo.

**Digit classifier.** Trained with scikit-learn on 27,000 synthetic printed cells (3,000 per digit; 56 of
them were rejected by the empty-cell test, so 26,944 were used), rendered with 19 font families (OpenCV
Hershey fonts plus the DejaVu and Ubuntu TrueType fonts installed on the training machine) with random
size, offset, rotation, shear, stroke weight, grid-line remnants, lighting, blur, noise, resolution and
JPEG quality. Three font families (`hershey_triplex`, `DejaVuSerif-Bold`, `UbuntuSansMono`) were held out.
Inference needs only NumPy; the weights are committed (`sudoku/models/digits.npz`, 132 KB).

### Measured accuracy (synthetic data only)

**(1) Per-digit accuracy on held-out synthetic cells** — `python -m sudoku.digits evaluate --per-class 1000
--empty 1000 --seed 12345` (new random cells, not seen in training; a digit wrongly judged empty counts as
an error):

| test set | cells | digit accuracy | digits judged empty | empty cells judged empty |
|---|---|---|---|---|
| training font families, new samples | 9,000 digits + 1,000 empty | 99.49 % | 18 | 1,000 / 1,000 |
| 3 held-out font families | 9,000 digits + 1,000 empty | 99.33 % | 12 | 1,000 / 1,000 |

| digit | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|
| training fonts | 99.3 % | 99.7 % | 99.1 % | 99.6 % | 99.3 % | 99.7 % | 99.7 % | 99.7 % | 99.3 % |
| held-out fonts | 99.5 % | 99.2 % | 99.5 % | 99.5 % | 98.8 % | 99.1 % | 99.9 % | 99.3 % | 99.2 % |

**(2) End-to-end on synthetic photographed grids** — `python -m sudoku.evaluate`. Each image is a random
uniquely solvable puzzle (24-36 givens) printed in a random font (all 22 families, including the held-out
ones) on a sheet placed on a cluttered background with a random rotation and perspective, lighting
gradients, blur, noise and JPEG compression (960x720 px). The evaluation images come from a different
generator than the training cells and were never used for training; seed 1 was used during development.

| setting (N = 300 images, seed 31337) | grid found in the right orientation (all corners within 10 px) | median corner error | cell accuracy (81 cells per image) | fully correct grids | solved correctly | wrong solution printed | other failures | s/image |
|---|---|---|---|---|---|---|---|---|
| default: rotation +-20 deg, corner jitter 10 % | 300/300 | 1.64 px | 24,296/24,300 (99.98 %) | 296/300 (98.7 %) | 297/300 (99.0 %) | 2, both flagged "multiple solutions" | 1 unsatisfiable | 0.75 |
| hard: rotation +-35 deg, corner jitter 18 % | 299/300 | 1.95 px | 24,276/24,300 (99.90 %) | 287/300 (95.7 %) | 288/300 (96.0 %) | 5: 4 flagged "multiple", **1 reported as unique but wrong** | 5 contradictory givens, 2 unsatisfiable | 0.75 |
| any rotation: +-180 deg, corner jitter 10 % | 299/300 | 1.83 px | 24,253/24,300 (99.81 %) | 291/300 (97.0 %) | 292/300 (97.3 %) | 0 | 6 contradictory givens, 2 unsatisfiable | 0.90 |

Commands: `python -m sudoku.evaluate --n 300 --seed 31337` (default), `... --max-rotation 35
--max-perspective 0.18` (hard), `... --max-rotation 180` (any rotation); model sha256 `bc0a913e...f39675`.
Times are wall-clock per image (detection + reading + solving + overlay) on the same loaded machine, five
evaluations running in parallel.

How to read this:
- "Solved correctly" = the solver proved a unique solution and it equals the true solution. It can
  exceed "fully correct grids": in image 265 one given was missed (read as empty) and the puzzle stayed
  uniquely solvable.
- One misread digit usually makes the givens contradictory or the puzzle unsatisfiable/ambiguous, which
  is reported, not silently solved. The dangerous case happened once (hard setting, image 214): r1c9 was
  read as 9 instead of 5 with probability 0.485, the misread puzzle still had a unique solution, and a
  wrong solution was printed. The CLI lists digits with p < 0.9 as "Low-confidence digits", so this case
  would have been flagged, but not prevented.
- Evaluation history: the first final run used seed 2024 and showed 3 hard-setting images read sideways
  (corner order shifted by a quarter turn). That led to the orientation check (step 6). Seed 2024
  before/after the fix: default 296/300 solved both times; hard 281/300 -> 283/300. Because seed 2024
  influenced a design change, the table above uses a fresh seed (31337) that was run only once, after
  the fix.

**What is not measured:** real photos (camera noise, glare, shadows across the grid, curved or folded
paper, newspaper print, handwriting, partially visible grids, very low resolution). Expect lower accuracy
there until it is measured. TODO(you): build a small labelled set of real photos and report the same
metrics.

## Reproducing the model and the numbers

```bash
pip install -e ".[dev]"
python -m sudoku.digits train --out sudoku/models/digits.npz --per-class 3000 --seed 0   # ~3.5 min CPU
python -m sudoku.digits evaluate --per-class 1000 --empty 1000 --seed 12345
python -m sudoku.evaluate --n 300 --seed 31337
python -m sudoku.evaluate --n 300 --seed 31337 --max-rotation 35 --max-perspective 0.18
python -m sudoku.evaluate --n 300 --seed 31337 --max-rotation 180
python scripts/bench_solvers.py --repeat 5
```

Training renders TrueType fonts from `/usr/share/fonts/truetype/{dejavu,ubuntu}` when they exist (Linux);
without them only the Hershey fonts are used and the resulting model and numbers will differ.

## Requirements

- Python >= 3.10 (developed and tested on CPython 3.14.4 only; the CI workflow targets 3.10 and 3.12 but
  has not run yet — TODO(you): check the first GitHub Actions run).
- Runtime: `numpy>=1.24,<3`, `opencv-python-headless>=4.8,<6` (tested with numpy 2.5.4, OpenCV 5.0.0).
- Training/synthetic data/tests: `scikit-learn>=1.3,<2` (tested 1.9.1), `pillow>=10,<14` (tested 13.0.0),
  `pytest`, `ruff`.
- The solver alone (`sudoku.solver`, `sudoku.naive`, `--puzzle` mode) needs only the standard library.

## Tests and CI

```bash
pytest -q          # solver, parsing, animation, CLI, digits, vision geometry, synthetic end-to-end
ruff check . && ruff format --check .
```

`.github/workflows/ci.yml` runs the same commands on Python 3.10 and 3.12 (CPU only, no downloads
besides pip packages). Locally (Python 3.14.4, fresh venv with `pip install -e ".[dev]"`): ruff clean,
all tests pass in about 10 s.

## Changes since the 2024 version

- `solve.py` (original script, kept): `CLEAR` is now `cls` on Windows and `clear` elsewhere (it used to
  print `sh: 1: cls: not found` on every frame on Linux/macOS), and it prints the working `board`.
- Input validation: `.` blanks are accepted, wrong lengths are rejected (an 80-character string used to
  build an 8-row board silently), duplicate givens are rejected (the original solver reported a board
  with a duplicate given as solved).
- Unsatisfiable input is detected quickly instead of searching for a very long time (see the table above).
- The README no longer claims Python 2.2+ support (the code uses Python 3 syntax) or "under one second
  for most puzzles" without saying under which conditions; measured numbers are given instead.

## Future work

- Real-photo evaluation set; confidence-aware correction (use the classifier's second choice for
  low-confidence cells when the read givens conflict).
- Alternative solvers (exact cover / Dancing Links, SAT) and a benchmark on a public set of hard puzzles.
- Live camera / AR overlay.

## Credits and provenance

- TODO(you): the original `solve.py` follows the widely shared "Python Sudoku backtracking" tutorial
  structure (`solve` / `is_valid` / find-empty helper). If it was based on a specific tutorial, link it here.
- The detection approach (adaptive threshold, largest grid-like quadrilateral, perspective warp, per-cell
  classification) is the standard OpenCV recipe used by many Sudoku-from-photo tutorials; the code in
  `sudoku/` was written for this repository.
- Training renders the DejaVu and Ubuntu fonts installed on the machine; the fonts themselves are not
  redistributed here. MNIST is not used.

## License

MIT — see [LICENSE](LICENSE).
