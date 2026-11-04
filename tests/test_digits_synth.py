import cv2
import numpy as np

from sudoku.digits import DEFAULT_MODEL, DigitClassifier, extract_digit, features
from sudoku.solver import count_solutions, is_complete_solution
from sudoku.synth import HERSHEY, FontFace, make_cell, make_puzzle, random_solution

# Hershey fonts are built into OpenCV, so these tests do not depend on system TrueType fonts.
HERSHEY_FACES = [FontFace(name) for name in HERSHEY]


def test_empty_cell_detection():
    rng = np.random.default_rng(0)
    empty = [make_cell(rng, HERSHEY_FACES[0], 0) for _ in range(50)]
    assert sum(extract_digit(c) is not None for c in empty) == 0
    lines_only = np.full((50, 50), 220, np.uint8)
    cv2.line(lines_only, (0, 2), (49, 3), 30, 3)
    cv2.line(lines_only, (47, 0), (46, 49), 30, 2)
    assert extract_digit(lines_only) is None
    with_digit = lines_only.copy()
    cv2.putText(with_digit, "7", (15, 38), cv2.FONT_HERSHEY_SIMPLEX, 1.1, 20, 3)
    img = extract_digit(with_digit)
    assert img is not None and img.shape == (28, 28) and img.max() > 0.5


def test_bundled_model_is_small_and_accurate_on_synthetic_cells():
    classifier = DigitClassifier.load()
    assert DEFAULT_MODEL.stat().st_size < 1_000_000
    assert classifier.meta["classes"] == list(range(1, 10))
    rng = np.random.default_rng(2)
    labels = np.tile(np.arange(1, 10), 20)
    imgs = [extract_digit(make_cell(rng, HERSHEY_FACES[rng.integers(len(HERSHEY_FACES))], int(d))) for d in labels]
    ok = np.array([i is not None for i in imgs])
    pred, conf = classifier.predict(np.stack([i for i in imgs if i is not None]))
    assert ok.mean() > 0.97
    assert (pred == labels[ok]).mean() > 0.97
    assert conf.min() > 0 and conf.max() <= 1
    assert features(np.zeros((2, 28, 28))).shape == (2, 520)


def test_synthetic_puzzles_are_valid_and_unique():
    rng = np.random.default_rng(5)
    assert is_complete_solution(random_solution(rng))
    puzzle, solution = make_puzzle(rng, 30)
    assert 81 - puzzle.count("0") == 30
    assert count_solutions(puzzle) == 1
    assert is_complete_solution(solution, puzzle)


def test_tall_three_near_the_border_is_not_erased_as_a_grid_line():
    # Regression: a first version cleared any border-band column whose ink spanned 70 % of the height,
    # which erased the back of large 3s (synthetic-cell evaluation: 31 of 2,700 digits lost, mostly 3s).
    rng = np.random.default_rng(4)
    clf = DigitClassifier.load()
    hits = 0
    for k in range(20):
        cell = np.full((50, 50), 225, np.uint8)
        cv2.putText(cell, "3", (12 + k % 4, 44), cv2.FONT_HERSHEY_DUPLEX, 1.45, 15, 3, cv2.LINE_AA)
        cell = np.clip(cell + rng.normal(0, 3, cell.shape), 0, 255).astype(np.uint8)
        img = extract_digit(cell)
        hits += img is not None and clf.predict(img[None])[0][0] == 3
    assert hits == 20


def test_model_save_load_round_trip(tmp_path):
    clf = DigitClassifier.load()
    path = tmp_path / "m.npz"
    clf.save(path)
    again = DigitClassifier.load(path)
    x = np.random.default_rng(0).random((3, 28, 28)).astype(np.float32)
    np.testing.assert_allclose(again.predict_proba(x), clf.predict_proba(x))
    assert again.meta == clf.meta
