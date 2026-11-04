import itertools

import cv2
import numpy as np
import pytest

from sudoku.__main__ import main
from sudoku.digits import DigitClassifier
from sudoku.solver import solve
from sudoku.synth import HERSHEY, FontFace, make_grid_photo
from sudoku.vision import (
    WARP_SIZE,
    GridNotFoundError,
    find_grid_corners,
    homography_to_square,
    order_corners,
    overlay_solution,
    read_grid,
    warp_grid,
)

# Hershey fonts are built into OpenCV, so these tests do not depend on system TrueType fonts.
HERSHEY_FACES = [FontFace(name) for name in HERSHEY]
TL_TR_BR_BL = np.array([[100, 80], [520, 120], [480, 560], [60, 500]], np.float32)


@pytest.fixture(scope="module")
def classifier():
    return DigitClassifier.load()


@pytest.fixture(scope="module")
def photos():
    return [make_grid_photo(np.random.default_rng([99, k]), HERSHEY_FACES) for k in range(3)]


@pytest.mark.parametrize("perm", list(itertools.permutations(range(4))))
def test_order_corners_any_input_order(perm):
    assert np.array_equal(order_corners(TL_TR_BR_BL[list(perm)]), TL_TR_BR_BL)


@pytest.mark.parametrize("angle", [-40, -25, -5, 0, 10, 30, 44])
def test_order_corners_rotated_square_has_four_distinct_points(angle):
    t = np.deg2rad(angle)
    rot = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    square = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float) @ rot.T * 100 + 300
    ordered = order_corners(square[::-1])
    assert len({tuple(p) for p in ordered.round(3)}) == 4
    np.testing.assert_allclose(ordered, square, atol=1e-3)  # TL stays TL for |angle| < 45


def test_homography_round_trip():
    h = homography_to_square(TL_TR_BR_BL)
    square = np.array([[0, 0], [WARP_SIZE, 0], [WARP_SIZE, WARP_SIZE], [0, WARP_SIZE]], np.float32)
    np.testing.assert_allclose(cv2.perspectiveTransform(TL_TR_BR_BL[None], h)[0], square, atol=1e-3)
    back = cv2.perspectiveTransform(square[None], np.linalg.inv(h))[0]
    np.testing.assert_allclose(back, TL_TR_BR_BL, atol=1e-3)


def test_grid_detection_matches_ground_truth_corners(photos):
    for photo in photos:
        found = find_grid_corners(photo.image)
        assert np.abs(found - photo.corners).max() < 6.0  # pixels, image is 960x720


def test_grid_is_preferred_over_paper_outline():
    # Regression: with "first candidate above threshold" the sheet outline (score ~0.52 here) won over
    # the grid (score ~0.80) for this seed; now the best-scoring quadrilateral is used.
    photo = make_grid_photo(np.random.default_rng([3, 3]), HERSHEY_FACES)
    assert np.abs(find_grid_corners(photo.image) - photo.corners).max() < 6.0


def test_warp_puts_grid_lines_at_cell_boundaries(photos):
    photo = photos[0]
    warped, _ = warp_grid(cv2.cvtColor(photo.image, cv2.COLOR_BGR2GRAY), photo.corners)
    assert warped.shape == (WARP_SIZE, WARP_SIZE)
    # the box border at x = 150 is darker than the middle of the neighbouring cells
    assert warped[:, 148:153].mean() < warped[:, 170:180].mean() - 20


def test_no_grid_raises():
    blank = np.full((400, 600, 3), 200, np.uint8)
    with pytest.raises(GridNotFoundError):
        find_grid_corners(blank)


def test_rectangles_that_are_not_sudoku_grids_are_rejected():
    page = np.full((600, 800), 120, np.uint8)
    cv2.rectangle(page, (100, 80), (700, 520), 235, -1)  # a blank sheet
    cv2.putText(page, "hello 123", (200, 300), cv2.FONT_HERSHEY_SIMPLEX, 2, 20, 3)
    table = np.full((600, 600), 230, np.uint8)  # a 4x4 table
    for i in range(5):
        cv2.line(table, (100 + i * 100, 100), (100 + i * 100, 500), 20, 3)
        cv2.line(table, (100, 100 + i * 100), (500, 100 + i * 100), 20, 3)
    for image in (page, table):
        with pytest.raises(GridNotFoundError):
            find_grid_corners(image)


def test_end_to_end_on_synthetic_photos(photos, classifier):
    cells = solved = 0
    for photo in photos:
        reading = read_grid(photo.image, classifier)
        cells += sum(a == int(b) for a, b in zip(reading.digits, photo.puzzle, strict=True))
        result = solve(reading.digits)
        solved += result.status == "unique" and result.solution == photo.solution
    assert cells / (81 * len(photos)) >= 0.98
    assert solved >= len(photos) - 1


@pytest.mark.parametrize("turn", [cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180, cv2.ROTATE_90_COUNTERCLOCKWISE])
def test_grid_turned_by_quarter_turns_is_read_upright(photos, classifier, turn):
    # Corner ordering assumes a roughly upright grid; the orientation check must undo quarter turns.
    photo = photos[0]
    turned = read_grid(cv2.rotate(photo.image, turn), classifier)
    assert "".join(map(str, turned.digits)) == photo.puzzle
    without_fix = read_grid(cv2.rotate(photo.image, turn), classifier, fix_orientation=False)
    assert "".join(map(str, without_fix.digits)) != photo.puzzle


def test_overlay_draws_only_inside_empty_cells(photos, classifier):
    photo = photos[1]
    reading = read_grid(photo.image, classifier)
    out = overlay_solution(photo.image, reading, photo.solution)
    assert out.shape == photo.image.shape and out.dtype == np.uint8
    changed = np.any(out != photo.image, axis=2)
    assert changed.any()
    inside = np.zeros(changed.shape, np.uint8)
    cv2.fillConvexPoly(inside, photo.corners.round().astype(np.int32), 1)
    assert not changed[inside == 0].any()
    # map changed pixels back into the rectified grid: they must fall in cells that were read as empty
    ys, xs = np.nonzero(changed)
    pts = cv2.perspectiveTransform(np.stack([xs, ys], 1).astype(np.float32)[None], reading.homography)[0]
    cells = (np.clip(pts[:, 1] // 50, 0, 8) * 9 + np.clip(pts[:, 0] // 50, 0, 8)).astype(int)
    assert all(reading.digits[i] == 0 for i in np.unique(cells))


def test_overlay_accepts_grayscale(photos, classifier):
    gray = cv2.cvtColor(photos[2].image, cv2.COLOR_BGR2GRAY)
    reading = read_grid(gray, classifier)
    out = overlay_solution(gray, reading, photos[2].solution)
    assert out.shape == (*gray.shape, 3)


def test_cli_image_mode(tmp_path, photos, capsys):
    src = tmp_path / "grid.png"
    cv2.imwrite(str(src), photos[0].image)
    out = tmp_path / "new_dir" / "solved.png"  # parent directory is created
    assert main([str(src), "--out", str(out), "--debug-dir", str(tmp_path / "dbg")]) == 0
    assert "Solution (unique)" in capsys.readouterr().out
    assert cv2.imread(str(out)).shape == photos[0].image.shape
    assert (tmp_path / "dbg" / "warped.png").exists()


def test_cli_image_errors(tmp_path, capsys):
    assert main([str(tmp_path / "missing.jpg")]) == 3
    noise = tmp_path / "noise.png"
    cv2.imwrite(str(noise), np.random.default_rng(0).integers(0, 255, (300, 300), dtype=np.uint8))
    assert main([str(noise)]) == 3
    assert "no Sudoku grid found" in capsys.readouterr().err
