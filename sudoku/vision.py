"""Photo -> grid -> 81 digits, and drawing the solution back onto the photo.

Steps (see README for the measured accuracy on synthetic images):

1. grayscale -> Gaussian blur -> adaptive threshold (inverted, so ink is white);
2. contours -> 4-vertex convex approximations (``approxPolyDP``); each candidate is rectified and
   scored by how strongly lines show up at the 8 expected inner positions in both directions; the
   best-scoring candidate wins (this rejects e.g. the outline of the sheet of paper) and a minimum
   score rejects images without a grid;
3. corners ordered TL, TR, BR, BL -> ``cv2.getPerspectiveTransform`` -> ``cv2.warpPerspective`` to a
   450x450 square (50x50 px per cell);
4. per cell: margin crop, empty-cell test and digit classification (:mod:`sudoku.digits`);
5. the solved digits are drawn on a blank 450x450 canvas and warped back with the *inverse*
   homography, then alpha-blended onto the original image.

Assumptions/limits: a flat (planar) grid; the best-scoring grid-like quadrilateral is taken as the puzzle.
Corners are ordered for a roughly upright grid; a grid that comes out turned by quarter turns is detected
from the classifier's confidence over the four orientations (``read_grid(fix_orientation=True)``).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .digits import DigitClassifier, extract_digit

WARP_SIZE = 450
CELL = WARP_SIZE // 9


class GridNotFoundError(RuntimeError):
    pass


@dataclass
class GridReading:
    digits: list[int]  # 81 values, 0 = empty
    confidences: list[float]  # classifier probability of the chosen digit (1.0 for cells judged empty)
    corners: np.ndarray  # (4, 2) float32, TL TR BR BL in input-image pixels
    homography: np.ndarray  # 3x3, input image -> rectified WARP_SIZE x WARP_SIZE grid
    warped: np.ndarray  # rectified grayscale grid
    cells: list[np.ndarray | None]  # normalised 28x28 digit images (None = empty)


def to_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def order_corners(points: np.ndarray) -> np.ndarray:
    """Order 4 points of a convex quadrilateral as top-left, top-right, bottom-right, bottom-left.

    Points are sorted by angle around their centroid (clockwise on screen, where y points down) and the
    sequence is rotated to start at the point with the smallest x + y. Unlike the plain sum/difference
    rule this never returns the same point twice.
    """
    pts = np.asarray(points, np.float32).reshape(4, 2)
    centre = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - centre[1], pts[:, 0] - centre[0])
    pts = pts[np.argsort(angles)]
    return np.roll(pts, -int(np.argmin(pts.sum(axis=1))), axis=0)


def homography_to_square(corners: np.ndarray, size: int = WARP_SIZE) -> np.ndarray:
    """Homography mapping ``corners`` (in the order TL, TR, BR, BL of the *output*) to a size x size square.

    The corners are used in the given order (not re-sorted), so a cyclically shifted order rotates the output.
    """
    dst = np.array([[0, 0], [size, 0], [size, size], [0, size]], np.float32)
    return cv2.getPerspectiveTransform(np.asarray(corners, np.float32).reshape(4, 2), dst)


def warp_grid(gray: np.ndarray, corners: np.ndarray, size: int = WARP_SIZE) -> tuple[np.ndarray, np.ndarray]:
    """Rectify the grid (corners in cyclic order, see :func:`homography_to_square`); returns (warped, homography)."""
    h = homography_to_square(corners, size)
    side = np.mean(np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1))
    shrink = side / size
    if shrink > 1.5:  # low-pass before downsampling to avoid aliasing thin strokes
        gray = cv2.GaussianBlur(gray, (0, 0), 0.4 * shrink)
    return cv2.warpPerspective(gray, h, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), h


def _binarise(gray: np.ndarray, block: int) -> np.ndarray:
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    return cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block, 5)


def grid_line_score(binary_warped: np.ndarray) -> float:
    """How much the 16 inner grid lines stand out in a rectified, binarised candidate.

    For each direction the ink profile (fraction of inked pixels per column/row) is compared with its
    median: score = median over the 16 expected line positions of (peak within +-3 px - median). A real
    grid gives a high score; a sheet outline, a photo frame or texture/noise gives a low one.
    """
    ink = binary_warped > 0
    cell = ink.shape[0] / 9
    scores = []
    for profile in (ink.mean(axis=0), ink.mean(axis=1)):  # columns -> vertical lines, rows -> horizontal
        base = float(np.median(profile))
        for k in range(1, 9):
            p = int(round(k * cell))
            scores.append(float(profile[max(p - 3, 0) : p + 4].max()) - base)
    return float(np.median(scores))


def find_grid_corners(
    image: np.ndarray, max_side: int = 1000, min_area: float = 0.04, min_score: float = 0.4
) -> np.ndarray:  # fmt: skip
    """Locate the Sudoku grid; returns its corners (TL, TR, BR, BL) in input-image pixels."""
    gray = to_gray(image)
    scale = min(1.0, max_side / max(gray.shape))
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else gray
    binary = _binarise(small, block=max(11, (min(small.shape) // 40) | 1))
    binary = cv2.dilate(binary, np.ones((3, 3), np.uint8))  # close small gaps in the grid lines
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    area_min = min_area * small.shape[0] * small.shape[1]
    candidates = sorted((c for c in contours if cv2.contourArea(c) >= area_min), key=cv2.contourArea, reverse=True)
    best, best_score = None, 0.0
    for contour in candidates[:25]:
        approx = cv2.approxPolyDP(contour, 0.02 * cv2.arcLength(contour, True), True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            continue
        corners = order_corners(approx.reshape(4, 2))
        h = homography_to_square(corners, 225)
        score = grid_line_score(_binarise(cv2.warpPerspective(small, h, (225, 225)), block=11))
        if score > best_score:  # e.g. the sheet of paper around the grid also passes, but scores lower
            best, best_score = corners, score
    if best is None or best_score < min_score:
        raise GridNotFoundError(
            f"no grid-like quadrilateral found ({len(candidates)} large contours, best line score {best_score:.2f})"
        )
    return (best / scale).astype(np.float32)


def _read_cells(warped: np.ndarray) -> list[np.ndarray | None]:
    return [
        extract_digit(warped[r * CELL : (r + 1) * CELL, c * CELL : (c + 1) * CELL]) for r in range(9) for c in range(9)
    ]


def orientation_scores(digit_images: np.ndarray, classifier: DigitClassifier) -> list[float]:
    """Mean log-probability of the predicted digits when the grid is turned by k = 0..3 quarter turns (CCW)."""
    scores = []
    for k in range(4):
        _, conf = classifier.predict(np.rot90(digit_images, k, axes=(1, 2)))
        scores.append(float(np.log(np.clip(conf, 1e-6, 1.0)).mean()))
    return scores


def read_grid(
    image: np.ndarray, classifier: DigitClassifier | None = None, fix_orientation: bool = True
) -> GridReading:  # fmt: skip
    """Detect, rectify and read the grid. Raises :class:`GridNotFoundError`.

    Corner ordering assumes the grid is roughly upright; with strong rotation plus perspective the grid can
    come out turned by 90/180/270 degrees. With ``fix_orientation`` the classifier's confidence is
    compared for the four quarter turns and, if a turn is clearly more confident (mean log-probability
    higher by more than 0.05), the corners are re-ordered and the grid is read again.
    """
    classifier = classifier or DigitClassifier.load()
    gray = to_gray(image)
    corners = find_grid_corners(image)
    warped, h = warp_grid(gray, corners)
    cells = _read_cells(warped)
    idx = [i for i, d in enumerate(cells) if d is not None]
    if fix_orientation and idx:
        scores = orientation_scores(np.stack([cells[i] for i in idx]), classifier)
        k = int(np.argmax(scores))
        if k and scores[k] - scores[0] > 0.05:
            # np.rot90(warped, k) moves the warped corner with index k to the top-left
            corners = np.roll(corners, -k, axis=0)
            warped, h = warp_grid(gray, corners)
            cells = _read_cells(warped)
            idx = [i for i, d in enumerate(cells) if d is not None]
    digits, conf = [0] * 81, [1.0] * 81
    if idx:
        pred, p = classifier.predict(np.stack([cells[i] for i in idx]))
        for i, d, c in zip(idx, pred, p, strict=True):
            digits[i], conf[i] = int(d), float(c)
    return GridReading(digits, conf, corners, h, warped, cells)


def overlay_solution(
    image: np.ndarray, reading: GridReading, solution: str, color: tuple[int, int, int] = (30, 150, 30)
) -> np.ndarray:
    """Draw the digits of ``solution`` into the cells that were read as empty, in perspective.

    The digits are rendered on a rectified canvas and mapped back with the inverse homography.
    Returns a BGR image with the same height and width as ``image``.
    """
    base = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image[..., :3]
    canvas = np.zeros((WARP_SIZE, WARP_SIZE), np.uint8)
    font, thickness = cv2.FONT_HERSHEY_SIMPLEX, 3
    scale = 0.6 * CELL / cv2.getTextSize("8", font, 1.0, thickness)[0][1]
    for i, ch in enumerate(solution):
        if reading.digits[i]:
            continue
        (tw, th), _ = cv2.getTextSize(ch, font, scale, thickness)
        r, c = divmod(i, 9)
        org = (int(c * CELL + (CELL - tw) / 2), int(r * CELL + (CELL + th) / 2))
        cv2.putText(canvas, ch, org, font, scale, 255, thickness, cv2.LINE_AA)
    h_inv = np.linalg.inv(reading.homography)
    height, width = base.shape[:2]
    alpha = cv2.warpPerspective(canvas, h_inv, (width, height), flags=cv2.INTER_LINEAR).astype(np.float32) / 255
    alpha = alpha[..., None]
    out = base.astype(np.float32) * (1 - alpha) + np.array(color, np.float32) * alpha
    return out.astype(np.uint8)


def save_debug(reading: GridReading, out_dir: str | Path) -> None:
    """Write the rectified grid (with the read digits) and a sheet of the normalised cell images."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    annotated = cv2.cvtColor(reading.warped, cv2.COLOR_GRAY2BGR)
    for i, d in enumerate(reading.digits):
        if d:
            r, c = divmod(i, 9)
            cv2.putText(annotated, str(d), (c * CELL + 2, r * CELL + 14), cv2.FONT_HERSHEY_PLAIN, 1.0, (0, 0, 255), 1)
    cv2.imwrite(str(out / "warped.png"), annotated)
    blank = np.zeros((28, 28), np.float32)
    tiles = [c if c is not None else blank for c in reading.cells]
    sheet = np.vstack([np.hstack(tiles[r * 9 : (r + 1) * 9]) for r in range(9)])
    cv2.imwrite(str(out / "cells.png"), (sheet * 255).astype(np.uint8))
