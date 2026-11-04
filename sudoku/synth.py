"""Synthetic data for the vision pipeline.

* :func:`make_cell` renders one printed digit (or an empty cell) the way a cell looks after the grid has
  been rectified: random font, size, offset, rotation/shear, stroke width, grid-line remnants,
  illumination gradient, blur, noise, low source resolution and JPEG artefacts. Used to train and test
  the digit classifier.
* :func:`make_grid_photo` renders a full puzzle on "paper", places it on a cluttered background with a
  random rotation and perspective, and adds lighting gradients, blur, noise and JPEG compression. Used
  for the end-to-end evaluation (it is *not* used for training).

Fonts: OpenCV's built-in Hershey fonts are always available; TrueType fonts are picked up from
``TTF_DIRS`` when present (Pillow is required for those). Nothing here claims to model real phone
photos (curved paper, glare, handwriting, motion blur are not simulated).
"""

from __future__ import annotations

import functools
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .solver import count_solutions, to_string

HERSHEY = {
    "hershey_simplex": cv2.FONT_HERSHEY_SIMPLEX,
    "hershey_plain": cv2.FONT_HERSHEY_PLAIN,
    "hershey_duplex": cv2.FONT_HERSHEY_DUPLEX,
    "hershey_complex": cv2.FONT_HERSHEY_COMPLEX,
    "hershey_triplex": cv2.FONT_HERSHEY_TRIPLEX,
    "hershey_complex_small": cv2.FONT_HERSHEY_COMPLEX_SMALL,
}
TTF_DIRS = ("/usr/share/fonts/truetype/dejavu", "/usr/share/fonts/truetype/ubuntu")
# Font families never shown to the classifier during training (used to measure font generalisation).
HELD_OUT_FAMILIES = ("hershey_triplex", "DejaVuSerif-Bold", "UbuntuSansMono[wght]")
# Very thin variable-font instances are skipped: they are rare in printed puzzles.
_SKIP_INSTANCE_WORDS = ("Thin", "ExtraLight")


@dataclass(frozen=True)
class FontFace:
    family: str  # Hershey font name or TTF file stem
    path: str | None = None  # TTF path (None for Hershey)
    instance: str | None = None  # named instance of a variable font

    @property
    def name(self) -> str:
        return f"{self.family}:{self.instance}" if self.instance else self.family


def list_fonts(ttf_dirs: tuple[str, ...] = TTF_DIRS) -> list[FontFace]:
    """All usable font faces, in a deterministic order. Symlinked duplicates are skipped."""
    return list(_list_fonts(tuple(ttf_dirs)))


@functools.lru_cache(maxsize=8)
def _list_fonts(ttf_dirs: tuple[str, ...]) -> tuple[FontFace, ...]:
    faces = [FontFace(name) for name in HERSHEY]
    try:
        from PIL import ImageFont
    except ImportError:  # Pillow missing: Hershey fonts only
        return tuple(faces)
    seen: set[Path] = set()
    for d in ttf_dirs:
        for path in sorted(Path(d).glob("*.ttf")) if Path(d).is_dir() else []:
            real = path.resolve()
            if real in seen:
                continue
            seen.add(real)
            font = ImageFont.truetype(str(real), 32)
            try:
                instances = [n.decode() if isinstance(n, bytes) else n for n in font.get_variation_names()]
            except OSError:  # not a variable font
                instances = []
            instances = [n for n in instances if not any(w in n for w in _SKIP_INSTANCE_WORDS)]
            if instances:
                faces.extend(FontFace(real.stem, str(real), inst) for inst in instances)
            else:
                faces.append(FontFace(real.stem, str(real)))
    return tuple(faces)


def split_fonts(faces: list[FontFace]) -> tuple[list[FontFace], list[FontFace]]:
    train = [f for f in faces if f.family not in HELD_OUT_FAMILIES]
    held = [f for f in faces if f.family in HELD_OUT_FAMILIES]
    return train, held


def pick_font(rng: np.random.Generator, faces: list[FontFace]) -> FontFace:
    """Uniform over families, then over the family's instances (so variable fonts do not dominate)."""
    families = sorted({f.family for f in faces})
    family = families[rng.integers(len(families))]
    options = [f for f in faces if f.family == family]
    return options[rng.integers(len(options))]


@functools.lru_cache(maxsize=4096)
def _glyph(face: FontFace, digit: int, weight: int) -> np.ndarray:
    """High-resolution coverage mask (float32, 0..1) of one digit, tightly cropped (~96 px tall)."""
    text = str(digit)
    if face.path is None:
        font = HERSHEY[face.family]
        scale = 96 / cv2.getTextSize("8", font, 1.0, 1)[0][1]
        thickness = max(1, int(round(scale * (0.8 + 0.6 * weight))))
        canvas = np.zeros((220, 220), np.uint8)
        cv2.putText(canvas, text, (40, 160), font, scale, 255, thickness, cv2.LINE_AA)
    else:
        from PIL import Image, ImageDraw, ImageFont

        font = ImageFont.truetype(face.path, 128)
        if face.instance:
            font.set_variation_by_name(face.instance)
        img = Image.new("L", (240, 240), 0)
        ImageDraw.Draw(img).text((40, 20), text, fill=255, font=font)
        canvas = np.asarray(img)
        if weight:  # optional extra boldness for static fonts
            canvas = cv2.dilate(canvas, np.ones((2 * weight + 1, 2 * weight + 1), np.uint8))
    ys, xs = np.nonzero(canvas)
    crop = canvas[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    return crop.astype(np.float32) / 255.0


def render_glyph(face: FontFace, digit: int, rng: np.random.Generator) -> np.ndarray:
    weight = int(rng.integers(0, 3)) if face.path is None else int(rng.random() < 0.15)
    return _glyph(face, digit, weight)


def _affine_glyph(glyph: np.ndarray, height: float, rng: np.random.Generator, max_rot: float = 6.0) -> np.ndarray:
    """Scale glyph to ``height`` px and apply a small random rotation/shear; returns a padded coverage mask."""
    h, w = glyph.shape
    s = height / h
    angle = np.deg2rad(rng.uniform(-max_rot, max_rot))
    shear = rng.uniform(-0.12, 0.12)
    a = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]) @ np.array([[1, shear], [0, 1]])
    a = a * s
    corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float64) @ a.T
    lo, hi = corners.min(0), corners.max(0)
    size = np.ceil(hi - lo).astype(int) + 2
    m = np.hstack([a, (-lo + 1)[:, None]])
    return cv2.warpAffine(glyph, m, (int(size[0]), int(size[1])), flags=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)


def _paste(canvas: np.ndarray, coverage: np.ndarray, cx: float, cy: float, ink: float) -> None:
    """Alpha-blend ``coverage`` (centred at cx, cy) onto ``canvas`` in ink colour, clipping at borders."""
    gh, gw = coverage.shape
    x0, y0 = int(round(cx - gw / 2)), int(round(cy - gh / 2))
    H, W = canvas.shape[:2]
    xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + gw, W), min(y0 + gh, H)
    if xa >= xb or ya >= yb:
        return
    a = coverage[ya - y0 : yb - y0, xa - x0 : xb - x0]
    if canvas.ndim == 3:
        a = a[..., None]
    region = canvas[ya:yb, xa:xb]
    canvas[ya:yb, xa:xb] = region * (1 - a) + ink * a


def _jpeg(img: np.ndarray, quality: int) -> np.ndarray:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    assert ok
    return cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)


def make_cell(rng: np.random.Generator, face: FontFace, digit: int, size: int = 50) -> np.ndarray:
    """One rectified cell (uint8, ``size`` x ``size``); ``digit == 0`` gives an empty cell."""
    r = int(rng.integers(22, 90))  # source resolution of the cell in the photo
    bg = rng.uniform(150, 250)
    ink = rng.uniform(0, min(110, bg - 70))
    yy, xx = np.mgrid[0:r, 0:r].astype(np.float32) / r
    g = rng.uniform(-18, 18, size=2)
    canvas = np.full((r, r), bg, np.float32) + g[0] * (xx - 0.5) + g[1] * (yy - 0.5)
    if digit:
        glyph = _affine_glyph(render_glyph(face, digit, rng), rng.uniform(0.42, 0.75) * r, rng)
        off = rng.uniform(-0.07, 0.07, size=2) * r
        _paste(canvas, glyph, r / 2 + off[0], r / 2 + off[1], ink)
    # remnants of grid lines near the cell border (imperfect corners / perspective)
    line_ink = rng.uniform(0, min(120, bg - 60))
    for side in range(4):
        if rng.random() < 0.6:
            t = max(1, int(round(rng.uniform(0.02, 0.09) * r)))
            o = rng.uniform(-0.03, 0.13) * r  # distance of the line centre from the border
            tilt = rng.uniform(-0.04, 0.04) * r
            p = [o, o + tilt] if side in (0, 1) else [r - 1 - o, r - 1 - o + tilt]
            if side % 2 == 0:  # horizontal
                pts = ((0, p[0]), (r - 1, p[1]))
            else:  # vertical
                pts = ((p[0], 0), (p[1], r - 1))
            sh = 4
            p1 = tuple(int(round(v * (1 << sh))) for v in pts[0])
            p2 = tuple(int(round(v * (1 << sh))) for v in pts[1])
            cv2.line(canvas, p1, p2, float(line_ink), t, cv2.LINE_AA, sh)
    sigma = rng.uniform(0, 1.2)
    if sigma > 0.3:
        canvas = cv2.GaussianBlur(canvas, (0, 0), sigma)
    canvas += rng.normal(0, rng.uniform(0, 10), canvas.shape).astype(np.float32)
    interp = cv2.INTER_AREA if r > size else cv2.INTER_LINEAR
    cell = np.clip(cv2.resize(canvas, (size, size), interpolation=interp), 0, 255).astype(np.uint8)
    if rng.random() < 0.5:
        cell = _jpeg(cell, rng.integers(40, 96))
    return cell


# ----------------------------------------------------------------------------------------------------
# Puzzles and full grid "photos"
# ----------------------------------------------------------------------------------------------------


def random_solution(rng: np.random.Generator) -> str:
    """A random valid grid: a base pattern shuffled by validity-preserving permutations."""

    def shuffled_axis() -> list[int]:
        bands = rng.permutation(3)
        return [int(b) * 3 + int(i) for b in bands for i in rng.permutation(3)]

    rows, cols, digits = shuffled_axis(), shuffled_axis(), rng.permutation(9) + 1
    grid = [int(digits[(3 * (r % 3) + r // 3 + c) % 9]) for r in rows for c in cols]
    if rng.random() < 0.5:  # transpose
        grid = [grid[c * 9 + r] for r in range(9) for c in range(9)]
    return to_string(grid)


def make_puzzle(rng: np.random.Generator, target_givens: int = 30) -> tuple[str, str]:
    """Remove givens from a random solution while the puzzle stays uniquely solvable."""
    solution = random_solution(rng)
    cells = [int(c) for c in solution]
    givens = 81
    for i in rng.permutation(81):
        if givens <= target_givens:
            break
        keep = cells[i]
        cells[i] = 0
        if count_solutions(cells, limit=2, max_nodes=20_000) != 1:
            cells[i] = keep
        else:
            givens -= 1
    return to_string(cells), solution


def render_grid(
    puzzle: str, face: FontFace, rng: np.random.Generator, grid_px: int
) -> tuple[np.ndarray, np.ndarray, float]:
    """Render ``puzzle`` on a sheet of paper. Returns (paper BGR float32, grid corners in paper coords, bg)."""
    cell = grid_px / 9
    margin = int(rng.uniform(0.06, 0.25) * grid_px)
    top_extra = int(rng.uniform(0, 0.25) * grid_px)  # room for a title above the grid
    W, H = grid_px + 2 * margin, grid_px + 2 * margin + top_extra
    paper_tone = rng.uniform(200, 250)
    tint = rng.uniform(-8, 8, size=3)
    paper = np.empty((H, W, 3), np.float32)
    paper[:] = paper_tone + tint
    ox, oy = margin, margin + top_extra
    ink = float(rng.uniform(0, 70))
    if top_extra > 0.08 * grid_px and rng.random() < 0.7:  # a title line made of random digits
        x = ox
        for _ in range(int(rng.integers(3, 9))):
            g = _affine_glyph(render_glyph(face, int(rng.integers(1, 10)), rng), 0.5 * top_extra, rng, 0)
            _paste(paper, g, x + g.shape[1] / 2, margin + top_extra / 2, ink)
            x += g.shape[1] * 1.2
    thin = max(1, int(round(rng.uniform(0.01, 0.03) * cell)))
    thick = max(thin + 1, int(round(rng.uniform(0.05, 0.11) * cell)))
    line_ink = float(rng.uniform(0, 60))
    for k in range(10):
        t = thick if k % 3 == 0 else thin
        pos = int(round(k * cell))
        cv2.line(paper, (ox + pos, oy), (ox + pos, oy + grid_px), (line_ink,) * 3, t, cv2.LINE_AA)
        cv2.line(paper, (ox, oy + pos), (ox + grid_px, oy + pos), (line_ink,) * 3, t, cv2.LINE_AA)
    height = rng.uniform(0.45, 0.68) * cell
    for i, ch in enumerate(puzzle):
        if ch in "0.":
            continue
        r, c = divmod(i, 9)
        g = _affine_glyph(render_glyph(face, int(ch), rng), height, rng, max_rot=1.5)
        jitter = rng.uniform(-0.03, 0.03, size=2) * cell
        _paste(paper, g, ox + (c + 0.5) * cell + jitter[0], oy + (r + 0.5) * cell + jitter[1], ink)
    half = thick / 2  # the outer border's outer edge is the detectable grid boundary
    corners = np.array(
        [[ox - half, oy - half], [ox + grid_px + half, oy - half], [ox + grid_px + half, oy + grid_px + half],
         [ox - half, oy + grid_px + half]],
        np.float32,
    )  # fmt: skip
    return paper, corners, paper_tone


@dataclass
class SyntheticPhoto:
    image: np.ndarray  # BGR uint8
    puzzle: str
    solution: str
    corners: np.ndarray  # (4, 2) grid corners TL, TR, BR, BL in image coordinates
    font: str
    params: dict = field(default_factory=dict)


def make_grid_photo(
    rng: np.random.Generator,
    faces: list[FontFace] | None = None,
    size: tuple[int, int] = (960, 720),
    max_rotation: float = 20.0,
    max_perspective: float = 0.10,
    target_givens: tuple[int, int] = (24, 36),
) -> SyntheticPhoto:
    """A photographed-style image of a random uniquely solvable puzzle (see module docstring)."""
    faces = faces or list_fonts()
    face = pick_font(rng, faces)
    puzzle, solution = make_puzzle(rng, int(rng.integers(target_givens[0], target_givens[1] + 1)))
    W, H = size
    grid_px = int(rng.uniform(0.45, 0.80) * min(W, H))
    paper, grid_corners, paper_tone = render_grid(puzzle, face, rng, grid_px)

    # background: darker or lighter than the paper, with smooth blotches and a few random strokes
    bg_tone = rng.uniform(40, 200)
    small = rng.normal(bg_tone, 25, size=(6, 8, 3)).astype(np.float32)
    image = cv2.resize(small, (W, H), interpolation=cv2.INTER_CUBIC)
    for _ in range(int(rng.integers(0, 6))):
        p1, p2 = rng.integers(0, [W, H], size=(2, 2))
        cv2.line(
            image, tuple(map(int, p1)), tuple(map(int, p2)), (float(rng.uniform(0, 255)),) * 3, int(rng.integers(1, 6))
        )

    # paper placement: rotation + scale + perspective jitter, kept inside the frame
    ph, pw = paper.shape[:2]
    src = np.array([[0, 0], [pw, 0], [pw, ph], [0, ph]], np.float32)
    angle = np.deg2rad(rng.uniform(-max_rotation, max_rotation))
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]], np.float32)
    centred = (src - src.mean(0)) @ rot.T
    jitter = rng.uniform(-max_perspective, max_perspective, size=(4, 2)).astype(np.float32) * max(pw, ph)
    quad = centred + jitter
    span = quad.max(0) - quad.min(0)
    scale = min(1.0, 0.97 * W / span[0], 0.97 * H / span[1])
    quad = quad * scale
    lo, hi = quad.min(0), quad.max(0)
    shift = np.array([rng.uniform(-lo[0], W - hi[0]), rng.uniform(-lo[1], H - hi[1])], np.float32)
    quad = (quad + shift).astype(np.float32)
    h_paper = cv2.getPerspectiveTransform(src, quad)
    warped = cv2.warpPerspective(paper, h_paper, (W, H), flags=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    mask = cv2.warpPerspective(np.ones((ph, pw), np.float32), h_paper, (W, H), flags=cv2.INTER_LINEAR)[..., None]
    image = image * (1 - mask) + warped * mask
    corners = cv2.perspectiveTransform(grid_corners[None], h_paper)[0]

    # photometric effects
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    gx, gy = rng.uniform(-0.35, 0.35, size=2)
    light = 1.0 + gx * (xx / W - 0.5) + gy * (yy / H - 0.5)
    if rng.random() < 0.5:  # soft radial vignette / spotlight
        cx, cy = rng.uniform(0, W), rng.uniform(0, H)
        light *= 1.0 - rng.uniform(0, 0.3) * np.clip(np.hypot(xx - cx, yy - cy) / max(W, H), 0, 1)
    image = image * light[..., None]
    sigma = rng.uniform(0, 1.5)
    if sigma > 0.3:
        image = cv2.GaussianBlur(image, (0, 0), sigma)
    image += rng.normal(0, rng.uniform(0, 8), image.shape).astype(np.float32)
    image = np.clip(image, 0, 255).astype(np.uint8)
    quality = int(rng.integers(40, 96))
    image = _jpeg(image, quality)
    params = {
        "rotation_deg": float(np.rad2deg(angle)),
        "grid_px": grid_px,
        "blur_sigma": float(sigma),
        "jpeg_quality": quality,
        "paper_tone": float(paper_tone),
        "background_tone": float(bg_tone),
    }
    return SyntheticPhoto(image, puzzle, solution, corners.astype(np.float32), face.name, params)


def main(argv: list[str] | None = None) -> int:
    import argparse
    import json

    ap = argparse.ArgumentParser(prog="python -m sudoku.synth", description="write synthetic grid photos")
    ap.add_argument("--n", type=int, default=1)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out-dir", default="outputs/synthetic")
    args = ap.parse_args(argv)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    faces = list_fonts()
    for k in range(args.n):
        photo = make_grid_photo(np.random.default_rng([args.seed, k]), faces)
        stem = out / f"synthetic_{args.seed}_{k}"
        cv2.imwrite(str(stem.with_suffix(".jpg")), photo.image, [cv2.IMWRITE_JPEG_QUALITY, 92])
        info = {"puzzle": photo.puzzle, "solution": photo.solution, "font": photo.font, **photo.params}
        stem.with_suffix(".json").write_text(json.dumps(info, indent=2))
        print(stem.with_suffix(".jpg"), photo.font)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
