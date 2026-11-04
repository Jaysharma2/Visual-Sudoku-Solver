"""Everything about a single rectified cell: empty-cell detection, digit normalisation and classification.

Pipeline per cell (grayscale, e.g. 50x50 after the grid warp):

1. crop a margin (default 12 % per side) to drop most of the grid lines;
2. contrast gate: if the 90th-2nd percentile spread is small the cell is empty;
3. Otsu threshold inside that range, connected components; drop specks, components far from the
   centre and elongated components touching the border (grid-line remnants); if nothing is left the
   cell is empty;
4. crop the digit's bounding box, scale its longer side to 20 px and centre it in 28x28 (MNIST-style);
5. features = HOG-style gradient histograms (implemented in NumPy) + a 14x14 thumbnail;
6. a small MLP (one hidden layer) gives probabilities for the digits 1-9.

The MLP is trained with scikit-learn on synthetic printed digits (``sudoku.synth.make_cell``) and its
weights are stored in ``sudoku/models/digits.npz``; inference needs only NumPy. Train/evaluate:

    python -m sudoku.digits train --out sudoku/models/digits.npz
    python -m sudoku.digits evaluate
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

DEFAULT_MODEL = Path(__file__).with_name("models") / "digits.npz"
OUT, INNER = 28, 20


def extract_digit(
    cell: np.ndarray, margin: float = 0.12, min_contrast: float = 40.0
) -> np.ndarray | None:  # fmt: skip
    """Return a normalised 28x28 float32 digit image (ink = 1) or ``None`` if the cell looks empty."""
    if cell.ndim == 3:
        cell = cv2.cvtColor(cell, cv2.COLOR_BGR2GRAY)
    h, w = cell.shape
    m = int(round(margin * min(h, w)))
    roi = cv2.GaussianBlur(cell[m : h - m, m : w - m], (3, 3), 0)
    H, W = roi.shape
    lo, hi = np.percentile(roi, [2, 90])
    if hi - lo < min_contrast:
        return None
    clipped = np.clip(roi, lo, hi)
    thr, _ = cv2.threshold(((clipped - lo) * (255.0 / (hi - lo))).astype(np.uint8), 0, 255, cv2.THRESH_OTSU)
    thr = lo + thr * (hi - lo) / 255.0
    mask = _clear_border_lines((roi < thr).astype(np.uint8))
    n, labels, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
    best, best_area = -1, 0
    for k in range(1, n):
        x, y, ww, hh, area = stats[k]
        if hh < 0.25 * H or area < 0.015 * H * W:
            continue  # specks / short fragments
        touches = x == 0 or y == 0 or x + ww == W or y + hh == H
        if touches and max(ww / W, hh / H) > 0.7 and min(ww / W, hh / H) < 0.2:
            continue  # grid-line remnant along the border
        cx, cy = cents[k]
        if abs(cx - W / 2) > 0.3 * W or abs(cy - H / 2) > 0.3 * H:
            continue  # not centred: neighbour digit or clutter
        if area > best_area:
            best, best_area = k, area
    if best < 0:
        return None
    x, y, ww, hh, _ = stats[best]
    # merge nearby pieces of the same digit (strokes broken by thresholding)
    pad = int(0.1 * max(H, W))
    x0, y0, x1, y1 = x - pad, y - pad, x + ww + pad, y + hh + pad
    keep = labels == best
    for k in range(1, n):
        if k == best:
            continue
        kx, ky, kw, kh, area = stats[k]
        if area >= 4 and kx >= x0 and ky >= y0 and kx + kw <= x1 and ky + kh <= y1:
            keep |= labels == k
    ys, xs = np.nonzero(keep)
    digit = keep[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1].astype(np.float32)
    return normalise(digit)


def _clear_border_lines(mask: np.ndarray, band: float = 0.22, min_run: float = 0.7) -> np.ndarray:
    """Erase grid-line remnants: rows (columns) in the outer ``band`` with an unbroken ink run longer than
    ``min_run`` of the width (height).

    Runs are measured on a 3-pixel-thick window so slightly tilted lines are still caught. Digit strokes
    near the border (the bar of a 7, the back of a 3) are shorter or interrupted.
    """
    mask = mask.copy()
    for m in (mask, mask.T):  # rows of mask = horizontal lines; rows of mask.T = vertical lines (views)
        n, length = m.shape
        padded = np.pad(m, ((1, 1), (0, 0)))
        thick = padded[:-2] | padded[1:-1] | padded[2:]
        b = int(np.ceil(band * n))
        for i in [*range(b), *range(n - b, n)]:
            if _longest_run(thick[i]) >= min_run * length:
                m[max(i - 1, 0) : i + 2] = 0
    return mask


def _longest_run(row: np.ndarray) -> int:
    edges = np.diff(np.concatenate(([0], row.astype(np.int8), [0])))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    return int((ends - starts).max()) if starts.size else 0


def normalise(digit: np.ndarray) -> np.ndarray:
    """Scale a tightly cropped ink mask so its longer side is 20 px and centre it in a 28x28 canvas."""
    dh, dw = digit.shape
    s = INNER / max(dh, dw)
    nh, nw = max(1, int(round(dh * s))), max(1, int(round(dw * s)))
    small = cv2.resize(digit, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    out = np.zeros((OUT, OUT), np.float32)
    y0, x0 = (OUT - nh) // 2, (OUT - nw) // 2
    out[y0 : y0 + nh, x0 : x0 + nw] = small
    return np.clip(out, 0, 1)


def features(images: np.ndarray) -> np.ndarray:
    """HOG-style features (4x4 cells of 7x7 px, 9 unsigned orientation bins, 2x2 block L2-Hys) + 14x14 thumbnail."""
    images = np.asarray(images, np.float32).reshape(-1, OUT, OUT)
    gx = np.zeros_like(images)
    gy = np.zeros_like(images)
    gx[:, :, 1:-1] = images[:, :, 2:] - images[:, :, :-2]
    gy[:, 1:-1, :] = images[:, 2:, :] - images[:, :-2, :]
    mag = np.hypot(gx, gy)
    ang = np.mod(np.arctan2(gy, gx), np.pi)
    bins = 9
    pos = ang / np.pi * bins - 0.5  # linear interpolation between neighbouring bins
    b0 = np.floor(pos).astype(np.int64)
    frac = pos - b0
    n = images.shape[0]
    cells = OUT // 7
    hist = np.zeros((n, cells, cells, bins), np.float32)
    cy = (np.arange(OUT) // 7)[None, :, None].repeat(OUT, 2)
    cx = (np.arange(OUT) // 7)[None, None, :].repeat(OUT, 1)
    idx_n = np.arange(n)[:, None, None]
    for b, wgt in ((b0 % bins, 1 - frac), ((b0 + 1) % bins, frac)):
        np.add.at(hist, (idx_n, cy, cx, b), mag * wgt)
    blocks = []
    for by in range(cells - 1):
        for bx in range(cells - 1):
            v = hist[:, by : by + 2, bx : bx + 2, :].reshape(n, -1)
            v = v / np.sqrt((v**2).sum(1, keepdims=True) + 1e-6)
            v = np.minimum(v, 0.2)
            v = v / np.sqrt((v**2).sum(1, keepdims=True) + 1e-6)
            blocks.append(v)
    thumb = images.reshape(n, 14, 2, 14, 2).mean((2, 4)).reshape(n, -1)
    return np.hstack(blocks + [thumb]).astype(np.float32)


class DigitClassifier:
    """NumPy-only inference for the small MLP stored in ``digits.npz``."""

    def __init__(self, params: dict[str, np.ndarray], meta: dict):
        self.p = params
        self.meta = meta

    @classmethod
    def load(cls, path: str | Path = DEFAULT_MODEL) -> DigitClassifier:
        with np.load(path, allow_pickle=False) as z:
            params = {k: z[k] for k in z.files if k != "meta"}
            meta = json.loads(str(z["meta"]))
        return cls(params, meta)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, meta=np.array(json.dumps(self.meta, sort_keys=True)), **self.p)

    def predict_proba(self, images: np.ndarray) -> np.ndarray:
        """Probabilities for digits 1..9, shape (n, 9)."""
        x = (features(images) - self.p["mean"]) / self.p["scale"]
        hidden = np.maximum(x @ self.p["W1"] + self.p["b1"], 0)
        logits = hidden @ self.p["W2"] + self.p["b2"]
        logits -= logits.max(1, keepdims=True)
        e = np.exp(logits)
        return e / e.sum(1, keepdims=True)

    def predict(self, images: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (digits 1..9, confidence) for a batch of 28x28 images."""
        proba = self.predict_proba(images)
        return proba.argmax(1) + 1, proba.max(1)


# ----------------------------------------------------------------------------------------------------
# Training / evaluation on synthetic printed digits (needs scikit-learn + Pillow: pip install -e ".[train]")
# ----------------------------------------------------------------------------------------------------


def synth_cells(n_per_class: int, seed: int, faces, empty: int = 0) -> tuple[list[np.ndarray], np.ndarray]:
    """Rendered cells for digits 1..9 (``n_per_class`` each) plus ``empty`` empty cells (label 0)."""
    from .synth import make_cell, pick_font

    rng = np.random.default_rng(seed)
    labels = np.concatenate([np.repeat(np.arange(1, 10), n_per_class), np.zeros(empty, np.int64)])
    rng.shuffle(labels)
    cells = [make_cell(rng, pick_font(rng, faces), int(d)) for d in labels]
    return cells, labels


def _extract_all(cells: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    imgs, ok = [], []
    for c in cells:
        d = extract_digit(c)
        ok.append(d is not None)
        imgs.append(d if d is not None else np.zeros((OUT, OUT), np.float32))
    return np.stack(imgs), np.array(ok)


def train(n_per_class: int, seed: int, hidden: int = 64) -> tuple[DigitClassifier, dict]:
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler

    from .synth import list_fonts, split_fonts

    train_faces, held_out = split_fonts(list_fonts())
    t0 = time.perf_counter()
    cells, labels = synth_cells(n_per_class, seed, train_faces)
    imgs, ok = _extract_all(cells)
    x, y = features(imgs[ok]), labels[ok]
    scaler = StandardScaler().fit(x)
    mlp = MLPClassifier(hidden_layer_sizes=(hidden,), alpha=1e-3, max_iter=200, early_stopping=True, random_state=seed)
    mlp.fit(scaler.transform(x), y)
    params = {
        "mean": scaler.mean_.astype(np.float32),
        "scale": scaler.scale_.astype(np.float32),
        "W1": mlp.coefs_[0].astype(np.float32),
        "b1": mlp.intercepts_[0].astype(np.float32),
        "W2": mlp.coefs_[1].astype(np.float32),
        "b2": mlp.intercepts_[1].astype(np.float32),
    }
    assert list(mlp.classes_) == list(range(1, 10))
    meta = {
        "classes": list(range(1, 10)),
        "seed": seed,
        "n_per_class": n_per_class,
        "n_train_used": int(ok.sum()),
        "n_dropped_as_empty": int((~ok).sum()),
        "hidden": hidden,
        "n_iter": int(mlp.n_iter_),
        "train_fonts": sorted({f.family for f in train_faces}),
        "held_out_fonts": sorted({f.family for f in held_out}),
        "train_seconds": round(time.perf_counter() - t0, 1),
    }
    return DigitClassifier(params, meta), meta


def evaluate(clf: DigitClassifier, n_per_class: int, seed: int, faces, empty: int) -> dict:
    """Per-digit accuracy (a digit missed as empty counts as wrong) and empty-cell detection accuracy."""
    cells, labels = synth_cells(n_per_class, seed, faces, empty)
    imgs, ok = _extract_all(cells)
    pred = np.zeros(len(labels), np.int64)
    if ok.any():
        pred[ok] = clf.predict(imgs[ok])[0]
    digit = labels > 0
    per_digit = {int(d): float((pred[labels == d] == d).mean()) for d in range(1, 10)}
    confusion = np.zeros((10, 10), np.int64)  # rows = truth (0 = empty), cols = prediction
    np.add.at(confusion, (labels, pred), 1)
    return {
        "n_digits": int(digit.sum()),
        "digit_accuracy": float((pred[digit] == labels[digit]).mean()),
        "per_digit_accuracy": per_digit,
        "digits_missed_as_empty": int((digit & ~ok).sum()),
        "n_empty": int((~digit).sum()),
        "empty_accuracy": float((pred[~digit] == 0).mean()) if (~digit).any() else None,
        "confusion": confusion.tolist(),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m sudoku.digits")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="train the MLP on synthetic printed digits")
    t.add_argument("--out", default=str(DEFAULT_MODEL))
    t.add_argument("--per-class", type=int, default=3000)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--hidden", type=int, default=64)
    e = sub.add_parser("evaluate", help="accuracy on held-out synthetic cells")
    e.add_argument("--model", default=str(DEFAULT_MODEL))
    e.add_argument("--per-class", type=int, default=1000)
    e.add_argument("--empty", type=int, default=1000)
    e.add_argument("--seed", type=int, default=12345)
    e.add_argument("--json", help="also write the results to this file")
    args = ap.parse_args(argv)

    from .synth import list_fonts, split_fonts

    if args.cmd == "train":
        clf, meta = train(args.per_class, args.seed, args.hidden)
        clf.save(args.out)
        print(json.dumps(meta, indent=2))
        print(f"saved {args.out} ({Path(args.out).stat().st_size} bytes)")
        return 0
    clf = DigitClassifier.load(args.model)
    train_faces, held_out = split_fonts(list_fonts())
    results = {
        "model": args.model,
        "seed": args.seed,
        "train_fonts_new_samples": evaluate(clf, args.per_class, args.seed, train_faces, args.empty),
        "held_out_fonts": evaluate(clf, args.per_class, args.seed + 1, held_out, args.empty) if held_out else None,
    }
    for name in ("train_fonts_new_samples", "held_out_fonts"):
        r = results[name]
        if r is None:
            print(f"{name}: no fonts available")
            continue
        per = " ".join(f"{d}:{a:.4f}" for d, a in r["per_digit_accuracy"].items())
        print(
            f"{name}: digit accuracy {r['digit_accuracy']:.4f} on {r['n_digits']} cells "
            f"(missed as empty: {r['digits_missed_as_empty']}); empty-cell accuracy {r['empty_accuracy']:.4f} "
            f"on {r['n_empty']} cells\n  per digit: {per}"
        )
    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
