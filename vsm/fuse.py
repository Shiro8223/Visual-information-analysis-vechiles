"""Stage 5: order-free fusion. Pieces have no positions, only the click order.

All terms are correlations (cv2.matchTemplate, every offset at once):
    fill     corr(gap(assembly), piece)
    fill'    corr(assembly, gap(piece))
    overlap  corr(assembly, piece)
    contact  corr(assembly, ring(piece))

where  = contact / |ring| - 2 * overlap / area   (seam and fill terms available via use=, off by default)
which  = most anchored piece next, by (fill + fill') / area; click order breaks ties

gap = holes + convex-hull deficiency. ring = 1 px outline (3x3 max filter).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .common import fill_holes, psnr, mask_scores

_K3 = np.ones((3, 3), np.uint8)


@dataclass
class Piece:
    name: str
    kind: str
    image: np.ndarray           # h x w x 3, zero outside mask
    mask: np.ndarray            # h x w uint8 {0, 1}
    true_offset: tuple = (0, 0)  # evaluation only, never used by fuse()


@dataclass
class FusionResult:
    image: np.ndarray
    mask: np.ndarray
    placements: dict            # name -> (x, y) from first piece
    sequence: list
    steps: list = field(default_factory=list)   # canvas after each placement


def pieces_from_split(split, rng: np.random.Generator | None = None) -> list:
    """One piece per part, shuffled, positions hidden."""
    pieces = []
    for p in split.parts:
        ys, xs = np.nonzero(p.mask)
        x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
        m = p.mask[y0:y1, x0:x1].astype(np.uint8)
        img = split.crop_bgr[y0:y1, x0:x1] * m[..., None]
        pieces.append(Piece(p.name, p.kind, img, m, (int(x0), int(y0))))
    if rng is not None:
        rng.shuffle(pieces)
    return pieces


def gap_map(mask: np.ndarray) -> np.ndarray:
    m = (mask > 0).astype(np.uint8)
    holes = fill_holes(m)
    hull = np.zeros_like(m)
    pts = cv2.findNonZero(m)
    if pts is not None:
        cv2.fillConvexPoly(hull, cv2.convexHull(pts), 1)
    return ((holes | hull) & (1 - m)).astype(np.float32)


def ring(mask: np.ndarray) -> np.ndarray:
    m = (mask > 0).astype(np.uint8)
    return (cv2.dilate(m, _K3) & (1 - m)).astype(np.float32)


def _corr(image: np.ndarray, template: np.ndarray) -> np.ndarray:
    return cv2.matchTemplate(image.astype(np.float32), template.astype(np.float32), cv2.TM_CCORR)


def _render(pieces_by_name: dict, placements: dict):
    xs = [placements[n][0] for n in placements]; ys = [placements[n][1] for n in placements]
    x1 = max(placements[n][0] + pieces_by_name[n].mask.shape[1] for n in placements)
    y1 = max(placements[n][1] + pieces_by_name[n].mask.shape[0] for n in placements)
    x0, y0 = min(xs), min(ys)
    img = np.zeros((y1 - y0, x1 - x0, 3), np.uint8)
    msk = np.zeros((y1 - y0, x1 - x0), np.uint8)
    for n, (px, py) in placements.items():
        p = pieces_by_name[n]
        h, w = p.mask.shape
        sl = (slice(py - y0, py - y0 + h), slice(px - x0, px - x0 + w))
        free = (p.mask > 0) & (msk[sl] == 0)
        img[sl][free] = p.image[free]
        msk[sl] |= p.mask
    return img, msk, (x0, y0)


# Location = contact - overlap. Fill / seam in the location score lowered IoU (report Table 5).
DEFAULT_TERMS = ('contact',)
COARSE_TARGET = 120   # coarse search piece size (px), speed only


def _score(piece: Piece, canvas_img, canvas_mask, canvas_gap, use):
    """Score and gap-fill per offset. (v, u) -> piece top-left (u + 1, v + 1)."""
    m = np.pad(piece.mask.astype(np.float32), 1)
    g = np.pad(gap_map(piece.mask), 1)
    r = ring(m)
    M = canvas_mask.astype(np.float32)
    area, ring_len = max(m.sum(), 1.0), max(r.sum(), 1.0)
    overlap = _corr(M, m)
    contact = _corr(M, r)
    score = -2 * overlap / area
    fill = (_corr(canvas_gap, m) + _corr(M, g)) / area
    if 'fill' in use:
        score += fill
    if 'contact' in use:
        score += contact / ring_len
    if 'seam' in use:
        P = np.pad(piece.image.astype(np.float32), ((1, 1), (1, 1), (0, 0)))
        # piece colour pushed 1 px outwards (3x3 mean)
        num = cv2.blur(P * m[..., None], (3, 3)); den = cv2.blur(m, (3, 3))[..., None]
        pext = np.where(den > 0, num / np.maximum(den, 1e-6), 0) * r[..., None]
        C = canvas_img.astype(np.float32) * M[..., None]
        sse = np.zeros_like(contact)
        for c in range(3):
            sse += _corr(C[..., c] ** 2, r) - 2 * _corr(C[..., c], pext[..., c]) + _corr(M, pext[..., c] ** 2)
        seam_rms = np.sqrt(np.maximum(sse, 0) / np.maximum(contact, 1) / 3)
        score -= seam_rms / 255.0
    admissible = contact > 0.5
    if admissible.any():
        score = np.where(admissible, score, -np.inf)
    return score, fill


def best_offset(piece: Piece, canvas_img: np.ndarray, canvas_mask: np.ndarray, use=DEFAULT_TERMS,
                canvas_gap: np.ndarray | None = None, window: tuple | None = None):
    """Best top-left (x, y), its score and gap-fill. window limits the search (fine stage)."""
    G = gap_map(canvas_mask) if canvas_gap is None else canvas_gap
    ox = oy = 0
    if window is not None:
        h, w = piece.mask.shape
        x_lo, x_hi, y_lo, y_hi = window
        X0, Y0 = max(0, x_lo - 1), max(0, y_lo - 1)
        X1, Y1 = min(canvas_mask.shape[1], x_hi + w + 1), min(canvas_mask.shape[0], y_hi + h + 1)
        if Y1 - Y0 >= h + 2 and X1 - X0 >= w + 2:
            canvas_img, canvas_mask, G = canvas_img[Y0:Y1, X0:X1], canvas_mask[Y0:Y1, X0:X1], G[Y0:Y1, X0:X1]
            ox, oy = X0, Y0
    score, fill = _score(piece, canvas_img, canvas_mask, G, use)
    v, u = np.unravel_index(int(np.argmax(score)), score.shape)
    return ox + int(u) + 1, oy + int(v) + 1, float(score[v, u]), float(fill[v, u])


def _downsample(p: Piece, f: int) -> Piece:
    h, w = p.mask.shape
    size = (max(1, int(round(w / f))), max(1, int(round(h / f))))
    m = (cv2.resize(p.mask.astype(np.float32), size, interpolation=cv2.INTER_AREA) > 0.5).astype(np.uint8)
    img = cv2.resize(p.image, size, interpolation=cv2.INTER_AREA) * m[..., None]
    return Piece(p.name, p.kind, img, m, p.true_offset)


def fuse(pieces: list, sequence: list, use=DEFAULT_TERMS, on_step=None, anchored: bool = True) -> FusionResult:
    """First click starts the assembly, then the best-anchored piece goes next. Unanchored pieces wait.

    Coarse-to-fine: rank on a canvas shrunk by f, refine the winner at full size within +-f px.
    anchored=False: baseline, place strictly in click order.
    """
    by_name = {p.name: p for p in pieces}
    order = [pieces[i] for i in sequence]
    placements = {order[0].name: (0, 0)}
    placed_order, steps = [order[0].name], []
    queue = order[1:]
    max_h = max(p.mask.shape[0] for p in pieces) + 2
    max_w = max(p.mask.shape[1] for p in pieces) + 2
    f = max(1, int(round(max(max_h, max_w) / COARSE_TARGET)))
    coarse = {p.name: _downsample(p, f) for p in pieces} if f > 1 else {}
    while queue:
        img, msk, (x0, y0) = _render(by_name, placements)
        # margin = largest piece size
        canvas_img = cv2.copyMakeBorder(img, max_h, max_h, max_w, max_w, cv2.BORDER_CONSTANT, value=0)
        canvas_msk = cv2.copyMakeBorder(msk, max_h, max_h, max_w, max_w, cv2.BORDER_CONSTANT, value=0)
        G = gap_map(canvas_msk)
        if f > 1:
            Hc, Wc = canvas_msk.shape[0] // f, canvas_msk.shape[1] // f
            c_img = cv2.resize(canvas_img, (Wc, Hc), interpolation=cv2.INTER_AREA)
            c_msk = (cv2.resize(canvas_msk.astype(np.float32), (Wc, Hc), interpolation=cv2.INTER_AREA) > 0.5
                     ).astype(np.uint8)
            c_gap = gap_map(c_msk)
        cands = []
        for rank, p in enumerate(queue if anchored else queue[:1]):
            cp = coarse.get(p.name)
            if cp is not None and cp.mask.sum() >= 4 and cp.mask.shape[0] + 2 <= Hc and cp.mask.shape[1] + 2 <= Wc:
                u, v, _, fill = best_offset(cp, c_img, c_msk, use, canvas_gap=c_gap)
                a_p, a_m = float(cp.mask.sum()), float(c_msk.sum())
                coarse_hit = True
                u, v = u * f, v * f
            else:
                u, v, _, fill = best_offset(p, canvas_img, canvas_msk, use, canvas_gap=G)
                a_p, a_m = float(p.mask.sum()), float(canvas_msk.sum())
                coarse_hit = False
            # normalise by the smaller of piece and assembly (piece area alone favoured small pieces)
            evidence = fill * a_p / max(1.0, min(a_p, a_m))
            cands.append((evidence, rank, p, (u, v), coarse_hit))
        fill, _, p, (u, v), was_coarse = (max(cands, key=lambda c: (round(c[0], 3), -c[1])) if anchored
                                          else cands[0])   # baseline: click order
        if was_coarse:   # refine at full size
            u, v, _, _ = best_offset(p, canvas_img, canvas_msk, use, canvas_gap=G, window=(u - f, u + f, v - f, v + f))
        placements[p.name] = (u - max_w + x0, v - max_h + y0)
        placed_order.append(p.name)
        queue.remove(p)
        steps.append(_render(by_name, placements)[0])
        if on_step is not None:
            on_step(steps[-1], p)
    img, msk, origin = _render(by_name, placements)
    return FusionResult(img, msk, {n: (x - origin[0], y - origin[1]) for n, (x, y) in placements.items()},
                        placed_order, steps)


# --- Baselines and evaluation ---
def fuse_stack_baseline(pieces: list, sequence: list) -> FusionResult:
    """Samples A/B overlay without coordinates: every part pasted at the origin."""
    h = max(p.mask.shape[0] for p in pieces); w = max(p.mask.shape[1] for p in pieces)
    img = np.zeros((h, w, 3), np.uint8); msk = np.zeros((h, w), np.uint8)
    for i in sequence:
        p = pieces[i]
        ph, pw = p.mask.shape
        sel = p.mask > 0
        img[:ph, :pw][sel] = p.image[sel]
        msk[:ph, :pw] |= p.mask
    return FusionResult(img, msk, {p.name: (0, 0) for p in pieces}, [pieces[i].name for i in sequence])


def fuse_oracle(pieces: list) -> FusionResult:
    """Samples A/B with true coordinates (oracle upper bound)."""
    by_name = {p.name: p for p in pieces}
    img, msk, _ = _render(by_name, {p.name: p.true_offset for p in pieces})
    return FusionResult(img, msk, {p.name: p.true_offset for p in pieces}, [p.name for p in pieces])


def evaluate_fusion(result: FusionResult, pieces: list, crop_bgr: np.ndarray, crop_mask: np.ndarray) -> dict:
    """Align to the segmented vehicle (best translation), then IoU, PSNR, share placed within 2 px."""
    H, W = crop_mask.shape
    rm = result.mask.astype(np.float32)
    pad = max(rm.shape) + 2
    big = cv2.copyMakeBorder(crop_mask.astype(np.float32), pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    if rm.shape[0] > big.shape[0] or rm.shape[1] > big.shape[1]:
        return dict(iou=0.0, psnr=0.0, placed_exact=0.0)
    c = cv2.matchTemplate(big, rm, cv2.TM_CCORR)
    v, u = np.unravel_index(int(np.argmax(c)), c.shape)
    ox, oy = u - pad, v - pad
    rec_m = np.zeros((H, W), np.uint8); rec_i = np.zeros((H, W, 3), np.uint8)
    for yy in range(rm.shape[0]):
        ty = yy + oy
        if not 0 <= ty < H:
            continue
        xs = np.arange(rm.shape[1]) + ox
        ok = (xs >= 0) & (xs < W)
        rec_m[ty, xs[ok]] = result.mask[yy, ok]
        rec_i[ty, xs[ok]] = result.image[yy, ok]
    target = crop_bgr * (crop_mask[..., None] > 0)
    union = (rec_m > 0) | (crop_mask > 0)
    s = mask_scores(rec_m, crop_mask)
    by_name = {p.name: p for p in pieces}
    exact = 0
    for n, (px, py) in result.placements.items():
        tx, ty = by_name[n].true_offset
        exact += abs(px + ox - tx) <= 2 and abs(py + oy - ty) <= 2
    return dict(iou=s['iou'], psnr=psnr(rec_i, target, union.astype(np.uint8)), placed_exact=exact / len(pieces),
                aligned=(rec_i, rec_m))


# --- Mouse / keyboard order selection ---
class SequenceSelector:
    """Click pieces in fusion order. u undo, r reset, a auto-complete, Enter/Space fuse, Esc/q cancel."""

    def __init__(self, pieces: list, tile: int = 160, cols: int = 4):
        self.pieces, self.tile, self.cols = pieces, tile, cols
        self.sequence: list = []
        self.done = self.cancelled = False

    def tile_at(self, x: int, y: int):
        c, r = x // self.tile, y // (self.tile + 24)
        i = r * self.cols + c
        return i if 0 <= c < self.cols and 0 <= i < len(self.pieces) else None

    def on_mouse(self, event, x, y, flags=None, param=None):
        if event == cv2.EVENT_LBUTTONDOWN:
            i = self.tile_at(x, y)
            if i is not None and i not in self.sequence:
                self.sequence.append(i)

    def auto_complete(self):
        rest = sorted((i for i in range(len(self.pieces)) if i not in self.sequence),
                      key=lambda i: -int(self.pieces[i].mask.sum()))
        self.sequence += rest

    def on_key(self, key: int):
        if key in (ord('u'), ord('U')) and self.sequence:
            self.sequence.pop()
        elif key in (ord('r'), ord('R')):
            self.sequence = []
        elif key in (ord('a'), ord('A')):
            self.auto_complete()
        elif key in (13, 10, 32):
            self.auto_complete()
            self.done = True
        elif key in (27, ord('q'), ord('Q')):
            self.cancelled = True

    def render(self) -> np.ndarray:
        rows = (len(self.pieces) + self.cols - 1) // self.cols
        th = self.tile + 24
        canvas = np.full((rows * th + 30, self.cols * self.tile, 3), 40, np.uint8)
        for i, p in enumerate(self.pieces):
            r, c = divmod(i, self.cols)
            h, w = p.mask.shape
            s = (self.tile - 10) / max(h, w)
            th_img = cv2.resize(p.image, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
            y0, x0 = r * th + 5, c * self.tile + 5
            canvas[y0:y0 + th_img.shape[0], x0:x0 + th_img.shape[1]] = th_img
            label = f'#{i} {p.kind}'
            cv2.putText(canvas, label, (x0, y0 + self.tile + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1)
            if i in self.sequence:
                cv2.rectangle(canvas, (c * self.tile + 1, r * th + 1), ((c + 1) * self.tile - 2, (r + 1) * th - 2),
                              (0, 200, 255), 2)
                cv2.putText(canvas, str(self.sequence.index(i) + 1), (x0 + 4, y0 + 24), cv2.FONT_HERSHEY_SIMPLEX,
                            0.9, (0, 200, 255), 2)
        cv2.putText(canvas, 'click parts in fusion order | u undo  r reset  a auto  Enter fuse  Esc cancel',
                    (6, rows * th + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1)
        return canvas

    def run(self, window: str = 'Select the fusion sequence') -> list | None:
        cv2.namedWindow(window)
        cv2.setMouseCallback(window, self.on_mouse)
        while not (self.done or self.cancelled):
            cv2.imshow(window, self.render())
            k = cv2.waitKey(30)
            if k >= 0:
                self.on_key(k & 0xFF)
        cv2.destroyWindow(window)
        return None if self.cancelled else self.sequence
