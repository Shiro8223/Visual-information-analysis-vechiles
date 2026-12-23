"""Unit tests. Run: python tests/run_tests.py"""
import pathlib
import sys

import cv2
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from vsm.common import fill_holes, iterative_threshold, estimate_noise_sigma, largest_component   # noqa: E402
from vsm.enhance import discrepancy_smoothing, enhance, switching_median                          # noqa: E402
from vsm.fuse import Piece, SequenceSelector, evaluate_fusion, fuse, gap_map                      # noqa: E402
from vsm.keyframes import _global_shift, _passages, extract_keyframes                             # noqa: E402
from vsm.parts import describe                                                                    # noqa: E402
from vsm.segment import segment_vehicle                                                           # noqa: E402

RNG = np.random.default_rng(0)


def test_iterative_threshold_separates_two_modes():
    x = np.concatenate([RNG.normal(50, 5, 5000), RNG.normal(200, 5, 1000)])
    t = iterative_threshold(x)
    assert 80 < t < 170


def test_iterative_threshold_histogram_path_matches_exact_path():
    x = np.concatenate([RNG.normal(30, 4, 40_000), RNG.normal(120, 9, 30_000)])
    assert abs(iterative_threshold(x) - iterative_threshold(x[:40_000:2].tolist() + x[40_000::2].tolist())) < 3


def test_noise_estimate_tracks_true_sigma():
    base = cv2.GaussianBlur(RNG.uniform(0, 255, (240, 320)).astype(np.float32), (0, 0), 6)
    for s in (5, 15):
        noisy = np.clip(base + RNG.normal(0, s, base.shape), 0, 255)
        assert abs(estimate_noise_sigma(noisy) - s) < 0.25 * s


def test_fill_holes_and_largest_component():
    m = np.zeros((50, 50), np.uint8)
    cv2.rectangle(m, (10, 10), (40, 40), 1, -1)
    m[20:25, 20:25] = 0           # hole
    m[2:4, 2:4] = 1               # small separate blob
    big, _ = largest_component(m)
    assert big[22, 22] == 0 and big[2, 2] == 0
    assert fill_holes(big)[22, 22] == 1


def test_switching_median_removes_impulses_but_keeps_edges():
    img = np.zeros((80, 80), np.uint8)
    img[:, 40:] = 200                                   # a strong edge
    noisy = img.copy()
    r = RNG.random(img.shape)
    noisy[r < 0.03] = 255
    noisy[r > 0.97] = 0
    out, frac = switching_median(noisy)
    assert frac > 0.02
    assert np.mean(out != img) < 0.01                   # impulses gone
    assert (out[:, 38] == 0).all() and (out[:, 41] == 200).all()   # edge intact


def test_discrepancy_rule_barely_touches_a_clean_image():
    # clean image: at most the smallest kernel, < 1 grey level change
    clean = cv2.GaussianBlur(RNG.uniform(0, 255, (120, 160, 3)).astype(np.float32), (0, 0), 3).astype(np.uint8)
    out, s = discrepancy_smoothing(clean, estimate_noise_sigma(cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY)))
    assert s <= 0.5 and np.abs(out.astype(int) - clean).mean() < 1.0


def test_discrepancy_rule_smooths_a_noisy_image():
    clean = cv2.GaussianBlur(RNG.uniform(0, 255, (120, 160, 3)).astype(np.float32), (0, 0), 3)
    noisy = np.clip(clean + RNG.normal(0, 15, clean.shape), 0, 255).astype(np.uint8)
    out, s = discrepancy_smoothing(noisy, estimate_noise_sigma(cv2.cvtColor(noisy, cv2.COLOR_BGR2GRAY)))
    assert s >= 0.8 and np.abs(out.astype(float) - clean).mean() < np.abs(noisy.astype(float) - clean).mean()


def test_enhance_brightens_a_dark_frame():
    dark = (RNG.uniform(0, 60, (120, 160, 3))).astype(np.uint8)
    out, p = enhance(dark)
    assert out.mean() > dark.mean() + 30 and p.gamma < 1


def test_global_shift_is_robust_to_a_moving_object():
    a = cv2.GaussianBlur(RNG.uniform(0, 255, (180, 320)).astype(np.float32), (0, 0), 2)
    b = np.roll(a, (2, -3), axis=(0, 1)).copy()         # camera: +2 down, -3 left
    b[60:120, 100:180] = 255                            # a bright vehicle appears in a couple of blocks
    dx, dy = _global_shift(a, b)
    assert abs(dx + 3) < 0.6 and abs(dy - 2) < 0.6


def test_passages_split_on_jumps_bridge_short_gaps_and_drop_flicker():
    n = 80
    complete, boxes = np.zeros(n, bool), [None] * n
    for t in range(0, 20):                       # vehicle 1 drives right, 5 px per frame (width 40)
        complete[t], boxes[t] = True, (5 * t, 50, 40, 20)
    for t in range(20, 40):                      # vehicle 2 jumps far away -> new passage
        complete[t], boxes[t] = True, (400 + 3 * (t - 20), 100, 40, 20)
    complete[50], boxes[50] = True, (100, 10, 10, 10)          # one-frame noise blob -> flicker, dropped
    for t in list(range(60, 70)) + list(range(72, 80)):       # vehicle 3 with a 2-frame dropout -> bridged
        complete[t], boxes[t] = True, (10 + 4 * (t - 60), 120, 50, 25)
    p = _passages(complete, boxes, dwell=6)
    assert [(e[0], e[-1], len(e)) for e in p] == [(0, 19, 20), (20, 39, 20), (60, 79, 18)]


def _toy_scene():
    bg = cv2.GaussianBlur(RNG.uniform(60, 120, (180, 320, 3)).astype(np.float32), (0, 0), 3).astype(np.uint8)
    fr = bg.copy()
    cv2.rectangle(fr, (100, 70), (220, 120), (30, 30, 200), -1)        # car body
    cv2.circle(fr, (125, 122), 14, (20, 20, 20), -1)                   # wheels
    cv2.circle(fr, (195, 122), 14, (20, 20, 20), -1)
    return bg, fr


def test_segmentation_recovers_toy_vehicle():
    bg, fr = _toy_scene()
    gt = (np.abs(fr.astype(int) - bg.astype(int)).sum(axis=2) > 0).astype(np.uint8)
    m = segment_vehicle(fr, bg).mask
    iou = (m & gt).sum() / (m | gt).sum()
    assert iou > 0.9


def test_keyframes_on_a_synthetic_video_pick_the_vehicle():
    bg = cv2.GaussianBlur(RNG.uniform(60, 120, (180, 320, 3)).astype(np.float32), (0, 0), 3).astype(np.uint8)
    frames = []
    for x in list(range(-80, 330, 8)):
        f = bg.copy()
        cv2.rectangle(f, (x, 80), (x + 70, 120), (40, 40, 220), -1)
        frames.append(np.clip(f + RNG.normal(0, 2, f.shape), 0, 255).astype(np.uint8))
    kf = extract_keyframes(frames, width=320, analysis_width=320)
    assert 1 <= len(kf.indices) <= 2
    for i in kf.indices:                                # the vehicle is completely inside the chosen frames
        x = -80 + 8 * i
        assert x >= 0 and x + 70 < 320


def test_fusion_rebuilds_a_shuffled_jigsaw_in_any_order():
    """Body + 2 windows + 2 wheels: every click order rebuilds it."""
    H, W = 90, 200
    img = np.zeros((H, W, 3), np.uint8)
    body = np.zeros((H, W), np.uint8)
    cv2.rectangle(body, (10, 20), (190, 70), 1, -1)
    img[body > 0] = (40, 40, 200)
    wins, wheels = [], []
    for x0 in (40, 110):
        w = np.zeros((H, W), np.uint8); cv2.rectangle(w, (x0, 28), (x0 + 40, 45), 1, -1)
        wins.append(w); body[w > 0] = 0; img[w > 0] = (200, 160, 90)
    for cx in (50, 150):
        k = np.zeros((H, W), np.uint8); cv2.circle(k, (cx, 70), 15, 1, -1)
        wheels.append(k); body[k > 0] = 0; img[k > 0] = (25, 25, 25)
    masks = [body] + wins + wheels
    names = ['body', 'glass_1', 'glass_2', 'wheel_1', 'wheel_2']
    pieces = []
    for n, m in zip(names, masks):
        ys, xs = np.nonzero(m)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        mm = m[y0:y1, x0:x1]
        pieces.append(Piece(n, n.split('_')[0], img[y0:y1, x0:x1] * mm[..., None], mm, (int(x0), int(y0))))
    crop_mask = np.clip(sum(masks), 0, 1).astype(np.uint8)
    for order in ([0, 1, 2, 3, 4], [3, 1, 0, 4, 2], [4, 3, 2, 1, 0], [1, 2, 3, 4, 0]):
        ev = evaluate_fusion(fuse(pieces, order), pieces, img, crop_mask)
        assert ev['iou'] > 0.97, (order, ev['iou'])


def test_hysteresis_ablation_returns_the_core_inside_the_full_mask():
    bg, fr = _toy_scene()
    full = segment_vehicle(fr, bg).mask
    core = segment_vehicle(fr, bg, hysteresis=False).mask
    assert core.sum() > 0 and (core <= full).all()


def test_class_subtraction_baseline_needs_a_luminance_difference():
    """Grey baseline finds a dark car but misses an iso-luminant red one. Proposed finds both."""
    from vsm.segment import baseline_class_subtraction
    bg, red = _toy_scene()
    dark = bg.copy()
    cv2.rectangle(dark, (100, 70), (220, 120), (15, 15, 15), -1)
    for fr, expect_found in ((dark, True), (red, False)):
        gt = (np.abs(fr.astype(int) - bg.astype(int)).sum(axis=2) > 0).astype(np.uint8)
        iou = lambda m: (m & gt).sum() / max(1, (m | gt).sum())   # noqa: E731
        assert (iou(baseline_class_subtraction(fr, bg)) > 0.8) == expect_found
        assert iou(segment_vehicle(fr, bg).mask) > 0.8          # the proposed evidence finds both


def test_sequence_assembly_baseline_follows_the_click_order():
    """anchored=False keeps the click order. Proposed defers the unanchored window."""
    H, W = 90, 200
    img = np.zeros((H, W, 3), np.uint8)
    body = np.zeros((H, W), np.uint8)
    cv2.rectangle(body, (10, 20), (190, 70), 1, -1)
    img[body > 0] = (40, 40, 200)
    win = np.zeros((H, W), np.uint8); cv2.rectangle(win, (40, 28), (80, 45), 1, -1)
    wheel = np.zeros((H, W), np.uint8); cv2.circle(wheel, (150, 70), 15, 1, -1)
    for m, c in ((win, (200, 160, 90)), (wheel, (25, 25, 25))):
        body[m > 0] = 0; img[m > 0] = c
    pieces = []
    for name, m in (('body', body), ('glass_1', win), ('wheel_1', wheel)):
        ys, xs = np.nonzero(m)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        mm = m[y0:y1, x0:x1]
        pieces.append(Piece(name, name.split('_')[0], img[y0:y1, x0:x1] * mm[..., None], mm, (int(x0), int(y0))))
    order = [2, 1, 0]                                   # wheel, window, body
    assert fuse(pieces, order, anchored=False).sequence == ['wheel_1', 'glass_1', 'body']
    assert fuse(pieces, order).sequence == ['wheel_1', 'body', 'glass_1']


def test_gap_map_contains_holes_and_concavities():
    m = np.zeros((40, 40), np.uint8)
    cv2.rectangle(m, (5, 5), (35, 35), 1, -1)
    m[15:25, 15:25] = 0                                 # hole
    m[30:36, 15:25] = 0                                 # notch in the middle of an edge (inside the hull)
    g = gap_map(m)
    assert g[20, 20] == 1 and g[33, 20] == 1 and g[10, 10] == 0


def test_sequence_selector_mouse_and_keys():
    pieces = [Piece(f'p{i}', 'body', np.zeros((10 + i, 10, 3), np.uint8), np.ones((10 + i, 10), np.uint8))
              for i in range(5)]
    sel = SequenceSelector(pieces, tile=100, cols=4)
    sel.on_mouse(cv2.EVENT_LBUTTONDOWN, 150, 50)        # tile 1
    sel.on_mouse(cv2.EVENT_LBUTTONDOWN, 50, 150)        # tile 4 (second row)
    sel.on_mouse(cv2.EVENT_LBUTTONDOWN, 150, 50)        # duplicate ignored
    assert sel.sequence == [1, 4]
    sel.on_key(ord('u'))
    assert sel.sequence == [1]
    sel.on_key(13)                                      # Enter auto-completes and finishes
    assert sel.done and sorted(sel.sequence) == [0, 1, 2, 3, 4] and sel.sequence[0] == 1
    assert sel.render().ndim == 3


def test_descriptors_of_a_disc_and_a_ring():
    m = np.zeros((101, 101), np.uint8)
    cv2.circle(m, (50, 50), 40, 1, -1)
    d = describe(m)
    assert d['circularity'] > 0.85 and d['eccentricity'] < 0.2 and d['euler'] == 1
    cv2.circle(m, (50, 50), 15, 0, -1)
    assert describe(m)['euler'] == 0                    # one hole (a tyre around its rim)


def test_keyframes_keep_a_small_vehicle_after_a_big_one():
    """Regression: a small vehicle after a big one must still get a key frame."""
    bg = cv2.GaussianBlur(RNG.uniform(60, 120, (180, 320, 3)).astype(np.float32), (0, 0), 3).astype(np.uint8)
    frames = [bg.copy() for _ in range(10)]
    for (w, h, col) in ((110, 60, (40, 40, 220)), (36, 22, (220, 200, 40))):     # big van, then small car
        for x in range(-w, 330, 8):
            f = bg.copy()
            cv2.rectangle(f, (x, 90), (x + w, 90 + h), col, -1)
            frames.append(f)
        frames += [bg.copy() for _ in range(10)]
    frames = [np.clip(f + RNG.normal(0, 2, f.shape), 0, 255).astype(np.uint8) for f in frames]
    kf = extract_keyframes(frames, width=320, analysis_width=320)
    assert len(kf.indices) == 2, kf.indices
