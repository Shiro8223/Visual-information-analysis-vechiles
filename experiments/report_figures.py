"""Report figures -> ../Report/figures/. Run run_all.py first. ~5 min."""
from __future__ import annotations

import ast
import pathlib
import shutil
import sys

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402
import pandas as pd               # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'experiments'))

import run_all as R                                                              # noqa: E402
from vsm import enhance as E                                                     # noqa: E402
from vsm import segment as S                                                     # noqa: E402
from vsm.common import overlay, resize_width                                              # noqa: E402
from vsm.keyframes import analyse_video, background_full, read_frames            # noqa: E402
from vsm.parts import PART_COLOURS, part_label_image, split_parts                # noqa: E402
from vsm.synth import CONDITIONS, make_video                                     # noqa: E402

RES = ROOT / 'results'
OUT = ROOT.parent / 'Report' / 'figures'
VID = ROOT / 'data' / 'videos'
# key frames for Figs 1, 6, 7 (must be key frames of this run)
FIG1 = ('cobbled_street', 319)
FIG6 = [('cobbled_street', 116), ('cobbled_street', 257), ('street_vans', 99), ('motorway_m62', 421),
        ('night_motorway', 400)]          # real vehicles only
FIG7 = ('cobbled_street', 257)


def rgb(x):
    return cv2.cvtColor(x, cv2.COLOR_BGR2RGB)


def keyframes_of(video):
    kf = pd.read_csv(RES / 'tables' / 'real_keyframes.csv').set_index('video')
    return ast.literal_eval(kf.loc[video, 'proposed']), ast.literal_eval(kf.loc[video, 'baseline_sample_ab'])


def pick(video, frame):
    return keyframes_of(video)[0][0] if frame is None else frame


def contour(img, mask, colour=(0, 255, 0)):
    out = img.copy()
    cs, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, cs, -1, colour, 1)
    return out


def crop_around(img, mask, pad=0.6):
    ys, xs = np.nonzero(mask)
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    ph, pw = int((y1 - y0) * pad) + 8, int((x1 - x0) * pad) + 8
    return img[max(0, y0 - ph):y1 + ph, max(0, x0 - pw):x1 + pw]


# ---------------------------------------------------------------------------------------------------------------
def fig1_pipeline():
    v, f = FIG1
    f = pick(v, f)
    assert f in keyframes_of(v)[0], (v, f)
    shutil.copy(RES / 'real' / v / f'{v}_kf{f:04d}_stages.png', OUT / 'fig1_pipeline.png')
    return f'{v} frame {f}'


def synth_scene(analyses, scene='motorway'):
    sprites = []
    for (v, fr), sc in zip(R.SPRITE_SOURCES[scene], R.SPRITE_SCALE[scene]):
        sp = R.get_sprite(analyses, v, fr)
        img = cv2.resize(sp.image, None, fx=sc * R.SYN_W / 960, fy=sc * R.SYN_W / 960, interpolation=cv2.INTER_AREA)
        msk = cv2.resize(sp.mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        sprites.append(type(sp)(img, msk))
    bv, bf = R.SCENE_BACKGROUND[scene]
    return resize_width(background_full(analyses[bv], bf), R.SYN_W), sprites


def mid_pass(vid, k=0):
    idx = [i for i, (vi, c) in enumerate(zip(vid.vehicle_id, vid.complete)) if vi == k and c]
    return idx[len(idx) // 2]


def fig2_and_fig4(analyses):
    background, sprites = synth_scene(analyses, 'motorway')
    vids = {c: make_video(background, sprites, c, seed=7) for c in CONDITIONS}
    # Fig. 2: conditions + ground-truth outline
    fig, ax = plt.subplots(2, 4, figsize=(14, 4.6))
    for a, c in zip(ax.ravel(), CONDITIONS):
        v = vids[c]; t = mid_pass(v)
        a.imshow(rgb(contour(v.frames[t], v.masks[t]))); a.set_title(c.replace('_', ' '), fontsize=10); a.axis('off')
    ax[1, 3].axis('off')
    ax[1, 3].text(0.02, 0.5, 'VIA-Synth: real empty background\n+ real vehicle sprite;\ngreen = exact ground truth',
                  fontsize=10, va='center')
    fig.tight_layout(); fig.savefig(OUT / 'fig2_synth_conditions.png', dpi=100); plt.close(fig)
    # Fig. 4: enhancement, cropped to the vehicle
    conds = ['gaussian_noise', 'salt_pepper', 'low_contrast', 'low_light']
    cols = [('degraded input', None), ('proposed', 'p'), ('fixed chain (median 5, γ 0.8, k 1.5)', E.baseline_fixed_chain),
            ('global HE (L3)', E.baseline_global_he), ('clean reference', 'clean')]
    fig, ax = plt.subplots(len(conds), len(cols), figsize=(15, 2.55 * len(conds)))
    for r, c in enumerate(conds):
        v = vids[c]; t = mid_pass(v); fr, m = v.frames[t], v.masks[t]
        for j, (name, fn) in enumerate(cols):
            img = fr if fn is None else v.clean_frames[t] if fn == 'clean' else E.enhance(fr)[0] if fn == 'p' else fn(fr)
            ax[r, j].imshow(rgb(crop_around(img, m))); ax[r, j].set_xticks([]); ax[r, j].set_yticks([])
            if r == 0:
                ax[r, j].set_title(name, fontsize=10)
        ax[r, 0].set_ylabel(c.replace('_', ' '), fontsize=10)
    fig.tight_layout(); fig.savefig(OUT / 'fig4_enhancement_examples.png', dpi=95); plt.close(fig)


def fig3_keyframes():
    videos = ['cobbled_street', 'motorway_m62']
    rows = []
    for v in videos:
        prop, base = keyframes_of(v)
        rows += [(v, 'proposed', prop), (v, 'Samples A/B', base)]
    cols = max(len(r[2]) for r in rows)
    fig, ax = plt.subplots(len(rows), cols, figsize=(2.3 * cols, 1.55 * len(rows)), squeeze=False)
    for r, (v, name, idx) in enumerate(rows):
        frames = read_frames(str(VID / f'{v}.mp4'), idx, 320)
        for j in range(cols):
            a = ax[r, j]; a.set_xticks([]); a.set_yticks([])
            for s in a.spines.values():
                s.set_visible(j < len(idx))
            if j < len(idx):
                a.imshow(rgb(frames[idx[j]])); a.set_title(f'frame {idx[j]}', fontsize=8)
        ax[r, 0].set_ylabel(f'{v}\n{name}', fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / 'fig3_keyframes_real.png', dpi=100); plt.close(fig)


def fig3a_static_vs_registered(an, frame=79):
    path = str(VID / 'street_vans.mp4')
    kf = read_frames(path, [frame], 960)[frame]
    static = np.median(an.frames[::3], axis=0).astype(np.uint8)
    static = cv2.resize(static, (kf.shape[1], kf.shape[0]), interpolation=cv2.INTER_LINEAR)
    reg = background_full(an, frame, 960)
    fig, ax = plt.subplots(1, 3, figsize=(15.5, 3.4))
    for a, img, t in zip(ax, (kf, static, reg), (f'frame {frame} (hand-held, panning)',
                                                  'temporal median of the whole video (static model)',
                                                  'motion-compensated median (proposed)')):
        a.imshow(rgb(img)); a.set_title(t, fontsize=10); a.axis('off')
    fig.tight_layout(); fig.savefig(OUT / 'fig3a_static_vs_registered.png', dpi=100); plt.close(fig)


def fig3b_street_vans(an):
    """All street_vans key frames with their segmentation (failure case)."""
    v = 'street_vans'
    idx = keyframes_of(v)[0]
    cols = 6
    rows = (len(idx) + cols - 1) // cols
    fig, ax = plt.subplots(rows, cols, figsize=(2.9 * cols, 1.85 * rows), squeeze=False)
    for a in ax.ravel():
        a.axis('off')
    for a, f in zip(ax.ravel(), idx):
        frame = read_frames(str(VID / f'{v}.mp4'), [f], 960)[f]   # decoded frame, as in the pipeline
        enh, p = E.enhance(frame); eb, _ = E.enhance(background_full(an, f), p)
        m = S.segment_vehicle(enh, eb).mask
        a.imshow(rgb(overlay(frame, m))); a.set_title(f'frame {f}', fontsize=9)
    fig.tight_layout(); fig.savefig(OUT / 'fig3b_street_vans_detections.png', dpi=90); plt.close(fig)


def fig5b_floor(analyses):
    """Where the 2F floor binds on real key frames, and its effect."""
    from vsm.common import iterative_threshold, robust_sigma
    rows, shown = [], {('cobbled_street', 257): None, ('cobbled_street', 319): None}
    for v in R.VIDEOS:
        for f in keyframes_of(v)[0]:
            frame = read_frames(str(VID / f'{v}.mp4'), [f], 960)[f]
            enh, p = E.enhance(frame); eb, _ = E.enhance(background_full(analyses[v], f), p)
            sc = S.frame_scales(enh, eb)
            d = S.tolerant_distance(enh, eb, sc, S.registration_radius(enh.shape[1]))
            it, two_f = iterative_threshold(d), 2 * (float(np.median(d)) + 3 * robust_sigma(d[::2, ::2]))
            m1 = S.segment_vehicle(enh, eb, scales=sc).mask
            m0 = S.segment_vehicle(enh, eb, scales=sc, significance_floor=False).mask
            # same frame from its saved JPEG (sensitivity check)
            jpg = cv2.imread(str(RES / 'real' / v / f'{v}_kf{f:04d}.jpg'))
            ej, pj = E.enhance(jpg); ebj, _ = E.enhance(background_full(analyses[v], f), pj)
            mj = S.segment_vehicle(ej, ebj).mask
            rows.append(dict(video=v, frame=f, iterative=round(it, 3), two_floor=round(two_f, 3), floor_binds=two_f > it,
                             mask_with_floor=round(float(m1.mean()), 4), mask_without_floor=round(float(m0.mean()), 4),
                             mask_from_saved_jpeg=round(float(mj.mean()), 4)))
            if (v, f) in shown:
                shown[(v, f)] = (frame, m1, m0)
    pd.DataFrame(rows).to_csv(RES / 'tables' / 'real_floor_binding.csv', index=False)
    fig, ax = plt.subplots(2, 2, figsize=(11, 6.4))
    for r, ((v, f), (frame, m1, m0)) in enumerate(shown.items()):
        for c, (m, t) in enumerate(((m1, 'with the floor (proposed)'), (m0, 'without the floor'))):
            ax[r, c].imshow(rgb(overlay(frame, m))); ax[r, c].set_title(f'{v} {f}: {t}', fontsize=9); ax[r, c].axis('off')
    fig.tight_layout(); fig.savefig(OUT / 'fig5b_floor_tradeoff.png', dpi=90); plt.close(fig)
    df = pd.DataFrame(rows)
    return f"floor binds on {int(df.floor_binds.sum())} of {len(df)} real key frames"


def fig6_parts(analyses):
    panels = []
    for v, f in FIG6:
        assert f in keyframes_of(v)[0], (v, f)
        frame = read_frames(str(VID / f'{v}.mp4'), [f], 960)[f]   # decoded frame, as in the pipeline
        bg = background_full(analyses[v], f)
        enh, p = E.enhance(frame); eb, _ = E.enhance(bg, p)
        try:
            split = split_parts(enh, S.segment_vehicle(enh, eb).mask)
        except ValueError:
            continue
        panels.append((f'{v} {f}', split))
    fig, ax = plt.subplots(2, len(panels), figsize=(3.6 * len(panels), 5.2), squeeze=False)
    for j, (t, split) in enumerate(panels):
        ax[0, j].imshow(rgb(split.crop_bgr * split.crop_mask[..., None])); ax[0, j].set_title(t, fontsize=9)
        ax[1, j].imshow(rgb(part_label_image(split)))
        kinds = sorted({p.kind for p in split.parts})
        ax[1, j].set_title(f'{len(split.parts)} parts: ' + ', '.join(kinds), fontsize=8)
        for a in ax[:, j]:
            a.axis('off')
    handles = [plt.Rectangle((0, 0), 1, 1, color=np.array(c) / 255) for c in PART_COLOURS.values()]
    fig.legend(handles, PART_COLOURS.keys(), loc='lower center', ncol=5, fontsize=9)
    fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig(OUT / 'fig6_parts_real.png', dpi=100); plt.close(fig)
    return [t for t, _ in panels]


def fig7_fusion():
    v, f = FIG7
    f = pick(v, f)
    assert f in keyframes_of(v)[0], (v, f)
    shutil.copy(RES / 'real' / v / f'{v}_kf{f:04d}_fusion_steps.png', OUT / 'fig7_fusion_steps.png')
    shutil.copy(RES / 'figures' / 'real_fusion_iou.png', OUT / 'fig7b_fusion_iou.png')
    return f'{v} frame {f}'


def copy_benchmark_figures():
    """Only the segmentation examples go into the report."""
    shutil.copy(RES / 'figures' / 'synth_segmentation_examples.png', OUT / 'fig5_segmentation_examples.png')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    analyses = {v: analyse_video(str(VID / f'{v}.mp4')) for v in R.VIDEOS}
    print('fig1', fig1_pipeline())
    fig2_and_fig4(analyses); print('fig2, fig4')
    fig3_keyframes(); print('fig3')
    fig3a_static_vs_registered(analyses['street_vans']); print('fig3a')
    fig3b_street_vans(analyses['street_vans']); print('fig3b')
    print('fig5b', fig5b_floor(analyses))
    print('fig6', fig6_parts(analyses))
    print('fig7', fig7_fusion())
    copy_benchmark_figures(); print('benchmark figures copied')


if __name__ == '__main__':
    main()
