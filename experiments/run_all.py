"""All experiments behind the report. ~10 min.

Part 1: real videos, full pipeline + fusion over 10 random click orders per key frame.
Part 2: VIA-Synth, 2 scenes x 7 conditions, every stage vs its baselines.
"""
from __future__ import annotations

import json
import pathlib
import sys
import time

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402
import pandas as pd               # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vsm import enhance as E                                                     # noqa: E402
from vsm import segment as S                                                     # noqa: E402
from vsm.common import mask_scores, overlay, psnr, resize_width                  # noqa: E402
from vsm.fuse import evaluate_fusion, fuse, fuse_oracle, fuse_stack_baseline, pieces_from_split   # noqa: E402
from vsm.keyframes import analyse_video, background_full, baseline_frame_difference, extract_keyframes   # noqa: E402
from vsm.parts import baseline_sample_a_parts, split_parts                       # noqa: E402
from vsm.pipeline import run_video                                               # noqa: E402
from vsm.synth import CONDITIONS, make_video, sprite_from                        # noqa: E402

VIDEOS = ['street_vans', 'cobbled_street', 'motorway_m62', 'night_motorway']
OUT = ROOT / 'results'
FIG = OUT / 'figures'
TAB = OUT / 'tables'
SYN_W = 640
N_ORDERS = 10

FUSION_VARIANTS = {     # all keep gap-fill anchoring, only the location score differs
    'proposed (contact score)': ('contact',),
    'variant: + gap-fill in the score (rejected)': ('fill', 'contact'),
    'variant: + seam colour term (rejected)': ('contact', 'seam'),
    'ablation: gap-fill score only': ('fill',),
}


def rgb(x):
    return cv2.cvtColor(x, cv2.COLOR_BGR2RGB)


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


# ---------------------------------------------------------------------------------------------------------------
def fusion_trials(split, rng, n=N_ORDERS):
    """Every fusion variant on n random click orders of the same pieces."""
    pieces = pieces_from_split(split, rng)
    rows = []
    orders = [list(rng.permutation(len(pieces))) for _ in range(n)]
    for name, use in FUSION_VARIANTS.items():
        for o in orders:
            ev = evaluate_fusion(fuse(pieces, o, use=use), pieces, split.crop_bgr, split.crop_mask)
            rows.append(dict(method=name, iou=ev['iou'], psnr=min(ev['psnr'], 60), exact=ev['placed_exact']))
    for o in orders:   # class baseline: click-order assembly
        ev = evaluate_fusion(fuse(pieces, o, anchored=False), pieces, split.crop_bgr, split.crop_mask)
        rows.append(dict(method='class method: assembly in click order (contact score)', iou=ev['iou'],
                         psnr=min(ev['psnr'], 60), exact=ev['placed_exact']))
    for o in orders:
        ev = evaluate_fusion(fuse_stack_baseline(pieces, o), pieces, split.crop_bgr, split.crop_mask)
        rows.append(dict(method='Samples A/B fusion, positions unknown (stack)', iou=ev['iou'],
                         psnr=min(ev['psnr'], 60), exact=ev['placed_exact']))
    ev = evaluate_fusion(fuse_oracle(pieces), pieces, split.crop_bgr, split.crop_mask)
    rows.append(dict(method='Samples A/B fusion, positions known (oracle)', iou=ev['iou'], psnr=min(ev['psnr'], 60),
                     exact=ev['placed_exact']))
    return rows, len(pieces)


def part1_real():
    log('PART 1 - real videos')
    rows_kf, rows_fu, analyses = [], [], {}
    for v in VIDEOS:
        path = str(ROOT / 'data' / 'videos' / f'{v}.mp4')
        out = OUT / 'real' / v
        summary = run_video(path, str(out), seed=0)
        bi, bframes, _ = baseline_frame_difference(path, 5)
        prop = [s['frame'] for s in summary]
        rows_kf.append(dict(video=v, proposed=prop, baseline_sample_ab=bi,
                            candidate_passages=summary[0]['candidate_passages'] if summary else 0,
                            min_passage_frames=summary[0]['min_passage'] if summary else 0))
        # baseline key-frame figure
        fig, ax = plt.subplots(1, len(bframes), figsize=(3.2 * len(bframes), 2.2))
        for a, f, i in zip(np.atleast_1d(ax), bframes, bi):
            a.imshow(rgb(f)); a.set_title(f'baseline frame {i}', fontsize=9); a.axis('off')
        fig.tight_layout(); fig.savefig(out / f'{v}_baseline_keyframes.png', dpi=90); plt.close(fig)
        # fusion trials per key frame
        an = analyse_video(path)
        analyses[v] = an
        rng = np.random.default_rng(1)
        for s in summary:
            if 'error' in s:
                continue
            # reuse the pipeline's parts (a JPEG re-read changes them)
            rows, n = fusion_trials(s['_split'], rng)
            for r in rows:
                r.update(video=v, frame=s['frame'], parts=n)
            rows_fu += rows
        log(f'  {v}: key frames {prop} | baseline {bi}')
    pd.DataFrame(rows_kf).to_csv(TAB / 'real_keyframes.csv', index=False)
    fu = pd.DataFrame(rows_fu)
    fu.to_csv(TAB / 'real_fusion_trials.csv', index=False)
    agg = fu.groupby('method').agg(iou_mean=('iou', 'mean'), iou_sd=('iou', 'std'), psnr_mean=('psnr', 'mean'),
                                   exact_mean=('exact', 'mean'), trials=('iou', 'size')).round(4)
    agg.to_csv(TAB / 'real_fusion_summary.csv')
    log('\n' + agg.to_string())
    return analyses


# ---------------------------------------------------------------------------------------------------------------
SPRITE_SOURCES = {     # (video, frame), checked by eye
    'motorway': [('motorway_m62', 20), ('motorway_m62', 127), ('motorway_m62', 422)],
    'street': [('cobbled_street', 268), ('street_vans', 79), ('motorway_m62', 20)],
}
SCENE_BACKGROUND = {'motorway': ('motorway_m62', 20), 'street': ('cobbled_street', 60)}
SPRITE_SCALE = {'motorway': [1.0, 1.0, 1.0], 'street': [0.55, 0.45, 2.2]}


def get_sprite(analyses, video, frame):
    an = analyses[video]
    f = resize_width(cv2.imread(str(OUT / 'real' / video / f'{video}_kf{frame:04d}.jpg')), 960) \
        if (OUT / 'real' / video / f'{video}_kf{frame:04d}.jpg').exists() else None
    if f is None:
        from vsm.keyframes import read_frames
        f = read_frames(an.path, [frame], 960)[frame]
    bg = background_full(an, frame)
    enh, p = E.enhance(f); eb, _ = E.enhance(bg, p)
    return sprite_from(f, S.segment_vehicle(enh, eb).mask)


def enhancement_methods():
    """(frame, background) -> both enhanced. HE reuses the frame's mapping for the background."""
    same = lambda fn: (lambda f, b: (fn(f), fn(b)))   # noqa: E731
    return {'none': same(lambda x: x), 'Laplacian sharpening (L5, fixed)': same(E.baseline_laplacian_sharpen),
            'global HE (L3)': lambda f, b: (E.baseline_global_he(f), E.baseline_global_he(b, reference=f)),
            'fixed chain (median5, gamma0.8, k1.5)': same(E.baseline_fixed_chain)}


def part_kind_map(split, shape, offset_fill=True):
    m = np.zeros(shape, np.uint8)
    code = {'body': 1, 'glass': 2, 'wheel': 3, 'light': 4, 'detail': 5}
    x, y = split.offset
    for p in split.parts:
        h, w = p.mask.shape
        sub = m[y:y + h, x:x + w]
        sub[p.mask > 0] = code[p.kind]
    return m


def baseline_kind_map(parts_dict, shape):
    m = np.zeros(shape, np.uint8)
    code = {'body': 1, 'windows': 2, 'wheels': 3, 'lights': 4}
    for k, lst in parts_dict.items():
        for pm in lst:
            m[pm > 0] = code[k]
    return m


def part2_synth(analyses):
    log('PART 2 - VIA-Synth')
    rows_kf, rows_enh, rows_seg, rows_parts, rows_fu = [], [], [], [], []
    examples = {}
    for scene, sources in SPRITE_SOURCES.items():
        sprites = []
        for (v, fr), sc in zip(sources, SPRITE_SCALE[scene]):
            sp = get_sprite(analyses, v, fr)
            img = cv2.resize(sp.image, None, fx=sc * SYN_W / 960, fy=sc * SYN_W / 960, interpolation=cv2.INTER_AREA)
            msk = cv2.resize(sp.mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
            sprites.append(type(sp)(img, msk))
        bv, bf = SCENE_BACKGROUND[scene]
        background = resize_width(background_full(analyses[bv], bf), SYN_W)
        clean_parts = {}
        for cond in CONDITIONS:
            vid = make_video(background, sprites, cond, seed=7)
            # --- key frames
            kf = extract_keyframes(vid.frames, width=SYN_W, analysis_width=320)
            bi, _, _ = baseline_frame_difference(vid.frames, 5, width=SYN_W, analysis_width=320)
            for name, sel in (('proposed', kf.indices), ('Samples A/B: top-5 frame difference', bi)):
                ok = [vid.complete[i] for i in sel]
                covered = {vid.vehicle_id[i] for i in sel if vid.complete[i]}
                rows_kf.append(dict(scene=scene, condition=cond, method=name, selected=len(sel),
                                    precision=float(np.mean(ok)) if ok else 0.0,
                                    coverage=len(covered) / len(sprites),
                                    redundancy=len(sel) / max(1, len(covered))))
            # --- evaluation frame: middle of each pass
            an = kf.analysis
            for k in range(len(sprites)):
                idx = [i for i, (vi, c) in enumerate(zip(vid.vehicle_id, vid.complete)) if vi == k and c]
                t = idx[len(idx) // 2]
                frame, gt, clean = vid.frames[t], vid.masks[t], vid.clean_frames[t]
                bg = background_full(an, t, SYN_W)
                # enhancement: PSNR + downstream IoU
                for name, fn in enhancement_methods().items():
                    e_f, e_b = fn(frame, bg)
                    seg = S.segment_vehicle(e_f, e_b).mask
                    rows_enh.append(dict(scene=scene, condition=cond, vehicle=k, method=name, psnr=psnr(e_f, clean),
                                         seg_iou=mask_scores(seg, gt)['iou']))
                enh, p = E.enhance(frame); eb, _ = E.enhance(bg, p)
                seg_prop = S.segment_vehicle(enh, eb)
                rows_enh.append(dict(scene=scene, condition=cond, vehicle=k, method='proposed (measure, then correct)',
                                     psnr=psnr(enh, clean), seg_iou=mask_scores(seg_prop.mask, gt)['iou']))
                # segmentation
                # same enhanced input for all; figure shows the first four
                segs = {'proposed (hysteresis on colour-change evidence)': seg_prop.mask,
                        'Samples A/B: Laplacian + 2-means': S.baseline_sample_ab(enh),
                        'class automatic: |frame - bg| > iterative threshold': S.baseline_class_subtraction(enh, eb),
                        'trial-and-error: |frame - bg| > 30': S.baseline_fixed_subtraction(enh, eb),
                        'class automatic: iterative grey threshold (no background)': S.baseline_global_threshold(enh),
                        'ablation: proposed without the significance floor':
                            S.segment_vehicle(enh, eb, significance_floor=False).mask,
                        'ablation: proposed without hysteresis (strong core only)':
                            S.segment_vehicle(enh, eb, hysteresis=False).mask}
                for name, m in segs.items():
                    sc = mask_scores(m, gt)
                    rows_seg.append(dict(scene=scene, condition=cond, vehicle=k, method=name, **sc))
                if cond in ('clean', 'gaussian_noise', 'low_contrast', 'tiny') and k == 0:
                    examples[(scene, cond)] = (frame, enh, segs, gt)
                # parts (stability vs clean) and fusion
                try:
                    split = split_parts(enh, seg_prop.mask)
                except ValueError:
                    continue
                kmap = part_kind_map(split, gt.shape)
                # Sample A rules, same frame and mask
                bmap = baseline_kind_map(baseline_sample_a_parts(enh, seg_prop.mask), gt.shape)
                if cond == 'clean':
                    clean_parts[k] = (kmap, bmap)
                elif k in clean_parts:
                    region = gt > 0
                    for name, a, b in (('proposed (structure-guided)', kmap, clean_parts[k][0]),
                                       ('Sample A rules', bmap, clean_parts[k][1])):
                        rows_parts.append(dict(scene=scene, condition=cond, vehicle=k, method=name,
                                               agreement=float(np.mean(a[region] == b[region]))))
                rows, n = fusion_trials(split, np.random.default_rng(k), n=5)
                for r in rows:
                    r.update(scene=scene, condition=cond, vehicle=k, parts=n)
                rows_fu += rows
            log(f'  {scene}/{cond}: kf {kf.indices} | baseline {bi}')
            del vid
    for name, rows in (('synth_keyframes', rows_kf), ('synth_enhancement', rows_enh), ('synth_segmentation', rows_seg),
                       ('synth_parts_stability', rows_parts), ('synth_fusion', rows_fu)):
        pd.DataFrame(rows).to_csv(TAB / f'{name}.csv', index=False)
    return examples


# ---------------------------------------------------------------------------------------------------------------
def summaries_and_figures(examples):
    out = {}
    kf = pd.read_csv(TAB / 'synth_keyframes.csv')
    out['keyframes'] = kf.groupby('method')[['precision', 'coverage', 'redundancy']].mean().round(3)
    enh = pd.read_csv(TAB / 'synth_enhancement.csv')
    out['enhancement_psnr'] = enh.pivot_table(index='condition', columns='method', values='psnr').round(2)
    out['enhancement_seg_iou'] = enh.pivot_table(index='condition', columns='method', values='seg_iou').round(3)
    seg = pd.read_csv(TAB / 'synth_segmentation.csv')
    out['segmentation_iou'] = seg.pivot_table(index='condition', columns='method', values='iou').round(3)
    out['segmentation_f1_overall'] = seg.groupby('method')[['iou', 'precision', 'recall', 'f1']].mean().round(3)
    parts = pd.read_csv(TAB / 'synth_parts_stability.csv')
    out['parts_agreement'] = parts.pivot_table(index='condition', columns='method', values='agreement').round(3)
    fu = pd.read_csv(TAB / 'synth_fusion.csv')
    out['fusion_synth'] = fu.groupby('method')[['iou', 'psnr', 'exact']].mean().round(3)
    for k, df in out.items():
        df.to_csv(TAB / f'summary_{k}.csv')
        log(f'\n== {k} ==\n{df.to_string()}')

    # figure: segmentation IoU by condition
    for key, title, fname in (('segmentation_iou', 'Vehicle segmentation IoU (VIA-Synth)', 'synth_segmentation_iou.png'),
                              ('enhancement_seg_iou', 'Downstream segmentation IoU per enhancement',
                               'synth_enhancement_downstream.png'),
                              ('enhancement_psnr', 'Restoration PSNR vs clean frame (dB)', 'synth_enhancement_psnr.png'),
                              ('parts_agreement', 'Part-map agreement with the clean condition',
                               'synth_parts_stability.png')):
        df = out[key]
        ax = df.plot(kind='bar', figsize=(11, 4.2), width=0.82)
        ax.set_title(title); ax.set_xlabel(''); ax.legend(fontsize=7, loc='lower left'); ax.grid(axis='y', alpha=.3)
        plt.xticks(rotation=0, fontsize=8); plt.tight_layout(); plt.savefig(FIG / fname, dpi=110); plt.close()
    # fusion (real) bars
    real = pd.read_csv(TAB / 'real_fusion_summary.csv', index_col=0)
    ax = real['iou_mean'].sort_values().plot(kind='barh', figsize=(9, 3.2), xerr=real['iou_sd'], color='#3b7dd8')
    ax.set_xlim(0, 1.02); ax.set_title('Fusion IoU on real key frames (10 random click orders each)')
    plt.tight_layout(); plt.savefig(FIG / 'real_fusion_iou.png', dpi=110); plt.close()
    # qualitative segmentation examples
    if examples:
        keys = list(examples)
        fig, ax = plt.subplots(len(keys), 5, figsize=(17, 2.6 * len(keys)))
        for r, key in enumerate(keys):
            frame, enh, segs, gt = examples[key]
            ax[r, 0].imshow(rgb(frame)); ax[r, 0].set_ylabel(f'{key[0]}\n{key[1]}', fontsize=9)
            for c, (name, m) in enumerate(list(segs.items())[:4], 1):
                ax[r, c].imshow(rgb(overlay(frame, m)))
                if r == 0:
                    ax[r, c].set_title(name, fontsize=8)
            for a in ax[r]:
                a.set_xticks([]); a.set_yticks([])
        ax[0, 0].set_title('input (degraded)', fontsize=8)
        fig.tight_layout(); fig.savefig(FIG / 'synth_segmentation_examples.png', dpi=90); plt.close(fig)
    return {k: v.reset_index().to_dict(orient='records') for k, v in out.items()}


def main():
    for d in (OUT, FIG, TAB):
        d.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    analyses = part1_real()
    examples = part2_synth(analyses)
    summary = summaries_and_figures(examples)
    summary['runtime_minutes'] = round((time.time() - t0) / 60, 1)
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=1, default=str), encoding='utf-8')
    log(f'done in {summary["runtime_minutes"]} min')


if __name__ == '__main__':
    main()
