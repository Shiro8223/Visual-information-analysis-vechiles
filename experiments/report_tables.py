"""Report tables as HTML, built from results/tables/*.csv -> results/report_tables.json."""
from __future__ import annotations

import ast
import json
import math
import pathlib

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
TAB = ROOT / 'results' / 'tables'
COUNT_COLS = {'trials', 'units', 'parts', 'named correctly'}   # print as int
SEG_SHORT = {   # short column names
    'proposed (hysteresis on colour-change evidence)': 'proposed',
    'Samples A/B: Laplacian + 2-means': 'Samples A/B (Laplacian + 2-means)',
    'class automatic: |frame - bg| > iterative threshold': 'class: |f − bg| > iterative T',
    'trial-and-error: |frame - bg| > 30': 'trial-and-error: |f − bg| > 30',
    'class automatic: iterative grey threshold (no background)': 'class: grey T, no background',
    'ablation: proposed without the significance floor': 'ablation: no floor',
    'ablation: proposed without hysteresis (strong core only)': 'ablation: no hysteresis'}
COND_ORDER = ['clean', 'gaussian_noise', 'salt_pepper', 'blur', 'low_contrast', 'low_light', 'tiny']


def html_table(df: pd.DataFrame, caption: str, fmt: str = '{:.3f}', best: str | None = None, index_name: str = '') -> str:
    """best='max'/'min' bolds the best value per row."""
    cols = list(df.columns)
    head = f'<th>{index_name}</th>' + ''.join(f'<th class="n">{c}</th>' for c in cols)
    rows = []
    for idx, r in df.iterrows():
        vals = r.values.astype(float)
        b = None
        if best and np.isfinite(vals).any():
            finite = np.where(np.isfinite(vals), vals, -np.inf if best == 'max' else np.inf)
            b = int(np.argmax(finite) if best == 'max' else np.argmin(finite))
        cells = ''.join(f'<td class="n{" best" if j == b else ""}">'
                        f'{"—" if not np.isfinite(v) else str(int(v)) if cols[j] in COUNT_COLS else fmt.format(v)}</td>'
                        for j, v in enumerate(vals))
        rows.append(f'<tr><td>{str(idx).replace("_", " ")}</td>{cells}</tr>')
    return f'<table><caption>{caption}</caption><thead><tr>{head}</tr></thead>{"".join(rows)}</table>'


def ordered(df):
    """Fixed condition order. Proposed first (wins ties), ablations last."""
    cols = sorted(df.columns, key=lambda c: (not str(c).startswith('proposed'), str(c).startswith('ablation'), str(c)))
    return df.reindex([c for c in COND_ORDER if c in df.index])[cols]


def sign_test(wins: int, losses: int) -> float:
    """Exact two-sided sign test, ties dropped."""
    n, k = wins + losses, min(wins, losses)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def paired_table(tie: float = 0.005) -> str:
    """Proposed vs comparators on identical cases."""
    def pairs(df, keys, value, prop, other):
        a = df[df.method == prop].set_index(keys)[value]
        b = df[df.method == other].set_index(keys)[value]
        d = (a - b.reindex(a.index)).dropna()
        return int((d > tie).sum()), int((d.abs() <= tie).sum()), int((d < -tie).sum())
    seg = pd.read_csv(TAB / 'synth_segmentation.csv')
    enh = pd.read_csv(TAB / 'synth_enhancement.csv')
    par = pd.read_csv(TAB / 'synth_parts_stability.csv')
    fr = pd.read_csv(TAB / 'real_fusion_trials.csv')
    fs = pd.read_csv(TAB / 'synth_fusion.csv')
    for df in (fr, fs):   # trial id: same order sequence per method
        df['trial'] = df.groupby('method').cumcount()
    kf = pd.read_csv(TAB / 'synth_keyframes.csv')
    P_SEG, P_ENH = 'proposed (hysteresis on colour-change evidence)', 'proposed (measure, then correct)'
    P_FU = 'proposed (contact score)'
    rows = [
        ('1 key frames: coverage (VIA-Synth, scene × condition)', 'Samples A/B: top-5 frame difference',
         pairs(kf, ['scene', 'condition'], 'coverage', 'proposed', 'Samples A/B: top-5 frame difference')),
        ('2 enhancement: downstream IoU (VIA-Synth vehicles)', 'fixed chain',
         pairs(enh, ['scene', 'condition', 'vehicle'], 'seg_iou', P_ENH, 'fixed chain (median5, gamma0.8, k1.5)')),
        ('2 enhancement: downstream IoU (VIA-Synth vehicles)', 'none',
         pairs(enh, ['scene', 'condition', 'vehicle'], 'seg_iou', P_ENH, 'none')),
        ('3 segmentation: IoU (VIA-Synth vehicles)', 'class: |f − bg| > iterative T',
         pairs(seg, ['scene', 'condition', 'vehicle'], 'iou', P_SEG, 'class automatic: |frame - bg| > iterative threshold')),
        ('3 segmentation: IoU (VIA-Synth vehicles)', 'trial-and-error: |f − bg| > 30',
         pairs(seg, ['scene', 'condition', 'vehicle'], 'iou', P_SEG, 'trial-and-error: |frame - bg| > 30')),
        ('4 parts: stability (VIA-Synth vehicles)', 'Sample A rules',
         pairs(par, ['scene', 'condition', 'vehicle'], 'agreement', 'proposed (structure-guided)', 'Sample A rules')),
        ('5 fusion: IoU (real key frames × click orders)', 'class: assembly in click order',
         pairs(fr, ['video', 'frame', 'trial'], 'iou', P_FU, 'class method: assembly in click order (contact score)')),
        ('5 fusion: IoU (VIA-Synth vehicles × click orders)', 'class: assembly in click order',
         pairs(fs, ['scene', 'condition', 'vehicle', 'trial'], 'iou', P_FU, 'class method: assembly in click order (contact score)')),
    ]
    body = ''.join(f'<tr><td>{stage}</td><td>{other}</td><td class="n">{w}</td><td class="n">{t}</td><td class="n">{l}</td>'
                   f'<td class="n">{sign_test(w, l):.2g}</td></tr>' for stage, other, (w, t, l) in rows)
    return ('<table><caption>Table 6. Paired comparison of the proposed method with the strongest comparators on '
            f'identical cases (tie = difference ≤ {tie}); p = exact two-sided sign test</caption><thead><tr><th>stage and measure</th>'
            '<th>comparator</th><th class="n">wins</th><th class="n">ties</th><th class="n">losses</th><th class="n">p</th></tr></thead>'
            + body + '</table>')


def main():
    out = {}
    kf = pd.read_csv(TAB / 'synth_keyframes.csv')
    agg = kf.groupby('method')[['precision', 'coverage', 'selected', 'redundancy']].mean()
    out['kf_overall'] = html_table(agg, 'Table 1. Key frames on VIA-Synth (mean over 2 scenes × 7 conditions)', index_name='method')
    cov = ordered(kf.pivot_table(index='condition', columns='method', values='coverage'))
    out['kf_coverage'] = html_table(cov, 'Table 1b. Key-frame coverage (fraction of vehicles captured) per condition', '{:.2f}', 'max', 'condition')
    real = pd.read_csv(TAB / 'real_keyframes.csv')
    ann = pd.read_csv(ROOT / 'experiments' / 'annotations' / 'real_keyframes_visual.csv', comment='#')
    rows = []
    for r in real.itertuples():
        prop, base = ast.literal_eval(r.proposed), ast.literal_eval(r.baseline_sample_ab)
        p = ann[(ann.video == r.video) & (ann.method == 'proposed')]
        b = ann[(ann.video == r.video) & (ann.method == 'baseline')]
        # labels must match this run's frames
        assert sorted(p.frame) == sorted(prop) and sorted(b.frame) == sorted(base), f're-annotate {r.video}'
        other = p[~p.label.str.startswith('vehicle')].label.value_counts()
        other_txt = ', '.join(f'{n} {k.replace("_", " ")}' for k, n in other.items()) or '—'
        rows.append(f'<tr><td>{r.video}</td><td>{", ".join(map(str, prop))}</td>'
                    f'<td class="n">{(p.label == "vehicle").sum()} + {(p.label == "vehicle_partial").sum()}</td>'
                    f'<td>{other_txt}</td><td>{", ".join(map(str, base))}</td>'
                    f'<td class="n">{(b.label == "vehicle").sum()} + {(b.label == "vehicle_partial").sum()}</td>'
                    f'<td class="n">{int(b.near_duplicate.sum())}</td>'
                    f'<td class="n">{len(prop)} of {int(r.candidate_passages)}</td></tr>')
    out['kf_real'] = ('<table><caption>Table 1c. Key frames on the real videos with the author\'s visual annotation '
                      '(<code>experiments/annotations/real_keyframes_visual.csv</code>); vehicle counts are complete + partial'
                      '</caption><thead><tr><th>video</th><th>proposed: key frames</th>'
                      '<th class="n">segmented object is a vehicle</th><th>other objects segmented</th>'
                      '<th>Samples A/B: top-5 frame difference</th><th class="n">frames showing a vehicle</th>'
                      '<th class="n">near-duplicate frames</th><th class="n">passages kept of candidates</th></tr></thead>'
                      + ''.join(rows) + '</table>')

    enh = pd.read_csv(TAB / 'synth_enhancement.csv')
    p = ordered(enh.pivot_table(index='condition', columns='method', values='psnr').replace(np.inf, np.nan))
    out['enh_psnr'] = html_table(p, 'Table 2a. Restoration PSNR (dB) against the clean frame (— = identical to clean)', '{:.1f}', 'max', 'condition')
    q = ordered(enh.pivot_table(index='condition', columns='method', values='seg_iou'))
    q.loc['mean'] = q.mean()
    out['enh_iou'] = html_table(q, 'Table 2b. Downstream vehicle-segmentation IoU obtained with each enhancement', '{:.3f}', 'max', 'condition')

    seg = pd.read_csv(TAB / 'synth_segmentation.csv')
    s = ordered(seg.pivot_table(index='condition', columns='method', values='iou'))
    s.loc['mean'] = s.mean()
    s = s.rename(columns=SEG_SHORT)
    out['seg_iou'] = html_table(s, 'Table 3a. Vehicle segmentation IoU on VIA-Synth', '{:.3f}', 'max', 'condition')
    out['seg_overall'] = html_table(seg.groupby('method')[['iou', 'precision', 'recall', 'f1']].mean()
                                    .sort_values('iou', ascending=False).rename(index=SEG_SHORT),
                                    'Table 3b. Segmentation, mean over all scenes, conditions and vehicles', index_name='method')
    alt = TAB / 'synth_segmentation_alt_sprites.csv'
    if alt.exists():
        a = pd.read_csv(alt).groupby('method').iou.mean()
        o = seg.groupby('method').iou.mean()
        both = pd.DataFrame({'sprites cut by the proposed method (Table 3a)': o[a.index], 'sprites cut by the class method': a})
        both = both.sort_values('sprites cut by the class method', ascending=False).rename(index=SEG_SHORT)
        out['seg_alt'] = html_table(both, 'Table 3c. Circularity check: mean segmentation IoU when the VIA-Synth sprites are cut '
                                    'by the class method instead of the proposed one', index_name='method')

    parts = pd.read_csv(TAB / 'synth_parts_stability.csv')
    pa = ordered(parts.pivot_table(index='condition', columns='method', values='agreement'))
    pa.loc['mean'] = pa.mean()
    out['parts'] = html_table(pa, 'Table 4. Part-map agreement with the clean condition (same vehicle, same frame)', '{:.3f}', 'max', 'condition')

    names = pd.read_csv(ROOT / 'experiments' / 'annotations' / 'real_parts_visual.csv', comment='#')
    nm = names.groupby('kind').correct.agg(['size', 'sum'])
    nm.loc['all non-body parts'] = nm.sum()
    nm['share named correctly'] = nm['sum'] / nm['size']
    nm.columns = ['parts', 'named correctly', 'share named correctly']
    out['parts_names'] = html_table(nm, "Table 4b. Part names on the ten real key frames that show a vehicle (author's visual check, "
                                    '<code>experiments/annotations/real_parts_visual.csv</code>)', '{:.2f}', index_name='part kind')
    fr = pd.read_csv(TAB / 'real_fusion_summary.csv', index_col=0)[['iou_mean', 'iou_sd', 'psnr_mean', 'exact_mean', 'trials']]
    fr.columns = ['IoU mean', 'IoU sd', 'PSNR (dB)', 'parts placed exactly', 'trials']
    out['fuse_real'] = html_table(fr.sort_values('IoU mean'), 'Table 5a. Fusion on the real key frames (10 random click orders per key frame)', '{:.3f}', index_name='method')
    fs = pd.read_csv(TAB / 'synth_fusion.csv').groupby('method')[['iou', 'psnr', 'exact']].mean()
    fs.columns = ['IoU', 'PSNR (dB)', 'parts placed exactly']
    out['fuse_synth'] = html_table(fs.sort_values('IoU'), 'Table 5b. Fusion on VIA-Synth (5 random click orders per vehicle and condition)', '{:.3f}', index_name='method')
    out['paired'] = paired_table()
    # order independence: IoU spread over click orders
    rows = []
    for name, df, keys in (('real key frames', pd.read_csv(TAB / 'real_fusion_trials.csv'), ['video', 'frame']),
                           ('VIA-Synth vehicles', pd.read_csv(TAB / 'synth_fusion.csv'), ['scene', 'condition', 'vehicle'])):
        d = df[df.method.str.startswith('proposed')].groupby(keys).iou.agg(['min', 'max', 'std'])
        rows.append(dict(set=name, units=len(d), identical=float(((d['max'] - d['min']) < 1e-6).mean()),
                         range_mean=float((d['max'] - d['min']).mean()), sd_mean=float(d['std'].mean())))
    o = pd.DataFrame(rows).set_index('set')
    o.columns = ['units', 'share with the same IoU for every order', 'mean IoU range', 'mean IoU sd']
    out['fuse_order'] = html_table(o, 'Table 5c. Order independence of the proposed fusion (same pieces, random click orders)',
                                   '{:.3f}', index_name='')
    (ROOT / 'results' / 'report_tables.json').write_text(json.dumps(out, indent=1), encoding='utf-8')
    print('wrote', len(out), 'tables')


if __name__ == '__main__':
    main()
