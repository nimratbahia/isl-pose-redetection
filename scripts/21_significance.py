"""Paired significance tests for the hand-recovery methods (fixed SVM pipeline).
1) McNemar exact test (two-sided binomial on discordant images) per test condition: final method (pose + low-threshold
   fallback) vs each other method. 2) 95% bootstrap CI of the accuracy gain over the first pass: NITJ resamples capture
   bursts (10,000 draws, seed 0); external resamples images (no signer IDs). 3) Wilcoxon signed-rank over
   leave-one-signer-out students. Output: p2/outputs/significance.csv and significance_loso.csv"""
import os, numpy as np, pandas as pd
from scipy.stats import binomtest, wilcoxon
E = os.path.expanduser; O = E('~/mnt/CLAUDE/p2/outputs')
NITJ = {'first_pass': O + '/preds/{s}_both_svm.parquet', 'pose': '~/retry_nitj/preds/{s}_both_svm.parquet',
        'thr01': '~/alt/thr01_nitj/preds/{s}_both_svm.parquet', 'up2': '~/alt/up2_nitj/preds/{s}_both_svm.parquet',
        'tile': '~/alt/tile_nitj/preds/{s}_both_svm.parquet', 'pose+thr01': '~/alt/pose+thr01_nitj/preds/{s}_both_svm.parquet'}
EXT = {'first_pass': 'base', 'pose': 'retry', 'thr01': 'thr01', 'up2': 'up2', 'tile': 'tile', 'pose+thr01': 'pose+thr01'}
FINAL = 'pose+thr01'; rng = np.random.default_rng(0); rows = []


def load(cond):
    out = {}
    for m in NITJ:
        if cond.startswith('ext_'):
            p = pd.read_parquet(E(f'~/ext/preds_{EXT[m]}_{cond[4:]}_svm.parquet')); key = p.file
        else:
            p = pd.read_parquet(E(NITJ[m].format(s=cond))); key = p.file
        out[m] = p.assign(ok=(p.y == p.pred).astype(int)).set_index(key)
    return out


for cond in ['plain_chars', 'cb_words', 'cb_chars', 'ext_kids', 'ext_adults', 'ext_teenagers']:
    P = load(cond); idx = P[FINAL].index
    f = P[FINAL].ok.reindex(idx).values
    for m in NITJ:
        if m == FINAL: continue
        g = P[m].ok.reindex(idx).values; b, c = int(((f == 1) & (g == 0)).sum()), int(((f == 0) & (g == 1)).sum())
        p = binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
        row = dict(condition=cond, vs=m, n=len(idx), acc_final=round(f.mean() * 100, 2), acc_other=round(g.mean() * 100, 2),
                   final_only_right=b, other_only_right=c, mcnemar_p=p)
        if m == 'first_pass':
            d = f - g
            if cond.startswith('ext_'):
                boots = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]; unit = 'image'
            else:
                bid = P[FINAL].burst_id.reindex(idx).values; ub = np.unique(bid); grp = {u: np.where(bid == u)[0] for u in ub}
                boots = [d[np.concatenate([grp[u] for u in rng.choice(ub, len(ub))])].mean() for _ in range(10000)]; unit = 'burst'
            row.update(gain=round(d.mean() * 100, 2), ci_low=round(np.percentile(boots, 2.5) * 100, 2), ci_high=round(np.percentile(boots, 97.5) * 100, 2), boot_unit=unit)
        rows.append(row)
r = pd.DataFrame(rows); r.to_csv(O + '/significance.csv', index=False)
pd.set_option('display.width', 250); print(r.to_string())

L = {'first_pass': 'results_loso.csv', 'pose': 'results_loso_retry.csv', 'pose+thr01': 'results_loso_alt_pose+thr01.csv',
     'thr01': 'results_loso_alt_thr01.csv', 'tile': 'results_loso_alt_tile.csv', 'up2': 'results_loso_alt_up2.csv'}
D = {m: pd.read_csv(os.path.join(O, f)).set_index(['set', 'student']).acc_all for m, f in L.items()}
lrows = []
for s in ('cb_words', 'plain_chars'):
    a = D[FINAL].loc[s]
    for m in L:
        if m == FINAL: continue
        b = D[m].loc[s].reindex(a.index); w = wilcoxon(a.values, b.values, zero_method='zsplit')
        lrows.append(dict(set=s, vs=m, n=len(a), mean_final=round(a.mean() * 100, 1), mean_other=round(b.mean() * 100, 1),
                          students_better=int((a > b).sum()), students_worse=int((a < b).sum()), wilcoxon_p=round(w.pvalue, 4)))
lr = pd.DataFrame(lrows); lr.to_csv(O + '/significance_loso.csv', index=False); print(lr.to_string())
