"""Figure: test accuracy of the first pass, the four single fixes and the final cascade, NITJ-ISL (a) and external (b)."""
import os, json, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
E = os.path.expanduser; O = E('~/mnt/CLAUDE/p2/outputs/'); FIG = E('~/mnt/CLAUDE/p2/paper/figures')
off = pd.read_csv(O + 'results_official.csv'); ret = pd.read_csv(O + 'results_retry.csv'); alt = pd.read_csv(O + 'results_alt.csv'); ex = pd.read_csv(O + 'ext/ext_results.csv')
q = lambda d: d[(d.feat == 'both') & (d.model == 'svm')]
off, alt = q(off), q(alt); ret = q(ret); ret = ret[ret.landmarks.astype(str).str.contains('retry')] if 'landmarks' in ret else ret
M = [('first', 'First pass'), ('thr01', 'Low threshold'), ('up2', 'Enlarge 2×'), ('tile', 'Tiling'), ('retry', 'Pose re-detection'), ('pose+thr01', 'Final (pose + threshold)')]
SETS = [('plain_chars', 'Plain chars'), ('cb_chars', 'Complex chars'), ('cb_words', 'Complex words')]
A = {}
for s, _ in SETS:
    A[('first', s)] = off[off.set == s].acc_all.iloc[0]; A[('retry', s)] = ret[ret.set == s].acc_all.iloc[0]
    for m in ['thr01', 'up2', 'tile', 'pose+thr01']: A[(m, s)] = alt[(alt.set == s) & (alt.method == m)].acc_all.iloc[0]
ex = ex[(ex.feat == 'both') & (ex.model == 'svm')]; G = [('kids', 'Kids'), ('adults', 'Adults'), ('teenagers', 'Teenagers')]
B = {(('first' if t == 'base' else t), g): ex[(ex.tag == t) & (ex.fold == g)].acc_all.iloc[0] for t in ['base', 'thr01', 'up2', 'tile', 'retry', 'pose+thr01'] for g, _ in G if len(ex[(ex.tag == t) & (ex.fold == g)])}
json.dump({f'{k[0]}|{k[1]}': round(v * 100, 1) for k, v in {**A, **B}.items()}, open(os.path.join(FIG, 'fig_methods.json'), 'w'), indent=0)
C = ['#bdbdbd', '#c6dbef', '#9ecae1', '#6baed6', '#3182bd', '#08306b']
f, axs = plt.subplots(1, 2, figsize=(7.0, 2.7), sharey=True, gridspec_kw=dict(wspace=0.06))
for ax, D, groups, ttl in ((axs[0], A, SETS, '(a) NITJ-ISL test students'), (axs[1], B, G, '(b) External dataset, unseen age group')):
    w = 0.13
    for i, (m, nm) in enumerate(M):
        xs = np.arange(len(groups)) + (i - 2.5) * w; v = [100 * D.get((m, g), np.nan) for g, _ in groups]
        ax.bar(xs, v, w * 0.9, color=C[i], label=nm, edgecolor='white', linewidth=0.5)
        if m in ('first', 'pose+thr01'):
            for x, vv in zip(xs, v): ax.text(x, vv + 0.8, f'{vv:.0f}', ha='center', fontsize=5.8, color='#08306b' if m != 'first' else '#555')
    ax.set_xticks(range(len(groups))); ax.set_xticklabels([g for _, g in groups], fontsize=7)
    ax.set_title(ttl, fontsize=8, loc='left'); ax.set_ylim(0, 95); ax.tick_params(axis='y', labelsize=6.5)
    ax.grid(axis='y', color='#eee', lw=0.6); ax.set_axisbelow(True)
    for sp in ['top', 'right']: ax.spines[sp].set_visible(False)
axs[0].set_ylabel('Test accuracy (%)', fontsize=7)
h, l = axs[0].get_legend_handles_labels(); f.legend(h, l, loc='lower center', ncol=6, fontsize=6.2, frameon=False, bbox_to_anchor=(0.5, -0.06), handlelength=1, columnspacing=0.9)
f.tight_layout(rect=(0, 0.06, 1, 1)); [f.savefig(os.path.join(FIG, f'fig_methods.{e}'), dpi=300, bbox_inches='tight') for e in ('png', 'pdf')]
print(open(os.path.join(FIG, 'fig_methods.json')).read().replace('\n', ' '))
