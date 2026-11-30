"""Figure: (a) hands found per image, first pass vs final method, per NITJ set (all images);
(b) palm length as % of image height (final method), NITJ sets vs external age groups. Output fig_stats.pdf/png + csv."""
import os, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
E = os.path.expanduser; FIG = E('~/mnt/CLAUDE/p2/paper/figures')
base = pd.read_parquet(E('~/mnt/CLAUDE/p2/outputs/landmarks.parquet')); fin = pd.read_parquet(E('~/alt/pose+thr01_nitj/landmarks.parquet'))
ext = pd.read_parquet(E('~/alt/pose+thr01_ext/landmarks.parquet'))
SN = {'plain_chars': 'Plain chars', 'cb_chars': 'Complex chars', 'cb_words': 'Complex words'}
rows = []
for s in SN:
    for lab, d in (('first pass', base), ('final', fin)):
        n = d[d.set_name == s].n_hands.clip(0, 2).value_counts(normalize=True).reindex([0, 1, 2], fill_value=0) * 100
        rows.append(dict(set=SN[s], stage=lab, none=n[0], one=n[1], two=n[2]))
A = pd.DataFrame(rows); A.to_csv(os.path.join(FIG, 'fig_stats_hands.csv'), index=False); print(A.round(1).to_string())
def palm(d):
    d = d[d.n_hands >= 1]
    return 100 * np.hypot((d.h0_x9 - d.h0_x0) * d.img_w, (d.h0_y9 - d.h0_y0) * d.img_h) / d.img_h
G = [(SN[s], palm(fin[fin.set_name == s])) for s in SN] + [(f'Ext. {a}', palm(ext[ext.age == a])) for a in ['kids', 'adults', 'teenagers']]
print({k: round(float(v.median()), 2) for k, v in G})
pd.DataFrame({k: v.describe() for k, v in G}).to_csv(os.path.join(FIG, 'fig_stats_palm.csv'))
C = ['#d0d0d0', '#86aee0', '#1f4e8c']
f, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.7), gridspec_kw=dict(width_ratios=[1.05, 1]))
y = []; lab = []
for i, r in A.iterrows():
    yy = (i // 2) * 2.6 + (i % 2) * 1.0; y.append(yy); lab.append(f"{r.set}\n{r.stage}" if i % 2 == 0 else r.stage)
    left = 0
    for v, c, nm in zip([r.none, r.one, r.two], C, ['no hand', 'one hand', 'two hands']):
        a1.barh(yy, v, left=left, color=c, height=0.85, edgecolor='white', linewidth=1, label=nm if i == 0 else None)
        if v >= 7: a1.text(left + v / 2, yy, f'{v:.0f}', ha='center', va='center', fontsize=6.5, color='white' if c == C[2] else '#222')
        left += v
a1.set_yticks(y); a1.set_yticklabels([f'{r.set}, {r.stage}' for _, r in A.iterrows()], fontsize=6.5); a1.invert_yaxis()
a1.set_xlim(0, 100); a1.set_xlabel('Images (%)', fontsize=7); a1.tick_params(axis='x', labelsize=6.5)
a1.legend(fontsize=6.5, ncol=3, loc='lower center', bbox_to_anchor=(0.45, 1.0), frameon=False, handlelength=1)
a1.set_title('(a) Hands found per image', fontsize=8, loc='left', pad=14)
for sp in ['top', 'right']: a1.spines[sp].set_visible(False)
bp = a2.boxplot([v.values for _, v in G], vert=True, widths=0.55, showfliers=False, whis=(5, 95), patch_artist=True, medianprops=dict(color='#1f4e8c', lw=1.5))
for i, b in enumerate(bp['boxes']): b.set(facecolor='#e8eef7' if i < 3 else '#f3f3f3', edgecolor='#555', lw=0.8)
for k in ['whiskers', 'caps']: [w.set(color='#555', lw=0.8) for w in bp[k]]
a2.set_xticks(range(1, len(G) + 1)); a2.set_xticklabels([k.replace(' ', '\n', 1) for k, _ in G], fontsize=6.3)
a2.set_ylabel('Palm length, % of image height\n(box: quartiles; whiskers: 5-95%)', fontsize=7); a2.tick_params(axis='y', labelsize=6.5); a2.set_yscale("log"); a2.set_ylim(1.5, 60)
a2.set_yticks([2, 5, 10, 20, 40]); a2.set_yticklabels(['2', '5', '10', '20', '40'])
a2.axvline(3.5, color='#bbb', lw=0.8, ls='--'); a2.text(2, 0.97, 'NITJ-ISL', transform=a2.get_xaxis_transform(), ha='center', fontsize=6.5, color='#555')
a2.text(5, 0.97, 'External', transform=a2.get_xaxis_transform(), ha='center', fontsize=6.5, color='#555')
a2.set_title('(b) Hand size in the image', fontsize=8, loc='left', pad=14)
for sp in ['top', 'right']: a2.spines[sp].set_visible(False)
a2.grid(axis='y', color='#eee', lw=0.6); a2.set_axisbelow(True)
f.tight_layout(pad=0.3, w_pad=1.2)
for e in ('png', 'pdf'): f.savefig(os.path.join(FIG, f'fig_stats.{e}'), dpi=300, bbox_inches='tight')
