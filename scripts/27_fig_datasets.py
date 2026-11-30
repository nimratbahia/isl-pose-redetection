"""One sample-grid figure per NITJ-ISL set (test-split images only). Faces blurred.
Outputs p2/paper/figures/fig_ds_{plain,complex,words}.png and a log of blurred-face counts for visual checking."""
import os, sys, numpy as np, pandas as pd, cv2, matplotlib, json
matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from blurutil import blur_faces
E = os.path.expanduser; D = E('~/mnt/CLAUDE/Dataset/'); FIG = E('~/mnt/CLAUDE/p2/paper/figures')
FO = {'plain_chars': 'NITJ-ISLW-PLAIN_BG_HS_BALANCED', 'cb_chars': 'NITJ-ISLC-CB_HS_BALANCED', 'cb_words': 'NITJ-ISLW-CB_24words_HS_BALANCED'}
lm = pd.read_parquet(E('~/mnt/CLAUDE/p2/outputs/landmarks.parquet'), columns=['set_name', 'file', 'class', 'student', 'split', 'burst_id'])
SPEC = {'plain_chars': (['A', 'B', 'C', 'D', 'G', 'K', 'L', 'V', 'W', 'Y', '3', '7'], 2, 6, (7.0, 2.75), 'fig_ds_plain.png'),
        'cb_chars': (['A', 'C', 'H', 'L', 'R', '5'], 2, 6, (7.0, 3.6), 'fig_ds_complex.png'),
        'cb_words': (['BOOK', 'FRIEND', 'GOOD', 'HOUSE', 'PRAY', 'THANKYOU'], 2, 6, (7.0, 3.6), 'fig_ds_words.png')}
FIN = pd.read_parquet(E('~/alt/pose+thr01_nitj/landmarks.parquet')).set_index(['set_name', 'file'])
log = {}
SHIFT = {('cb_chars', 'A'): 1}
for s, (classes, R, C, size, name) in SPEC.items():
    t = lm[(lm.set_name == s) & (lm.split == 'test')]
    studs = sorted(t.student.unique())
    f, axs = plt.subplots(R, C, figsize=size); axs = np.atleast_2d(axs)
    for i, c in enumerate(classes):
        st = studs[(i + SHIFT.get((s, c), 0)) % len(studs)]
        g = t[(t['class'].astype(str) == c) & (t.student == st)]
        if g.empty: g = t[t['class'].astype(str) == c]
        r = g.sort_values('file').iloc[len(g) // 2]
        im = cv2.cvtColor(cv2.imread(os.path.join(D, FO[s], r.file)), cv2.COLOR_BGR2RGB)
        n = 0
        if s != 'plain_chars': im, n = blur_faces(im)
        log[f'{s}/{r.file}'] = n
        if s == 'plain_chars':
            ax = axs[i // C, i % C]
        else:
            ax = axs[0, i]; q = FIN.loc[(s, r.file)]; H, W = im.shape[:2]
            hs = []
            for k in range(int(q.n_hands)):
                hx = np.clip(np.r_[[q[f'h{k}_x{j}'] for j in range(21)]], 0, 1) * W; hy = np.clip(np.r_[[q[f'h{k}_y{j}'] for j in range(21)]], 0, 1) * H
                hs.append((hx, hy, np.hypot(hx[9] - hx[0], hy[9] - hy[0])))
            hs.sort(key=lambda h: h[1][0]); a = hs[0]; keep = [a]          # signing hand = highest wrist
            for b in hs[1:]:
                if np.hypot(b[0].mean() - a[0].mean(), b[1].mean() - a[1].mean()) < 3.5 * a[2]: keep.append(b)
            xs = np.concatenate([h[0] for h in keep]); ys = np.concatenate([h[1] for h in keep]); palm = a[2]
            cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2; side = max(xs.ptp(), ys.ptp(), 3 * palm) * 1.4
            x0, y0 = int(max(cx - side / 2, 0)), int(max(cy - side / 2, 0)); x1, y1 = int(min(cx + side / 2, W)), int(min(cy + side / 2, H))
            z = cv2.resize(im[y0:y1, x0:x1], (240, int(240 * (y1 - y0) / (x1 - x0))), interpolation=cv2.INTER_CUBIC)
            im = im.copy(); cv2.rectangle(im, (x0, y0), (x1, y1), (255, 210, 0), 2)
            az = axs[1, i]; az.imshow(z); az.set_xticks([]); az.set_yticks([])
            az.set_xlabel(f'hand region, palm {palm:.0f} px', fontsize=6.5, labelpad=1)
            for sp in az.spines.values(): sp.set_edgecolor('#d9a400'); sp.set_linewidth(1.0)
        ax.imshow(im); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"{c.replace('_', '/')}", fontsize=8, pad=2)
        for sp in ax.spines.values(): sp.set_edgecolor('#5c5c5c'); sp.set_linewidth(0.6)
    f.tight_layout(pad=0.3, w_pad=0.3, h_pad=0.5); f.savefig(os.path.join(FIG, name), dpi=300, bbox_inches='tight'); plt.close(f)
json.dump(log, open(os.path.join(FIG, 'fig_ds_blur_log.json'), 'w'), indent=1); print(log)
