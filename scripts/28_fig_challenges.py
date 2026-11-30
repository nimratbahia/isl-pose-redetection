"""Figure: what makes NITJ-ISL hard for hand-landmark extraction (test-split images only, faces blurred).
Panels are picked by rule from the landmark tables, not by hand. Output p2/paper/figures/fig_challenges.png (+ json log)."""
import os, sys, json, numpy as np, pandas as pd, cv2, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from blurutil import blur_faces
E = os.path.expanduser; D = E('~/mnt/CLAUDE/Dataset/'); FIG = E('~/mnt/CLAUDE/p2/paper/figures')
FO = {'plain_chars': 'NITJ-ISLW-PLAIN_BG_HS_BALANCED', 'cb_chars': 'NITJ-ISLC-CB_HS_BALANCED', 'cb_words': 'NITJ-ISLW-CB_24words_HS_BALANCED'}
base = pd.read_parquet(E('~/mnt/CLAUDE/p2/outputs/landmarks.parquet'))
fin = pd.read_parquet(E('~/alt/pose+thr01_nitj/landmarks.parquet'))
k = ['set_name', 'file']; t = fin[fin.split == 'test'].merge(base[k + ['n_hands']].rename(columns={'n_hands': 'n0'}), on=k)
def hand(q, i, W, H):
    return np.clip(np.r_[[q[f'h{i}_x{j}'] for j in range(21)]], 0, 1) * W, np.clip(np.r_[[q[f'h{i}_y{j}'] for j in range(21)]], 0, 1) * H
def palm(q, i=0): x, y = hand(q, i, q.img_w, q.img_h); return np.hypot(x[9] - x[0], y[9] - y[0])
def box(q, i): x, y = hand(q, i, q.img_w, q.img_h); return x.min(), y.min(), x.max(), y.max()
def iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0])); h = max(0, min(a[3], b[3]) - max(a[1], b[1])); i = w * h
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)
cb = t[t.set_name != 'plain_chars']; rng = np.random.default_rng(0)
P = []
# (a) small, distant signing hand
c = t[(t.set_name == 'cb_chars') & (t.n_hands >= 1)].copy(); c['p'] = c.apply(palm, axis=1); c = c.sort_values('p')
P.append(('(a) Small, distant hand', c.iloc[len(c) // 50], True))
# (b) missed by the first pass, recovered by pose re-detection
c = cb[(cb.n0 == 0) & (cb.n_hands >= 1)]; P.append(('(b) Missed by first pass', c.iloc[len(c) // 3], False))
# (c) touching / overlapping hands
c = cb[cb.n_hands == 2].copy(); c['o'] = c.apply(lambda q: iou(box(q, 0), box(q, 1)), axis=1); c = c.sort_values('o', ascending=False)
P.append(('(c) Touching, overlapping hands', c.iloc[5], False))
# (d) second hand resting at the side (distractor for the classifier)
c = t[(t.set_name == 'cb_chars') & (t.n_hands == 2)].copy()
c['g'] = c.apply(lambda q: abs(q.h0_y0 - q.h1_y0) * q.img_h / max(palm(q, 0), 1), axis=1); c = c.sort_values('g', ascending=False)
P.append(('(d) Resting second hand', c.iloc[len(c) // 20], False))
# (e) low light / blur: lowest Laplacian variance among 400 random complex-background test images
s = cb.iloc[rng.choice(len(cb), 400, replace=False)].copy()
def sharp(q):
    g = cv2.imread(os.path.join(D, FO[q.set_name], q.file), 0); g = cv2.resize(g, (480, int(480 * g.shape[0] / g.shape[1])))
    return cv2.Laplacian(g, cv2.CV_64F).var()
s['v'] = s.apply(sharp, axis=1); s = s.sort_values('v'); P.append(('(e) Washed-out, low contrast', s.iloc[2], False))
# (f) no hand found even after recovery
c = t[(t.set_name == 'plain_chars') & (t.n_hands == 0)]; P.append(('(f) No hand found (plain close-up)', c.iloc[len(c) // 2], False))
f, axs = plt.subplots(2, 3, figsize=(7.0, 5.6)); log = {}
CON = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]
for ax, (ttl, q, inset) in zip(axs.ravel(), P):
    im = cv2.cvtColor(cv2.imread(os.path.join(D, FO[q.set_name], q.file)), cv2.COLOR_BGR2RGB); n = 0
    if q.set_name != 'plain_chars': im, n = blur_faces(im)
    H, W = im.shape[:2]; lw = max(1, W // 300)
    for i in range(int(q.n_hands)):
        x, y = hand(q, i, W, H)
        for a, b in CON: cv2.line(im, (int(x[a]), int(y[a])), (int(x[b]), int(y[b])), (255, 210, 0), lw, cv2.LINE_AA)
    ax.imshow(im); ax.set_xticks([]); ax.set_yticks([])
    if inset and q.n_hands:
        x, y = hand(q, 0, W, H); p = np.hypot(x[9] - x[0], y[9] - y[0]); cx, cy = x.mean(), y.mean(); h = 4.0 * p
        z = im[int(max(cy - h, 0)):int(cy + h), int(max(cx - h, 0)):int(cx + h)]
        ia = ax.inset_axes([0.52, 0.02, 0.46, 0.34]); ia.imshow(z); ia.set_xticks([]); ia.set_yticks([])
        for sp in ia.spines.values(): sp.set_edgecolor('#d9a400'); sp.set_linewidth(1.2)
        ax.text(0.03, 0.03, f'palm {p:.0f} px', transform=ax.transAxes, fontsize=6.5, color='w', bbox=dict(fc='k', alpha=0.6, lw=0, pad=1.5))
    sub = {'plain_chars': 'plain chars', 'cb_chars': 'complex chars', 'cb_words': 'words'}[q.set_name]
    ax.set_title(ttl, fontsize=8, pad=2, loc='left'); ax.set_xlabel(f'{sub}, {q["class"]}; hands found {int(q.n0)} \u2192 {int(q.n_hands)}', fontsize=6.5, labelpad=2)
    for sp in ax.spines.values(): sp.set_edgecolor('#5c5c5c'); sp.set_linewidth(0.6)
    log[ttl] = dict(set=q.set_name, file=q.file, faces_blurred=n, n0=int(q.n0), n=int(q.n_hands))
f.tight_layout(pad=0.3, w_pad=0.4, h_pad=0.8); f.savefig(os.path.join(FIG, 'fig_challenges.png'), dpi=300, bbox_inches='tight')
json.dump(log, open(os.path.join(FIG, 'fig_challenges_log.json'), 'w'), indent=1); print(json.dumps(log, indent=0))
