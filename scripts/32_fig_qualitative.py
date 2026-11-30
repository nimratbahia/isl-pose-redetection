"""Figure: qualitative NITJ-ISL test results. Top row: images the first pass got wrong and the final method got right
(hand recovered). Bottom row: images still wrong after recovery. Two per set, picked by a fixed rule; faces blurred.
Crops centred on the detected hands (side 7 palm lengths). Output fig_qualitative.png + json log."""
import os, sys, json, numpy as np, pandas as pd, cv2, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from blurutil import blur_faces
E = os.path.expanduser; D = E('~/mnt/CLAUDE/Dataset/'); FIG = E('~/mnt/CLAUDE/p2/paper/figures')
FO = {'plain_chars': 'NITJ-ISLW-PLAIN_BG_HS_BALANCED', 'cb_chars': 'NITJ-ISLC-CB_HS_BALANCED', 'cb_words': 'NITJ-ISLW-CB_24words_HS_BALANCED'}
SN = {'plain_chars': 'plain', 'cb_chars': 'complex chars', 'cb_words': 'words'}
base = pd.read_parquet(E('~/mnt/CLAUDE/p2/outputs/landmarks.parquet')); fin = pd.read_parquet(E('~/alt/pose+thr01_nitj/landmarks.parquet'))
CON = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]
pick = {}
for s in SN:
    p0 = pd.read_parquet(E(f'~/mnt/CLAUDE/p2/outputs/preds/{s}_both_svm.parquet'))[['file', 'y', 'pred']].rename(columns={'pred': 'p0'})
    p1 = pd.read_parquet(E(f'~/alt/pose+thr01_nitj/preds/{s}_both_svm.parquet'))[['file', 'pred']]
    m = p0.merge(p1, on='file').merge(base[base.set_name == s][['file', 'n_hands']].rename(columns={'n_hands': 'n0'}), on='file')
    m = m.merge(fin[fin.set_name == s][['file', 'n_hands', 'student']], on='file')
    m['y'] = m.y.astype(str); m['p0'] = m.p0.astype(str); m['pred'] = m.pred.astype(str)
    fx = m[(m.p0 != m.y) & (m.pred == m.y) & (m.n_hands > m.n0)].sort_values('file')
    wr = m[(m.pred != m.y) & (m.n_hands >= 1)].sort_values('file')
    for nm, g in (('fixed', fx), ('wrong', wr)):
        g = g.drop_duplicates('y'); sel = []; used = set()
        for _, r in g.iloc[len(g) // 4:].iterrows():
            if r.student not in used: sel.append(r); used.add(r.student)
            if len(sel) == 2: break
        pick[(s, nm)] = sel
    print(s, 'fixed', len(fx), 'wrong', len(wr))
f, axs = plt.subplots(2, 6, figsize=(7.0, 3.2)); log = []
for ri, nm in enumerate(['fixed', 'wrong']):
    ci = 0
    for s in SN:
        for r in pick[(s, nm)]:
            ax = axs[ri, ci]; ci += 1
            q = fin[(fin.set_name == s) & (fin.file == r.file)].iloc[0]
            im = cv2.cvtColor(cv2.imread(os.path.join(D, FO[s], r.file)), cv2.COLOR_BGR2RGB); n = 0
            if s != 'plain_chars': im, n = blur_faces(im)
            H, W = im.shape[:2]; lw = max(1, W // 350); xs, ys, pal = [], [], []
            new0 = base[(base.set_name == s) & (base.file == r.file)].iloc[0]
            for k in range(int(q.n_hands)):
                x = np.r_[[q[f'h{k}_x{j}'] for j in range(21)]] * W; y = np.r_[[q[f'h{k}_y{j}'] for j in range(21)]] * H
                old = any(abs(new0[f'h{kk}_x0'] * W - x[0]) < 3 and abs(new0[f'h{kk}_y0'] * H - y[0]) < 3 for kk in range(int(new0.n_hands)))
                col = (255, 210, 0) if old else (60, 230, 90)
                for a, b in CON: cv2.line(im, (int(x[a]), int(y[a])), (int(x[b]), int(y[b])), col, lw, cv2.LINE_AA)
                xs += list(x); ys += list(y); pal.append(np.hypot(x[9] - x[0], y[9] - y[0]))
            if s != 'plain_chars':
                cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2; side = max(max(xs) - min(xs), max(ys) - min(ys)) + 4 * max(pal)
                x0, y0 = int(np.clip(cx - side / 2, 0, W - side)), int(np.clip(cy - side / 2, 0, H - side))
                im = im[max(y0, 0):int(y0 + side), max(x0, 0):int(x0 + side)]
            ax.imshow(im); ax.set_xticks([]); ax.set_yticks([])
            ok = r.pred == r.y
            ax.set_title(f'{SN[s]}: {r.y}', fontsize=6.5, pad=2)
            ax.set_xlabel(r.p0.replace('__NONE__', 'no hand') + ' \u2192 ' + r.pred, fontsize=7, labelpad=2, color='#1a7f37' if ok else '#c62828', weight='bold')
            for sp in ax.spines.values(): sp.set_edgecolor('#1a7f37' if ok else '#c62828'); sp.set_linewidth(1.2)
            log.append(dict(row=nm, set=s, file=r.file, y=r.y, first=r.p0, final=r.pred, n0=int(r.n0), n=int(r.n_hands), faces_blurred=n))
axs[0, 0].set_ylabel('Fixed by\nhand recovery', fontsize=7); axs[1, 0].set_ylabel('Still wrong', fontsize=7)
f.tight_layout(pad=0.2, w_pad=0.3, h_pad=0.6); f.savefig(os.path.join(FIG, 'fig_qualitative.png'), dpi=300, bbox_inches='tight')
json.dump(log, open(os.path.join(FIG, 'fig_qualitative_log.json'), 'w'), indent=1)
for l in log: print(l)
