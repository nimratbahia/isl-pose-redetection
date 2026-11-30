"""Figure: processing stages on one NITJ-ISL test image (complex-background words), face blurred.
Re-runs first pass + pose re-detection live to show intermediate outputs. Output fig_stages.png (+ json)."""
import os, sys, json, numpy as np, pandas as pd, cv2, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, ConnectionPatch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from blurutil import blur_faces
from retry import Retry, SCALE, SIZE, VIS
import features
E = os.path.expanduser; D = E('~/mnt/CLAUDE/Dataset/'); FIG = E('~/mnt/CLAUDE/p2/paper/figures')
FO = 'NITJ-ISLW-CB_24words_HS_BALANCED'
base = pd.read_parquet(E('~/mnt/CLAUDE/p2/outputs/landmarks.parquet'))
fin = pd.read_parquet(E('~/alt/pose+thr01_nitj/landmarks.parquet')); ret = pd.read_parquet(E('~/retry_nitj/landmarks_retry.parquet'))
pr = pd.read_parquet(E('~/alt/pose+thr01_nitj/preds/cb_words_both_svm.parquet'))
k = ['set_name', 'file']
c = fin[(fin.set_name == 'cb_words') & (fin.split == 'test') & (fin.n_hands == 2)].merge(base[k + ['n_hands']].rename(columns={'n_hands': 'n0'}), on=k)
c = c.merge(ret[k + ['added']].rename(columns={'added': 'padd'}), on=k).merge(pr[['file', 'y', 'pred']], on='file')
c = c[(c.n0 == 1) & (c.padd == 1) & (c.y == c.pred)].sort_values('file')
R = Retry(); CON = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]
for _, q in c.iloc[len(c) // 2:].iterrows():           # first candidate whose live re-run reproduces 1 -> 2 hands
    raw = cv2.cvtColor(cv2.imread(os.path.join(D, FO, q.file)), cv2.COLOR_BGR2RGB)
    first = R._parse(R.hands.process(raw))
    hands, info = R(raw, first=list(first))
    if len(first) == 1 and len(hands) == 2: break
H, W = raw.shape[:2]; im, nf = blur_faces(raw); lw = max(2, W // 250)
pl = R.pose.process(raw).pose_landmarks.landmark; sw = max(np.hypot((pl[11].x - pl[12].x) * W, (pl[11].y - pl[12].y) * H), 20)
def draw(img, hs, col):
    img = img.copy()
    for h in hs:
        L = h[2]
        for a, b in CON: cv2.line(img, (int(L[a, 0] * W), int(L[a, 1] * H)), (int(L[b, 0] * W), int(L[b, 1] * H)), col, lw, cv2.LINE_AA)
        for p in L: cv2.circle(img, (int(p[0] * W), int(p[1] * H)), lw + 1, col, -1, cv2.LINE_AA)
    return img
crops = []
for w, i in ((15, 19), (16, 20)):
    if pl[w].visibility < VIS: continue
    cx, cy = (pl[w].x + pl[i].x) / 2 * W, (pl[w].y + pl[i].y) / 2 * H; s = SCALE * sw
    x0, y0, x1, y1 = int(max(0, cx - s / 2)), int(max(0, cy - s / 2)), int(min(W, cx + s / 2)), int(min(H, cy + s / 2))
    cr = cv2.resize(im[y0:y1, x0:x1], (SIZE, SIZE), interpolation=cv2.INTER_CUBIC)
    ch = R._parse(R.crop_hands.process(cv2.resize(raw[y0:y1, x0:x1], (SIZE, SIZE), interpolation=cv2.INTER_CUBIC)))
    crops.append(((x0, y0, x1, y1), cr, ch))
new = [h for h in hands if not any(h is f for f in first)]
f = plt.figure(figsize=(7.0, 4.6)); gs = f.add_gridspec(2, 4, hspace=0.32, wspace=0.12)
ax = [f.add_subplot(gs[r, cc]) for r in range(2) for cc in range(4)]
def show(a, img, t):
    a.imshow(img); a.set_xticks([]); a.set_yticks([]); a.set_title(t, fontsize=7.5, loc='left', pad=2)
    for sp in a.spines.values(): sp.set_edgecolor('#5c5c5c'); sp.set_linewidth(0.6)
show(ax[0], im, '(a) Input image')
show(ax[1], draw(im, first, (255, 210, 0)), f'(b) First pass: {len(first)} hand')
pi = im.copy()
for a_, b_ in ((11, 12), (11, 13), (13, 15), (12, 14), (14, 16)):
    cv2.line(pi, (int(pl[a_].x * W), int(pl[a_].y * H)), (int(pl[b_].x * W), int(pl[b_].y * H)), (0, 200, 255), lw, cv2.LINE_AA)
for j in (11, 12, 13, 14, 15, 16): cv2.circle(pi, (int(pl[j].x * W), int(pl[j].y * H)), 2 * lw, (0, 200, 255), -1)
show(ax[2], pi, '(c) Pose: shoulders, wrists')
for (x0, y0, x1, y1), _, ch in crops:
    ax[2].add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec='#ff3b3b', lw=1.2))
ci = max(range(len(crops)), key=lambda i: len(crops[i][2]))
(x0, y0, x1, y1), cr, ch = crops[ci]
cd = cr.copy()
nw = [(h[2][0, 0] * W, h[2][0, 1] * H) for h in new]
for h in ch:
    L = h[2]; wx, wy = (L[0, 0] * (x1 - x0) + x0), (L[0, 1] * (y1 - y0) + y0)
    col = (60, 230, 90) if any(np.hypot(wx - a_, wy - b_) < 3 for a_, b_ in nw) else (255, 210, 0)
    for a_, b_ in CON: cv2.line(cd, (int(L[a_, 0] * SIZE), int(L[a_, 1] * SIZE)), (int(L[b_, 0] * SIZE), int(L[b_, 1] * SIZE)), col, 2, cv2.LINE_AA)
show(ax[3], cd, f'(d) {SIZE}-px crop, Hands re-run')
for sp in ax[3].spines.values(): sp.set_edgecolor('#ff3b3b'); sp.set_linewidth(1.2)
f.add_artist(ConnectionPatch((x1, y0), (0, 0), 'data', 'axes fraction', axesA=ax[2], axesB=ax[3], color='#ff3b3b', lw=0.8))
f.add_artist(ConnectionPatch((x1, y1), (0, 1), 'data', 'axes fraction', axesA=ax[2], axesB=ax[3], color='#ff3b3b', lw=0.8))
show(ax[4], draw(draw(im, first, (255, 210, 0)), new, (60, 230, 90)), f'(e) Final: {len(hands)} hands')
# (f) normalised landmarks
row = c[c.file == q.file].iloc[:1]
Pn = []
for h in sorted(hands, key=lambda h: h[2][0, 0]):
    L = h[2][:, :2] * [W, H]; rel = L - L[0]; Pn.append(rel / np.linalg.norm(rel[9]))
a = ax[5]
for P_, col, off in zip(Pn, ['#c99700', '#2e9d4f'], [-1.6, 1.6]):
    for a_, b_ in CON: a.plot([P_[a_, 0] + off, P_[b_, 0] + off], [P_[a_, 1], P_[b_, 1]], color=col, lw=1)
    a.scatter(P_[:, 0] + off, P_[:, 1], s=5, color=col, zorder=3)
    a.scatter([off], [0], s=18, color='#d62728', zorder=4)
a.set_aspect('equal'); a.invert_yaxis(); a.set_xticks([]); a.set_yticks([]); a.set_title('(f) Wrist origin, palm = 1', fontsize=7.5, loc='left', pad=2)
for sp in a.spines.values(): sp.set_edgecolor('#5c5c5c'); sp.set_linewidth(0.6)
X = features.build(row, 'both')[0]
a = ax[6]; seg = [(0, 63, 'coords L'), (63, 126, 'coords R'), (126, 361, 'geometry L'), (361, 596, 'geometry R'), (596, 605, '2-hand')]
a.imshow(np.tanh(X / 3)[None, :].repeat(60, 0), aspect='auto', cmap='RdBu_r', vmin=-1, vmax=1)
for s0, s1, nm in seg:
    a.axvline(s0 - 0.5, color='k', lw=0.6); a.text((s0 + s1) / 2, 64, nm, rotation=90, fontsize=5.5, ha='center', va='top')
a.set_xticks([]); a.set_yticks([]); a.set_title(f'(g) Feature vector ({len(X)})', fontsize=7.5, loc='left', pad=2)
a = ax[7]; a.axis('off'); a.set_title('(h) RBF-SVM', fontsize=7.5, loc='left', pad=2)
a.text(0.5, 0.62, 'Predicted sign', ha='center', fontsize=7.5, transform=a.transAxes)
a.text(0.5, 0.42, str(q.pred), ha='center', fontsize=13, weight='bold', color='#1f4e8c', transform=a.transAxes)
a.text(0.5, 0.25, f'(true: {q.y})', ha='center', fontsize=7, color='#555', transform=a.transAxes)
f.savefig(os.path.join(FIG, 'fig_stages.png'), dpi=300, bbox_inches='tight')
json.dump(dict(file=q.file, faces_blurred=nf, first=len(first), final=len(hands), crops=len(crops), y=q.y, pred=q.pred), open(os.path.join(FIG, 'fig_stages_log.json'), 'w'))
print(q.file, nf, len(first), len(hands), q.y, q.pred)
