"""Figure: the 21 MediaPipe hand landmarks and the three feature types (normalised coordinates, joint angle,
pairwise distance, palm normal), drawn on a real detected open hand (NITJ test split, plain chars class 5 or W)."""
import os, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
E = os.path.expanduser; FIG = E('~/mnt/CLAUDE/p2/paper/figures')
fin = pd.read_parquet(E('~/alt/pose+thr01_nitj/landmarks.parquet'))
c = fin[(fin.split == 'test') & (fin.set_name == 'plain_chars') & (fin['class'].astype(str) == '5') & (fin.n_hands >= 1)]
if c.empty: c = fin[(fin.split == 'test') & (fin['class'].astype(str) == '5') & (fin.n_hands >= 1)]
def spread(q):
    P = np.c_[[q[f'h0_x{j}'] * q.img_w for j in range(21)], [q[f'h0_y{j}'] * q.img_h for j in range(21)]]
    return np.linalg.norm(P[4] - P[20]) / np.linalg.norm(P[9] - P[0])
c = c.assign(s=c.apply(spread, axis=1)).sort_values('s'); q = c.iloc[int(len(c) * 0.8)]
P = np.c_[[q[f'h0_x{j}'] * q.img_w for j in range(21)], [q[f'h0_y{j}'] * q.img_h for j in range(21)]]
P = (P - P[0]) / np.linalg.norm(P[9] - P[0])
t = np.arctan2(P[9, 1], P[9, 0]) - np.arctan2(-1, 0); Rm = np.array([[np.cos(-t), -np.sin(-t)], [np.sin(-t), np.cos(-t)]]); P = P @ Rm.T   # middle finger up
if P[4, 0] > P[20, 0]: P[:, 0] *= -1                    # thumb on the left for a consistent drawing
CON = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]
FC = ['#8c564b', '#1f77b4', '#2ca02c', '#d62728', '#9467bd']; fing = {j: (j - 1) // 4 for j in range(1, 21)}
f, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 3.3))
for a, ttl in ((a1, '(a) 21 hand landmarks'), (a2, '(b) Features from the landmarks')):
    for i, j in CON: a.plot(P[[i, j], 0], P[[i, j], 1], color=FC[fing[j]] if j else '#666', lw=1.6 if a is a1 else 1.0, alpha=1 if a is a1 else 0.45, zorder=1)
    a.scatter(P[:, 0], P[:, 1], s=26 if a is a1 else 10, c=['#333'] + [FC[fing[j]] for j in range(1, 21)], zorder=3, edgecolors='white', linewidths=0.5)
    a.set_aspect('equal'); a.invert_yaxis(); a.axis('off'); a.set_title(ttl, fontsize=8, loc='left', pad=14)
for j in range(21):
    d = P[j] - P[0] if j else np.array([0, 1.0]); d = d / (np.linalg.norm(d) + 1e-9)
    a1.text(P[j, 0] + 0.11 * d[0] + 0.04, P[j, 1] + 0.11 * d[1], str(j), fontsize=6.5, ha='center', va='center')
for nm, j in zip(['thumb', 'index', 'middle', 'ring', 'little'], [4, 8, 12, 16, 20]):
    a1.text(P[j, 0], P[j, 1] - 0.22, nm, fontsize=6.5, ha='center', color=FC[fing[j]], weight='bold')
a1.text(P[0, 0], P[0, 1] + 0.3, 'wrist', fontsize=6.5, ha='center')
# (b) annotations: palm-length unit, a joint angle, a distance, palm direction and normal
a2.annotate('', P[9], P[0], arrowprops=dict(arrowstyle='<->', color='k', lw=1.1))
a2.text(*(P[0] + P[9]) / 2 + [0.06, 0.12], 'palm length\n= 1 (scale)', fontsize=6.5, va='center')
def ang(j): u = P[j - 1] - P[j]; v = P[j + 1] - P[j]; return np.degrees(np.arccos(np.dot(u, v) / np.linalg.norm(u) / np.linalg.norm(v)))
j = min([2, 3, 6, 7, 10, 14, 18], key=ang); u = P[j - 1] - P[j]; v = P[j + 1] - P[j]; a0 = np.degrees(np.arctan2(u[1], u[0])); a1_ = np.degrees(np.arctan2(v[1], v[0]))
dl = ((a1_ - a0 + 180) % 360) - 180; lo, hi = min(a0, a0 + dl), max(a0, a0 + dl)
from matplotlib.patches import Arc
a2.add_patch(Arc(P[j], 0.32, 0.32, theta1=lo, theta2=hi, color='#d62728', lw=1.4))
a2.text(P[j, 0] - 0.2, P[j, 1], r'joint angle $\theta$', fontsize=6.5, color='#d62728', ha='right', va='center')
a2.plot(P[[4, 20], 0], P[[4, 20], 1], ls='--', color='#1f77b4', lw=1.1)
m = (P[4] + P[20]) / 2; a2.text(m[0], m[1] - 0.12, 'pairwise distance $d_{4,20}$', fontsize=6.5, color='#1f77b4', ha='center')
a2.scatter([0], [0], s=40, color='#d62728', zorder=4); a2.text(0.08, 0.1, 'origin', fontsize=6.5, color='#d62728')
a2.text(1.02, 0.30, 'Per hand (298):\n• 63 normalised x, y, z\n• 19 joint and spread angles\n• 210 pairwise distances\n• 6 palm direction, normal\nTwo-hand block (9):\n• offset, size ratio,\n  fingertip distances',
         transform=a2.transAxes, fontsize=6.5, va='center', ha='left', bbox=dict(fc='#f5f7fb', ec='#c9d3e3', lw=0.6, pad=4))
f.tight_layout(pad=0.3, w_pad=0.5); f.savefig(os.path.join(FIG, 'fig_landmarks.png'), dpi=300, bbox_inches='tight')
for e in ('pdf',): f.savefig(os.path.join(FIG, f'fig_landmarks.{e}'), bbox_inches='tight')
print(q.set_name, q.file)
