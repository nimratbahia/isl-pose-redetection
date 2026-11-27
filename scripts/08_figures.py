"""P2 paper figures (300 dpi PNG) -> p2/paper/figures/. Palette: validated categorical slots (colour-blind safe),
hatching + direct labels so figures read in greyscale print."""
import os, numpy as np, pandas as pd, cv2, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
OUT = os.path.expanduser('~/mnt/CLAUDE/p2/outputs'); FIG = os.path.expanduser('~/mnt/CLAUDE/p2/paper/figures')
DATA = os.path.expanduser('~/mnt/CLAUDE/Dataset')
FOLDER = {'plain_chars': 'NITJ-ISLW-PLAIN_BG_HS_BALANCED', 'cb_words': 'NITJ-ISLW-CB_24words_HS_BALANCED', 'cb_chars': 'NITJ-ISLC-CB_HS_BALANCED'}
SETN = {'plain_chars': 'Characters, plain bg', 'cb_words': 'Words, complex bg', 'cb_chars': 'Characters, complex bg'}
SETS = ['plain_chars', 'cb_words', 'cb_chars']
C = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac']; INK, INK2, GRID = '#1f1f1f', '#5c5c5c', '#e6e6e6'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID,
                     'axes.axisbelow': True, 'grid.linewidth': 0.6, 'legend.frameon': False})
off = pd.read_csv(os.path.join(OUT, 'results_official.csv')); hog = pd.read_csv(os.path.join(OUT, 'results_hog.csv'))
save = lambda f, n: (f.savefig(os.path.join(FIG, n), dpi=300, bbox_inches='tight'), plt.close(f))

# Fig: accuracy per set, HOG baseline vs four landmark classifiers (combined features)
models = [('hog', 'HOG + linear SVM'), ('svm', 'Landmarks + SVM'), ('rf', 'Landmarks + RF'), ('lgbm', 'Landmarks + LightGBM'), ('mlp', 'Landmarks + MLP')]
hatch = ['////', '', '..', 'xx', '\\\\']
f, ax = plt.subplots(figsize=(7, 3.2)); w = 0.16; x = np.arange(3)
for i, (m, lab) in enumerate(models):
    v = [hog[hog.set == s].acc_all.iloc[0] if m == 'hog' else off[(off.set == s) & (off.feat == 'both') & (off.model == m)].acc_all.iloc[0] for s in SETS]
    b = ax.bar(x + (i - 2) * w, np.array(v) * 100, w - 0.02, color=C[i], hatch=hatch[i], edgecolor='white', linewidth=0, label=lab)
    for xi, vi in zip(x + (i - 2) * w, v): ax.text(xi, vi * 100 + 1, f'{vi*100:.0f}', ha='center', fontsize=7, color=INK)
ax.set_xticks(x, [SETN[s] for s in SETS]); ax.set_ylabel('Test accuracy (%)'); ax.set_ylim(0, 100); ax.grid(axis='x', visible=False)
ax.legend(ncol=3, fontsize=7.5, loc='upper left', bbox_to_anchor=(0, 1.18)); save(f, 'fig_accuracy_by_model.png')

# Fig: LOSO per-signer accuracy vs landmark detection rate
lo = pd.read_csv(os.path.join(OUT, 'results_loso.csv'))
f, ax = plt.subplots(figsize=(4.2, 3.2))
for i, (s, mk) in enumerate([('plain_chars', 'o'), ('cb_words', 's')]):
    d = lo[lo.set == s]; ax.scatter(d.det_rate * 100, d.acc_all * 100, s=40, marker=mk, color=C[i], edgecolor='white', linewidth=1, label=SETN[s], zorder=3)
    for _, r in d.iterrows(): ax.annotate(f'S{r.student}', (r.det_rate * 100, r.acc_all * 100), xytext=(4, 2), textcoords='offset points', fontsize=6.5, color=INK2)
ax.set_xlabel('Hand detected in held-out signer images (%)'); ax.set_ylabel('Held-out signer accuracy (%)'); ax.legend(fontsize=7.5, loc='lower right')
save(f, 'fig_loso_detection_vs_accuracy.png')

# Fig: normalised confusion matrices (SVM, combined features), one per set
for s in SETS:
    p = pd.read_parquet(os.path.join(OUT, 'preds', f'{s}_both_svm.parquet')); labs = sorted(p.y.unique())
    cm = confusion_matrix(p.y, p.pred, labels=labs + ['__NONE__'])[:len(labs)]; cm = cm / cm.sum(1, keepdims=True)
    n = len(labs) + 1; f, ax = plt.subplots(figsize=(0.17 * n + 1.2, 0.17 * n + 0.6))
    im = ax.imshow(cm, cmap=matplotlib.colors.LinearSegmentedColormap.from_list('b', ['#ffffff', '#cce3fd', '#338ced', '#0e3d7e']), vmin=0, vmax=1)
    ax.set_xticks(range(n), labs + ['no hand'], rotation=90, fontsize=6); ax.set_yticks(range(len(labs)), labs, fontsize=6); ax.grid(False)
    ax.set_xlabel('Predicted'); ax.set_ylabel('True'); plt.colorbar(im, ax=ax, fraction=0.03, pad=0.02).ax.tick_params(labelsize=6)
    save(f, f'fig_confusion_{s}.png')

# Fig: landmark detection rate per class (small multiples)
cls = pd.read_csv(os.path.join(OUT, 'failure', 'detection_by_class.csv'), dtype={'class': str})
f, axs = plt.subplots(3, 1, figsize=(7, 6.2))
for ax, s in zip(axs, SETS):
    d = cls[cls.set_name == s].sort_values('det_rate')
    ax.bar(d['class'], d.det_rate * 100, 0.7, color=C[0], label='>=1 hand')
    ax.bar(d['class'], d.two_hand_rate * 100, 0.35, color=C[1], hatch='////', edgecolor='white', linewidth=0, label='2 hands')
    ax.set_ylim(0, 105); ax.set_title(SETN[s], fontsize=8.5, loc='left', color=INK); ax.tick_params(axis='x', labelsize=6, rotation=90); ax.grid(axis='x', visible=False)
    ax.set_ylabel('% images', fontsize=8)
axs[0].legend(ncol=2, fontsize=7, loc='lower right', bbox_to_anchor=(1, 1.02)); f.tight_layout(); save(f, 'fig_detection_by_class.png')

# Fig: accuracy vs classifier size (deployment trade-off), CB characters
bc = pd.read_csv(os.path.join(OUT, 'bench_classifiers.csv'))
f, axs = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True)
for ax, s in zip(axs, SETS):
    for i, (m, lab) in enumerate(models):
        key = 'hog+linsvm (full pipeline)' if m == 'hog' else m
        kb = bc[(bc.set == s) & (bc.model == key)].size_kb.iloc[0]
        acc = hog[hog.set == s].acc_all.iloc[0] if m == 'hog' else off[(off.set == s) & (off.feat == 'both') & (off.model == m)].acc_all.iloc[0]
        ax.scatter(kb / 1024, acc * 100, s=45, color=C[i], marker='osD^v'[i], edgecolor='white', linewidth=1, zorder=3, label=lab)
    ax.set_xscale('log'); ax.set_title(SETN[s], fontsize=8, loc='left'); ax.set_xlabel('Classifier size (MB, log)')
axs[0].set_ylabel('Test accuracy (%)'); axs[0].legend(fontsize=6.5, loc='lower left', bbox_to_anchor=(0, 1.12), ncol=5, columnspacing=0.8)
save(f, 'fig_accuracy_vs_size.png')

# Fig: example images with MediaPipe landmarks: one detected and one missed per set (test split)
lm = pd.read_parquet(os.path.join(OUT, 'landmarks.parquet'))
CONN = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),(5,9),(9,10),(10,11),(11,12),(9,13),(13,14),(14,15),(15,16),(13,17),(17,18),(18,19),(19,20),(0,17)]
f, axs = plt.subplots(2, 3, figsize=(7, 5))
for j, s in enumerate(SETS):
    t = lm[(lm.set_name == s) & (lm.split == 'test')]
    for i, row in enumerate([t[t.n_hands == 2].sample(1, random_state=3).iloc[0], t[t.n_hands == 0].sample(1, random_state=3).iloc[0]]):
        im = cv2.cvtColor(cv2.imread(os.path.join(DATA, FOLDER[s], row.file)), cv2.COLOR_BGR2RGB); H, W = im.shape[:2]
        for k in range(int(row.n_hands)):
            pts = [(int(row[f'h{k}_x{q}'] * W), int(row[f'h{k}_y{q}'] * H)) for q in range(21)]
            for a, b in CONN: cv2.line(im, pts[a], pts[b], (37, 125, 224), 2)
            for pt in pts: cv2.circle(im, pt, 3, (244, 114, 48), -1)
        ax = axs[i, j]; ax.imshow(im); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        ax.set_title(f"{SETN[s]}\nclass {row['class']}: {'2 hands detected' if row.n_hands else 'no hand detected'}", fontsize=7)
f.tight_layout(); save(f, 'fig_examples_landmarks.png')
print(sorted(os.listdir(FIG)))
