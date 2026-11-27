"""Choose the hand-recovery method on VALIDATION students only (same rule as the classifier choice in 02):
for each method and NITJ set, train the SVM (combined features, C in {3, 30}) on training students' detected images
and score all validation images (no hand = error); report the best C. Selection = highest mean over the 3 sets.
Resumable; rows -> p2/outputs/val_select_methods.csv"""
import os, sys, time, numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features as F
E = os.path.expanduser
SRC = {'first_pass': '~/mnt/CLAUDE/p2/outputs/landmarks.parquet', 'pose': '~/retry_nitj/landmarks_retry.parquet',
       'thr01': '~/alt/thr01_nitj/landmarks.parquet', 'up2': '~/alt/up2_nitj/landmarks.parquet', 'tile': '~/alt/tile_nitj/landmarks.parquet',
       'pose+thr01': '~/alt/pose+thr01_nitj/landmarks.parquet'}
RES = E('~/mnt/CLAUDE/p2/outputs/val_select_methods.csv')
done = set() if not os.path.exists(RES) else set(zip(*[pd.read_csv(RES)[c] for c in ('method', 'set')]))
t0 = time.time()
for m, p in SRC.items():
    if all((m, s) in done for s in ('cb_words', 'plain_chars', 'cb_chars')): continue
    df = pd.read_parquet(E(p))
    for s in ('cb_words', 'plain_chars', 'cb_chars'):
        if (m, s) in done: continue
        if time.time() - t0 > float(sys.argv[1] if len(sys.argv) > 1 else 140): print('budget'); sys.exit()
        d = df[df.set_name == s].reset_index(drop=True); X = F.build(d, 'both'); y = d['class'].astype(str).values
        det = (d.n_hands > 0).values; tr = (d.split == 'train').values & det; va = (d.split == 'validate').values
        best = 0
        for C in (3, 30):
            mdl = make_pipeline(StandardScaler(), SVC(C=C, gamma='scale')).fit(X[tr], y[tr])
            pred = np.full(va.sum(), '__NONE__', dtype=object); vd = det[va]; pred[vd] = mdl.predict(X[va][vd])
            best = max(best, float((pred == y[va]).mean()))
        row = dict(method=m, set=s, val_acc_all=round(best, 4), val_det=round(float(det[va].mean()), 4))
        pd.DataFrame([row]).to_csv(RES, mode='a', header=not os.path.exists(RES), index=False); print(row, flush=True)
