"""P2: leave-one-signer-out CV with the fixed pipeline (combined features + SVM-RBF), chosen by mean validation
accuracy over the three sets in 02_train_eval.py. C per set = value chosen on validation there.
Each fold: train on all other students (detected images), test on the held-out student (no-hand images count wrong).
Resumable: rows appended to p2/outputs/results_loso.csv.
Usage: python 04_loso.py [--sets plain_chars cb_words cb_chars] [--budget 150]
"""
import os, sys, time, json, argparse
import numpy as np, pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features as F
OUT = os.path.expanduser('~/mnt/CLAUDE/p2/outputs'); RES = os.path.join(OUT, 'results_loso.csv')

ap = argparse.ArgumentParser(); ap.add_argument('--sets', nargs='+', default=['plain_chars', 'cb_words']); ap.add_argument('--budget', type=float, default=150); ap.add_argument('--src', default=None); ap.add_argument('--res', default=None)
a = ap.parse_args()
if a.res: RES = a.res
df = pd.read_parquet(a.src or os.path.join(OUT, 'landmarks.parquet')); off = pd.read_csv(os.path.join(OUT, 'results_official.csv'))
done = set() if not (os.path.exists(RES) and os.path.getsize(RES)) else set(map(tuple, pd.read_csv(RES)[['set', 'student']].values.tolist()))
t0 = time.time()
for s in a.sets:
    C = json.loads(off[(off.set == s) & (off.feat == 'both') & (off.model == 'svm')].params.iloc[0])['C']
    d = df[df.set_name == s].reset_index(drop=True); X = F.build(d, 'both')
    labels = sorted(d['class'].astype(str).unique()); y = d['class'].astype(str).map({c: i for i, c in enumerate(labels)}).values
    det = (d.n_hands > 0).values
    for st in sorted(d.student.unique()):
        if (s, st) in done: continue
        if time.time() - t0 > a.budget: print('budget reached; rerun'); sys.exit()
        te = (d.student == st).values; tr = ~te & det
        m = make_pipeline(StandardScaler(), SVC(C=C, gamma='scale')).fit(X[tr], y[tr])
        p = np.full(te.sum(), -1); dm = det[te]; p[dm] = m.predict(X[te][dm]); yt = y[te]
        row = dict(set=s, student=st, C=C, n_test=int(te.sum()), det_rate=round(dm.mean(), 4), acc_all=round(accuracy_score(yt, p), 4),
                   f1_all=round(f1_score(yt, p, labels=list(range(len(labels))), average='macro', zero_division=0), 4),
                   acc_det=round(accuracy_score(yt[dm], p[dm]), 4), n_classes_present=int(len(np.unique(yt))))
        pd.DataFrame([row]).to_csv(RES, mode='a', header=not (os.path.exists(RES) and os.path.getsize(RES)), index=False)
        print(row, flush=True)
print('done')
