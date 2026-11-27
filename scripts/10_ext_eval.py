"""P2 external validation, step 2: the fixed P2 pipeline (combined landmark features + RBF SVM) and the small
MLP on the published dataset (Singh et al. 2022), with an age-group split: the three groups are different people,
so holding one group out tests on unseen signers. Folds: test kids (train teenagers+adults; main), test
teenagers (train kids+adults), test adults (train kids+teenagers).
C / alpha chosen on an inner validation group (one of the two training groups), then refit on both.
Training images: detected only, capped at 200 per class per group (seed 0) to fit the 3.9 GB VM; test = ALL images
of the held-out group, no-hand = error. Usage: python 10_ext_eval.py --fold kids|teenagers|adults [--feat both]
Appends to p2/outputs/ext/ext_results.csv and writes per-image predictions to ~/ext/preds_<fold>_<model>.parquet."""
import os, sys, json, time, argparse
import numpy as np, pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features as F
WORK = os.path.expanduser('~/ext'); OUTS = os.path.expanduser('~/mnt/CLAUDE/p2/outputs/ext'); RES = os.path.join(OUTS, 'ext_results.csv')
TRAINVAL = {'kids': ('teenagers', 'adults'), 'teenagers': ('kids', 'adults'), 'adults': ('teenagers', 'kids')}  # (train, inner-val)
CAP = 200


def sample(d, groups, seed=0):
    s = d[d.age.isin(groups) & (d.n_hands > 0)]
    return s.groupby(['age', 'class'], group_keys=False).apply(lambda g: g.sample(min(len(g), CAP), random_state=seed))


def make(model, p):
    if model == 'svm':
        return make_pipeline(StandardScaler(), SVC(C=p, gamma='scale'))
    return make_pipeline(StandardScaler(), MLPClassifier((256, 128), alpha=p, early_stopping=True, max_iter=100, n_iter_no_change=8, random_state=0))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--fold', required=True); ap.add_argument('--feat', default='both')
    ap.add_argument('--models', nargs='+', default=['svm', 'mlp']); ap.add_argument('--src', default=os.path.join(WORK, 'ext_landmarks.parquet'))
    ap.add_argument('--tag', default='base'); a = ap.parse_args()
    d = pd.read_parquet(a.src); d['class'] = d['class'].astype(str)
    labels = sorted(d['class'].unique()); idx = {c: i for i, c in enumerate(labels)}
    tr_g, va_g = TRAINVAL[a.fold]
    tr, va, trva = sample(d, [tr_g]), sample(d, [va_g]), sample(d, [tr_g, va_g])
    te = d[d.age == a.fold].reset_index(drop=True)
    X = {k: F.build(v, a.feat) for k, v in [('tr', tr), ('va', va), ('trva', trva), ('te', te)]}
    y = {k: v['class'].map(idx).values for k, v in [('tr', tr), ('va', va), ('trva', trva), ('te', te)]}
    det = (te.n_hands > 0).values
    for model in a.models:
        t0 = time.time(); grid = (3, 30) if model == 'svm' else (1e-4, 1e-2)
        best = max(grid, key=lambda p: accuracy_score(y['va'], make(model, p).fit(X['tr'], y['tr']).predict(X['va'])))
        m = make(model, best).fit(X['trva'], y['trva'])
        pred = np.full(len(te), -1); pred[det] = m.predict(X['te'][det]); yt = y['te']
        L = np.array(labels + ['__NONE__'], dtype=object)
        pd.DataFrame(dict(file=te.file, y=L[yt], pred=L[pred], n_hands=te.n_hands, sleeve=te.sleeve)).to_parquet(os.path.join(WORK, f'preds_{a.tag}_{a.fold}_{model}.parquet'), index=False)
        by = {f'acc_{k}hand': round(float((pred[te.n_hands.values == k] == yt[te.n_hands.values == k]).mean()), 4) for k in (1, 2)}
        row = dict(tag=a.tag, fold=a.fold, train=f'{tr_g}+{va_g}', feat=a.feat, model=model, param=best, n_train=len(trva), n_test=len(te),
                   det_rate=round(det.mean(), 4), two_rate=round(float((te.n_hands == 2).mean()), 4),
                   acc_all=round(accuracy_score(yt, pred), 4), f1_all=round(f1_score(yt, pred, labels=list(range(len(labels))), average='macro', zero_division=0), 4),
                   acc_det=round(accuracy_score(yt[det], pred[det]), 4), **by, secs=round(time.time() - t0, 1))
        os.makedirs(OUTS, exist_ok=True)
        pd.DataFrame([row]).to_csv(RES, mode='a', header=not (os.path.exists(RES) and os.path.getsize(RES)), index=False); print(row, flush=True)


if __name__ == '__main__':
    main()
