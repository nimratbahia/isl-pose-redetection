"""P2 Step 2: landmark classifiers on the official signer-independent split.
Protocol: classifiers are trained only on images with >=1 detected hand. Hyper-parameters are chosen on the
validation students (detected images); the chosen setting is refit on train+validation and scored once on test.
Test images with no detected hand count as wrong in the main ('all') metrics; 'det' metrics use detected-only.
Burst vote: majority of per-frame predictions within each test burst (no-hand frames abstain).
Resumable: each (set, feature, model) row is appended to p2/outputs/results_official.csv; done rows are skipped.
Usage: python 02_train_eval.py [--budget 160]
"""
import os, sys, time, json, pickle, argparse, itertools
import numpy as np, pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
import lightgbm as lgb
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features as F

OUT = os.path.expanduser('~/mnt/CLAUDE/p2/outputs')
PRED = os.path.join(OUT, 'preds'); MODELS = os.path.expanduser('~/p2_models')
RES = os.path.join(OUT, 'results_official.csv')
SETS = ['plain_chars', 'cb_words', 'cb_chars']; FEATS = ['coords', 'eng', 'both']; MODS = ['svm', 'rf', 'lgbm', 'mlp']
EST = {'svm': 25, 'rf': 40, 'lgbm': 60, 'mlp': 15}           # rough seconds; cb_chars x2.5
SEED = 0


def grid(model):
    if model == 'svm':
        return [dict(C=c) for c in (3, 30)]
    if model == 'rf':
        return [dict(min_samples_leaf=1)]
    if model == 'lgbm':
        return [dict()]
    if model == 'mlp':
        return [dict(alpha=a) for a in (1e-4, 1e-2)]


def make(model, p, n_iter=None):
    if model == 'svm':
        return make_pipeline(StandardScaler(), SVC(C=p['C'], gamma='scale', random_state=SEED))
    if model == 'rf':
        return RandomForestClassifier(n_estimators=300, min_samples_leaf=p['min_samples_leaf'], n_jobs=4, random_state=SEED)
    if model == 'lgbm':
        return lgb.LGBMClassifier(n_estimators=n_iter or 250, learning_rate=0.1, num_leaves=15, colsample_bytree=0.5,
                                  subsample=0.8, subsample_freq=1, n_jobs=4, random_state=SEED, verbose=-1)
    if model == 'mlp':
        return make_pipeline(StandardScaler(), MLPClassifier((256, 128), alpha=p['alpha'], early_stopping=True,
                                                             max_iter=100, n_iter_no_change=8, random_state=SEED))


def run(df, set_name, feat, model):
    d = df[df.set_name == set_name].reset_index(drop=True)
    X = F.build(d, feat); labels = sorted(d['class'].astype(str).unique())
    y = d['class'].astype(str).map({c: i for i, c in enumerate(labels)}).values; det = (d.n_hands > 0).values
    tr = (d.split == 'train').values & det; va = (d.split == 'validate').values & det; te = (d.split == 'test').values
    t0 = time.time(); best, best_acc, n_iter = None, -1, None
    for p in grid(model):
        m = make(model, p)
        if model == 'lgbm':
            m.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], callbacks=[lgb.early_stopping(20, verbose=False)])
            n_iter = max(int(m.best_iteration_ or 250), 10)
        else:
            m.fit(X[tr], y[tr])
        acc = accuracy_score(y[va], m.predict(X[va]))
        if acc > best_acc:
            best, best_acc = p, acc
    trva = tr | va
    t1 = time.time(); m = make(model, best, n_iter).fit(X[trva], y[trva]); fit_s = time.time() - t1
    pred = np.full(len(d), -1, dtype=int)
    pred[te & det] = m.predict(X[te & det])
    yt, pt = y[te], pred[te]; dm = det[te]
    L = np.array(labels + ['__NONE__'], dtype=object)
    tdf = pd.DataFrame(dict(file=d.file[te], burst_id=d.burst_id[te], student=d.student[te], y=L[yt], pred=L[pt], det=dm))
    os.makedirs(PRED, exist_ok=True); tdf.to_parquet(os.path.join(PRED, f'{set_name}_{feat}_{model}.parquet'), index=False)
    def vote(g):
        v = g.pred[g.pred != '__NONE__']
        return (v.mode().iloc[0] if len(v) else '__NONE__') == g.y.iloc[0]
    burst = tdf.groupby('burst_id').apply(vote, include_groups=False)
    os.makedirs(MODELS, exist_ok=True); pickle.dump(m, open(os.path.join(MODELS, f'{set_name}_{feat}_{model}.pkl'), 'wb'))
    return dict(set=set_name, feat=feat, model=model, n_features=X.shape[1], params=json.dumps(best | ({'n_iter': n_iter} if n_iter else {})),
                val_acc_det=round(best_acc, 4), n_train=int(trva.sum()), n_test=int(te.sum()), test_det_rate=round(dm.mean(), 4),
                acc_all=round(accuracy_score(yt, pt), 4), f1_all=round(f1_score(yt, pt, labels=list(range(len(labels))), average='macro', zero_division=0), 4),
                acc_det=round(accuracy_score(yt[dm], pt[dm]), 4), f1_det=round(f1_score(yt[dm], pt[dm], labels=list(range(len(labels))), average='macro', zero_division=0), 4),
                burst_acc=round(burst.mean(), 4), n_bursts=len(burst), refit_s=round(fit_s, 1), total_s=round(time.time() - t0, 1))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--budget', type=float, default=160); a = ap.parse_args()
    df = pd.read_parquet(os.path.join(OUT, 'landmarks.parquet'))
    done = set()
    if os.path.exists(RES):
        r = pd.read_csv(RES); done = set(zip(r.set, r.feat, r.model))
    todo = [c for c in itertools.product(SETS, FEATS, MODS) if c not in done]
    todo.sort(key=lambda c: -EST[c[2]] * (2.5 if c[0] == 'cb_chars' else 1))
    t0 = time.time(); ran = 0
    for c in todo:
        est = EST[c[2]] * (2.5 if c[0] == 'cb_chars' else 1)
        if time.time() - t0 + est > a.budget and ran:
            continue
        row = run(df, *c); ran += 1
        pd.DataFrame([row]).to_csv(RES, mode='a', header=not os.path.exists(RES), index=False)
        print(f"{c}: acc_all={row['acc_all']} f1_all={row['f1_all']} acc_det={row['acc_det']} burst={row['burst_acc']} ({row['total_s']}s)", flush=True)
    left = len(todo) - ran
    print(f'remaining {left}')


if __name__ == '__main__':
    main()
