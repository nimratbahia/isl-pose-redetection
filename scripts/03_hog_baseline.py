"""P2 baseline: HOG + linear SVM on the whole image (128x128 grayscale), official signer-independent split.
HOG (OpenCV): window 128, block 16, stride 8, cell 8, 9 bins -> 8,100 dims. Linear SVM trained by SGD (hinge);
alpha chosen on validation, refit on train+val.
Step 'extract' is resumable (500-image chunks cached as float16 in ~/hog_cache, outside CLAUDE/).
Usage: python 03_hog_baseline.py extract [--max-seconds 150] | train --set <name>
"""
import os, sys, time, json, argparse, pickle
import numpy as np, pandas as pd, cv2
OUT = os.path.expanduser('~/mnt/CLAUDE/p2/outputs'); DATA = os.path.expanduser('~/mnt/CLAUDE/Dataset')
CACHE = os.path.expanduser('~/hog_cache'); CHUNK = 500
FOLDER = {'plain_chars': 'NITJ-ISLW-PLAIN_BG_HS_BALANCED', 'cb_words': 'NITJ-ISLW-CB_24words_HS_BALANCED', 'cb_chars': 'NITJ-ISLC-CB_HS_BALANCED'}
HOG = dict(win=(128, 128), block=(16, 16), stride=(8, 8), cell=(8, 8), bins=9)


def hog():
    return cv2.HOGDescriptor(HOG['win'], HOG['block'], HOG['stride'], HOG['cell'], HOG['bins'])


def feat_one(h, path):
    im = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    return h.compute(cv2.resize(im, HOG['win'], interpolation=cv2.INTER_AREA)).ravel()


def _chunk(args):
    cid, paths = args
    h = hog(); X = np.stack([feat_one(h, p) for p in paths]).astype(np.float16)
    tmp = os.path.join(CACHE, f'.tmp_{cid:04d}.npy'); np.save(tmp, X); os.replace(tmp, os.path.join(CACHE, f'chunk_{cid:04d}.npy'))
    return cid


def meta():
    m = pd.read_parquet(os.path.join(OUT, 'landmarks.parquet'), columns=['set_name', 'file', 'class', 'student', 'split', 'burst_id'])
    m['path'] = [os.path.join(DATA, FOLDER[s], f) for s, f in zip(m.set_name, m.file)]
    return m


def extract(maxs):
    os.makedirs(CACHE, exist_ok=True); m = meta(); n = (len(m) + CHUNK - 1) // CHUNK
    todo = [c for c in range(n) if not os.path.exists(os.path.join(CACHE, f'chunk_{c:04d}.npy'))]
    from multiprocessing import Pool
    t0 = time.time(); pool = Pool(3)
    try:
        for c in pool.imap_unordered(_chunk, [(c, m.path[c*CHUNK:(c+1)*CHUNK].tolist()) for c in todo]):
            if time.time() - t0 > maxs: break
    finally:
        pool.terminate(); pool.join()
    done = sum(os.path.exists(os.path.join(CACHE, f'chunk_{c:04d}.npy')) for c in range(n))
    print(f'hog chunks {done}/{n}')


def train(set_name):
    """Linear SVM = SGDClassifier(hinge loss, one-vs-rest, 3 threads). liblinear's LinearSVC needs >3.9 GB RAM on the
    19k x 8,100 CB-character matrix, so the SGD solver is used for all three sets. alpha chosen on validation."""
    from sklearn.linear_model import SGDClassifier
    from sklearn.metrics import accuracy_score, f1_score
    m = meta(); idx = np.where((m.set_name == set_name).values)[0]; d = m.iloc[idx].reset_index(drop=True)
    cs = range(idx[0] // CHUNK, idx[-1] // CHUNK + 1)
    X = np.concatenate([np.load(os.path.join(CACHE, f'chunk_{c:04d}.npy')) for c in cs])[idx - cs[0] * CHUNK].astype(np.float64)
    labels = sorted(d['class'].astype(str).unique()); y = d['class'].astype(str).map({c: i for i, c in enumerate(labels)}).values
    tr, va, te = [(d.split == s).values for s in ('train', 'validate', 'test')]
    mk = lambda a: SGDClassifier(loss='hinge', alpha=a, max_iter=30, tol=1e-3, n_jobs=3, random_state=0)
    t0 = time.time(); best, bacc = None, -1
    for a in (1e-4, 1e-3):
        acc = accuracy_score(y[va], mk(a).fit(X[tr], y[tr]).predict(X[va]))
        if acc > bacc: best, bacc = a, acc
    t1 = time.time(); clf = mk(best).fit(X[tr | va], y[tr | va]); fit_s = time.time() - t1
    p = clf.predict(X[te]); L = np.array(labels, dtype=object)
    tdf = pd.DataFrame(dict(file=d.file[te], burst_id=d.burst_id[te], student=d.student[te], y=L[y[te]], pred=L[p]))
    os.makedirs(os.path.join(OUT, 'preds'), exist_ok=True); tdf.to_parquet(os.path.join(OUT, 'preds', f'{set_name}_hog_linsvm.parquet'), index=False)
    burst = tdf.groupby('burst_id').apply(lambda g: g.pred.mode().iloc[0] == g.y.iloc[0], include_groups=False)
    os.makedirs(os.path.expanduser('~/p2_models'), exist_ok=True); pickle.dump(clf, open(os.path.expanduser(f'~/p2_models/{set_name}_hog_linsvm.pkl'), 'wb'))
    row = dict(set=set_name, feat='hog', model='linsvm_sgd', n_features=X.shape[1], params=json.dumps({'alpha': best}), val_acc_det=round(bacc, 4),
               n_train=int((tr | va).sum()), n_test=int(te.sum()), test_det_rate=1.0, acc_all=round(accuracy_score(y[te], p), 4),
               f1_all=round(f1_score(y[te], p, average='macro'), 4), acc_det=round(accuracy_score(y[te], p), 4), f1_det=round(f1_score(y[te], p, average='macro'), 4),
               burst_acc=round(float(burst.mean()), 4), n_bursts=len(burst), refit_s=round(fit_s, 1), total_s=round(time.time() - t0, 1))
    f = os.path.join(OUT, 'results_hog.csv'); pd.DataFrame([row]).to_csv(f, mode='a', header=not (os.path.exists(f) and os.path.getsize(f) > 0), index=False); print(row)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('mode'); ap.add_argument('--set'); ap.add_argument('--max-seconds', type=float, default=150)
    a = ap.parse_args(); extract(a.max_seconds) if a.mode == 'extract' else train(a.set)
