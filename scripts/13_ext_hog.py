"""HOG + linear SVM baseline on the published dataset, same age-group folds and HOG settings as 03_hog_baseline.py.
Training: 200 images per class per training group (all images, detection not required; seed 0); alpha chosen on the
inner-validation group; refit on both; test = all images of the held-out group. HOG computed in memory (4 workers),
nothing large written to disk. Usage: python 13_ext_hog.py --fold kids|teenagers|adults"""
import os, sys, time, json, argparse
import numpy as np, pandas as pd, cv2
from multiprocessing import Pool
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, f1_score
ROOT = os.path.expanduser('~/mnt/Static gestures of Indian Sign Language (ISL) for English Alphabet, Hindi Vowels and Numerals/ISL Images')
RES = os.path.expanduser('~/mnt/CLAUDE/p2/outputs/ext/ext_results.csv')
TRAINVAL = {'kids': ('teenagers', 'adults'), 'teenagers': ('kids', 'adults'), 'adults': ('teenagers', 'kids')}


def hog_batch(files):
    h = cv2.HOGDescriptor((128, 128), (16, 16), (8, 8), (8, 8), 9)
    return np.stack([h.compute(cv2.resize(cv2.imread(os.path.join(ROOT, f), cv2.IMREAD_GRAYSCALE), (128, 128), interpolation=cv2.INTER_AREA)).ravel() for f in files]).astype(np.float32)


def feats(pool, files):
    parts = [files[i:i + 250] for i in range(0, len(files), 250)]
    return np.concatenate(pool.map(hog_batch, parts))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--fold', required=True); ap.add_argument('--test-frac', type=float, default=1.0); a = ap.parse_args()
    m = pd.read_csv(os.path.expanduser('~/ext/manifest.csv'), dtype={'class': str, 'folder_class': str})
    labels = sorted(m['class'].unique()); idx = {c: i for i, c in enumerate(labels)}
    samp = lambda g: m[m.age == g].groupby('class', group_keys=False).apply(lambda x: x.sample(min(len(x), 200), random_state=0))
    tr_g, va_g = TRAINVAL[a.fold]; tr, va = samp(tr_g), samp(va_g); te = m[m.age == a.fold]
    if a.test_frac < 1: te = te.groupby('class', group_keys=False).apply(lambda x: x.sample(frac=a.test_frac, random_state=0))   # time limit: stratified subsample
    t0 = time.time()
    with Pool(4) as pool:
        Xtr, Xva = feats(pool, tr.file.tolist()), feats(pool, va.file.tolist())
        ytr, yva = tr['class'].map(idx).values, va['class'].map(idx).values
        mk = lambda al: SGDClassifier(loss='hinge', alpha=al, max_iter=30, tol=1e-3, n_jobs=4, random_state=0)
        best = max((1e-4, 1e-3), key=lambda al: accuracy_score(yva, mk(al).fit(Xtr, ytr).predict(Xva)))
        clf = mk(best).fit(np.concatenate([Xtr, Xva]), np.concatenate([ytr, yva])); del Xtr, Xva
        yte = te['class'].map(idx).values; pred = np.concatenate([clf.predict(x) for x in pool.imap(hog_batch, [te.file.tolist()[i:i + 250] for i in range(0, len(te), 250)])])
    row = dict(tag='hog', fold=a.fold, train=f'{tr_g}+{va_g}', feat='hog', model='linsvm_sgd', param=best, n_train=len(tr) + len(va), n_test=len(te), **({'note': f'test subsample {a.test_frac}'} if a.test_frac < 1 else {}),
               det_rate=1.0, two_rate=np.nan, acc_all=round(accuracy_score(yte, pred), 4), f1_all=round(f1_score(yte, pred, average='macro'), 4),
               acc_det=round(accuracy_score(yte, pred), 4), acc_1hand=np.nan, acc_2hand=np.nan, secs=round(time.time() - t0, 1))
    row.pop('note', None); row.pop('note', None); pd.DataFrame([row]).to_csv(RES, mode='a', header=False, index=False); print(row)


if __name__ == '__main__':
    main()
