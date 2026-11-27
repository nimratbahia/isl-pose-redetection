"""P2 deployment: per-image CPU latency (single image, 1 thread) and on-disk size of every classifier, plus the
landmark-feature step and the HOG + linear SVM baseline (HOG computation + prediction). 200 test images per set.
Output: p2/outputs/bench_classifiers.csv"""
import os, sys, time, pickle, io, numpy as np, pandas as pd, cv2
os.environ['OMP_NUM_THREADS'] = '1'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features as F
OUT = os.path.expanduser('~/mnt/CLAUDE/p2/outputs'); MOD = os.path.expanduser('~/p2_models'); DATA = os.path.expanduser('~/mnt/CLAUDE/Dataset')
FOLDER = {'plain_chars': 'NITJ-ISLW-PLAIN_BG_HS_BALANCED', 'cb_words': 'NITJ-ISLW-CB_24words_HS_BALANCED', 'cb_chars': 'NITJ-ISLC-CB_HS_BALANCED'}
df = pd.read_parquet(os.path.join(OUT, 'landmarks.parquet'))
def t_ms(fn, items):
    for it in items[:5]: fn(it)
    ts = []
    for it in items:
        t = time.perf_counter(); fn(it); ts.append((time.perf_counter() - t) * 1000)
    return round(float(np.median(ts)), 3)
rows = []
for s in FOLDER:
    d = df[(df.set_name == s) & (df.split == 'test') & (df.n_hands > 0)].sample(200, random_state=0).reset_index(drop=True)
    rows.append(dict(set=s, model='feature_build(both)', ms_median=t_ms(lambda i: F.build(d.iloc[[i]], 'both'), list(range(200))), size_kb=0))
    X = F.build(d, 'both')
    for mname in ['svm', 'rf', 'lgbm', 'mlp']:
        m = pickle.load(open(os.path.join(MOD, f'{s}_both_{mname}.pkl'), 'rb'))
        for attr in ('n_jobs',):
            if hasattr(m, attr): setattr(m, attr, 1)
        if mname == 'svm': nsv = int(m[-1].support_vectors_.shape[0])
        rows.append(dict(set=s, model=mname, ms_median=t_ms(lambda i: m.predict(X[i:i + 1]), list(range(200))),
                         size_kb=round(len(pickle.dumps(m)) / 1024, 1), n_support_vectors=nsv if mname == 'svm' else np.nan))
    hog = cv2.HOGDescriptor((128, 128), (16, 16), (8, 8), (8, 8), 9)
    clf = pickle.load(open(os.path.join(MOD, f'{s}_hog_linsvm.pkl'), 'rb'))
    paths = [os.path.join(DATA, FOLDER[s], f) for f in d.file]
    ims = [cv2.imread(p) for p in paths]
    def hog_pipe(im):
        g = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (128, 128), interpolation=cv2.INTER_AREA)
        return clf.predict(hog.compute(g).reshape(1, -1).astype(np.float64))
    rows.append(dict(set=s, model='hog+linsvm (full pipeline)', ms_median=t_ms(hog_pipe, ims), size_kb=round(len(pickle.dumps(clf)) / 1024, 1)))
r = pd.DataFrame(rows); r.to_csv(os.path.join(OUT, 'bench_classifiers.csv'), index=False); print(r.to_string())
