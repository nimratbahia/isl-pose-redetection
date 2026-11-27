"""Re-run the HOG + linear SVM (SGD) baseline for the plain-background set after the class-3 fix, with the exact
settings of 03_hog_baseline.py (128x128 grey, 8,100-d HOG, alpha in {1e-4, 1e-3} on validation, refit train+val),
but computing HOG in memory (the old cache was deleted to save disk). Appends to p2/outputs/results_hog.csv."""
import os, sys, json, time, importlib, numpy as np, pandas as pd, cv2
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
H = importlib.import_module('03_hog_baseline')
def batch(paths):
    h = H.hog(); return np.stack([H.feat_one(h, p) for p in paths]).astype(np.float32)
if __name__ == '__main__':
    m = H.meta(); idx = np.where((m.set_name == 'plain_chars').values)[0]
    paths = m.path.values[idx].tolist()
    with Pool(4) as p: X = np.concatenate(p.map(batch, [paths[i:i + 300] for i in range(0, len(paths), 300)]))
    os.makedirs(H.CACHE, exist_ok=True)
    # reuse 03's train() by feeding it a temporary cache that holds only these rows
    import types
    n = (len(m) + H.CHUNK - 1) // H.CHUNK
    for c in range(idx[0] // H.CHUNK, idx[-1] // H.CHUNK + 1):
        lo, hi = c * H.CHUNK, min((c + 1) * H.CHUNK, len(m)); full = np.zeros((hi - lo, X.shape[1]), np.float16)
        sel = (np.arange(lo, hi) >= idx[0]) & (np.arange(lo, hi) <= idx[-1]); full[sel] = X[np.arange(lo, hi)[sel] - idx[0]]
        np.save(os.path.join(H.CACHE, f'chunk_{c:04d}.npy'), full)
    H.train('plain_chars')
