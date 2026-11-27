"""P2 external validation, step 1: MediaPipe Hands landmarks on the published ISL dataset of
Singh, Singh, Mittal & Gupta (2022), Mendeley Data, doi:10.17632/7tsw22y96w.1 (CC BY 4.0, research use).
Uses English Alphabet + Numerals only (Hindi vowels excluded). E1/E2 -> E and 9a/9b -> 9 (the dataset
documents them as interchangeable signs). Groups: Kids (4 people), Teenagers (23), Adults (6); no person IDs.
Same MediaPipe settings as 01_extract_landmarks.py. Resumable chunks in ~/ext_chunks (VM home; PC disk is full).
Usage: python 09_ext_extract.py [--max-seconds 150] [--merge]
"""
import os, sys, time, glob, argparse, shutil, tempfile
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.expanduser('~/mnt/Static gestures of Indian Sign Language (ISL) for English Alphabet, Hindi Vowels and Numerals/ISL Images')
WORK = os.path.expanduser('~/ext'); CHUNKS = os.path.join(WORK, 'chunks'); CHUNK = 500
OUTS = os.path.expanduser('~/mnt/CLAUDE/p2/outputs/ext')
CFG = dict(static_image_mode=True, max_num_hands=2, model_complexity=1, min_detection_confidence=0.5)
MAP = {'E1': 'E', 'E2': 'E', '9a': '9', '9b': '9'}


def manifest():
    rows = []
    ls = lambda p: sorted(x for x in os.listdir(p) if not x.startswith('.') and os.path.isdir(os.path.join(p, x)))
    for g in ls(ROOT):
        age = g.split('. ')[1].split(' ')[0].lower()           # kids / teenagers / adults
        for s in ls(os.path.join(ROOT, g)):
            sleeve = 'full' if 'Full' in s else 'half'
            for cat in ('English Alphabet', 'Numerals'):
                for c in ls(os.path.join(ROOT, g, s, cat)):
                    for f in sorted(os.listdir(os.path.join(ROOT, g, s, cat, c))):
                        if f.startswith('.'): continue
                        rows.append(dict(file=os.path.join(g, s, cat, c, f), age=age, sleeve=sleeve, folder_class=c, **{'class': MAP.get(c, c)}))
    return pd.DataFrame(rows)


_h = None
def _init():
    global _h
    import mediapipe as mp
    _h = mp.solutions.hands.Hands(**CFG)


def cols():
    c = ['n_hands', 'img_w', 'img_h', 'ms', 'error']
    for k in range(2):
        c += [f'h{k}_label', f'h{k}_score'] + [f'h{k}_{a}{j}' for j in range(21) for a in 'xyz'] + [f'h{k}_w{a}{j}' for j in range(21) for a in 'xyz']
    return c


def detect(img_rgb):
    """Returns list of (label, score, landmarks[21x3 image-normalised], world[21x3])."""
    res = _h.process(img_rgb); out = []
    for k, lm in enumerate((res.multi_hand_landmarks or [])[:2]):
        cl = res.multi_handedness[k].classification[0]
        out.append((cl.label, cl.score, np.array([[p.x, p.y, p.z] for p in lm.landmark]),
                    np.array([[p.x, p.y, p.z] for p in res.multi_hand_world_landmarks[k].landmark])))
    return out


def to_rec(hands, rec):
    rec['n_hands'] = len(hands)
    for k, (lab, sc, L, W) in enumerate(hands):
        rec[f'h{k}_label'], rec[f'h{k}_score'] = lab, sc
        for j in range(21):
            for ai, a in enumerate('xyz'):
                rec[f'h{k}_{a}{j}'] = L[j, ai]; rec[f'h{k}_w{a}{j}'] = W[j, ai]
    return rec


def run_chunk(args):
    cid, sub = args
    import cv2
    recs = []
    for f in sub.file:
        rec = {c: np.nan for c in cols()}; rec.update(n_hands=0, error='', h0_label='', h1_label='')
        try:
            im = cv2.imread(os.path.join(ROOT, f))
            if im is None: raise IOError('unreadable')
            rec['img_h'], rec['img_w'] = im.shape[:2]
            t = time.perf_counter(); hands = detect(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)); rec['ms'] = (time.perf_counter() - t) * 1000
            to_rec(hands, rec)
        except Exception as e:
            rec['error'] = repr(e)[:200]
        recs.append(rec)
    out = pd.concat([sub.reset_index(drop=True), pd.DataFrame(recs, columns=cols())], axis=1)
    fd, tmp = tempfile.mkstemp(suffix='.parquet', dir=WORK); os.close(fd); out.to_parquet(tmp, index=False)
    os.replace(tmp, os.path.join(CHUNKS, f'chunk_{cid:04d}.parquet')); return cid, len(out), int((out.n_hands > 0).sum())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--max-seconds', type=float, default=150); ap.add_argument('--merge', action='store_true'); a = ap.parse_args()
    os.makedirs(CHUNKS, exist_ok=True); os.makedirs(OUTS, exist_ok=True)
    mf = os.path.join(WORK, 'manifest.csv')
    if not os.path.exists(mf): manifest().to_csv(mf, index=False)
    m = pd.read_csv(mf, dtype={'class': str, 'folder_class': str}); n = (len(m) + CHUNK - 1) // CHUNK
    done = {int(f[6:10]) for f in os.listdir(CHUNKS) if f.endswith('.parquet')}
    todo = [c for c in range(n) if c not in done]; print(f'images={len(m)} chunks={n} todo={len(todo)}', flush=True)
    if todo:
        from multiprocessing import Pool
        t0 = time.time(); pool = Pool(3, initializer=_init)
        try:
            for cid, k, det in pool.imap_unordered(run_chunk, [(c, m.iloc[c*CHUNK:(c+1)*CHUNK][['file', 'age', 'sleeve', 'folder_class', 'class']]) for c in todo]):
                if time.time() - t0 > a.max_seconds: break
        finally:
            pool.terminate(); pool.join()
    done = {int(f[6:10]) for f in os.listdir(CHUNKS) if f.endswith('.parquet')}; print(f'progress {len(done)}/{n}')
    if a.merge and len(done) == n:
        df = pd.concat([pd.read_parquet(os.path.join(CHUNKS, f'chunk_{c:04d}.parquet')) for c in range(n)], ignore_index=True)
        assert len(df) == len(m); df.to_parquet(os.path.join(WORK, 'ext_landmarks.parquet'), index=False)
        s = df.assign(det=df.n_hands > 0, two=df.n_hands == 2).groupby('age').agg(images=('file', 'size'), det=('det', 'mean'), two=('two', 'mean'),
            errors=('error', lambda x: (x != '').sum()), ms=('ms', 'median'), w=('img_w', 'median'), h=('img_h', 'median')).round(4)
        s.to_csv(os.path.join(OUTS, 'ext_detection_summary.csv')); print(s.to_string())


if __name__ == '__main__':
    main()
