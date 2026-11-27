"""Apply pose-guided re-detection (retry.py) to every image where the first pass found < 2 hands.
--data nitj : p2/outputs/landmarks.parquet -> ~/retry_nitj/landmarks_retry.parquet
--data ext  : ~/ext/ext_landmarks.parquet  -> ~/ext/ext_landmarks_retry.parquet
Rows with 2 hands are copied unchanged. Resumable 500-row chunks; time-boxed per call (--max-seconds)."""
import os, sys, time, argparse, tempfile
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
CFG = {
    'nitj': dict(src='~/mnt/CLAUDE/p2/outputs/landmarks.parquet', work='~/retry_nitj', out='landmarks_retry.parquet', root='~/mnt/CLAUDE/Dataset',
                 folder={'plain_chars': 'NITJ-ISLW-PLAIN_BG_HS_BALANCED', 'cb_words': 'NITJ-ISLW-CB_24words_HS_BALANCED', 'cb_chars': 'NITJ-ISLC-CB_HS_BALANCED'}),
    'ext': dict(src='~/ext/ext_landmarks.parquet', work='~/ext/retry', out='../ext_landmarks_retry.parquet',
                root='~/mnt/Static gestures of Indian Sign Language (ISL) for English Alphabet, Hindi Vowels and Numerals/ISL Images', folder=None)}
_rt = None; _cfg = None


def _init(name):
    global _rt, _cfg
    import retry
    _rt = retry.Retry(); _cfg = CFG[name]


def _path(r):
    root = os.path.expanduser(_cfg['root'])
    return os.path.join(root, _cfg['folder'][r['set_name']], r['file']) if _cfg['folder'] else os.path.join(root, r['file'])


def _hands_from_row(r):
    hs = []
    for k in range(int(r['n_hands'])):
        L = np.array([[r[f'h{k}_{a}{j}'] for a in 'xyz'] for j in range(21)]); W = np.array([[r[f'h{k}_w{a}{j}'] for a in 'xyz'] for j in range(21)])
        hs.append([r[f'h{k}_label'], r[f'h{k}_score'], L, W])
    return hs


def run_chunk(args):
    cid, sub, work = args
    import cv2
    rows = []
    for _, r in sub.iterrows():
        r = r.copy(); r['retried'] = False; r['pose_found'] = False; r['added'] = 0; r['retry_ms'] = 0.0
        if r['n_hands'] < 2 and r['error'] == '':
            im = cv2.cvtColor(cv2.imread(_path(r)), cv2.COLOR_BGR2RGB)
            t = time.perf_counter(); hands, info = _rt(im, _hands_from_row(r)); r['retry_ms'] = (time.perf_counter() - t) * 1000
            r['retried'], r['pose_found'], r['added'] = True, info['pose'], info['added']
            for k, (lab, sc, L, W) in enumerate(hands[int(r['n_hands']):], start=int(r['n_hands'])):
                r[f'h{k}_label'], r[f'h{k}_score'] = lab, sc
                for j in range(21):
                    for ai, a in enumerate('xyz'):
                        r[f'h{k}_{a}{j}'] = L[j, ai]; r[f'h{k}_w{a}{j}'] = W[j, ai]
            r['n_hands'] = len(hands)
        rows.append(r)
    out = pd.DataFrame(rows)
    fd, tmp = tempfile.mkstemp(suffix='.parquet', dir=work); os.close(fd); out.to_parquet(tmp, index=False)
    os.replace(tmp, os.path.join(work, f'chunk_{cid:04d}.parquet')); return cid


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--data', required=True); ap.add_argument('--max-seconds', type=float, default=150); a = ap.parse_args()
    c = CFG[a.data]; work = os.path.expanduser(c['work']); os.makedirs(work, exist_ok=True)
    df = pd.read_parquet(os.path.expanduser(c['src'])); n = (len(df) + 499) // 500
    done = {int(f[6:10]) for f in os.listdir(work) if f.startswith('chunk_')}; todo = [i for i in range(n) if i not in done]
    print(f'{a.data}: rows={len(df)} chunks={n} todo={len(todo)}', flush=True)
    if todo:
        from multiprocessing import Pool
        t0 = time.time(); pool = Pool(4, initializer=_init, initargs=(a.data,))
        try:
            for _ in pool.imap_unordered(run_chunk, [(i, df.iloc[i*500:(i+1)*500], work) for i in todo]):
                if time.time() - t0 > a.max_seconds: break
        finally:
            pool.terminate(); pool.join()
    done = {int(f[6:10]) for f in os.listdir(work) if f.startswith('chunk_')}; print(f'progress {len(done)}/{n}', flush=True)
    if len(done) == n:
        out = pd.concat([pd.read_parquet(os.path.join(work, f'chunk_{i:04d}.parquet')) for i in range(n)], ignore_index=True)
        assert len(out) == len(df) and (out.file.values == df.file.values).all()
        out.to_parquet(os.path.join(work, c['out']), index=False)
        key = 'set_name' if 'set_name' in out else 'age'
        print(pd.DataFrame({'before_det': (df.n_hands > 0).groupby(df[key]).mean(), 'after_det': (out.n_hands > 0).groupby(out[key]).mean(),
                            'before_two': (df.n_hands == 2).groupby(df[key]).mean(), 'after_two': (out.n_hands == 2).groupby(out[key]).mean(),
                            'retry_ms_med': out[out.retried].retry_ms.groupby(out[key]).median()}).round(4).to_string())


if __name__ == '__main__':
    main()
