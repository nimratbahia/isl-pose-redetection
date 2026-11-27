"""Apply a simpler alternative (alt.py: thr01 | up2 | tile) to every image where the first pass found < 2 hands.
Same data, chunks and output format as 11_retry_extract.py. Output: ~/alt/<method>_<data>/landmarks.parquet.
Usage: python 18_alt_extract.py --data nitj|ext --method thr01|up2|tile [--max-seconds 150]"""
import os, sys, time, argparse, tempfile
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import importlib
R = importlib.import_module('11_retry_extract')
_a = None


def _init(data, method):
    global _a
    import alt
    _a = alt.Alt(method); R._cfg = R.CFG[data]


def run_chunk(args):
    cid, sub, work = args
    import cv2
    rows = []
    for _, r in sub.iterrows():
        r = r.copy(); r['retried'] = False; r['added'] = 0; r['retry_ms'] = 0.0
        if r['n_hands'] < 2 and r['error'] == '':
            im = cv2.cvtColor(cv2.imread(R._path(r)), cv2.COLOR_BGR2RGB)
            t = time.perf_counter(); hands, info = _a(im, R._hands_from_row(r)); r['retry_ms'] = (time.perf_counter() - t) * 1000
            r['retried'], r['added'] = True, info['added']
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
    ap = argparse.ArgumentParser(); ap.add_argument('--data', required=True); ap.add_argument('--method', required=True)
    ap.add_argument('--max-seconds', type=float, default=150)
    ap.add_argument('--after-pose', action='store_true', help='start from the pose re-detection landmarks (cascade: pose, then this method)')
    a = ap.parse_args()
    c = R.CFG[a.data]; tag = ('pose+' if a.after_pose else '') + a.method
    work = os.path.expanduser(f'~/alt/{tag}_{a.data}'); os.makedirs(work, exist_ok=True)
    src = {'nitj': '~/retry_nitj/landmarks_retry.parquet', 'ext': '~/ext/ext_landmarks_retry.parquet'}[a.data] if a.after_pose else c['src']
    df = pd.read_parquet(os.path.expanduser(src)); n = (len(df) + 499) // 500
    done = {int(f[6:10]) for f in os.listdir(work) if f.startswith('chunk_')}; todo = [i for i in range(n) if i not in done]
    print(f'{tag}/{a.data}: chunks={n} todo={len(todo)}', flush=True)
    if todo:
        from multiprocessing import Pool
        t0 = time.time(); pool = Pool(4, initializer=_init, initargs=(a.data, a.method))
        try:
            for _ in pool.imap_unordered(run_chunk, [(i, df.iloc[i*500:(i+1)*500], work) for i in todo]):
                if time.time() - t0 > a.max_seconds: break
        finally:
            pool.terminate(); pool.join()
    done = {int(f[6:10]) for f in os.listdir(work) if f.startswith('chunk_')}; print(f'progress {len(done)}/{n}', flush=True)
    if len(done) == n and not os.path.exists(os.path.join(work, 'landmarks.parquet')):
        out = pd.concat([pd.read_parquet(os.path.join(work, f'chunk_{i:04d}.parquet')) for i in range(n)], ignore_index=True)
        assert len(out) == len(df) and (out.file.values == df.file.values).all()
        out.to_parquet(os.path.join(work, 'landmarks.parquet'), index=False)
        for f in os.listdir(work):
            if f.startswith('chunk_'): os.remove(os.path.join(work, f))
        key = 'set_name' if 'set_name' in out else 'age'
        print(pd.DataFrame({'before_det': (df.n_hands > 0).groupby(df[key]).mean(), 'after_det': (out.n_hands > 0).groupby(out[key]).mean(),
                            'before_two': (df.n_hands == 2).groupby(df[key]).mean(), 'after_two': (out.n_hands == 2).groupby(out[key]).mean(),
                            'ms_med': out[out.retried].retry_ms.groupby(out[key]).median()}).round(4).to_string())


if __name__ == '__main__':
    main()
