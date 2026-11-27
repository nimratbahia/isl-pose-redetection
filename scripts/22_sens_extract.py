"""Sensitivity of pose-guided re-detection to its two settings: crop scale (x shoulder width) and detection
confidence on the crop. Same procedure as 11_retry_extract.py on NITJ with retry.Retry(scale, conf).
Output: ~/sens/s<scale>_c<conf>/landmarks.parquet. Usage: python 22_sens_extract.py --scale 1.0 --conf 0.5"""
import os, sys, time, argparse, tempfile, importlib
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
R = importlib.import_module('11_retry_extract')


def _init(scale, conf):
    import retry
    R._rt = retry.Retry(scale=scale, conf=conf); R._cfg = R.CFG['nitj']


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--scale', type=float, required=True); ap.add_argument('--conf', type=float, required=True)
    ap.add_argument('--max-seconds', type=float, default=150); a = ap.parse_args()
    work = os.path.expanduser(f'~/sens/s{a.scale}_c{a.conf}'); os.makedirs(work, exist_ok=True)
    df = pd.read_parquet(os.path.expanduser(R.CFG['nitj']['src'])); n = (len(df) + 499) // 500
    done = {int(f[6:10]) for f in os.listdir(work) if f.startswith('chunk_')}; todo = [i for i in range(n) if i not in done]
    if todo and not os.path.exists(os.path.join(work, 'landmarks.parquet')):
        from multiprocessing import Pool
        t0 = time.time(); pool = Pool(4, initializer=_init, initargs=(a.scale, a.conf))
        try:
            for _ in pool.imap_unordered(R.run_chunk, [(i, df.iloc[i*500:(i+1)*500], work) for i in todo]):
                if time.time() - t0 > a.max_seconds: break
        finally:
            pool.terminate(); pool.join()
    done = {int(f[6:10]) for f in os.listdir(work) if f.startswith('chunk_')}; print(f's{a.scale}_c{a.conf}: {len(done)}/{n}', flush=True)
    if len(done) == n and not os.path.exists(os.path.join(work, 'landmarks.parquet')):
        out = pd.concat([pd.read_parquet(os.path.join(work, f'chunk_{i:04d}.parquet')) for i in range(n)], ignore_index=True)
        assert len(out) == len(df) and (out.file.values == df.file.values).all()
        out.to_parquet(os.path.join(work, 'landmarks.parquet'), index=False)
        for f in os.listdir(work):
            if f.startswith('chunk_'): os.remove(os.path.join(work, f))
        print((out.n_hands > 0).groupby(out.set_name).mean().round(4).to_dict(), (out.n_hands == 2).groupby(out.set_name).mean().round(4).to_dict())


if __name__ == '__main__':
    main()
