"""P2 Step 1: MediaPipe Hands landmark extraction for all NITJ-ISL images.
Resumable: 500-image chunks -> p2/outputs/landmark_chunks/chunk_XXXX.parquet (existing chunks skipped).
Runs for at most --max-seconds then exits (device shell kills background jobs), rerun to continue.
Usage: python 01_extract_landmarks.py [--max-seconds 150] [--workers 3] [--merge]
Env: mediapipe 0.10.18 (legacy Hands solution; bundled models), static_image_mode=True, max_num_hands=2,
     model_complexity=1, min_detection_confidence=0.5.
"""
import os, sys, time, json, argparse, shutil, tempfile
import numpy as np, pandas as pd

ROOT = os.path.expanduser('~/mnt/CLAUDE')
DATA = os.path.join(ROOT, 'Dataset')
OUT = os.path.join(ROOT, 'p2', 'outputs')
CHUNKS = os.path.join(OUT, 'landmark_chunks')
SETS = [('plain_chars', 'NITJ-ISLW-PLAIN_BG_HS_BALANCED'),
        ('cb_words', 'NITJ-ISLW-CB_24words_HS_BALANCED'),
        ('cb_chars', 'NITJ-ISLC-CB_HS_BALANCED')]
CHUNK = 500
CFG = dict(static_image_mode=True, max_num_hands=2, model_complexity=1, min_detection_confidence=0.5)


def manifest():
    rows = []
    for name, folder in SETS:
        df = pd.read_csv(os.path.join(DATA, folder, 'official_split.csv'), dtype={'class': str})
        df.insert(0, 'set_name', name)
        df['folder'] = folder
        base = df['file'].str.split('/').str[-1].str.replace('256Resized', '', regex=False)
        df['burst_id'] = base.str.rsplit('_', n=1).str[0]
        rows.append(df.rename(columns={'set': 'split', 'student_no': 'student'}))
    return pd.concat(rows, ignore_index=True)


_hands = None
def _init():
    global _hands
    import mediapipe as mp
    _hands = mp.solutions.hands.Hands(**CFG)


def _cols():
    c = ['n_hands', 'img_w', 'img_h', 'ms', 'error']
    for k in range(2):
        c += [f'h{k}_label', f'h{k}_score']
        c += [f'h{k}_{a}{j}' for j in range(21) for a in 'xyz']
        c += [f'h{k}_w{a}{j}' for j in range(21) for a in 'xyz']
    return c


def run_chunk(args):
    cid, sub = args
    import cv2
    recs = []
    for r in sub.itertuples(index=False):
        rec = {c: np.nan for c in _cols()}
        rec.update(n_hands=0, error='')
        for k in range(2):
            rec[f'h{k}_label'] = ''
        try:
            im = cv2.imread(os.path.join(DATA, r.folder, r.file))
            if im is None:
                raise IOError('unreadable')
            rec['img_h'], rec['img_w'] = im.shape[:2]
            t = time.perf_counter()
            res = _hands.process(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
            rec['ms'] = (time.perf_counter() - t) * 1000
            lms = res.multi_hand_landmarks or []
            rec['n_hands'] = len(lms)
            for k, lm in enumerate(lms[:2]):
                cl = res.multi_handedness[k].classification[0]
                rec[f'h{k}_label'], rec[f'h{k}_score'] = cl.label, cl.score
                wl = res.multi_hand_world_landmarks[k].landmark
                for j, p in enumerate(lm.landmark):
                    rec[f'h{k}_x{j}'], rec[f'h{k}_y{j}'], rec[f'h{k}_z{j}'] = p.x, p.y, p.z
                    rec[f'h{k}_wx{j}'], rec[f'h{k}_wy{j}'], rec[f'h{k}_wz{j}'] = wl[j].x, wl[j].y, wl[j].z
        except Exception as e:
            rec['error'] = repr(e)[:200]
        recs.append(rec)
    out = pd.concat([sub.drop(columns=['folder']).reset_index(drop=True),
                     pd.DataFrame(recs, columns=_cols())], axis=1)
    fd, tmp = tempfile.mkstemp(suffix='.parquet', dir=os.path.expanduser('~/tmp')); os.close(fd)
    out.to_parquet(tmp, index=False)
    shutil.move(tmp, os.path.join(CHUNKS, f'chunk_{cid:04d}.parquet'))
    return cid, len(out), int((out.n_hands > 0).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--max-seconds', type=float, default=150)
    ap.add_argument('--workers', type=int, default=3)
    ap.add_argument('--merge', action='store_true')
    a = ap.parse_args()
    os.makedirs(CHUNKS, exist_ok=True); os.makedirs(os.path.expanduser('~/tmp'), exist_ok=True)
    m = manifest()
    n_chunks = (len(m) + CHUNK - 1) // CHUNK
    done = {int(f[6:10]) for f in os.listdir(CHUNKS) if f.startswith('chunk_') and f.endswith('.parquet')}
    todo = [c for c in range(n_chunks) if c not in done]
    log = open(os.path.join(OUT, 'extract_log.txt'), 'a')
    def say(s):
        s = time.strftime('%Y-%m-%d %H:%M:%S ') + s; print(s); log.write(s + '\n'); log.flush()
    say(f'images={len(m)} chunks={n_chunks} done={len(done)} todo={len(todo)}')
    if todo:
        from multiprocessing import Pool
        t0 = time.time()
        pool = Pool(a.workers, initializer=_init)
        it = pool.imap_unordered(run_chunk, [(c, m.iloc[c*CHUNK:(c+1)*CHUNK]) for c in todo])
        try:
            for cid, n, det in it:
                say(f'chunk {cid:04d}: {n} imgs, hands detected {det} ({det/n:.1%})')
                if time.time() - t0 > a.max_seconds:
                    say('time budget reached; rerun to continue'); break
        finally:
            pool.terminate(); pool.join()
    done = {int(f[6:10]) for f in os.listdir(CHUNKS) if f.startswith('chunk_') and f.endswith('.parquet')}
    say(f'progress {len(done)}/{n_chunks} chunks')
    if a.merge and len(done) == n_chunks:
        df = pd.concat([pd.read_parquet(os.path.join(CHUNKS, f'chunk_{c:04d}.parquet')) for c in range(n_chunks)], ignore_index=True)
        assert len(df) == len(m) and (df.file.values == m.file.values).all()
        df.to_parquet(os.path.join(OUT, 'landmarks.parquet'), index=False)
        summ = df.assign(detected=df.n_hands > 0).groupby(['set_name', 'split']).agg(
            images=('file', 'size'), detected=('detected', 'mean'), two_hands=('n_hands', lambda s: (s == 2).mean()),
            errors=('error', lambda s: (s != '').sum()), ms_median=('ms', 'median')).reset_index()
        summ.to_csv(os.path.join(OUT, 'landmark_detection_summary.csv'), index=False)
        json.dump(dict(mediapipe='0.10.18', **CFG), open(os.path.join(OUT, 'landmark_config.json'), 'w'), indent=1)
        say('merged -> landmarks.parquet'); print(summ.to_string())


if __name__ == '__main__':
    main()
