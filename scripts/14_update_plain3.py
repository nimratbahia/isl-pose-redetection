"""Re-extract landmarks for plain-background class '3' after its images were replaced (27 Nov 2026):
first pass (same settings as 01) and pose-guided re-detection (retry.py); rows replaced in
p2/outputs/landmarks.parquet and ~/retry_nitj/landmarks_retry.parquet."""
import os, sys, time, cv2, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import retry
D = os.path.expanduser('~/mnt/CLAUDE/Dataset/NITJ-ISLW-PLAIN_BG_HS_BALANCED/')
L1 = os.path.expanduser('~/mnt/CLAUDE/p2/outputs/landmarks.parquet'); L2 = os.path.expanduser('~/retry_nitj/landmarks_retry.parquet')
a, b = pd.read_parquet(L1), pd.read_parquet(L2)
m = (a.set_name == 'plain_chars') & (a['class'].astype(str) == '3'); assert m.sum() == 300 and (a.file.values == b.file.values).all()
R = retry.Retry()
def put(df, i, hands):
    for c in df.columns:
        if c.startswith('h0_') or c.startswith('h1_'): df.at[i, c] = '' if c.endswith('_label') else np.nan
    df.at[i, 'n_hands'] = len(hands)
    for k, (lab, sc, L, W) in enumerate(hands):
        df.at[i, f'h{k}_label'], df.at[i, f'h{k}_score'] = lab, sc
        for j in range(21):
            for ai, ax in enumerate('xyz'):
                df.at[i, f'h{k}_{ax}{j}'] = L[j, ai]; df.at[i, f'h{k}_w{ax}{j}'] = W[j, ai]
for i in a.index[m]:
    im = cv2.cvtColor(cv2.imread(D + a.at[i, 'file']), cv2.COLOR_BGR2RGB)
    a.at[i, 'img_h'], a.at[i, 'img_w'] = im.shape[:2]; b.at[i, 'img_h'], b.at[i, 'img_w'] = im.shape[:2]
    t = time.perf_counter(); first = R._parse(R.hands.process(im)); a.at[i, 'ms'] = b.at[i, 'ms'] = (time.perf_counter() - t) * 1000
    put(a, i, first); a.at[i, 'error'] = b.at[i, 'error'] = ''
    t = time.perf_counter(); hands, info = R(im, [h[:] for h in first])
    put(b, i, hands); b.at[i, 'retried'], b.at[i, 'pose_found'], b.at[i, 'added'] = info['retried'], info['pose'], info['added']; b.at[i, 'retry_ms'] = (time.perf_counter() - t) * 1000 if info['retried'] else 0.0
a.to_parquet(L1, index=False); b.to_parquet(L2, index=False)
print('class 3 first pass: hands found', (a.loc[m, 'n_hands'] > 0).mean(), 'two', (a.loc[m, 'n_hands'] == 2).mean(), '| after retry', (b.loc[m, 'n_hands'] > 0).mean())
print('plain set overall det', (a[a.set_name == 'plain_chars'].n_hands > 0).mean().round(4))
