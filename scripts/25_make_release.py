"""Build the public NITJ-ISL landmark release (no images, no faces): per set, the official split table and MediaPipe
landmarks from the first pass and from the final method (pose-guided re-detection + low-threshold fallback).
Output: p2/release_data/ (parquet, float32, zstd)."""
import os, pandas as pd, numpy as np
E = os.path.expanduser; OUT = E('~/mnt/CLAUDE/p2/release_data'); os.makedirs(OUT, exist_ok=True)
SETN = {'plain_chars': 'chars_plain_bg', 'cb_chars': 'chars_complex_bg', 'cb_words': 'words_complex_bg'}
srcs = {'first_pass': E('~/mnt/CLAUDE/p2/outputs/landmarks.parquet'), 'final_method': E('~/alt/pose+thr01_nitj/landmarks.parquet')}
lm = [f'h{k}_{p}{a}{j}' for k in (0, 1) for p in ('', 'w') for j in range(21) for a in 'xyz']
meta = ['file', 'class', 'student', 'split', 'burst_id']
for s, name in SETN.items():
    for tag, p in srcs.items():
        d = pd.read_parquet(p); d = d[d.set_name == s]
        cols = meta + ['img_w', 'img_h', 'n_hands', 'h0_label', 'h0_score', 'h1_label', 'h1_score'] + lm
        x = d[cols].copy(); x[lm + ['h0_score', 'h1_score']] = x[lm + ['h0_score', 'h1_score']].astype('float32')
        x.to_parquet(os.path.join(OUT, f'{name}_landmarks_{tag}.parquet'), index=False, compression='zstd')
    d[meta].to_csv(os.path.join(OUT, f'{name}_split.csv'), index=False)
for f in sorted(os.listdir(OUT)): print(f, round(os.path.getsize(os.path.join(OUT, f)) / 1e6, 2), 'MB')
