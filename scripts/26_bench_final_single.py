"""Single-process latency of the final method (pose-guided re-detection, then the low-threshold pass if fewer than
two hands remain) on 150 random images per condition that the first pass left with < 2 hands (same samples as 17)."""
import os, sys, time, numpy as np, pandas as pd, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import retry, alt
OUT = os.path.expanduser('~/mnt/CLAUDE/p2/outputs'); D = os.path.expanduser('~/mnt/CLAUDE/Dataset/')
EXT = os.path.expanduser('~/mnt/Static gestures of Indian Sign Language (ISL) for English Alphabet, Hindi Vowels and Numerals/ISL Images/')
FO = {'plain_chars': 'NITJ-ISLW-PLAIN_BG_HS_BALANCED/', 'cb_words': 'NITJ-ISLW-CB_24words_HS_BALANCED/', 'cb_chars': 'NITJ-ISLC-CB_HS_BALANCED/'}
R = retry.Retry(); A = alt.Alt('thr01'); rows = []
nitj = pd.read_parquet(os.path.join(OUT, 'landmarks.parquet'), columns=['set_name', 'file', 'split', 'n_hands'])
ext = pd.read_parquet(os.path.expanduser('~/ext/ext_landmarks.parquet'), columns=['age', 'file', 'n_hands'])
jobs = [(s, [D + FO[s] + f for f in nitj[(nitj.set_name == s) & (nitj.split == 'test') & (nitj.n_hands < 2)].file.sample(150, random_state=0)]) for s in FO]
jobs += [('ext_' + a, [EXT + f for f in ext[(ext.age == a) & (ext.n_hands < 2)].file.sample(150, random_state=0)]) for a in ('kids', 'adults', 'teenagers')]
for name, paths in jobs:
    ims = [cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB) for p in paths]
    for im in ims[:5]: A(im, R(im)[0])
    ts = []; fb = 0
    for im in ims:
        first = R._parse(R.hands.process(im))
        t = time.perf_counter(); h, _ = R(im, first)
        if len(h) < 2: h, _ = A(im, h); fb += 1
        ts.append((time.perf_counter() - t) * 1000)
    rows.append(dict(set=name, n=len(ims), final_ms_median=round(np.median(ts), 1), final_ms_p90=round(np.percentile(ts, 90), 1), fallback_share=round(fb / len(ims), 3)))
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(os.path.join(OUT, 'bench_final_single.csv'), index=False)
