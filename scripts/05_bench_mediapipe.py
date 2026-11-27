"""P2 deployment: single-process MediaPipe Hands latency (ms/image) on 300 random test images per set, plus the
size of the bundled MediaPipe Hands models. Run with the mediapipe 0.10.18 venv. Output: p2/outputs/bench_mediapipe.csv"""
import os, time, glob, numpy as np, pandas as pd, cv2, mediapipe as mp
OUT = os.path.expanduser('~/mnt/CLAUDE/p2/outputs'); DATA = os.path.expanduser('~/mnt/CLAUDE/Dataset')
FOLDER = {'plain_chars': 'NITJ-ISLW-PLAIN_BG_HS_BALANCED', 'cb_words': 'NITJ-ISLW-CB_24words_HS_BALANCED', 'cb_chars': 'NITJ-ISLC-CB_HS_BALANCED'}
m = pd.read_parquet(os.path.join(OUT, 'landmarks.parquet'), columns=['set_name', 'file', 'split'])
h = mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=2, model_complexity=1, min_detection_confidence=0.5)
rows = []
for s, f in FOLDER.items():
    files = m[(m.set_name == s) & (m.split == 'test')].file.sample(300, random_state=0)
    ims = [cv2.imread(os.path.join(DATA, f, x)) for x in files]
    for im in ims[:10]: h.process(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))          # warm-up
    ts = []
    for im in ims:
        t = time.perf_counter(); h.process(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)); ts.append((time.perf_counter() - t) * 1000)
    rows.append(dict(set=s, stage='mediapipe_hands', n=len(ts), ms_median=round(np.median(ts), 2), ms_mean=round(np.mean(ts), 2), ms_p95=round(np.percentile(ts, 95), 2), img=f'{ims[0].shape[1]}x{ims[0].shape[0]}'))
mods = os.path.join(os.path.dirname(mp.__file__), 'modules')
size = sum(os.path.getsize(p) for p in glob.glob(mods + '/hand_landmark/hand_landmark_full.tflite') + glob.glob(mods + '/palm_detection/palm_detection_full.tflite'))
pd.DataFrame(rows).assign(mediapipe_models_kb=round(size / 1024, 1)).to_csv(os.path.join(OUT, 'bench_mediapipe.csv'), index=False)
print(pd.read_csv(os.path.join(OUT, 'bench_mediapipe.csv')).to_string())
print(sorted(os.path.relpath(p, mods) for p in glob.glob(mods + '/*/*.tflite')))
