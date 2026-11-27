"""Fixed pipeline (combined + SVM) on the NITJ official split for each pose re-detection setting from 22_sens_extract.py
(pose only, no fallback). Results -> p2/outputs/results_sensitivity.csv (scale, conf, set, test accuracy etc.)."""
import os, sys, importlib, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
T = importlib.import_module('02_train_eval')
RES = os.path.expanduser('~/mnt/CLAUDE/p2/outputs/results_sensitivity.csv'); T.MODELS = os.path.expanduser('~/alt/models_tmp')
done = set() if not os.path.exists(RES) else set(zip(*[pd.read_csv(RES)[c] for c in ('tag', 'set')]))
for tag in sys.argv[1:]:
    df = pd.read_parquet(os.path.expanduser(f'~/sens/{tag}/landmarks.parquet')); T.PRED = os.path.expanduser(f'~/sens/{tag}/preds')
    for s in ['cb_words', 'plain_chars', 'cb_chars']:
        if (tag, s) in done: continue
        row = T.run(df, s, 'both', 'svm'); sc, cf = tag[1:].split('_c')
        row = {'tag': tag, 'scale': float(sc), 'conf': float(cf), **row}
        pd.DataFrame([row]).to_csv(RES, mode='a', header=not os.path.exists(RES), index=False)
        print({k: row[k] for k in ('tag', 'set', 'test_det_rate', 'acc_all', 'f1_all', 'burst_acc')}, flush=True)
