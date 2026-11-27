"""Fixed pipeline (combined features + SVM) on the NITJ official split with landmarks from each simpler alternative
(alt.py). Same protocol as 02_train_eval.py (imports its run()). Results -> p2/outputs/results_alt.csv (column 'method').
Usage: python 19_eval_alt_nitj.py thr01 up2 tile"""
import os, sys, importlib, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
T = importlib.import_module('02_train_eval')
RES = os.path.expanduser('~/mnt/CLAUDE/p2/outputs/results_alt.csv')
T.MODELS = os.path.expanduser('~/alt/models_tmp')
done = set() if not (os.path.exists(RES) and os.path.getsize(RES)) else set(zip(*[pd.read_csv(RES)[c] for c in ('method', 'set')]))
for m in sys.argv[1:]:
    df = pd.read_parquet(os.path.expanduser(f'~/alt/{m}_nitj/landmarks.parquet'))
    T.PRED = os.path.expanduser(f'~/alt/{m}_nitj/preds')
    for s in ['cb_words', 'plain_chars', 'cb_chars']:
        if (m, s) in done: continue
        row = T.run(df, s, 'both', 'svm'); row = {'method': m, **row}
        pd.DataFrame([row]).to_csv(RES, mode='a', header=not (os.path.exists(RES) and os.path.getsize(RES)), index=False)
        print({k: row[k] for k in ('method', 'set', 'params', 'test_det_rate', 'acc_all', 'f1_all', 'acc_det', 'burst_acc')}, flush=True)
