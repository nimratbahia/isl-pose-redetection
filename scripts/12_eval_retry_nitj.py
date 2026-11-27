"""Re-run the fixed pipeline (combined + SVM) and MLP on the NITJ official split using landmarks after
pose-guided re-detection. Same protocol as 02_train_eval.py (imports its run()); results -> p2/outputs/results_retry.csv."""
import os, sys, importlib, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
T = importlib.import_module('02_train_eval')
T.PRED = os.path.expanduser('~/retry_nitj/preds'); T.MODELS = os.path.expanduser('~/retry_nitj/models')
RES = os.path.expanduser('~/mnt/CLAUDE/p2/outputs/results_retry.csv')
df = pd.read_parquet(os.path.expanduser('~/retry_nitj/landmarks_retry.parquet'))
done = set() if not (os.path.exists(RES) and os.path.getsize(RES)) else set(zip(*[pd.read_csv(RES)[c] for c in ('set', 'model')]))
for s in ['cb_words', 'plain_chars', 'cb_chars']:
    for m in sys.argv[1:] or ['svm', 'mlp']:
        if (s, m) in done: continue
        row = T.run(df, s, 'both', m); row['landmarks'] = 'retry'
        pd.DataFrame([row]).to_csv(RES, mode='a', header=not (os.path.exists(RES) and os.path.getsize(RES)), index=False)
        print({k: row[k] for k in ('set', 'model', 'test_det_rate', 'acc_all', 'f1_all', 'acc_det', 'burst_acc')}, flush=True)
