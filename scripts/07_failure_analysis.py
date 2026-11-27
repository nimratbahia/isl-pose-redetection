"""P2 failure analysis of MediaPipe Hands on children's signing images + error analysis of the fixed pipeline
(combined features + SVM-RBF). Outputs CSVs in p2/outputs/failure/."""
import os, numpy as np, pandas as pd
from sklearn.metrics import f1_score
OUT = os.path.expanduser('~/mnt/CLAUDE/p2/outputs'); FO = os.path.join(OUT, 'failure'); os.makedirs(FO, exist_ok=True)
df = pd.read_parquet(os.path.join(OUT, 'landmarks.parquet'))
df['det'] = df.n_hands > 0; df['two'] = df.n_hands == 2
P = lambda k: np.hypot((df[f'h{k}_x9'] - df[f'h{k}_x0']) * df.img_w, (df[f'h{k}_y9'] - df[f'h{k}_y0']) * df.img_h)
df['palm_px'] = P(0); df['palm_rel'] = df.palm_px / df[['img_w', 'img_h']].min(1)

# 1. detection by set / class / student
cls = df.groupby(['set_name', 'class']).agg(images=('file', 'size'), det_rate=('det', 'mean'), two_hand_rate=('two', 'mean'),
                                             palm_px_median=('palm_px', 'median')).reset_index()
cls.round(4).to_csv(os.path.join(FO, 'detection_by_class.csv'), index=False)
stu = df.groupby(['set_name', 'student']).agg(images=('file', 'size'), det_rate=('det', 'mean'), two_hand_rate=('two', 'mean')).reset_index()
stu.round(4).to_csv(os.path.join(FO, 'detection_by_student.csv'), index=False)
burst = df.groupby(['set_name', 'burst_id']).det.mean().rename('burst_det_rate').reset_index()
bsum = burst.groupby('set_name').burst_det_rate.agg(bursts='size', all_frames_missed=lambda s: (s == 0).sum(),
                                                    under_half=lambda s: (s < 0.5).sum(), all_detected=lambda s: (s == 1).sum()).reset_index()
bsum.to_csv(os.path.join(FO, 'detection_by_burst_summary.csv'), index=False)

# 2. hand size per set (pixels, wrist->middle MCP) and spurious tiny detections
hs = df[df.det].groupby('set_name').agg(palm_px_p5=('palm_px', lambda s: s.quantile(.05)), palm_px_median=('palm_px', 'median'),
                                        palm_rel_median=('palm_rel', 'median'), tiny_lt8px=('palm_px', lambda s: int((s < 8).sum()))).reset_index()
hs.round(3).to_csv(os.path.join(FO, 'hand_size_by_set.csv'), index=False)

# 3. sign type from the ISL teachers (p2/outputs/sign_hands.csv): one hand vs two hands touching
SH = pd.read_csv(os.path.join(OUT, 'sign_hands.csv'), dtype={'class': str})
TYPE = {('chars' if r.set == 'chars' else 'words', r['class']): ('two hands, touching' if r.hands == 2 else 'one hand') for _, r in SH.iterrows()}
df['sign_type'] = [TYPE[('words' if s == 'cb_words' else 'chars', c)] for s, c in zip(df.set_name, df['class'].astype(str))]
RT = pd.read_parquet(os.path.expanduser('~/retry_nitj/landmarks_retry.parquet'), columns=['file', 'set_name', 'n_hands']).rename(columns={'n_hands': 'n_hands_retry'})
df = df.merge(RT, on=['file', 'set_name'])
st = df.groupby(['set_name', 'sign_type']).agg(classes=('class', 'nunique'), images=('file', 'size'), det=('det', 'mean'),
        two_first=('two', 'mean'), det_retry=('n_hands_retry', lambda s: (s > 0).mean()), two_retry=('n_hands_retry', lambda s: (s == 2).mean())).reset_index()
two_cls = sorted(SH[SH.hands == 2]['class'])

# 4. error analysis of fixed pipeline (SVM, both features) on official test split
rows, conf = [], []
for s in ['plain_chars', 'cb_words', 'cb_chars']:
    p = pd.read_parquet(os.path.join(OUT, 'preds', f'{s}_both_svm.parquet'))
    p = p.merge(df[['file', 'set_name', 'n_hands']][df.set_name == s], on='file')
    for nh, g in p.groupby('n_hands'):
        rows.append(dict(set=s, n_hands_detected=nh, images=len(g), acc=round((g.y == g.pred).mean(), 4)))
    pr = pd.read_parquet(os.path.expanduser(f'~/retry_nitj/preds/{s}_both_svm.parquet'))
    for (lab, q) in (('first', p), ('retry', pr)):
        q = q.assign(t=[TYPE[('words' if s == 'cb_words' else 'chars', c)] for c in q.y])
        for t, g in q.groupby('t'):
            st.loc[(st.set_name == s) & (st.sign_type == t), f'test_acc_{lab}'] = round((g.y == g.pred).mean(), 4)
    labels = sorted(p.y.unique())
    f1 = f1_score(p.y, p.pred, labels=labels, average=None, zero_division=0)
    pd.DataFrame({'class': labels, 'f1': f1.round(4)}).to_csv(os.path.join(FO, f'per_class_f1_{s}_svm.csv'), index=False)
    c = p[(p.y != p.pred) & (p.pred != '__NONE__')].groupby(['y', 'pred']).size().rename('n').reset_index().sort_values('n', ascending=False).head(10)
    conf.append(c.assign(set=s))
pd.DataFrame(rows).to_csv(os.path.join(FO, 'accuracy_by_hands_detected.csv'), index=False)
pd.concat(conf).to_csv(os.path.join(FO, 'top_confusions_svm.csv'), index=False)

print(bsum.to_string()); print(hs.round(3).to_string()); st.round(4).to_csv(os.path.join(FO, 'by_sign_type.csv'), index=False); print(st.round(3).to_string())
print(pd.DataFrame(rows).to_string()); print(pd.concat(conf).groupby('set').head(5).to_string())
for s in ['plain_chars', 'cb_words', 'cb_chars']:
    c = cls[cls.set_name == s].sort_values('det_rate').head(4); print(s, 'lowest det:', list(zip(c['class'], c.det_rate.round(3))))
print(stu.sort_values('det_rate').head(5).round(3).to_string())
