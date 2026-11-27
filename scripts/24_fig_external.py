"""Figure: published ISL dataset (Singh et al. 2022, CC BY 4.0), one example per age group where the first pass found
fewer than two hands and the final method (pose-guided re-detection + low-threshold fallback) recovered the second hand.
Top row: first pass. Bottom row: final method (recovered hand drawn in orange). Faces blurred as in Fig. 1."""
import os, sys, numpy as np, pandas as pd, cv2, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
import mediapipe as mp
E = os.path.expanduser
ROOT = E('~/mnt/Static gestures of Indian Sign Language (ISL) for English Alphabet, Hindi Vowels and Numerals/ISL Images')
FIG = E('~/mnt/CLAUDE/p2/paper/figures')
CONN = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),(5,9),(9,10),(10,11),(11,12),(9,13),(13,14),(14,15),(15,16),(13,17),(17,18),(18,19),(19,20),(0,17)]
fd = mp.solutions.face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.3)
pose = mp.solutions.pose.Pose(static_image_mode=True, model_complexity=1)


def faces(im):
    H, W = im.shape[:2]; out = []
    for d in (fd.process(im).detections or []):
        b = d.location_data.relative_bounding_box; out.append((b.xmin * W, b.ymin * H, b.width * W, b.height * H))
    if not out:
        p = pose.process(im).pose_landmarks
        if p:
            pts = np.array([[p.landmark[i].x * W, p.landmark[i].y * H] for i in range(11)])
            x0, y0 = pts.min(0); x1, y1 = pts.max(0); w = max(x1 - x0, 1) * 1.4
            out.append((x0 - 0.2 * w, y0 - 0.5 * w, w, w * 1.3))
    return out


def blur_faces(im):
    im = im.copy(); H, W = im.shape[:2]; n = 0
    for x, y, w, h in faces(im):
        cx, cy = x + w / 2, y + h * 0.42; ax, ay = w * 0.80, h * 1.00; k = int(max(w, h) * 0.6) | 1
        bl = cv2.GaussianBlur(cv2.GaussianBlur(im, (k, k), 0), (k, k), 0)
        mask = np.zeros((H, W), np.float32); cv2.ellipse(mask, (int(cx), int(cy)), (int(ax), int(ay)), 0, 0, 360, 1.0, -1)
        f = int(max(w, h) * 0.25) | 1; mask = cv2.GaussianBlur(mask, (f, f), 0)[..., None]
        im = (bl * mask + im * (1 - mask)).astype(np.uint8); n += 1
    return im, n


def draw(im, row, ks, color):
    H, W = im.shape[:2]; t = max(2, W // 250)
    for k in ks:
        pts = [(int(row[f'h{k}_x{q}'] * W), int(row[f'h{k}_y{q}'] * H)) for q in range(21)]
        for a, b in CONN: cv2.line(im, pts[a], pts[b], color, t)
        for pt in pts: cv2.circle(im, pt, t + 1, color, -1)


a = pd.read_parquet(E('~/ext/ext_landmarks.parquet')); b = pd.read_parquet(E('~/alt/pose+thr01_ext/landmarks.parquet'))
assert (a.file.values == b.file.values).all()
f, axs = plt.subplots(2, 3, figsize=(7, 5.4)); log = []
for j, age in enumerate(['kids', 'teenagers', 'adults']):
    p = pd.read_parquet(E(f'~/ext/preds_pose+thr01_{age}_svm.parquet')).set_index('file')
    q = pd.read_parquet(E(f'~/ext/preds_base_{age}_svm.parquet')).set_index('file')
    m = (a.age == age) & (a.n_hands == 1) & (b.n_hands == 2)
    cand = a[m].file
    cand = [x for x in cand if p.loc[x, 'pred'] == p.loc[x, 'y'] and q.loc[x, 'pred'] != q.loc[x, 'y']]
    x = pd.Series(cand).sample(1, random_state=4).iloc[0]; ra, rb = a[a.file == x].iloc[0], b[b.file == x].iloc[0]
    im0 = cv2.cvtColor(cv2.imread(os.path.join(ROOT, x)), cv2.COLOR_BGR2RGB); im0, nf = blur_faces(im0)
    top, bot = im0.copy(), im0.copy()
    draw(top, ra, [0], (37, 125, 224)); draw(bot, rb, [0], (37, 125, 224)); draw(bot, rb, [1], (244, 114, 48))
    log.append((age, x, nf, q.loc[x, 'pred'], p.loc[x, 'pred'], p.loc[x, 'y']))
    H, W = im0.shape[:2]; xs = np.r_[[rb[f'h{k}_x{q}'] for k in (0, 1) for q in range(21)]] * W; ys = np.r_[[rb[f'h{k}_y{q}'] for k in (0, 1) for q in range(21)]] * H
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2 - 0.15 * H; side = min(max(xs.ptp(), ys.ptp()) * 4.0, H)
    x0, y0 = int(np.clip(cx - side / 2, 0, W - side)), int(np.clip(cy - side / 2, 0, H - side)); s_ = int(side)
    top, bot = top[y0:y0 + s_, x0:x0 + s_], bot[y0:y0 + s_, x0:x0 + s_]
    for i, (im, ttl) in enumerate([(top, f"{age.capitalize()}, sign {p.loc[x, 'y']}\nfirst pass: 1 hand, predicted {q.loc[x, 'pred']}"),
                                   (bot, f"final method: 2 hands,\npredicted {p.loc[x, 'pred']}")]):
        ax = axs[i, j]; ax.imshow(im); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(ttl, fontsize=7.5)
        for sp in ax.spines.values(): sp.set_edgecolor('#5c5c5c')
f.tight_layout(); f.savefig(os.path.join(FIG, 'fig_external_examples.png'), dpi=300, bbox_inches='tight'); print(log)
