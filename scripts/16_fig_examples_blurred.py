"""Fig. 1 (example images with MediaPipe landmarks) with every face blurred, for publication.
Faces are found with MediaPipe Face Detection (full range); if it misses, MediaPipe Pose face points are used.
Each face gets a smooth Gaussian blur inside a feathered ellipse that covers forehead to chin. Landmarks are drawn
after blurring. Same example images as 08_figures.py (random_state 3). Run with the mediapipe 0.10.18 venv."""
import os, numpy as np, pandas as pd, cv2, mediapipe as mp, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
OUT = os.path.expanduser('~/mnt/CLAUDE/p2/outputs'); FIG = os.path.expanduser('~/mnt/CLAUDE/p2/paper/figures'); DATA = os.path.expanduser('~/mnt/CLAUDE/Dataset')
FOLDER = {'plain_chars': 'NITJ-ISLW-PLAIN_BG_HS_BALANCED', 'cb_words': 'NITJ-ISLW-CB_24words_HS_BALANCED', 'cb_chars': 'NITJ-ISLC-CB_HS_BALANCED'}
SETN = {'plain_chars': 'Characters, plain bg', 'cb_words': 'Words, complex bg', 'cb_chars': 'Characters, complex bg'}
CONN = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),(5,9),(9,10),(10,11),(11,12),(9,13),(13,14),(14,15),(15,16),(13,17),(17,18),(18,19),(19,20),(0,17)]
fd = mp.solutions.face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.3)
pose = mp.solutions.pose.Pose(static_image_mode=True, model_complexity=1)


def faces(im):
    H, W = im.shape[:2]; out = []
    r = fd.process(im)
    for d in (r.detections or []):
        b = d.location_data.relative_bounding_box
        out.append((b.xmin * W, b.ymin * H, b.width * W, b.height * H))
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
        cx, cy = x + w / 2, y + h * 0.42; ax, ay = w * 0.80, h * 1.00          # ellipse: forehead to chin, ear to ear
        k = int(max(w, h) * 0.6) | 1
        blurred = cv2.GaussianBlur(im, (k, k), 0); blurred = cv2.GaussianBlur(blurred, (k, k), 0)
        mask = np.zeros((H, W), np.float32)
        cv2.ellipse(mask, (int(cx), int(cy)), (int(ax), int(ay)), 0, 0, 360, 1.0, -1)
        f = int(max(w, h) * 0.25) | 1; mask = cv2.GaussianBlur(mask, (f, f), 0)[..., None]   # feathered edge
        im = (blurred * mask + im * (1 - mask)).astype(np.uint8); n += 1
    return im, n


lm = pd.read_parquet(os.path.join(OUT, 'landmarks.parquet'))
f, axs = plt.subplots(2, 3, figsize=(7, 5)); counts = []
for j, s in enumerate(['plain_chars', 'cb_words', 'cb_chars']):
    t = lm[(lm.set_name == s) & (lm.split == 'test')]
    for i, row in enumerate([t[t.n_hands == 2].sample(1, random_state=3).iloc[0], t[t.n_hands == 0].sample(1, random_state=3).iloc[0]]):
        im = cv2.cvtColor(cv2.imread(os.path.join(DATA, FOLDER[s], row.file)), cv2.COLOR_BGR2RGB); H, W = im.shape[:2]
        im, n = blur_faces(im) if s != 'plain_chars' else (im, 0); counts.append((s, row.file, n))
        for k in range(int(row.n_hands)):
            pts = [(int(row[f'h{k}_x{q}'] * W), int(row[f'h{k}_y{q}'] * H)) for q in range(21)]
            for a, b in CONN: cv2.line(im, pts[a], pts[b], (37, 125, 224), 2)
            for pt in pts: cv2.circle(im, pt, 3, (244, 114, 48), -1)
        ax = axs[i, j]; ax.imshow(im); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values(): sp.set_edgecolor('#5c5c5c')
        ax.set_title(f"{SETN[s]}\nclass {row['class']}: {'2 hands detected' if row.n_hands else 'no hand detected'}", fontsize=7)
f.tight_layout(); f.savefig(os.path.join(FIG, 'fig_examples_landmarks.png'), dpi=300, bbox_inches='tight'); print(counts)
