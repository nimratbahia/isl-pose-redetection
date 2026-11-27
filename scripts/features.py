"""Landmark feature builder for P2.
(a) coords : wrist-origin, palm-size-scaled pixel coords (x, y, z) of 21 points per hand (63/hand)
(b) eng    : 15 finger-joint angles + 4 inter-finger spread angles + 210 pairwise distances (world landmarks,
             scaled by wrist->middle-MCP length) + 6 orientation components (palm direction, palm normal) (235/hand)
(c) both   : (a) + (b)
Two-hand order: if two hands, slot 0 = hand whose wrist is further left in the image. Absent hand -> zeros.
Palm size floored at 5 px; all features clipped to [-20, 20].
Inter-hand block (9): second-hand flag, wrist offset (2), log palm-size ratio, 5 fingertip-to-fingertip distances.
"""
import numpy as np, pandas as pd

FINGERS = [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19, 20]]
TIPS = [4, 8, 12, 16, 20]
IU = np.triu_indices(21, 1)


def _arr(df, pre):
    out = np.zeros((len(df), 2, 21, 3), np.float32)
    for k in range(2):
        for ai, a in enumerate('xyz'):
            out[:, k, :, ai] = df[[f'h{k}_{pre}{a}{j}' for j in range(21)]].to_numpy(np.float32)
    return out


def _angle(u, v):
    cu = np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1) + 1e-9
    return np.arccos(np.clip((u * v).sum(-1) / cu, -1, 1))


def _unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


def build(df, kind='both', mirror=False):
    """mirror=True flips the image horizontally (left/right-hand signer augmentation)."""
    P = _arr(df, '')
    W = _arr(df, 'w')
    if mirror:
        P[..., 0] = 1 - P[..., 0]; W[..., 0] = -W[..., 0]
    wh = df[['img_w', 'img_h', 'img_w']].to_numpy(np.float32)[:, None, None, :]
    P = P * wh                                    # pixel units (z uses width scale, as MediaPipe defines)
    present = ~np.isnan(P[:, :, 0, 0])
    both = present.all(1)
    swap = both & (P[:, 0, 0, 0] > P[:, 1, 0, 0])
    P[swap] = P[swap][:, ::-1]; W[swap] = W[swap][:, ::-1]
    P = np.nan_to_num(P); W = np.nan_to_num(W)

    rel = P - P[:, :, :1]
    palm = np.linalg.norm(rel[:, :, 9, :2], axis=-1)            # (N,2)
    palm_s = np.maximum(palm, 5.0)[:, :, None, None]   # floor 5 px guards tiny/spurious detections
    feats = {}
    feats['coords'] = (rel / palm_s).reshape(len(df), 2, -1)

    Wr = W - W[:, :, :1]
    wpalm = np.linalg.norm(Wr[:, :, 9], axis=-1)
    wpalm = np.maximum(wpalm, 1e-3)
    ang = []
    for f in FINGERS:
        pts = [0] + f
        for i in range(1, 4):
            ang.append(_angle(W[:, :, pts[i - 1]] - W[:, :, pts[i]], W[:, :, pts[i + 1]] - W[:, :, pts[i]]))
    dirs = [W[:, :, f[3]] - W[:, :, f[0]] for f in FINGERS]
    for i in range(4):
        ang.append(_angle(dirs[i], dirs[i + 1]))
    ang = np.stack(ang, -1)                                      # (N,2,19)
    d = np.linalg.norm(W[:, :, :, None] - W[:, :, None], axis=-1)[:, :, IU[0], IU[1]] / wpalm[:, :, None]
    ori = np.concatenate([_unit(rel[:, :, 9]), _unit(np.cross(rel[:, :, 5], rel[:, :, 17]))], -1)
    eng = np.concatenate([ang, d, ori], -1)
    eng[~present.any(1)] = 0
    eng[:, 1][~both] = 0
    feats['eng'] = eng

    off = (P[:, 1, 0, :2] - P[:, 0, 0, :2]) / palm_s[:, 0, 0]
    ratio = np.log(np.where(both, palm[:, 1] / palm_s[:, 0, 0, 0], 1))
    tipd = np.linalg.norm(P[:, 1, TIPS, :2] - P[:, 0, TIPS, :2], axis=-1) / palm_s[:, 0, 0]
    inter = np.concatenate([both[:, None].astype(np.float32), off, ratio[:, None], tipd], 1)
    inter[~both] = 0

    parts = {'coords': ['coords'], 'eng': ['eng'], 'both': ['coords', 'eng']}[kind]
    X = np.concatenate([feats[p].reshape(len(df), -1) for p in parts] + [inter], 1)
    return np.clip(np.nan_to_num(X), -20, 20).astype(np.float32)   # clip outliers from spurious detections
