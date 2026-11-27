"""Simpler alternatives to pose-guided re-detection, for comparison (applied only when the first pass finds < 2 hands):
  thr01 : MediaPipe Hands again on the full image with min_detection_confidence 0.1 (instead of 0.5)
  up2   : MediaPipe Hands on the full image enlarged 2x (bicubic), confidence 0.5
  tile  : 2x2 overlapping tiles (each 60% of width and height), each resized to 256x256 (bicubic), confidence 0.5
New hands are mapped to full-image coordinates and kept only if their wrist is farther than DUP x the larger palm
length (wrist to middle knuckle, px) from every hand already found; at most two hands are kept."""
import numpy as np, cv2
DUP = 0.6


def _parse(res):
    out = []
    for k, lm in enumerate((res.multi_hand_landmarks or [])[:2]):
        cl = res.multi_handedness[k].classification[0]
        out.append([cl.label, cl.score, np.array([[p.x, p.y, p.z] for p in lm.landmark]),
                    np.array([[p.x, p.y, p.z] for p in res.multi_hand_world_landmarks[k].landmark])])
    return out


class Alt:
    def __init__(self, method):
        import mediapipe as mp
        self.m = method
        conf = 0.1 if method == 'thr01' else 0.5
        self.h = mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=2, model_complexity=1, min_detection_confidence=conf)

    def _cands(self, im):
        H, W = im.shape[:2]
        if self.m == 'thr01':
            return _parse(self.h.process(im))
        if self.m == 'up2':
            return _parse(self.h.process(cv2.resize(im, (2 * W, 2 * H), interpolation=cv2.INTER_CUBIC)))
        out = []
        tw, th = int(0.6 * W), int(0.6 * H)
        for x0 in (0, W - tw):
            for y0 in (0, H - th):
                crop = cv2.resize(im[y0:y0 + th, x0:x0 + tw], (256, 256), interpolation=cv2.INTER_CUBIC)
                for lab, sc, L, Wl in _parse(self.h.process(crop)):
                    L = L.copy(); L[:, 0] = (L[:, 0] * tw + x0) / W; L[:, 1] = (L[:, 1] * th + y0) / H; L[:, 2] = L[:, 2] * tw / W
                    out.append([lab, sc, L, Wl])
        return out

    def __call__(self, im, first):
        H, W = im.shape[:2]
        hands = [h[:] for h in first]; info = dict(retried=len(hands) < 2, added=0)
        if len(hands) >= 2:
            return hands, info
        palm = lambda L: np.hypot((L[9, 0] - L[0, 0]) * W, (L[9, 1] - L[0, 1]) * H)
        for c in sorted(self._cands(im), key=lambda c: -c[1]):
            if len(hands) >= 2: break
            wx, wy = c[2][0, 0] * W, c[2][0, 1] * H
            if all(np.hypot(wx - h[2][0, 0] * W, wy - h[2][0, 1] * H) > DUP * max(palm(c[2]), palm(h[2]), 5) for h in hands):
                hands.append(c); info['added'] += 1
        return hands, info
