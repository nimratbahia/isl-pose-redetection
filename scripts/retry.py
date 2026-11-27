"""Pose-guided hand re-detection (the P2 fix). When MediaPipe Hands finds fewer than two hands in an image,
MediaPipe Pose locates the wrists; a square around each wrist (side = SCALE x shoulder width) is cut out,
enlarged to SIZE px and passed to Hands again. New hands are mapped back to full-image coordinates and kept
only if their wrist is farther than DUP x shoulder width from every hand already found. CPU-only; uses the
pose and hand models bundled with mediapipe 0.10.18. Crop settings were tuned on NITJ training students only."""
import numpy as np, cv2
SCALE, SIZE, CONF, VIS, DUP = 1.6, 256, 0.5, 0.3, 0.25


class Retry:
    def __init__(self, scale=SCALE, size=SIZE, conf=CONF):
        import mediapipe as mp
        self.scale, self.size = scale, size
        self.hands = mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=2, model_complexity=1, min_detection_confidence=0.5)
        self.crop_hands = mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=2, model_complexity=1, min_detection_confidence=conf)
        self.pose = mp.solutions.pose.Pose(static_image_mode=True, model_complexity=1)

    @staticmethod
    def _parse(res):
        out = []
        for k, lm in enumerate((res.multi_hand_landmarks or [])[:2]):
            cl = res.multi_handedness[k].classification[0]
            out.append([cl.label, cl.score, np.array([[p.x, p.y, p.z] for p in lm.landmark]),
                        np.array([[p.x, p.y, p.z] for p in res.multi_hand_world_landmarks[k].landmark])])
        return out

    def __call__(self, im, first=None):
        """im: RGB array. first: hands from the normal pass (else computed). Returns (hands, info)."""
        H, W = im.shape[:2]
        hands = self._parse(self.hands.process(im)) if first is None else first
        info = dict(retried=False, pose=False, added=0)
        if len(hands) >= 2:
            return hands, info
        info['retried'] = True
        pl = self.pose.process(im).pose_landmarks
        if pl is None:
            return hands, info
        info['pose'] = True
        P = pl.landmark; sw = max(np.hypot((P[11].x - P[12].x) * W, (P[11].y - P[12].y) * H), 20)
        for w, i in ((15, 19), (16, 20)):
            if P[w].visibility < VIS or len(hands) >= 2:
                continue
            cx, cy = (P[w].x + P[i].x) / 2 * W, (P[w].y + P[i].y) / 2 * H; side = self.scale * sw
            x0, y0 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2)); x1, y1 = int(min(W, cx + side / 2)), int(min(H, cy + side / 2))
            if x1 - x0 < 20 or y1 - y0 < 20:
                continue
            cw, ch = x1 - x0, y1 - y0
            for lab, sc, L, Wl in self._parse(self.crop_hands.process(cv2.resize(im[y0:y1, x0:x1], (self.size, self.size), interpolation=cv2.INTER_CUBIC))):
                L = L.copy(); L[:, 0] = (L[:, 0] * cw + x0) / W; L[:, 1] = (L[:, 1] * ch + y0) / H; L[:, 2] = L[:, 2] * cw / W
                wx, wy = L[0, 0] * W, L[0, 1] * H
                if all(np.hypot(wx - h[2][0, 0] * W, wy - h[2][0, 1] * H) > DUP * sw for h in hands) and len(hands) < 2:
                    hands.append([lab, sc, L, Wl]); info['added'] += 1
        return hands, info
