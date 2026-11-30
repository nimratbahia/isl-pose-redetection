"""Face blurring used for every published figure: MediaPipe Face Detection (full range), MediaPipe Pose face points as
fallback, smooth Gaussian blur inside a feathered ellipse covering forehead to chin. Same settings as 16 and 24."""
import numpy as np, cv2, mediapipe as mp
_fd = mp.solutions.face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.3)
_pose = mp.solutions.pose.Pose(static_image_mode=True, model_complexity=1)


def faces(im):
    H, W = im.shape[:2]; out = []
    for d in (_fd.process(im).detections or []):
        b = d.location_data.relative_bounding_box; out.append((b.xmin * W, b.ymin * H, b.width * W, b.height * H))
    if not out:
        p = _pose.process(im).pose_landmarks
        if p and min(p.landmark[i].visibility for i in (0, 2, 5)) > 0.3:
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
