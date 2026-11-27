# NITJ-ISL landmark release (no images)

MediaPipe Hands landmarks for all 37,440 NITJ-ISL images, with the official signer-independent split. No images and
no faces are included; the images are available from the corresponding author on reasonable request.

| Set | Files |
|---|---|
| 36 characters, plain background (10 students, 10,800 images) | `chars_plain_bg_*` |
| 36 characters, complex background (20 students, 21,600 images) | `chars_complex_bg_*` (landmarks split into `_train` and `_val_test` to stay under GitHub's 25 MB limit) |
| 24 words, complex background (7 students, 5,040 images) | `words_complex_bg_*` |

- `*_split.csv`: `file`, `class`, `student` (anonymous number), `split` (train / validate / test), `burst_id` (capture burst).
- `*_landmarks_first_pass.parquet`: MediaPipe Hands 0.10.18 on the full image (static mode, at most 2 hands, model complexity 1, confidence 0.5).
- `*_landmarks_final_method.parquet`: after pose-guided re-detection with the low-threshold fallback (see `scripts/retry.py`, `scripts/alt.py`).
- Columns: `img_w`, `img_h`, `n_hands`, `h{k}_label` / `h{k}_score` (handedness), `h{k}_{x,y,z}{j}` (image landmarks, x and y normalised to the image) and `h{k}_w{x,y,z}{j}` (world landmarks, metres), for hand k = 0, 1 and landmark j = 0..20. Missing hands are empty (NaN).
- Features and models: `scripts/features.py`, `scripts/02_train_eval.py`.

Licence: CC BY-NC 4.0. Please cite the article (see the repository README).
