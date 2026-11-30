# isl-pose-redetection

Code for the article:

> N. K. Bahia, R. Rani. *Pose-guided hand re-detection for Indian Sign Language recognition.* Submitted to Signal, Image and Video Processing.

The pipeline extracts MediaPipe Hands landmarks, builds 605 rotation- and scale-invariant geometric features, and classifies them with an RBF SVM (random forest, LightGBM and MLP are compared). When fewer than two hands are found, **pose-guided hand re-detection** runs: MediaPipe Pose finds the wrists, a square around each visible wrist (side 1.6 × shoulder width) is resized to 256 × 256 px and MediaPipe Hands runs again on it; if fewer than two hands remain (for example when no body is visible), Hands runs once more on the full image at detection confidence 0.1. Three simpler fixes (lower threshold, 2× enlargement, 2×2 tiling) are included for comparison, together with a HOG + linear SVM baseline.

## Data

- **NITJ-ISL** (37,440 images from 37 deaf school students; 36 characters on plain and complex backgrounds, 24 words on complex backgrounds) was collected by the authors and is available from the corresponding author on reasonable request. A face-anonymised sample subset is public at https://doi.org/10.5281/zenodo.21713512.
- **`data/`**: MediaPipe landmarks of all NITJ-ISL images and the official split files will be added here when the article is published (no images or faces). See `data/README.md`.
- **External dataset**: Singh et al. (2022), *Static gestures of Indian Sign Language (ISL) for English alphabet, Hindi vowels and numerals*, Mendeley Data, doi:[10.17632/7tsw22y96w.1](https://doi.org/10.17632/7tsw22y96w.1), CC BY 4.0.

## Environment

Two Python environments were used (Linux, CPU only):

- `scripts/requirements_extract.txt`: landmark and pose extraction (`mediapipe==0.10.18`, which still ships the legacy `mp.solutions.hands` / `pose` models).
- `scripts/requirements_models.txt`: features, classifiers, statistics and figures (`scikit-learn==1.7.2`, `lightgbm==4.7.0`, `scipy`, `scikit-image`).

## Paths

The scripts use fixed paths from our setup: the NITJ-ISL folders under `~/mnt/CLAUDE/Dataset/`, outputs under `~/mnt/CLAUDE/p2/outputs/`, and the external dataset under `~/mnt/Static gestures of Indian Sign Language (ISL) .../ISL Images`. Edit the path constants at the top of each script for your machine. Once the landmarks are in `data/`, you can start from them instead of images with `features.py` and `02_train_eval.py`.

## Scripts (in `scripts/`, run in order)

| Script | Purpose |
|---|---|
| `01_extract_landmarks.py` | First-pass MediaPipe Hands landmarks for all NITJ-ISL images |
| `features.py` | Feature construction: normalised coordinates, geometry (angles, distances, orientation), two-hand block |
| `02_train_eval.py` | SVM / random forest / LightGBM / MLP on the official split |
| `03_hog_baseline.py` | HOG + linear SVM (SGD, hinge loss) baseline |
| `04_loso.py` | Leave-one-signer-out evaluation |
| `05_bench_mediapipe.py`, `06_bench_classifiers.py` | Latency and model size |
| `07_failure_analysis.py` | Detection by set, class, signer and sign type |
| `08_figures.py` | Figures |
| `09_ext_extract.py`, `10_ext_eval.py`, `13_ext_hog.py` | External dataset: extraction, held-out age-group evaluation, HOG baseline |
| `retry.py` | Pose-guided re-detection (class `Retry`) |
| `11_retry_extract.py`, `12_eval_retry_nitj.py` | Pose re-detection on NITJ-ISL / external data and its evaluation |
| `alt.py`, `18_alt_extract.py`, `19_eval_alt_nitj.py` | Simpler fixes (`thr01`, `up2`, `tile`) and the final method (`--after-pose --method thr01`: pose, then low-threshold fallback) |
| `20_val_select.py` | Choice of the re-detection method on validation students |
| `21_significance.py` | McNemar tests, burst-bootstrap intervals, Wilcoxon tests over LOSO students |
| `22_sens_extract.py`, `23_eval_sens.py` | Sensitivity to crop scale and detection confidence |
| `14_update_plain3.py`, `15_hog_plain.py` | Re-extraction and HOG after re-cropping plain-background class 3 |
| `16_fig_examples_blurred.py`, `24_fig_external.py` | Example figures with faces blurred |
| `17_bench_retry_single.py`, `26_bench_final_single.py` | Single-process latency of re-detection and of the final method |
| `25_make_release.py` | Builds the landmark release in `data/` |
| `blurutil.py` | Face detection (MediaPipe FaceDetection, pose fallback) and feathered elliptical face blur for figures |
| `27_fig_datasets.py` | Sample-image grids of the three NITJ-ISL sets (test students, faces blurred) |
| `28_fig_challenges.py` | Challenging images for hand detection, picked by fixed rules |
| `29_fig_stats.py` | Hands found per image and palm size per set |
| `30_fig_stages.py` | Processing stages on one test image |
| `31_fig_landmarks.py` | Hand landmarks and feature diagram |
| `32_fig_qualitative.py` | Corrected and remaining errors on NITJ-ISL test images |
| `33_fig_methods.py` | Accuracy of all re-detection methods |

## Licence

Code: MIT (see `LICENSE`). Landmark data (after publication): see `data/README.md`.
