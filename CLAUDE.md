# MECH 492 – T26: Fault diagnosis of rotating machinery (CWRU bearings)

## Goal
Classify bearing condition from drive-end vibration and compare
(a) hand-crafted features + a classical classifier against
(b) a 1D CNN on raw windows (optionally (c) a 2D CNN on spectrograms).
The professor's key requirement: **train and test are split by operating
condition (motor load)** so no recording leaks from training into testing.

## How to explain things to me
Short, accurate, plain language. Get the point across simply; no walls of text.

## Decisions (2026-11-29)
- **Main task = 10 classes** (`label10` / `y10_*`): fault type AND size
  (Normal, IR/Ball/OR x 0.007/0.014/0.021 in). 4-class `label` kept as a secondary view.
- **All recordings are low-passed at 5 kHz** (zero-phase 8th-order Butterworth, in
  `catalog.py`, `LOWPASS_HZ`) so the CNN can't use the recorder's 5.5-6 kHz roll-off
  to spot Normal. Check with `python -I src/check_band_cue.py`.

## Results so far
- **Step 1 baseline (2026-11-29)**, `src/features.py` + `src/baseline.py`: 27 hand-crafted
  features (time, band energies, envelope at BPFI/BPFO/BSF) from raw low-passed windows;
  SVM (RBF) and random forest, hyper-params picked on val, refit on train+val.
  LOLO 10-class macro-F1: SVM 0.999 ± 0.001, RF 0.990 ± 0.018 (RF fold 3: 21 Ball021->Ball014).
  Leaky random split: 1.000 for both. Outputs in `results/`, `figures/baseline_*`.
- **Caveat:** CWRU has ONE physical bearing per fault type x size, run at all 4 loads.
  LOLO stops recording leakage but the test bearing is still one the model trained on, so
  it may learn bearing identity, not fault. This is why LOLO ~= leaky here.
- **Unseen-bearing test (LOSO) added 2026-11-29**: hold out one fault SIZE *and* one load
  (12 folds), 4-class fault type. `dataset.loso_index` / `loso_fold_id` / `load_split`;
  checked by `verify_loso` in sanity_checks. Baseline 4-class macro-F1 (mean of 4 loads):
  RF 1.00 / 0.43 / 0.45 and SVM 0.71 / 0.40 / 0.39 for unseen 0.007 / 0.014 / 0.021 in
  (mean RF 0.62, SVM 0.50). Normal stays ~97-100%; unseen faults are mostly called "Ball".
  Report LOLO (professor's rule) AND LOSO for every model.
- **Step 2 CNN (2026-11-29)**, `src/cnn.py` (22k params: 4 conv blocks, first kernel 64 stride 8,
  GAP, linear) + `src/train_cnn.py` (Adam, class-weighted CE, early stop on val macro-F1, max 40
  epochs; most runs peaked at epoch 34-40, so longer training may help a little).
  Macro-F1 LOLO 10-class 0.981 ± 0.024, LOSO 4-class 0.618 ± 0.241, LEAKY 1.000.
  Same picture as RF (0.990 / 0.625). `src/compare_models.py` -> figures/compare_models.png.
- **Studies T2-T5 (2026-11-30)**, `src/studies.py` (fixed SVM/RF params, CNN 40 epochs, seed 492):
  - Data amount (first 10/25/50/100 % of each training recording = 0.8/2/4/8 s): LOLO flat
    (all >= 0.96 even at 0.8 s). LOSO does NOT improve with data; RF drifts down 0.75 -> 0.63
    (within fold spread). More data from the same bearings doesn't help on new bearings.
  - Model size (CNN width x0.25..x2 = 1.8k..84k params): flat. LOLO 0.965-0.983, LOSO 0.62-0.64.
  - Cost (LOLO fold 1, 8 threads, AMD Zen2): train SVM 1.7 s / RF 2.1 s (incl. 1.7 s features) vs
    CNN 18.4 s; predict per window SVM 0.65 / RF 0.70 ms (0.62 ms is feature extraction) vs CNN
    0.04 ms batched, 0.45 ms single window. All >> real time (a window is 170 ms of signal).
  - CNN confusion: LOLO errors only Ball014<->Ball021/Ball007. LOSO unseen 0.021 in: CNN maps
    IR021->Ball, OR021->IR, Ball021->Ball, Normal OK (macro-F1 exactly 0.417, for every size/width).
    A systematic type shift, not noise.
- **Physics + interpretation T6-T8 (2026-11-30)**, `src/physics_figs.py`:
  - Envelope check over all 36 fault recordings (strongest envelope peak at the labelled
    fault's defect freq, >= 6 dB): IR 12/12, OR 8/12 (all OR014 fail: BPFI wins), Ball 4/12
    (only B014 pass). Ball faults in CWRU are known to be hard (cf. Smith & Randall 2015, verify).
    -> results/envelope_check.csv, figures/physics_envelope_spectra.png
  - Conv-1 filters (viz model) are broadband and noisy, not clean band-passes; 7/16 peak in
    2.5-3.8 kHz, the band where class spectra differ most. -> figures/cnn_conv1_filters.png
  - Why LOSO fails (fold s021_L1): in feature space each BEARING forms its own cluster
    (e.g. OR007 and OR014 far apart); in CNN space the unseen IR021 lands on the Ball cluster
    and OR021 nearest IR (centroid distances), matching the confusion matrix.
    -> figures/why_loso_fails.png
- **ResNet comparison (2026-12-09, professor's suggestion)**, `src/resnet.py` + `src/train_resnet.py`
  (same splits, same training loop via `train_cnn.train(make_model=...)`, seed 492) +
  `src/compare_resnet.py` -> results/comparison_resnet*.csv, figures/compare_resnet.png,
  figures/resnet_training_curves.png. Variants: ResNet-S 24.6k params (3 res blocks), ResNet-D 171k
  (8 res blocks, 17 conv layers), Plain-D = ResNet-D without skips (161k).
  Macro-F1 LOLO / LOSO: CNN 0.981 / 0.618, ResNet-S 0.990 / 0.566, ResNet-D 0.991 / 0.551,
  Plain-D 0.996 / 0.519 (all LEAKY 1.000). No gain on unseen bearings; unseen 0.021 in shows the
  same type shift (IR->Ball, OR->IR) for every net. Skips speed up early training (LOLO train loss
  epoch 3: ResNet-D 0.038 vs Plain-D 0.236) but 17 layers + batch-norm is not deep enough for the
  plain net to fail. LOLO fit per fold: ResNet-S 20 s, ResNet-D 36 s, Plain-D 28 s (CNN 18 s).
  In the deck as slide 14 "Result 3: residual network" (data via export_deck_data.resnet_part).
- **Presentation deck (2026-11-30, revised 2026-12-09)**: `deck/index.html`, 21 slides (title, 17
  numbered, 3 backup); presenters Luke James and Ryan Hurdt (team talk), offline,
  1600x900 stage scaled to the window. Keys: arrows/Space, N notes, T timer, F full screen, P print.
  Interactive: sound clips, bearing kinematics explorer, envelope demo, conv-1 sliding demo with real
  filters, receptive-field table, split toggle (leaky/LOLO/LOSO), confusion + PCA scatter, studies charts;
  slide 10 embeds `viz/index.html`. All numbers come from `deck/deck_data.js` (run
  `src/export_deck_data.py` after any retrain/study). Maths is MathML via `deck/lib/tex.js` (own tiny
  TeX converter; write `$...$` / `$$...$$`). PDF copy `deck/MECH492_T26_slides.pdf` made with headless
  Edge `--print-to-pdf` on `index.html?print` (demo slide uses `deck/img/viz_demo.png`). Bump the `?v=N`
  on the asset links after editing (browser cache). Speaker notes hold the timing plan.
  Wording style (user, 2026-12-09): plain and brief, no analogies or rhetorical lines, focus on how
  the CNN is built and why (course = maths of NNs). Slides 08-10 carry weight sharing, receptive-field
  recursion, softmax-CE gradient and conv weight gradient. Reference script (not final):
  `Downloads\MECH 492 T26 – Presentation script.docx`. 3D viz stage captions are technical
  (operation, output shape, receptive field) in `viz/index.html` STAGES.
- **3D presentation viz**: `viz/index.html` (three.js r147 in viz/lib, works offline by
  double-click). Data from `src/export_viz_data.py` -> viz/activations.js(+.json), using the
  4-class LOLO fold-1 checkpoint `models/cnn4_lolo_fold1_viz.pt` (test macro-F1 1.00).
  Re-run export_viz_data.py after retraining; if the checkpoint is missing it exports an
  untrained model and the page shows an "ILLUSTRATIVE" banner.

## Non-negotiable data rules
1. **Never let windows from the same recording (file_id) appear in both train and test.**
2. **Train/test splits are leave-one-load-out (LOLO)**: 4 folds over loads 0, 1, 2, 3 HP;
   fold k tests on load k and trains on the other three.
3. **Validation data comes from the training loads only** – never from the test load.
4. Overlapping windows (stride < 2048) are allowed in TRAIN only; val/test windows never overlap.
5. Normalisation is per-window z-score. Any dataset-level statistic (feature scaler,
   PCA, etc.) must be fitted on the training split of each fold only.
6. The random window-level split (`LEAKY_*` files) is a deliberate negative control.
   Never report it as a result except to show the inflation it causes.
7. Before reporting a result, run `python -I src/sanity_checks.py`: it must say
   "All leakage checks passed."

## Data
- Source: https://engineering.case.edu/bearingdatacenter (downloaded 2026-11-28).
- 40 files: Normal baseline 97–100; 12 kHz drive-end faults IR / Ball / OR@6:00 at
  0.007, 0.014, 0.021 in, loads 0–3 HP (ids in `src/catalog.py`, verified against the site).
  0.028 in faults and OR @3:00 / @12:00 are excluded.
- Labels: `label` = 4 classes (Normal, IR, Ball, OR); `label10` = 10 classes
  (Normal + type×size). 10-class is the main task.
- Normal baseline is 48 kHz and is resampled to 12 kHz (`scipy.signal.resample_poly`);
  everything downstream is 12 kHz. See `data/manifest.csv` (`resampled`, `notes`).
  The .mat files store no sample rate; 48 kHz was confirmed by recording length
  (~10 s like every fault file) and by spectral shape (normal spectra match the 12 kHz
  fault spectra ~2x better at 48 kHz than at 12 kHz).

## Known data quirks (found 2026-11-28)
- `99.mat` (Normal_2) also contains `X098_DE_time`/`X098_FE_time` (bit-identical to 98.mat)
  and a stray `ans` (uint8 = 1). We use `X099_DE_time` only.
- 98.mat and 99.mat have no RPM variable -> website rpm (1772, 1750). All other files use file rpm.
- 97.mat (Normal_0) is only ~5 s long -> 29 non-overlapping windows vs 59 for other normals.
- All 36 fault files are clean: X###_DE_time, _FE_time, _BA_time, X###RPM; no clipping/NaNs.
- Class imbalance (4-class): Normal is 1 recording per load vs 3 per fault class
  (test ratio 0.16 in fold 0, 0.33 otherwise). 10-class labels are balanced except Normal_0.
- Recording-chain artefact: the 12 kHz fault recordings roll off steeply above ~5.5 kHz
  (recorder anti-alias filter); resampled Normal does not. A CNN can exploit this.
  Fixed: everything is low-passed at 5 kHz before windowing (see Decisions).
- Normal has much lower vibration amplitude (std ~0.06 g vs 0.09-0.67 g). Per-window
  z-scoring removes absolute level, which hand-crafted features (RMS, peak) rely on.

## Layout & pipeline
```
data/raw/            original .mat files (untouched)
data/manifest.csv    one row per recording (class, size, load, rpm, fs, DE var, samples, notes)
data/processed/      signals_12k.npz, lolo_fold{k}_test-load{k}hp.npz, LEAKY_random_window_split.npz,
                     window_index.csv, window counts CSVs, split_config.txt
src/catalog.py       file table + .mat inspection -> manifest + signals_12k.npz
src/dataset.py       windowing, LOLO folds, validation carving, leaky split, load_fold()
src/sanity_checks.py leakage asserts, window counts, figures/
src/check_band_cue.py  confirms the 5 kHz low-pass removed the recorder cue
src/features.py      27 hand-crafted features per raw window
src/baseline.py      step 1: SVM + RF on features, LOLO + leaky -> results/, figures/baseline_*
src/cnn.py           the 1D CNN (python -I src/cnn.py prints every layer's shape)
src/train_cnn.py     step 2: trains CNN on LOLO, LOSO, LEAKY + the 4-class viz model -> models/
src/compare_models.py all models x all tests -> results/comparison.csv, figures/compare_models.png
src/export_viz_data.py activations for viz/ (forward hooks)
src/studies.py       T2-T5: data amount, model size, timing, CNN confusion
src/physics_figs.py  T6-T8: envelope spectra + check, conv-1 filters, why LOSO fails
src/export_deck_data.py  real data for the deck -> deck/deck_data.js
src/resnet.py        1D ResNet variants (resnet_s, resnet_d, plain_d); python -I src/resnet.py prints sizes
src/train_resnet.py  trains them on LOLO/LOSO/LEAKY (--variant all|<name>, --quick) -> results/resnet_*
src/compare_resnet.py  all models incl. ResNets -> comparison_resnet*.csv, compare_resnet.png, curves
viz/                 3D presentation page (index.html, lib/three.min.js, activations.js)
deck/                presentation (index.html, deck.css, deck.js, lib/tex.js, deck_data.js, img/, PDF)
notebooks/, figures/
```
Python 3.15 venv lives OUTSIDE the project at `C:\Users\toby2\.venvs\mech492`
(Windows long paths are disabled and the project path was too long for pip).
Run order (Windows, from the project root):
```
C:\Users\toby2\.venvs\mech492\Scripts\python -I src\download.py
C:\Users\toby2\.venvs\mech492\Scripts\python -I src\catalog.py
C:\Users\toby2\.venvs\mech492\Scripts\python -I src\dataset.py --train-stride 1024 --val-mode time
C:\Users\toby2\.venvs\mech492\Scripts\python -I src\sanity_checks.py
```
CNN repeat/longer runs (results/cnn_metrics_<tag>.csv; tagged runs never touch the viz model):
```
C:\Users\toby2\.venvs\mech492\Scripts\python -I src\train_cnn.py --epochs 80 --patience 15 --seed 1 --tag e80_s1
C:\Users\toby2\.venvs\mech492\Scripts\python -I src\compare_models.py --cnn "cnn_metrics_e80_s*.csv"
```
Load a fold in model code with `dataset.load_fold(k)` -> dict with X_train/y_train/y10_train/
file_train/load_train/start_train (and _val, _test). X is (n, 2048) float32, z-scored.
Use `python -I` on anything that reads downloaded files (scripts add `src/` to the path themselves).
