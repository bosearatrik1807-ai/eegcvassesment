# Part 2: Computer Vision — Is the Mask Worn Correctly? — Answers

All numbers below come directly from files in `part2_cv/` (`data_audit.json`, `duplicate_candidates.csv`, `split_summary.json`, `eval_test_buggy/operating_point.json`, `eval_val/operating_point.json`, `eval_test/ap_per_class.json`, `eval_test/operating_point.json`, `eval_test_x0.5/operating_point.json`, `task2_4_stats.json`, `size_bin_recall.csv`, `landmarks_starter_analysis.json`, and `landmarks_analysis.json`). Training used `seed=0`.

---

## Task 2.1 — Audit the Data

1. **Box counts, image counts, and face size (`sqrt(box area)`, px) per class** (`data_audit.json`, 853 images, 4,072 boxes total, 0 XML/image size mismatches, 12 boxes 1 px out of bounds):

| Class | Boxes | Images | Min | p25 | Median | Mean | p75 | p90 | Max | `<32 px` | `32–96 px` | `>96 px` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `with_mask` | 3232 | 768 | 1.41 | 15.49 | 23.45 | 33.64 | 38.34 | 71.71 | 326.85 | 2164 | 871 | 197 |
| `without_mask` | 717 | 286 | 2.45 | 12.96 | 18.97 | 28.21 | 31.0 | 59.13 | 154.84 | 544 | 128 | 45 |
| `mask_weared_incorrect` | 123 | 97 | 5.0 | 18.5 | 29.39 | 40.47 | 49.05 | 92.41 | 183.0 | 67 | 45 | 11 |

2. **Duplicate and near-duplicate check** (`audit_data.py` → `duplicate_candidates.csv`, `duplicate_candidates.png`):
   - Checked exact duplicates via **SHA-256** and near-duplicates / same-scene bursts via **64-bit dHash** (`<= 6`), **horizontally flipped dHash** (`<= 4`), **64-bit DCT pHash** (`<= 8`), and **z-scored 32×32 grayscale cosine similarity** (`>= 0.92`).
   - Found **5 exact SHA-256 pairs** (`13/737`, `146/219`, `410/428`, `653/775`, `656/690`) and **31 candidate pairs total** forming **28 connected groups covering 58 images** (visually inspected in `duplicate_candidates.png`: exact/re-encoded duplicates, shifted crops like `222/359/656/690`, and same-person webcam bursts like `369/491` and `468/608`).
   - Updated `prepare_data.py` to build connected groups via union-find and keep every group wholly inside one split (`cross_split_duplicate_groups: 0` in `split_summary.json`).

3. **Group-stratified split** (`split.csv`, `split_summary.json`, 60/20/20 ratio, seed 0, balancing `mask_weared_incorrect` boxes first, then `without_mask`, then image count; also clips the 12 1-px out-of-bounds boxes to `[0, W] × [0, H]`):

| Split | Images | Total Boxes | `with_mask` | `without_mask` | `mask_weared_incorrect` |
|---|---:|---:|---:|---:|---:|
| `train` | 511 | 2449 | 1947 | 429 | 73 |
| `val` | 171 | 727 | 558 | 144 | 25 |
| `test` | 171 | 896 | 727 | 144 | 25 |

---

## Task 2.2 — Find the Bugs

| # | File & Defect | Evidence (from repo files) | Effect on Reported Numbers | Fix Commit |
|---|---|---|---|---|
| 1 | `prepare_data.py`: `to_yolo()` outputs top-left `(x1/W, y1/H)` instead of box center `((x1+x2)/2/W, (y1+y2)/2/H)`. | `bug1_yolo_box_shift.png` shows the decoded starter box shifted up-left onto the man's hair/ear while the true VOC box covers his face; `data_audit.json` (`bug1_to_yolo_shift`) reports mean IoU **`0.1429`** (exact theoretical `1/7`) across all 4,072 boxes and **`100.0%`** of boxes with `IoU < 0.5`. | **Severely downward**: corrupts every training label, collapsing localization and AP/recall. | `abc3feb` |
| 2 | `evaluate.py`: `fn` only counts GT faces detected *under another class* at `>= thr`, omitting faces never detected at all (or below `thr`). | In `eval_test_buggy/operating_point.json`, `without_mask` reports `TP=80, FN=0, n_gt=144` → `recall=1.0` (dropping 64 undetected faces), and `with_mask` reports `TP=654, FN=3, n_gt=727` → `recall=0.9954` (dropping 70 undetected faces). | **Strongly upward** on recall: shrinks the `TP + FN` denominator by ignoring missed detections. | `2fdb0d5` |
| 3 | `evaluate.py`: selects the confidence threshold directly on the evaluated split (tuning on `test` when `--split test`), with no option to apply fixed `val` thresholds. | Comparing `eval_test_buggy/operating_point.json` (test-tuned) against `eval_test/operating_point.json` (val-tuned via `--thresholds eval_val/operating_point.json`): `without_mask` picked `0.5621` on test (`precision=0.9091`) vs `0.3327` from val (`test precision=0.7724`, `-13.67 pp`). For `mask_weared_incorrect`, test picked `0.3751` (`17 TP, 1 FP, P=0.9444, R=0.68`) vs val `0.4695` (`16 TP, 0 FP, P=1.0, R=0.64`). | **Upward** (optimistic): leaks test labels into threshold tuning, guaranteeing `>= target` precision on test and hiding real-world miscalibration. | `475649c` |

---

## Task 2.3 — Train and Evaluate

Detector: COCO-pretrained `yolo11n.pt`, trained with `seed=0`, `epochs=25`, `imgsz=640`, `batch=8`, `device=mps` (`train_results.csv`; best val `mAP50=0.82839` at epoch 18, `mAP50-95=0.5449` at epoch 25).

**Test set results** (`eval_test/ap_per_class.json`, `eval_test/operating_point.json`, val-chosen thresholds):

| Class | AP@0.5 | AP@0.5:0.95 | Val-Chosen Threshold | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| `with_mask` | 0.9257 | 0.6208 | 0.4341 | 0.9175 | 0.8721 |
| `without_mask` | 0.7682 | 0.4508 | 0.3327 | 0.7724 | 0.6597 |
| `mask_weared_incorrect` | 0.7886 | 0.5845 | 0.4695 | 1.0 | 0.64 |
| **Overall mAP** | **0.8275** | **0.552** | — | — | — |

**Why overall mAP is a misleading headline for this product:**
`mAP` averages equally across all three classes and across all confidence thresholds, so a strong `with_mask` score (`AP50 = 0.9257`, 81.1% of test boxes) props up the headline even though `mask_weared_incorrect` (`AP50 = 0.7886`) is the product's primary class. Moreover, `mAP` measures ranking across the entire PR curve rather than precision/recall at a single deployed threshold, so it cannot tell you whether false alarms stay below 10% at the chosen operating point. For a costly-false-alarm product, per-class precision with a confidence interval (and recall at that threshold) matters far more than overall `mAP`.

---

## Task 2.4 — Choose the Operating Point (`mask_weared_incorrect`)

1. **Threshold selection:** **`0.4695`**, chosen on the **validation set** (`eval_val/operating_point.json`: `TP=11, FP=1, FN=14, n_gt=25, precision=0.9167, recall=0.44`) as the lowest threshold achieving `>= 90%` precision on `val`. Choosing it on `val` (not `test`) keeps the test evaluation unbiased (see `pr_curve_val_test.png`).
2. **Test performance at `thr = 0.4695`** (`task2_4_stats.json`):
   - Counts: **`TP = 16`, `FP = 0`, `FN = 9`** (`n_gt = 25`)
   - Precision: **`1.0`** (`16/16`), 95% Clopper-Pearson CI **`[0.7941, 1.0]`** (Wilson **`[0.8064, 1.0]`**)
   - Recall: **`0.64`** (`16/25`), 95% Clopper-Pearson CI **`[0.4252, 0.8203]`** (Wilson **`[0.4452, 0.7975]`**)
3. **Can you claim the 90% requirement is met?**
   **No.** Even with zero false positives (`16/16`), the 95% CI lower bound is **`0.7941`**, well below `0.90`, because `n_pred = 16` is too small. From `task2_4_stats.json` (`sample_size_for_90pct_precision_ci`):
   - At **0% error (100% precision)**: at least **`35` predicted positives** (`~55` GT boxes at 64% recall) for lower bound `0.90`.
   - At **95% true precision**: **`127` predicted positives** (`~199` GT boxes).
   - At **93% true precision**: **`363` predicted positives** (`~568` GT boxes).
4. **How undetected vs wrong-class faces count** (`mwi_error_breakdown` in `task2_4_stats.json`):
   - A **face never detected at all** (above `thr`) counts as **1 FN** (lowering recall, leaving precision unchanged). At `0.4695`, **`1`** of the `9` `mask_weared_incorrect` FNs was never detected above `thr`.
   - A **face detected with the wrong class** counts as **1 FN** for its true class (e.g., **`8`** of the `9` `mask_weared_incorrect` FNs: `6` predicted as `with_mask`, `2` as `without_mask`) **and** as **1 FP** for the wrongly predicted class (lowering the wrong class's precision).

---

## Task 2.5 — Small Faces

Recall per class per size bin at the fixed val-chosen thresholds (`size_bin_recall.csv`, `size_bin_recall.png`):

| Class | Bin | `n_gt` | Recall (`scale=1.0`) | Recall (`scale=0.5`) | Change |
|---|---|---:|---:|---:|---:|
| `with_mask` | `<32 px` | 470 | 0.817 (`384/470`) | 0.7426 (`349/470`) | `-0.0744` |
| `with_mask` | `32–96 px` | 213 | 0.9765 (`208/213`) | 0.9624 (`205/213`) | `-0.0141` |
| `with_mask` | `>96 px` | 44 | 0.9545 (`42/44`) | 0.9318 (`41/44`) | `-0.0227` |
| `without_mask` | `<32 px` | 112 | 0.6071 (`68/112`) | 0.4196 (`47/112`) | `-0.1875` |
| `without_mask` | `32–96 px` | 26 | 0.8077 (`21/26`) | 0.8077 (`21/26`) | `0.0` |
| `without_mask` | `>96 px` | 6 | 1.0 (`6/6`) | 1.0 (`6/6`) | `0.0` |
| `mask_weared_incorrect` | `<32 px` | 11 | 0.5455 (`6/11`) | 0.2727 (`3/11`) | `-0.2728` |
| `mask_weared_incorrect` | `32–96 px` | 13 | 0.6923 (`9/13`) | 0.6923 (`9/13`) | `0.0` |
| `mask_weared_incorrect` | `>96 px` | 1 | 1.0 (`1/1`) | 1.0 (`1/1`) | `0.0` |

Overall test recall (`eval_test/operating_point.json` vs `eval_test_x0.5/operating_point.json`) drops from `0.8721` → `0.8184` (`with_mask`), `0.6597` → `0.5139` (`without_mask`), and `0.64` → `0.52` (`mask_weared_incorrect`).

**What changes and why:** Almost the entire drop hits the **`<32 px` bin** (`mask_weared_incorrect` recall is halved from `0.5455` to `0.2727`; `without_mask` falls `-18.75 pp`), while `32–96 px` and `>96 px` stay virtually flat. Downscaling by `0.5` compresses `<32 px` faces to `<16 px` before detection, destroying high-frequency cues (nostrils, mask upper edge) that cannot be recovered when Ultralytics upscales back to `imgsz=640`.

---

## Task 2.6 — The Landmark Shortcut

1. **Crop margin and upscaling critique** (`landmarks_starter.csv` vs `landmarks.csv`):
   - Starter `landmarks.py` used `margin=0.25`, no border padding (clipping faces near image edges off-center), and unbounded `min_side=256` bicubic upscaling (blowing tiny `<15 px` faces up `17–40×` into blurry blobs).
   - Updated `landmarks.py` to `margin=0.45`, `cv2.BORDER_REPLICATE` square padding to keep faces centered (visible in `landmark_examples/with_mask_maksssksksss257_6.png` vs starter), and `--max-scale 8.0`.
   - Detection rates barely changed overall: starter `14/40`, `22/40`, `29/50` vs updated `15/40`, `25/40`, `27/50`.

2. **Per-class results** (`landmarks_analysis.json`, `landmarks_analysis.png`, `landmarks.csv`):

| Class | Found (All) | Found (`<32 px`) | Found (`>=32 px`) | `median size_px` (All / Found / Missed) |
|---|---:|---:|---:|---:|
| `with_mask` | `15/40` (`0.375`) | `7/30` (`0.2333`) | **`8/10` (`0.8`)** | `19.9 / 32.0 / 16.0` |
| `without_mask` | `25/40` (`0.625`) | `11/22` (`0.5`) | **`14/18` (`0.7778`)** | `29.45 / 36.2 / 15.0` |
| `mask_weared_incorrect` | `27/50` (`0.54`) | `10/27` (`0.3704`) | **`17/23` (`0.7391`)** | `26.55 / 48.3 / 19.8` |

   - **Confounding by size:** The lower overall `with_mask` rate (`0.375`) is purely due to more tiny `<32 px` faces in the random sample (`30/40`); for `>=32 px` faces, `with_mask` (`0.8`) is actually found *more* often than `without_mask` (`0.7778`) and `mask_weared_incorrect` (`0.7391`).
   - **Visibility / presence:** Completely empty (`None`) in MediaPipe Face Landmarker's output for all detected faces (`missing_or_empty_in_mediapipe_output`).
   - **Positions (`with_mask` vs `mask_weared_incorrect` AUROC):** Near chance across every feature — `nose_y: 0.5753`, `upper_lip_y: 0.5728`, `lower_lip_y: 0.5481`, `nose_to_upper_lip: 0.4062`, `lip_gap: 0.3889`. (The committed example images in `landmark_examples/` visibly place the red nose-tip and lip dots directly on top of solid white surgical masks.)

3. **Why this happens, and how to use landmarks properly:**
   MediaPipe Face Landmarker is a regression model trained to fit a rigid/articulated 478-point 3D face mesh template using global facial geometry (eyes, brow, head contour, cheeks), so when the lower face is occluded by a mask it still *infers and projects* nose-tip and lip coordinates onto the mask surface rather than reporting occlusion. Therefore landmark presence/position cannot classify mask wearing on its own. However, landmarks are genuinely useful for **geometric ROI alignment** (normalizing face pose/scale and pinpointing where the nose bridge, nostrils, and mouth *should* be). To combine them with an appearance model, align each detected face crop via eye/nose landmarks and extract a tight local patch around the predicted nose-and-mouth region, then feed that aligned patch (plus optionally a nose-region vs cheek/mask-region texture contrast map) into a dedicated lightweight CNN classifier trained to decide whether skin/nostrils or mask fabric covers the nose.
