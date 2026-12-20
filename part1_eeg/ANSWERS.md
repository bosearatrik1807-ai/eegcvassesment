# Part 1: EEG and Deep Learning — Answers

All numbers below come directly from files in `part1_eeg/` (`results.jsonl`, `baseline_train.log`, `audit_bugs.json`, `erd_mu.log`, `erd_mu_buggy.log`, `eog_decoder_results.json`, `eog_loso_check.json`, and `task1_4_stats.json`). Seed `0` was used for all runs.

---

## Task 1.1 — Find the Bugs

| # | File & Defect | Evidence (from repo files) | Effect on Result | Fix Commit |
|---|---|---|---|---|
| 1 | `data.py`: `RUNS = [5, 9, 13]` loads **executed** movement of both fists vs both feet instead of **imagined** movement (`[6, 10, 14]`). | PhysioNet `eegmmidb` maps Task 3 (real movement) to runs 5, 9, 13 and Task 4 (imagined) to runs 6, 10, 14. In `audit_bugs.json`, `0.5–3.5 s` signal RMS is `50.958 µV` (runs `[5, 9, 13]`) vs `43.03 µV` (runs `[6, 10, 14]`), and `C3_fists` / `C4_feet` mu ERD differ substantially between sets (450 trials each, same `T0`/`T1`/`T2` annotations). | **Upward** (optimistic): real movement produces stronger/cleaner motor patterns and potential movement/EMG artifacts than motor imagery, and invalidates the imagery task. | `e5966b8` |
| 2 | `erd.py`: `BASELINE = (0.0, 0.5)` uses the **post-cue** window as `P_ref` instead of a pre-cue rest period. | In `audit_bugs.json` (`bug2_erd_baseline`), `mean_ERD_0.0_0.5s` is pinned to `0.0%` under `(0.0, 0.5)` while under `(-1.5, -0.5)` the `0.0–0.5 s` window contains a cue-onset evoked burst (`+12.45%` to `+27.39%`), raising `mean_p_ref_uV2` (e.g., `Cz_both_feet`: `189.105` vs `157.119 µV²`). Visualized in `erd_mu_baseline_compare.png` and `erd_mu_buggy.png`. | **Downward** (more negative ERD%): inflated `P_ref` shifts the entire curve artificially negative (`Cz_both_feet` mean `0.5–3.5 s`: `-22.62%` buggy vs `-6.24%` fixed; `C3_both_feet`: `-14.69%` vs `-0.53%`). | `af30948` |
| 3 | `train.py`: channel standardisation (`mu`, `sd`) is computed on **all** data before splitting train/val/test. | In `audit_bugs.json` (`bug3_standardisation`), global vs train-only stats differ by up to `105.42%` in SD (`mean_rel_sd_diff_pct: 25.61%`, `max_abs_mu_diff_uV: 0.31 µV`). After train-only norm, test channel std averages `1.9303` (max `3.8906`) vs `1.5038` under global norm. | **Upward** (optimistic): leaks val/test amplitude distribution into training normalisation, hiding subject-to-subject scale shift. | `b1ef840` |
| 4 | `train.py`: uses random trial-level `train_test_split` instead of a subject-independent split. | Starter `results.jsonl` line 1 reports `"test_subjects": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]`; `audit_bugs.json` confirms `overlap_train_test: [1..10]` vs `[]` with `GroupShuffleSplit` (`train=[1, 2, 5, 6, 7, 10]`, `val=[4, 8]`, `test=[3, 9]`). | **Strongly upward** (optimistic): the model sees every test subject during training and can exploit subject-specific spatial/impedance/background signatures. | `cb71d53` |
| 5 | `train.py`: selects `best_state` using `test_acc > best_acc` instead of `val_acc > best_acc`. | In `baseline_train.log` / `audit_bugs.json` (`bug5_checkpoint_selection`), `best_by_test` picks epoch `24` (`val=0.694`, `test=0.700`), whereas `best_by_val_first` picks epoch `1` (`val=0.722`, `test=0.567`), a `+0.133` gap (max-val tied epochs 1, 9, 14, 15, 16 had `test` `0.567–0.656`). | **Upward** (optimistic): peeking at the test set across 30 epochs picks the luckiest checkpoint on test. | `b519987` |

**Accuracy before vs after all fixes** (`results.jsonl`, seed 0):
- **Before (starter, `--channels all`)**: `test_acc = 0.7` (`n_test = 90`, `test_subjects = [1..10]`, `best_epoch = 24`).
- **After all 5 fixes (`--channels all`)**: `val_acc = 0.7444`, `test_acc = 0.5111` (`n_test = 90`, `test_subjects = [3, 9]`, `best_epoch = 6`).

---

## Task 1.2 — Mu ERD (`erd.py --band mu`)

From `erd_mu.log` and `erd_mu.png` (mean mu ERD% over `0.5–3.5 s`, baseline `-1.5 to -0.5 s`, imagined runs `[6, 10, 14]`):
- **C3**: `both fists = -12.69%`, `both feet = -0.53%`
- **C4**: `both fists = -8.37%`, `both feet = -5.87%`
- **Cz**: `both fists = -3.16%`, `both feet = -6.24%`

This matches motor-cortex somatotopy: lateral electrodes C3 and C4 sit directly over the left and right hand areas on the convexity of the precentral gyrus, so bilateral fists imagery produces the strongest sustained mu desynchronisation at C3 (and stronger ERD than feet at both C3 and C4), whereas midline Cz shows stronger mu ERD for both feet (`-6.24%`) than for both fists (`-3.16%`). Cz is weaker in absolute magnitude than C3/C4 because the foot/leg representation lies deep inside the interhemispheric fissure on the medial wall (paracentral lobule), farther from the scalp and with less radially oriented dipoles. Grand-averaging over 10 subjects with a fixed `8–13 Hz` band and no spatial filtering (e.g., Laplacian/CAR) further blurs and weakens the focal midline foot ERD. (The large positive spike around `0.2–0.4 s` across all three channels reflects cue-onset evoked activity and transient eye-movement artifacts rather than motor imagery.)

---

## Task 1.3 — What Is the Model Using?

1. **Non-brain signal, electrodes, and time window:**
   - **Signal:** **Vertical electrooculogram (VEOG)** / vertical saccade and blink artifacts caused by looking upward (fists target) vs downward (feet target) when the cue appears.
   - **Electrodes:** Frontopolar and anterior-frontal electrodes closest to the eyes: `Fp1`, `Fpz`, `Fp2`, `AF7`, `AF3`, `AFz`, `AF4`, `AF8` (and nearby frontal electrodes `F7–F8`).
   - **Time window:** Beginning around `~0.15–0.5 s` after the cue (saccade onset). In `eog_decoder_results.json` / `eog_erp.png`, the grand-average fists-minus-feet difference peaks at **`0.438–0.444 s`** with opposite-polarity deflections reaching **`+34.2 µV` (`Fp1`), `+31.65 µV` (`Fpz`), and `+32.31 µV` (`Fp2`)** (followed by a high-pass filter rebound around `1.0–1.3 s`).

2. **Frontal-only vs all-channel EEGNet** (`results.jsonl`, 17-channel `frontal` = `Fp1, Fpz, Fp2, AF7, AF3, AFz, AF4, AF8, F7, F5, F3, F1, Fz, F2, F4, F6, F8`, matched in size to 17-channel `motor`):
   - `--channels all` (64 ch): `val_acc = 0.7444`, `test_acc = 0.5111` (`best_epoch = 6`)
   - `--channels frontal` (17 ch): `val_acc = 0.7333`, `test_acc = 0.5222` (`best_epoch = 2`)
   - `--channels motor` (17 ch): `val_acc = 0.7667`, `test_acc = 0.5778` (`best_epoch = 10`)
   - Frontal channels alone nearly match all 64 channels on `val` (`0.7333` vs `0.7444`) and slightly beat `all` on `test` (`0.5222` vs `0.5111`), showing that frontal non-motor activity carries comparable decodable variance to the full montage.

3. **Classical (non-DL) decoder on VEOG only** (`eog_decoder.py` -> `eog_decoder_results.json`, exact same held-out subjects `[3, 9]`, majority-class test chance = `0.5111`):
   - `logreg_fp_mean_3feat` (3 window-mean voltages from `avg(Fp1, Fpz, Fp2)`): `val_acc = 0.7667`, `test_acc = 0.5889` (`53/90`, one-sided binomial `p = 0.056672`; `S003: 0.5556`, `S009: 0.6222`).
   - `logreg_fp_af_32feat` (4 window features × 8 `Fp`/`AF` channels): `val_acc = 0.7111`, `test_acc = 0.5778` (`52/90`, `p = 0.085121`; `S003: 0.5556`, `S009: 0.6`).
   - Across all 10 subjects via leave-one-subject-out CV (`eog_loso_check.json`), `logreg_fp_mean_3feat` averages **`0.6378`** (up to `0.8444` on `S004` and `0.7333` on `S010`). Notably, `9/10` subjects show positive `Fpz` fists-minus-feet differences in `0.15–0.6 s`; the two test subjects `S003` (`+1.5 µV`) and `S009` (`-1.2 µV`) happen to have the smallest VEOG asymmetry, explaining why both `frontal` and `all` models score near chance on `[3, 9]` while scoring `0.73–0.77` on `val` (`S004: +26.78 µV`, `S008: +13.01 µV`).

---

## Task 1.4 — Short Answers

1. **Is 58% on 45 trials above chance?**
   No. From `task1_4_stats.json`, 58% of 45 trials is `26/45 = 0.5778`; an exact binomial test against `p = 0.5` gives one-sided `p = 0.1856` (two-sided `p = 0.3713`), well above `0.05`. With 45 trials (`SD = 0.0745`), you need at least `29/45 = 64.44%` (one-sided) or `30/45 = 66.67%` (two-sided) to reject chance at `α = 0.05`.

2. **What does EEGNet's depthwise layer (`Conv2d(F1, F1*D, (n_ch, 1), groups=F1)`) learn, in EEG terms?**
   For each of the `F1` narrowband temporal/frequency filters learned in the first layer, it learns `D` **frequency-specific spatial filters** (weighted linear combinations across all `n_ch` electrodes, analogous to Common Spatial Patterns). These isolate the topographic scalp projections of task-relevant cortical sources while attenuating noise and irrelevant channels.

3. **One change to stop a model from using the Task 1.3 signal:**
   Replace the top/bottom spatial target cues with a **central, non-spatial symbolic cue** (e.g., color, shape, letter, or auditory tone) while instructing subjects to maintain gaze on a central fixation cross.
