# Part 1: EEG Imagined Both Fists vs Both Feet

Setup:
```bash
pip install -r requirements.txt
```

Commands to reproduce every number and figure in `ANSWERS.md` (all seed `0`):
```bash
python erd.py --band mu > erd_mu.log                  # writes erd_mu.png and erd_mu.log
python eog_decoder.py > eog_decoder.log               # writes eog_decoder_results.json and eog_erp.png
python train.py --channels all > train_all_fixed.log  # appends to results.jsonl
python train.py --channels frontal > train_frontal_fixed.log
python train.py --channels motor > train_motor_fixed.log
python task1_4_stats.py                               # writes task1_4_stats.json
```

Notes:
- `audit_bugs.py` requires PhysioNet runs `[5, 9, 13]` and `[6, 10, 14]` and generates `audit_bugs.json` and `erd_mu_baseline_compare.png`.
- `baseline_train.log`, `erd_mu_buggy.log`, `erd_mu_buggy.png`, and line 1 of `results.jsonl` preserve the starter (unfixed) outputs for Task 1.1 comparison.
- `eog_loso_check.json` records the leave-one-subject-out check of the classical VEOG decoder across all 10 subjects.
