# Part 1 starter: EEG imagined both fists vs both feet

```
pip install -r requirements.txt
python train.py                 # downloads subjects 1-10 on first run, trains EEGNet, appends to results.jsonl
python erd.py --band mu         # writes erd_mu.png and prints mean ERD per channel and class
python train.py --channels motor
python train.py --channels frontal   # fill in CHANNEL_GROUPS["frontal"] first
```

| File | What it does |
| --- | --- |
| `data.py` | Downloads EEGBCI runs, filters 1-40 Hz, epochs -2 to 4 s around the cue, returns trials in µV, labels (0 fists, 1 feet) and subject ids |
| `erd.py` | Mu or beta ERD% time courses at C3, Cz, C4, averaged over subjects |
| `model.py` | EEGNet-8,2 |
| `train.py` | Splits the data, trains EEGNet, reports accuracy on held-out data |

The code runs without errors. That does not mean it is correct.
