"""Load PhysioNet EEGBCI imagined both-fists vs both-feet trials.

Returns trials in microvolts, labels (0 = both fists, 1 = both feet)
and the subject id of every trial.
"""
import numpy as np
import mne
from mne.datasets import eegbci

SUBJECTS = list(range(1, 11))

# Motor imagery runs: imagine opening and closing both fists (T1)
# or both feet (T2). Target shown at the top (fists) or bottom (feet).
# (Runs 5, 9, 13 are executed/real movement; 6, 10, 14 are imagined.)
RUNS = [6, 10, 14]

TMIN, TMAX = -2.0, 4.0  # seconds around the cue
L_FREQ, H_FREQ = 1.0, 40.0
SFREQ = 160.0


def load_subject(subject, runs=RUNS):
    files = eegbci.load_data(subject, runs, update_path=True, verbose="error")
    raws = []
    for f in files:
        raw = mne.io.read_raw_edf(f, preload=True, verbose="error")
        if raw.info["sfreq"] != SFREQ:
            raise ValueError(f"S{subject:03d} {f}: sfreq {raw.info['sfreq']}, expected {SFREQ}")
        raws.append(raw)
    raw = mne.concatenate_raws(raws, verbose="error")
    eegbci.standardize(raw)  # "C3.." -> "C3"
    raw.filter(L_FREQ, H_FREQ, fir_design="firwin", verbose="error")

    events, _ = mne.events_from_annotations(raw, event_id=dict(T1=1, T2=2), verbose="error")
    epochs = mne.Epochs(raw, events, event_id=dict(fists=1, feet=2), tmin=TMIN, tmax=TMAX,
                        baseline=None, preload=True, verbose="error")
    X = epochs.get_data(units="uV").astype(np.float32)  # (trials, channels, samples)
    y = (epochs.events[:, 2] == 2).astype(np.int64)
    return X, y, epochs.ch_names, epochs.times


def load_all(subjects=SUBJECTS):
    Xs, ys, gs = [], [], []
    for s in subjects:
        X, y, ch_names, times = load_subject(s)
        Xs.append(X)
        ys.append(y)
        gs.append(np.full(len(y), s))
        print(f"S{s:03d}: {len(y)} trials ({(y == 0).sum()} fists, {(y == 1).sum()} feet)")
    return np.concatenate(Xs), np.concatenate(ys), np.concatenate(gs), ch_names, times
