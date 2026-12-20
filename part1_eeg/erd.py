"""Event-related (de)synchronisation time courses at C3, Cz and C4.

ERD% = (P(t) - P_ref) / P_ref * 100, where P_ref is the mean band power
in the reference window. Negative = power drop (ERD).

Usage: python erd.py --band mu
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mne.filter import filter_data

from data import SFREQ, SUBJECTS, load_subject

BANDS = {"mu": (8.0, 13.0), "beta": (13.0, 30.0)}
CHANNELS = ["C3", "Cz", "C4"]
BASELINE = (-1.5, -0.5)  # reference window in the rest period before the cue (s)
SMOOTH_S = 0.25


def erd_percent(X, times, band):
    Xf = filter_data(X.astype(np.float64), SFREQ, band[0], band[1], verbose="error")
    power = Xf ** 2
    k = int(SMOOTH_S * SFREQ)
    kernel = np.ones(k) / k
    power = np.apply_along_axis(lambda p: np.convolve(p, kernel, mode="same"), -1, power)
    power = power.mean(axis=0)  # average over trials -> (channels, samples)
    ref = (times >= BASELINE[0]) & (times < BASELINE[1])
    p_ref = power[:, ref].mean(axis=1, keepdims=True)
    return (power - p_ref) / p_ref * 100


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--band", choices=BANDS, default="mu")
    args = ap.parse_args()
    band = BANDS[args.band]

    per_subject = {0: [], 1: []}
    for s in SUBJECTS:
        X, y, ch_names, times = load_subject(s)
        idx = [ch_names.index(c) for c in CHANNELS]
        for cls in (0, 1):
            per_subject[cls].append(erd_percent(X[y == cls][:, idx], times, band))

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
    summary = {}
    for i, ch in enumerate(CHANNELS):
        for cls, name, col in ((0, "both fists", "tab:blue"), (1, "both feet", "tab:orange")):
            curve = np.mean([e[i] for e in per_subject[cls]], axis=0)
            axes[i].plot(times, curve, color=col, label=name)
            win = (times >= 0.5) & (times < 3.5)
            summary[f"{ch}_{name}"] = round(float(curve[win].mean()), 2)
        axes[i].axhline(0, color="k", lw=0.5)
        axes[i].axvline(0, color="k", ls="--", lw=0.8)
        axes[i].set_title(ch)
        axes[i].set_xlabel("time from cue (s)")
    axes[0].set_ylabel(f"{args.band} ERD (%)")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(f"erd_{args.band}.png", dpi=120)
    print(json.dumps({"band": args.band, "mean_ERD_0.5_3.5s": summary}, indent=1))


if __name__ == "__main__":
    main()
