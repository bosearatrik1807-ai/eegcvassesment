"""Task 1.3.3: Classical (non-DL) decoder using only frontal vertical-EOG features.

Uses the exact same subject-independent split as fixed train.py (GroupShuffleSplit,
seed=0: 6 train / 2 val / 2 test subjects). Also saves eog_erp.png showing the
grand-average frontal ERP (both fists vs both feet) and the time window of the
eye-movement deflection after the cue.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data import load_all

# Frontopolar / anterior-frontal channels closest to the eyes (VEOG pickup)
EOG_CHANNELS = ["Fp1", "Fpz", "Fp2", "AF7", "AF3", "AFz", "AF4", "AF8"]


def extract_veog_features(X, ch_names, times, channels):
    """Simple hand-made time-domain features targeting saccade/VEOG deflections."""
    idx = [ch_names.index(c) for c in channels]
    Xf = X[:, idx, :]  # (n_trials, n_ch, n_times)
    # Windows relative to cue onset (s)
    w_pre = (times >= -0.5) & (times < 0.0)
    w_sacc1 = (times >= 0.15) & (times < 0.5)
    w_sacc2 = (times >= 0.5) & (times < 1.0)
    w_late = (times >= 1.0) & (times < 2.0)

    # Baseline-relative mean amplitude in post-cue windows (signed voltage = gaze direction)
    pre_mean = Xf[:, :, w_pre].mean(axis=2)
    f1 = Xf[:, :, w_sacc1].mean(axis=2) - pre_mean
    f2 = Xf[:, :, w_sacc2].mean(axis=2) - pre_mean
    f3 = Xf[:, :, w_late].mean(axis=2) - pre_mean
    # Peak-to-peak / max-min amplitude in saccade window
    f4 = Xf[:, :, w_sacc1].max(axis=2) - Xf[:, :, w_sacc1].min(axis=2)
    return np.concatenate([f1, f2, f3, f4], axis=1)


def extract_avg_veog_features(X, ch_names, times, channels):
    """Even simpler: 3 scalar features from the mean of Fp1/Fpz/Fp2 (signed deflections)."""
    idx = [ch_names.index(c) for c in channels]
    sig = X[:, idx, :].mean(axis=1)  # (n_trials, n_times)
    pre = sig[:, (times >= -0.5) & (times < 0.0)].mean(axis=1, keepdims=True)
    sig = sig - pre
    windows = [(0.15, 0.5), (0.5, 1.0), (1.0, 2.0)]
    return np.stack([sig[:, (times >= a) & (times < b)].mean(axis=1) for a, b in windows], axis=1)


def main():
    X, y, groups, ch_names, times = load_all()

    # Exact same subject-independent split as fixed train.py (seed=0)
    gss_te = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=0)
    trva_idx, te_idx = next(gss_te.split(X, y, groups))
    gss_va = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=0)
    tr_rel, va_rel = next(gss_va.split(X[trva_idx], y[trva_idx], groups[trva_idx]))
    tr_idx, va_idx = trva_idx[tr_rel], trva_idx[va_rel]

    # Save grand-average ERP plot at Fpz, Fp1, Fp2, Cz to visualize the VEOG time window
    plot_chs = ["Fp1", "Fpz", "Fp2", "Cz"]
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.4), sharey=True)
    win_peak = (times >= 0.0) & (times <= 2.0)
    erp_stats = {}
    for i, ch in enumerate(plot_chs):
        ci = ch_names.index(ch)
        for cls, label, col in ((0, "both fists (top)", "tab:blue"), (1, "both feet (bottom)", "tab:orange")):
            # Subject-averaged ERP so each subject contributes equally
            subj_means = [X[(groups == s) & (y == cls), ci, :].mean(axis=0) for s in np.unique(groups)]
            curve = np.mean(subj_means, axis=0)
            axes[i].plot(times, curve, color=col, label=label)
        diff = (
            np.mean([X[(groups == s) & (y == 0), ci, :].mean(axis=0) for s in np.unique(groups)], axis=0)
            - np.mean([X[(groups == s) & (y == 1), ci, :].mean(axis=0) for s in np.unique(groups)], axis=0)
        )
        pk_i = np.argmax(np.abs(diff[win_peak]))
        pk_t = float(times[win_peak][pk_i])
        pk_v = float(diff[win_peak][pk_i])
        erp_stats[ch] = {"peak_diff_time_s": round(pk_t, 3), "peak_diff_uV": round(pk_v, 2)}
        axes[i].axhline(0, color="k", lw=0.5)
        axes[i].axvline(0, color="k", ls="--", lw=0.8)
        axes[i].set_title(ch)
        axes[i].set_xlabel("time from cue (s)")
    axes[0].set_ylabel("amplitude (uV)")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("eog_erp.png", dpi=120)
    plt.close(fig)

    # Model A: Logistic regression on frontal (Fp/AF) VEOG hand-made features
    F_all = extract_veog_features(X, ch_names, times, EOG_CHANNELS)
    # Model B: Minimal 3-feature logistic regression on mean(Fp1, Fpz, Fp2)
    F_min = extract_avg_veog_features(X, ch_names, times, ["Fp1", "Fpz", "Fp2"])

    results = {
        "train_subjects": sorted(int(s) for s in np.unique(groups[tr_idx])),
        "val_subjects": sorted(int(s) for s in np.unique(groups[va_idx])),
        "test_subjects": sorted(int(s) for s in np.unique(groups[te_idx])),
        "n_train": int(len(tr_idx)),
        "n_val": int(len(va_idx)),
        "n_test": int(len(te_idx)),
        "chance_acc": round(float(max((y[te_idx] == 0).mean(), (y[te_idx] == 1).mean())), 4),
        "erp_peak_fists_minus_feet": erp_stats,
        "decoders": {},
    }

    for name, F, desc in (
        ("logreg_fp_af_32feat", F_all, "LogisticRegression on 4 window features x 8 frontal channels (Fp1/z/2, AF7/3/z/4/8)"),
        ("logreg_fp_mean_3feat", F_min, "LogisticRegression on 3 window mean voltages of avg(Fp1, Fpz, Fp2)"),
    ):
        best_c, best_val = 1.0, -1.0
        for C in (0.01, 0.1, 1.0, 10.0):
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=1000, random_state=0))
            clf.fit(F[tr_idx], y[tr_idx])
            va_acc = float((clf.predict(F[va_idx]) == y[va_idx]).mean())
            if va_acc > best_val:
                best_val, best_c = va_acc, C
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=best_c, max_iter=1000, random_state=0))
        clf.fit(F[tr_idx], y[tr_idx])
        pred_te = clf.predict(F[te_idx])
        correct = int((pred_te == y[te_idx]).sum())
        n_te = int(len(te_idx))
        te_acc = correct / n_te
        pval = float(binomtest(correct, n_te, p=0.5, alternative="greater").pvalue)
        # Also evaluate per-test-subject accuracy
        per_subj = {}
        for s in sorted(np.unique(groups[te_idx])):
            m = groups[te_idx] == s
            per_subj[f"S{int(s):03d}"] = round(float((pred_te[m] == y[te_idx][m]).mean()), 4)
        results["decoders"][name] = {
            "description": desc,
            "n_features": int(F.shape[1]),
            "selected_C": best_c,
            "val_acc": round(best_val, 4),
            "test_correct": correct,
            "test_n": n_te,
            "test_acc": round(te_acc, 4),
            "binom_p_gt_0.5": round(pval, 6),
            "per_test_subject_acc": per_subj,
        }

    with open("eog_decoder_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
