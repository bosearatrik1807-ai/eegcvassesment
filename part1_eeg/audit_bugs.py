"""Collect quantitative evidence for the 5 starter bugs in part1_eeg.

Saves structured evidence to audit_bugs.json and a baseline-comparison plot
to erd_mu_baseline_compare.png. Runs without modifying starter behavior.
"""
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
from mne.datasets import eegbci
from mne.filter import filter_data
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from data import L_FREQ, H_FREQ, SFREQ, SUBJECTS, TMAX, TMIN, load_subject

EXEC_RUNS = [5, 9, 13]
IMAG_RUNS = [6, 10, 14]
CHANNELS_ERD = ["C3", "Cz", "C4"]
MU_BAND = (8.0, 13.0)
SMOOTH_S = 0.25


def erd_with_baseline(X, times, band, baseline):
    Xf = filter_data(X.astype(np.float64), SFREQ, band[0], band[1], verbose="error")
    power = Xf ** 2
    k = int(SMOOTH_S * SFREQ)
    kernel = np.ones(k) / k
    power = np.apply_along_axis(lambda p: np.convolve(p, kernel, mode="same"), -1, power)
    power = power.mean(axis=0)  # (channels, samples)
    ref = (times >= baseline[0]) & (times < baseline[1])
    p_ref = power[:, ref].mean(axis=1, keepdims=True)
    return (power - p_ref) / p_ref * 100.0, p_ref.squeeze(-1), power


def load_dataset(runs):
    Xs, ys, gs = [], [], []
    for s in SUBJECTS:
        X, y, ch_names, times = load_subject(s, runs=runs)
        Xs.append(X)
        ys.append(y)
        gs.append(np.full(len(y), s))
    return np.concatenate(Xs), np.concatenate(ys), np.concatenate(gs), ch_names, times


def main():
    out = {}

    # Load both executed [5, 9, 13] and imagined [6, 10, 14] runs
    X_exec, y_exec, g_exec, ch_names, times = load_dataset(EXEC_RUNS)
    X_imag, y_imag, g_imag, _, _ = load_dataset(IMAG_RUNS)
    idx_erd = [ch_names.index(c) for c in CHANNELS_ERD]
    win_post = (times >= 0.5) & (times < 3.5)
    win_early = (times >= 0.0) & (times < 0.5)
    win_precue = (times >= -1.5) & (times < -0.5)

    # Check raw annotation strings on S001 for both run sets
    exec_f = eegbci.load_data(1, [5], update_path=True, verbose="error")[0]
    imag_f = eegbci.load_data(1, [6], update_path=True, verbose="error")[0]
    raw_e = mne.io.read_raw_edf(exec_f, preload=False, verbose="error")
    raw_i = mne.io.read_raw_edf(imag_f, preload=False, verbose="error")

    # 1. Evidence for Bug 1: RUNS [5, 9, 13] (executed) vs [6, 10, 14] (imagined)
    exec_rms = float(np.sqrt(np.mean(X_exec[:, :, win_post] ** 2)))
    imag_rms = float(np.sqrt(np.mean(X_imag[:, :, win_post] ** 2)))
    exec_mu_erd, imag_mu_erd = {}, {}
    for cls, cname in ((0, "fists"), (1, "feet")):
        e_curves, i_curves = [], []
        for s in SUBJECTS:
            me = (g_exec == s) & (y_exec == cls)
            mi = (g_imag == s) & (y_imag == cls)
            ec, _, _ = erd_with_baseline(X_exec[me][:, idx_erd], times, MU_BAND, (-1.5, -0.5))
            ic, _, _ = erd_with_baseline(X_imag[mi][:, idx_erd], times, MU_BAND, (-1.5, -0.5))
            e_curves.append(ec)
            i_curves.append(ic)
        e_mean = np.mean(e_curves, axis=0)
        i_mean = np.mean(i_curves, axis=0)
        for ci, ch in enumerate(CHANNELS_ERD):
            exec_mu_erd[f"{ch}_{cname}"] = round(float(e_mean[ci, win_post].mean()), 2)
            imag_mu_erd[f"{ch}_{cname}"] = round(float(i_mean[ci, win_post].mean()), 2)

    out["bug1_runs"] = {
        "starter_runs": EXEC_RUNS,
        "imagined_runs": IMAG_RUNS,
        "n_trials_exec": int(len(y_exec)),
        "n_trials_imag": int(len(y_imag)),
        "s001_r05_annotations_unique": sorted(set(raw_e.annotations.description)),
        "s001_r06_annotations_unique": sorted(set(raw_i.annotations.description)),
        "exec_rms_uV_0.5_3.5s": round(exec_rms, 3),
        "imag_rms_uV_0.5_3.5s": round(imag_rms, 3),
        "exec_mean_mu_ERD_precue_ref": exec_mu_erd,
        "imag_mean_mu_ERD_precue_ref": imag_mu_erd,
        "ch_names": ch_names,
    }

    # 2. Evidence for Bug 2: erd.py BASELINE = (0.0, 0.5) vs (-1.5, -0.5) on imagined runs
    erd_comp = {}
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    for b_label, base, ls in (("buggy_(0.0,0.5)", (0.0, 0.5), "--"),
                              ("fixed_(-1.5,-0.5)", (-1.5, -0.5), "-")):
        erd_comp[b_label] = {"mean_ERD_0.5_3.5s": {}, "mean_ERD_0.0_0.5s": {}, "mean_p_ref_uV2": {}}
        for cls, cname, col in ((0, "both_fists", "tab:blue"), (1, "both_feet", "tab:orange")):
            curves, prefs = [], []
            for s in SUBJECTS:
                mi = (g_imag == s) & (y_imag == cls)
                c, pr, _ = erd_with_baseline(X_imag[mi][:, idx_erd], times, MU_BAND, base)
                curves.append(c)
                prefs.append(pr)
            mean_curve = np.mean(curves, axis=0)
            mean_pref = np.mean(prefs, axis=0)
            for ci, ch in enumerate(CHANNELS_ERD):
                key = f"{ch}_{cname}"
                erd_comp[b_label]["mean_ERD_0.5_3.5s"][key] = round(float(mean_curve[ci, win_post].mean()), 2)
                erd_comp[b_label]["mean_ERD_0.0_0.5s"][key] = round(float(mean_curve[ci, win_early].mean()), 2)
                erd_comp[b_label]["mean_p_ref_uV2"][key] = round(float(mean_pref[ci]), 3)
                axes[ci].plot(times, mean_curve[ci], color=col, ls=ls,
                              label=f"{cname.replace('_', ' ')} ({base[0]} to {base[1]} s)")
    for ci, ch in enumerate(CHANNELS_ERD):
        axes[ci].axhline(0, color="k", lw=0.5)
        axes[ci].axvline(0, color="k", ls=":", lw=0.8)
        axes[ci].axvspan(-1.5, -0.5, color="green", alpha=0.08, label="pre-cue ref" if ci == 0 else None)
        axes[ci].axvspan(0.0, 0.5, color="red", alpha=0.08, label="buggy ref" if ci == 0 else None)
        axes[ci].set_title(ch)
        axes[ci].set_xlabel("time from cue (s)")
    axes[0].set_ylabel("mu ERD (%)")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig("erd_mu_baseline_compare.png", dpi=120)
    plt.close(fig)
    out["bug2_erd_baseline"] = erd_comp

    # 3. Evidence for Bug 3: Standardisation before vs after split (on imagined runs, 0-4s)
    keep_t = (times >= 0.0) & (times <= 4.0)
    Xw = X_imag[:, :, keep_t]
    gss_te = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=0)
    trva_idx, te_idx = next(gss_te.split(Xw, y_imag, g_imag))
    gss_va = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=0)
    tr_rel, va_rel = next(gss_va.split(Xw[trva_idx], y_imag[trva_idx], g_imag[trva_idx]))
    tr_idx, va_idx = trva_idx[tr_rel], trva_idx[va_rel]

    mu_all = Xw.mean(axis=(0, 2), keepdims=True)
    sd_all = Xw.std(axis=(0, 2), keepdims=True)
    mu_tr = Xw[tr_idx].mean(axis=(0, 2), keepdims=True)
    sd_tr = Xw[tr_idx].std(axis=(0, 2), keepdims=True)
    X_te_global = (Xw[te_idx] - mu_all) / sd_all
    X_te_train = (Xw[te_idx] - mu_tr) / sd_tr
    out["bug3_standardisation"] = {
        "max_abs_mu_diff_uV": round(float(np.abs(mu_all - mu_tr).max()), 4),
        "mean_abs_mu_diff_uV": round(float(np.abs(mu_all - mu_tr).mean()), 4),
        "max_rel_sd_diff_pct": round(float((np.abs(sd_all - sd_tr) / sd_tr).max() * 100), 2),
        "mean_rel_sd_diff_pct": round(float((np.abs(sd_all - sd_tr) / sd_tr).mean() * 100), 2),
        "test_std_after_global_norm_mean": round(float(X_te_global.std(axis=(0, 2)).mean()), 4),
        "test_std_after_train_norm_mean": round(float(X_te_train.std(axis=(0, 2)).mean()), 4),
        "test_std_after_train_norm_max": round(float(X_te_train.std(axis=(0, 2)).max()), 4),
    }

    # 4. Evidence for Bug 4: Random trial split vs subject-independent GroupShuffleSplit
    idx = np.arange(len(y_imag))
    r_trva, r_te = train_test_split(idx, test_size=0.2, random_state=0, stratify=y_imag)
    r_tr, r_va = train_test_split(r_trva, test_size=0.2, random_state=0, stratify=y_imag[r_trva])
    out["bug4_split"] = {
        "random_split": {
            "train_subjects": sorted(int(s) for s in np.unique(g_imag[r_tr])),
            "val_subjects": sorted(int(s) for s in np.unique(g_imag[r_va])),
            "test_subjects": sorted(int(s) for s in np.unique(g_imag[r_te])),
            "overlap_train_test": sorted(int(s) for s in set(g_imag[r_tr]) & set(g_imag[r_te])),
            "n_train": int(len(r_tr)), "n_val": int(len(r_va)), "n_test": int(len(r_te)),
        },
        "group_split": {
            "train_subjects": sorted(int(s) for s in np.unique(g_imag[tr_idx])),
            "val_subjects": sorted(int(s) for s in np.unique(g_imag[va_idx])),
            "test_subjects": sorted(int(s) for s in np.unique(g_imag[te_idx])),
            "overlap_train_test": sorted(int(s) for s in set(g_imag[tr_idx]) & set(g_imag[te_idx])),
            "n_train": int(len(tr_idx)), "n_val": int(len(va_idx)), "n_test": int(len(te_idx)),
        },
    }

    # 5. Evidence for Bug 5: Checkpoint selection on test_acc vs val_acc (from baseline_train.log)
    rows = []
    if os.path.exists("baseline_train.log"):
        pat = re.compile(r"epoch\s+(\d+)\s+loss\s+([\d.]+)\s+val\s+([\d.]+)\s+test\s+([\d.]+)")
        for line in open("baseline_train.log"):
            m = pat.search(line)
            if m:
                rows.append({
                    "epoch": int(m.group(1)),
                    "loss": float(m.group(2)),
                    "val": float(m.group(3)),
                    "test": float(m.group(4)),
                })
    if rows:
        best_by_test = max(rows, key=lambda r: r["test"])
        max_val = max(r["val"] for r in rows)
        val_tied = [r for r in rows if r["val"] == max_val]
        best_by_val_first = val_tied[0]
        out["bug5_checkpoint_selection"] = {
            "source": "baseline_train.log",
            "best_by_test": best_by_test,
            "best_by_val_first": best_by_val_first,
            "all_max_val_epochs": val_tied,
            "test_acc_optimism": round(best_by_test["test"] - best_by_val_first["test"], 4),
        }

    with open("audit_bugs.json", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
