"""Task 2.6 analysis: test whether MediaPipe nose/mouth landmarks separate mask classes.

Reads a landmarks CSV (default: landmarks.csv) and writes:
- landmarks_analysis.json (or --out-json)
- landmarks_analysis.png (or --out-png)
"""
import argparse
import csv
import json
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import kruskal, mannwhitneyu

CLASSES = ["with_mask", "without_mask", "mask_weared_incorrect"]


def auroc(pos, neg):
    if len(pos) == 0 or len(neg) == 0:
        return None
    u = mannwhitneyu(pos, neg, alternative="two-sided").statistic
    return round(float(u / (len(pos) * len(neg))), 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="landmarks.csv")
    ap.add_argument("--out-json", default="landmarks_analysis.json")
    ap.add_argument("--out-png", default="landmarks_analysis.png")
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.csv)))
    by_cls = defaultdict(list)
    for r in rows:
        by_cls[r["cls"]].append(r)

    summary = {"source_csv": args.csv, "classes": {}, "features_test": {}}
    feats = {c: defaultdict(list) for c in CLASSES}
    for c in CLASSES:
        rc = by_cls[c]
        found = [r for r in rc if int(r["found"]) == 1]
        lt32 = [r for r in rc if float(r["size_px"]) < 32]
        ge32 = [r for r in rc if float(r["size_px"]) >= 32]
        summary["classes"][c] = {
            "n_faces": len(rc),
            "n_found": len(found),
            "found_rate": round(len(found) / len(rc), 4) if rc else None,
            "n_lt_32px": len(lt32),
            "found_rate_lt_32px": round(sum(int(r["found"]) for r in lt32) / len(lt32), 4) if lt32 else None,
            "n_ge_32px": len(ge32),
            "found_rate_ge_32px": round(sum(int(r["found"]) for r in ge32) / len(ge32), 4) if ge32 else None,
            "median_size_px_all": round(float(np.median([float(r["size_px"]) for r in rc])), 2) if rc else None,
            "median_size_px_found": round(float(np.median([float(r["size_px"]) for r in found])), 2) if found else None,
            "median_size_px_missed": round(float(np.median([float(r["size_px"]) for r in rc if int(r["found"]) == 0])), 2) if len(found) < len(rc) else None,
        }
        for r in found:
            ny = float(r["nose_y"])
            uy = float(r["upper_lip_y"])
            ly = float(r["lower_lip_y"])
            feats[c]["nose_y"].append(ny)
            feats[c]["upper_lip_y"].append(uy)
            feats[c]["lower_lip_y"].append(ly)
            feats[c]["nose_to_upper_lip"].append(uy - ny)
            feats[c]["lip_gap"].append(ly - uy)
            for k in ("nose_visibility", "nose_presence", "upper_lip_visibility", "upper_lip_presence", "lower_lip_visibility", "lower_lip_presence"):
                v = r.get(k, "")
                if v not in ("", "None"):
                    feats[c][k].append(float(v))

    # Test separability of each landmark feature across the 3 classes
    for fk in ("nose_y", "upper_lip_y", "lower_lip_y", "nose_to_upper_lip", "lip_gap",
               "nose_visibility", "nose_presence", "upper_lip_visibility", "upper_lip_presence",
               "lower_lip_visibility", "lower_lip_presence"):
        vals = [feats[c][fk] for c in CLASSES]
        if any(len(v) == 0 for v in vals):
            summary["features_test"][fk] = {"status": "missing_or_empty_in_mediapipe_output"}
            continue
        all_vals = np.concatenate(vals)
        unique_n = int(len(np.unique(all_vals)))
        entry = {
            "n_unique": unique_n,
            "medians": {c: round(float(np.median(feats[c][fk])), 4) for c in CLASSES},
            "means": {c: round(float(np.mean(feats[c][fk])), 4) for c in CLASSES},
            "stds": {c: round(float(np.std(feats[c][fk])), 4) for c in CLASSES},
        }
        if unique_n > 1:
            stat, pval = kruskal(*vals)
            entry["kruskal_H"] = round(float(stat), 4)
            entry["kruskal_p"] = round(float(pval), 4)
            entry["auroc_with_vs_incorrect"] = auroc(feats["with_mask"][fk], feats["mask_weared_incorrect"][fk])
            entry["auroc_with_vs_without"] = auroc(feats["with_mask"][fk], feats["without_mask"][fk])
            entry["auroc_without_vs_incorrect"] = auroc(feats["without_mask"][fk], feats["mask_weared_incorrect"][fk])
        else:
            entry["status"] = "constant"
        summary["features_test"][fk] = entry

    with open(args.out_json, "w") as f:
        json.dump(summary, f, indent=2)

    # Plot: detection rate overall & by size + landmark position boxplots
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8))
    x = np.arange(len(CLASSES))
    w = 0.27
    axes[0].bar(x - w, [summary["classes"][c]["found_rate"] or 0 for c in CLASSES], w, label="all")
    axes[0].bar(x, [summary["classes"][c]["found_rate_lt_32px"] or 0 for c in CLASSES], w, label="<32 px")
    axes[0].bar(x + w, [summary["classes"][c]["found_rate_ge_32px"] or 0 for c in CLASSES], w, label=">=32 px")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([c.replace("_", "\n") for c in CLASSES], fontsize=8.5)
    axes[0].set_ylim(0, 1.08)
    axes[0].set_ylabel("Face-landmark found rate")
    axes[0].set_title("MediaPipe Detection Rate")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].boxplot([feats[c]["nose_to_upper_lip"] for c in CLASSES], tick_labels=[c.replace("_", "\n") for c in CLASSES])
    axes[1].set_title("upper_lip_y - nose_y (norm)")
    axes[1].grid(axis="y", alpha=0.3)

    axes[2].boxplot([feats[c]["lip_gap"] for c in CLASSES], tick_labels=[c.replace("_", "\n") for c in CLASSES])
    axes[2].set_title("lower_lip_y - upper_lip_y (norm)")
    axes[2].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(args.out_png, dpi=120)
    plt.close(fig)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
