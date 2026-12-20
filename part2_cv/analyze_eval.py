"""Tasks 2.3, 2.4, and 2.5 analysis: CIs, sample size, PR curve, and size-bin recall.

Reads outputs produced by evaluate.py:
- eval_val/{detections.csv, ground_truth.csv, operating_point.json}
- eval_test/{ap_per_class.json, detections.csv, ground_truth.csv, operating_point.json}
- eval_test_x0.5/{detections.csv, ground_truth.csv, operating_point.json}
- (optional) eval_test_buggy/operating_point.json

Writes:
- task2_4_stats.json
- size_bin_recall.csv
- size_bin_recall.png
- pr_curve_val_test.png
"""
import csv
import json
import math
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import beta

CLASSES = ["with_mask", "without_mask", "mask_weared_incorrect"]
SIZE_BINS = [("<32px", 0.0, 32.0), ("32-96px", 32.0, 96.0), (">96px", 96.0, 1e9)]


def clopper_pearson_ci(k, n, alpha=0.05):
    if n == 0:
        return (None, None)
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return (round(lo, 4), round(hi, 4))


def wilson_ci(k, n, z=1.959963984540054):
    if n == 0:
        return (None, None)
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def min_n_for_ci_lower(target_lo=0.90, assumed_p=0.95, alpha=0.05, max_n=2000):
    """Smallest n such that 95% Clopper-Pearson lower bound at k=round(assumed_p*n) >= target_lo."""
    for n in range(1, max_n + 1):
        k = int(round(assumed_p * n)) if assumed_p < 1.0 else n
        lo, _ = clopper_pearson_ci(k, n, alpha=alpha)
        if lo is not None and lo >= target_lo:
            return {"n_pred": n, "tp": k, "fp": n - k, "lower_95": lo, "upper_95": clopper_pearson_ci(k, n, alpha)[1]}
    return None


def recall_by_size_bin(eval_dir, op_json):
    gts = list(csv.DictReader(open(os.path.join(eval_dir, "ground_truth.csv"))))
    dets = list(csv.DictReader(open(os.path.join(eval_dir, "detections.csv"))))
    rows = []
    for c_idx, cname in enumerate(CLASSES):
        thr = op_json[cname]["threshold"]
        hit = set()
        if thr is not None:
            for d in dets:
                if int(d["cls"]) == c_idx and float(d["conf"]) >= thr and int(d["tp"]) == 1:
                    hit.add((d["image"], int(d["gt_id"])))
        for bname, lo, hi in SIZE_BINS:
            gb = [
                g for g in gts
                if int(g["cls"]) == c_idx and (
                    (lo <= float(g["size_px"]) < hi) if bname == "<32px" else (lo <= float(g["size_px"]) <= hi if bname == "32-96px" else float(g["size_px"]) > lo)
                )
            ]
            n = len(gb)
            tp = sum(1 for g in gb if (g["image"], int(g["gt_id"])) in hit)
            rows.append({
                "eval_dir": eval_dir,
                "class": cname,
                "bin": bname,
                "threshold": thr,
                "n_gt": n,
                "tp": tp,
                "fn": n - tp,
                "recall": round(tp / n, 4) if n > 0 else None,
            })
    return rows


def pr_curve(eval_dir, c_idx):
    gts = [g for g in csv.DictReader(open(os.path.join(eval_dir, "ground_truth.csv"))) if int(g["cls"]) == c_idx]
    n_gt = len(gts)
    dc = [d for d in csv.DictReader(open(os.path.join(eval_dir, "detections.csv"))) if int(d["cls"]) == c_idx]
    dc.sort(key=lambda d: -float(d["conf"]))
    tps = np.cumsum([int(d["tp"]) for d in dc])
    fps = np.cumsum([1 - int(d["tp"]) for d in dc])
    confs = np.array([float(d["conf"]) for d in dc])
    prec = tps / np.maximum(tps + fps, 1)
    rec = tps / max(n_gt, 1)
    return confs, prec, rec, n_gt


def main():
    val_op = json.load(open("eval_val/operating_point.json"))
    test_op = json.load(open("eval_test/operating_point.json"))
    test_ap = json.load(open("eval_test/ap_per_class.json"))
    half_op = json.load(open("eval_test_x0.5/operating_point.json")) if os.path.exists("eval_test_x0.5/operating_point.json") else None
    buggy_op = json.load(open("eval_test_buggy/operating_point.json")) if os.path.exists("eval_test_buggy/operating_point.json") else None

    # Task 2.4 CIs for every class (and focus on mask_weared_incorrect)
    cis = {}
    for cname in CLASSES:
        o = test_op[cname]
        tp, fp, fn, n_gt = o.get("TP", 0), o.get("FP", 0), o.get("FN", 0), o["n_gt"]
        cis[cname] = {
            "threshold": o["threshold"],
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "n_gt": n_gt,
            "precision": o.get("precision"),
            "precision_ci95_clopper_pearson": clopper_pearson_ci(tp, tp + fp),
            "precision_ci95_wilson": wilson_ci(tp, tp + fp),
            "recall": o.get("recall"),
            "recall_ci95_clopper_pearson": clopper_pearson_ci(tp, tp + fn),
            "recall_ci95_wilson": wilson_ci(tp, tp + fn),
        }

    # Also compute exact sample size needed for 95% CI lower bound >= 0.90
    mwi = test_op["mask_weared_incorrect"]
    obs_p = mwi["precision"] if mwi.get("precision") is not None else 0.95
    obs_r = mwi["recall"] if mwi.get("recall") is not None else 0.50
    sample_sizes = {
        "zero_error_100pct": min_n_for_ci_lower(0.90, 1.0),
        "assumed_97pct": min_n_for_ci_lower(0.90, 0.97),
        "assumed_95pct": min_n_for_ci_lower(0.90, 0.95),
        "assumed_93pct": min_n_for_ci_lower(0.90, 0.93),
    }
    if obs_p > 0.90:
        sample_sizes["observed_precision"] = min_n_for_ci_lower(0.90, obs_p)
    # Translate required n_pred into approximate n_gt using observed precision/recall
    for k, v in sample_sizes.items():
        if v and obs_r and obs_r > 0:
            v["approx_n_gt_at_obs_recall"] = int(math.ceil(v["n_pred"] * obs_p / obs_r))

    # Misclassified vs never-detected breakdown on test for mask_weared_incorrect
    c_idx = CLASSES.index("mask_weared_incorrect")
    thr = test_op["mask_weared_incorrect"]["threshold"]
    gts = [g for g in csv.DictReader(open("eval_test/ground_truth.csv")) if int(g["cls"]) == c_idx]
    dets = list(csv.DictReader(open("eval_test/detections.csv")))
    kept_c = [d for d in dets if int(d["cls"]) == c_idx and thr is not None and float(d["conf"]) >= thr]
    hit_ids = {(d["image"], int(d["gt_id"])) for d in kept_c if int(d["tp"]) == 1}
    other_boxes = defaultdict(list)
    for d in dets:
        if int(d["cls"]) != c_idx and thr is not None and float(d["conf"]) >= thr:
            other_boxes[d["image"]].append((int(d["cls"]), float(d["x1"]), float(d["y1"]), float(d["x2"]), float(d["y2"])))

    def iou(a, b):
        x1, y1 = max(a[0], b[0]), max(a[1], b[1])
        x2, y2 = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
        return inter / union if union > 0 else 0.0

    fn_misclass, fn_never = 0, 0
    fn_misclass_by_cls = defaultdict(int)
    for g in gts:
        if (g["image"], int(g["gt_id"])) in hit_ids:
            continue
        gb = (float(g["x1"]), float(g["y1"]), float(g["x2"]), float(g["y2"]))
        best_iou, best_oc = 0.0, -1
        for oc, x1, y1, x2, y2 in other_boxes[g["image"]]:
            v = iou(gb, (x1, y1, x2, y2))
            if v > best_iou:
                best_iou, best_oc = v, oc
        if best_iou >= 0.5:
            fn_misclass += 1
            fn_misclass_by_cls[CLASSES[best_oc]] += 1
        else:
            fn_never += 1

    # Also check FP breakdown for mask_weared_incorrect: wrong-class face vs background
    gt_by_img = defaultdict(list)
    for g in csv.DictReader(open("eval_test/ground_truth.csv")):
        gt_by_img[g["image"]].append((int(g["cls"]), float(g["x1"]), float(g["y1"]), float(g["x2"]), float(g["y2"])))
    fp_wrong_cls = defaultdict(int)
    fp_bg = 0
    for d in kept_c:
        if int(d["tp"]) == 1:
            continue
        db = (float(d["x1"]), float(d["y1"]), float(d["x2"]), float(d["y2"]))
        best_iou, best_gc = 0.0, -1
        for gc, x1, y1, x2, y2 in gt_by_img[d["image"]]:
            v = iou(db, (x1, y1, x2, y2))
            if v > best_iou:
                best_iou, best_gc = v, gc
        if best_iou >= 0.5:
            fp_wrong_cls[CLASSES[best_gc]] += 1
        else:
            fp_bg += 1

    out = {
        "val_operating_point": val_op,
        "test_ap": test_ap,
        "test_operating_point_with_ci": cis,
        "buggy_test_operating_point": buggy_op,
        "mwi_error_breakdown": {
            "fn_misclassified_at_other_class_thr": fn_misclass,
            "fn_misclassified_by_pred_class": dict(fn_misclass_by_cls),
            "fn_never_detected_above_thr": fn_never,
            "fp_wrong_gt_class": dict(fp_wrong_cls),
            "fp_background_or_duplicate": fp_bg,
        },
        "sample_size_for_90pct_precision_ci": sample_sizes,
    }
    with open("task2_4_stats.json", "w") as f:
        json.dump(out, f, indent=2)

    # Size-bin recall table (Task 2.5)
    size_rows = recall_by_size_bin("eval_test", test_op)
    if half_op is not None:
        size_rows += recall_by_size_bin("eval_test_x0.5", half_op)
    with open("size_bin_recall.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(size_rows[0].keys()))
        w.writeheader()
        w.writerows(size_rows)

    # Plot size-bin recall comparison (full-res vs half-res)
    if half_op is not None:
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
        x = np.arange(len(SIZE_BINS))
        width = 0.36
        for i, cname in enumerate(CLASSES):
            r_full = [next(r["recall"] or 0 for r in size_rows if r["eval_dir"] == "eval_test" and r["class"] == cname and r["bin"] == b[0]) for b in SIZE_BINS]
            r_half = [next(r["recall"] or 0 for r in size_rows if r["eval_dir"] == "eval_test_x0.5" and r["class"] == cname and r["bin"] == b[0]) for b in SIZE_BINS]
            ns = [next(r["n_gt"] for r in size_rows if r["eval_dir"] == "eval_test" and r["class"] == cname and r["bin"] == b[0]) for b in SIZE_BINS]
            axes[i].bar(x - width / 2, r_full, width, label="scale 1.0")
            axes[i].bar(x + width / 2, r_half, width, label="scale 0.5")
            axes[i].set_xticks(x)
            axes[i].set_xticklabels([f"{b[0]}\n(n={n})" for b, n in zip(SIZE_BINS, ns)])
            axes[i].set_title(cname)
            axes[i].set_ylim(0, 1.08)
            axes[i].grid(axis="y", alpha=0.3)
        axes[0].set_ylabel("Recall at val-chosen threshold")
        axes[0].legend()
        fig.tight_layout()
        fig.savefig("size_bin_recall.png", dpi=120)
        plt.close(fig)

    # Plot PR curve for mask_weared_incorrect on val vs test
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    for split_dir, label, col in (("eval_val", "val", "tab:blue"), ("eval_test", "test", "tab:orange")):
        confs, prec, rec, _ = pr_curve(split_dir, c_idx)
        ax.plot(rec, prec, color=col, lw=2, label=label)
        # Mark val-chosen threshold
        if thr is not None:
            op_r = (val_op if split_dir == "eval_val" else test_op)["mask_weared_incorrect"]
            if op_r.get("recall") is not None and op_r.get("precision") is not None:
                ax.scatter([op_r["recall"]], [op_r["precision"]], color=col, s=70, zorder=5,
                           label=f"{label} @ thr={thr:.4f} (P={op_r['precision']:.2f}, R={op_r['recall']:.2f})")
    ax.axhline(0.90, color="red", ls="--", lw=1, label="90% precision target")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("PR Curve: mask_weared_incorrect")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.04)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("pr_curve_val_test.png", dpi=120)
    plt.close(fig)

    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
