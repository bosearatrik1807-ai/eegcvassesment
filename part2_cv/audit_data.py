"""Task 2.1 & Task 2.2 Bug 1 evidence: audit Kaggle Face Mask Detection dataset.

Checks:
- image/XML alignment, dimension mismatches, out-of-bounds or degenerate boxes
- box counts per class, image counts per class, face size (sqrt(area)) stats
- exact duplicates (SHA-256) and near-duplicates (dHash + pHash + grayscale cosine)
  including horizontal flips
- visual contact sheet of candidate duplicate pairs (duplicate_pairs.png)
- visual comparison of starter to_yolo() shifted boxes vs true VOC boxes (bug1_yolo_box_shift.png)
"""
import argparse
import csv
import glob
import hashlib
import json
import os
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from prepare_data import CLASSES, parse_voc, to_yolo


def dhash(gray, hash_size=8):
    resized = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    return diff.flatten()


def phash(gray, hash_size=8, highfreq_factor=4):
    img_size = hash_size * highfreq_factor
    resized = cv2.resize(gray, (img_size, img_size), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(resized)[:hash_size, :hash_size]
    med = np.median(dct[1:, :])  # exclude DC term
    return (dct > med).flatten()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dhash-thr", type=int, default=6)
    ap.add_argument("--phash-thr", type=int, default=8)
    args = ap.parse_args()

    xml_dir = os.path.join(args.src, "annotations")
    if not os.path.isdir(xml_dir):
        xml_dir = os.path.join(args.src, "xml")
    img_dir = os.path.join(args.src, "images")

    xml_paths = sorted(glob.glob(os.path.join(xml_dir, "*.xml")))
    class_box_counts = Counter()
    class_img_counts = Counter()
    class_sizes = defaultdict(list)
    dim_mismatches = []
    oob_boxes = []
    bad_boxes = []
    items = []

    hashes_sha = {}
    dhashes = {}
    dhashes_flip = {}
    phashes = {}
    thumbs = {}
    img_meta = {}

    for xp in xml_paths:
        fname, W_xml, H_xml, boxes = parse_voc(xp)
        ip = os.path.join(img_dir, fname)
        raw_bytes = open(ip, "rb").read()
        sha = hashlib.sha256(raw_bytes).hexdigest()
        img = cv2.imread(ip)
        H, W = img.shape[:2]
        if (W, H) != (W_xml, H_xml):
            dim_mismatches.append({"image": fname, "xml_WH": [W_xml, H_xml], "img_WH": [W, H]})

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        hashes_sha[fname] = sha
        dhashes[fname] = dhash(gray)
        dhashes_flip[fname] = dhash(cv2.flip(gray, 1))
        phashes[fname] = phash(gray)
        t = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32).flatten()
        t = (t - t.mean()) / (t.std() + 1e-8)
        thumbs[fname] = t
        img_meta[fname] = {"W": W, "H": H, "n_boxes": len(boxes)}

        seen_cls = set()
        for c, x1, y1, x2, y2 in boxes:
            class_box_counts[c] += 1
            seen_cls.add(c)
            if x2 <= x1 or y2 <= y1:
                bad_boxes.append({"image": fname, "cls": c, "box": [x1, y1, x2, y2]})
            if x1 < 0 or y1 < 0 or x2 > W or y2 > H:
                oob_boxes.append({"image": fname, "cls": c, "box": [x1, y1, x2, y2], "WH": [W, H]})
            sz = float(np.sqrt(max(0.0, (x2 - x1) * (y2 - y1))))
            class_sizes[c].append(sz)
        for c in seen_cls:
            class_img_counts[c] += 1
        items.append((fname, W, H, boxes))

    # Distribution stats per class
    size_stats = {}
    for c in CLASSES:
        arr = np.array(class_sizes[c], dtype=np.float64)
        size_stats[c] = {
            "n_boxes": int(len(arr)),
            "n_images": int(class_img_counts[c]),
            "min": round(float(arr.min()), 2),
            "p10": round(float(np.percentile(arr, 10)), 2),
            "p25": round(float(np.percentile(arr, 25)), 2),
            "median": round(float(np.median(arr)), 2),
            "mean": round(float(arr.mean()), 2),
            "p75": round(float(np.percentile(arr, 75)), 2),
            "p90": round(float(np.percentile(arr, 90)), 2),
            "max": round(float(arr.max()), 2),
            "lt_32px": int((arr < 32).sum()),
            "32_to_96px": int(((arr >= 32) & (arr <= 96)).sum()),
            "gt_96px": int((arr > 96).sum()),
        }

    # Exact SHA-256 duplicate check
    sha_groups = defaultdict(list)
    for fn, s in hashes_sha.items():
        sha_groups[s].append(fn)
    exact_dups = [sorted(v) for v in sha_groups.values() if len(v) > 1]

    # Near-duplicate pairwise check (dHash, flipped dHash, pHash, thumbnail cosine)
    fnames = sorted(img_meta.keys())
    D = np.stack([dhashes[f] for f in fnames]).astype(np.uint8)
    DF = np.stack([dhashes_flip[f] for f in fnames]).astype(np.uint8)
    P = np.stack([phashes[f] for f in fnames]).astype(np.uint8)
    T = np.stack([thumbs[f] for f in fnames])  # already z-scored
    n = len(fnames)
    cos_mat = (T @ T.T) / T.shape[1]

    # Also compute pixel hash distances in vectorized chunks
    pairs = []
    for i in range(n):
        dd = np.sum(D[i] != D[i + 1:], axis=1)
        df = np.sum(D[i] != DF[i + 1:], axis=1)
        pd = np.sum(P[i] != P[i + 1:], axis=1)
        cs = cos_mat[i, i + 1:]
        hits = np.where((dd <= args.dhash_thr) | (pd <= args.phash_thr) | (df <= 4) | (cs >= 0.92))[0]
        for off in hits:
            j = i + 1 + int(off)
            pairs.append({
                "img_a": fnames[i],
                "img_b": fnames[j],
                "exact_sha": hashes_sha[fnames[i]] == hashes_sha[fnames[j]],
                "dhash_dist": int(dd[off]),
                "dhash_flip_dist": int(df[off]),
                "phash_dist": int(pd[off]),
                "thumb_cosine": round(float(cs[off]), 4),
                "size_a": [img_meta[fnames[i]]["W"], img_meta[fnames[i]]["H"]],
                "size_b": [img_meta[fnames[j]]["W"], img_meta[fnames[j]]["H"]],
                "n_boxes_a": img_meta[fnames[i]]["n_boxes"],
                "n_boxes_b": img_meta[fnames[j]]["n_boxes"],
            })

    pairs.sort(key=lambda r: (min(r["dhash_dist"], r["phash_dist"], r["dhash_flip_dist"]), -r["thumb_cosine"]))

    # Save visual contact sheet of ALL candidate pairs (up to 30) so we inspect visually!
    show_pairs = pairs[:30]
    if show_pairs:
        cols = 3
        rows = int(np.ceil(len(show_pairs) / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(13, 2.4 * rows))
        axes = np.array(axes).reshape(-1)
        for ax in axes:
            ax.axis("off")
        for idx, pr in enumerate(show_pairs):
            ia = cv2.cvtColor(cv2.imread(os.path.join(img_dir, pr["img_a"])), cv2.COLOR_BGR2RGB)
            ib = cv2.cvtColor(cv2.imread(os.path.join(img_dir, pr["img_b"])), cv2.COLOR_BGR2RGB)
            ia = cv2.resize(ia, (160, 120))
            ib = cv2.resize(ib, (160, 120))
            canvas = np.concatenate([ia, np.full((120, 6, 3), 255, dtype=np.uint8), ib], axis=1)
            axes[idx].imshow(canvas)
            axes[idx].set_title(
                f"{pr['img_a'].replace('maksssksksss','m')} vs {pr['img_b'].replace('maksssksksss','m')}\n"
                f"d={pr['dhash_dist']} df={pr['dhash_flip_dist']} p={pr['phash_dist']} c={pr['thumb_cosine']:.2f}",
                fontsize=7.5,
            )
        fig.tight_layout()
        fig.savefig("duplicate_candidates.png", dpi=110)
        plt.close(fig)

    # Save CSV of all candidate pairs
    if pairs:
        with open("duplicate_candidates.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(pairs[0].keys()))
            w.writeheader()
            w.writerows(pairs)

    # Save face-size distribution histogram (sqrt area, px) per class
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    for c, col in zip(CLASSES, ("tab:green", "tab:red", "tab:orange")):
        arr = np.array(class_sizes[c])
        ax.hist(arr, bins=30, alpha=0.5, label=f"{c} (n={len(arr)}, med={np.median(arr):.1f} px)", color=col, density=True)
    ax.axvline(32, color="k", ls="--", lw=1, label="32 px")
    ax.axvline(96, color="gray", ls=":", lw=1, label="96 px")
    ax.set_xlabel("Face size: sqrt(box area) [px]")
    ax.set_ylabel("Density")
    ax.set_title("Face Size Distribution by Class")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("face_size_dist.png", dpi=120)
    plt.close(fig)

    # Task 2.2 Bug 1 visual evidence: draw true VOC box (green) vs starter to_yolo() box (red)
    # Pick a clean image with 1-5 medium/large boxes including mask_weared_incorrect if available
    sample_item = next(
        (it for it in items if 1 <= len(it[3]) <= 4 and any(b[0] == "mask_weared_incorrect" for b in it[3]) and min((b[3]-b[1])*(b[4]-b[2]) for b in it[3]) > 2500),
        items[0],
    )
    sfname, sW, sH, sboxes = sample_item
    simg = cv2.cvtColor(cv2.imread(os.path.join(img_dir, sfname)), cv2.COLOR_BGR2RGB)
    fig, ax = plt.subplots(figsize=(7.0, 5.5))
    ax.imshow(simg)
    for b in sboxes:
        cls_name, x1, y1, x2, y2 = b
        ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec="lime", lw=2.2, label="True VOC box"))
        # Starter buggy YOLO decode (assuming written values are center cx, cy)
        bx, by, bw, bh = to_yolo(b, sW, sH)
        # Re-interpret as YOLO center coords:
        dx1, dy1 = (bx - bw / 2) * sW, (by - bh / 2) * sH
        ax.add_patch(plt.Rectangle((dx1, dy1), bw * sW, bh * sH, fill=False, ec="red", lw=2.2, ls="--", label="Starter to_yolo() decoded box"))
    # Deduplicate legend
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax.legend(by_label.values(), by_label.keys(), loc="upper right", fontsize=9)
    ax.set_title(f"Bug 1 evidence ({sfname}): starter to_yolo() shifts boxes up-left by (w/2, h/2)")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig("bug1_yolo_box_shift.png", dpi=120)
    plt.close(fig)

    # Also compute mean IoU between true VOC boxes and starter to_yolo() decoded boxes across entire dataset!
    ious = []
    for _, W, H, boxes in items:
        for b in boxes:
            _, x1, y1, x2, y2 = b
            bx, by, bw, bh = to_yolo(b, W, H)
            dx1, dy1 = (bx - bw / 2) * W, (by - bh / 2) * H
            dx2, dy2 = dx1 + bw * W, dy1 + bh * H
            ix1, iy1 = max(x1, dx1), max(y1, dy1)
            ix2, iy2 = min(x2, dx2), min(y2, dy2)
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            union = 2 * (x2 - x1) * (y2 - y1) - inter
            ious.append(inter / union if union > 0 else 0.0)
    ious = np.array(ious)

    out = {
        "n_images": len(items),
        "total_boxes": sum(class_box_counts.values()),
        "dim_mismatches": dim_mismatches,
        "oob_boxes_count": len(oob_boxes),
        "oob_boxes_sample": oob_boxes[:5],
        "bad_boxes": bad_boxes,
        "class_stats": size_stats,
        "exact_sha256_duplicates": exact_dups,
        "n_candidate_near_duplicate_pairs": len(pairs),
        "candidate_pairs": pairs,
        "bug1_to_yolo_shift": {
            "sample_image": sfname,
            "mean_iou_true_vs_buggy_yolo": round(float(ious.mean()), 4),
            "expected_theoretical_iou": round(1.0 / 7.0, 4),  # (0.5*0.5)/(1+1-0.25)=0.25/1.75=1/7
            "pct_boxes_with_iou_lt_0.5": round(float((ious < 0.5).mean() * 100), 2),
        },
    }
    with open("data_audit.json", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps({k: v for k, v in out.items() if k != "candidate_pairs"}, indent=2))
    print(f"\nSaved {len(pairs)} candidate pairs to duplicate_candidates.csv")
    if pairs:
        print("Top 20 candidate pairs:")
        for pr in pairs[:20]:
            print(f"  {pr['img_a']} vs {pr['img_b']}  sha={pr['exact_sha']} d={pr['dhash_dist']} df={pr['dhash_flip_dist']} p={pr['phash_dist']} cos={pr['thumb_cosine']} boxes={pr['n_boxes_a']}/{pr['n_boxes_b']}")


if __name__ == "__main__":
    main()
