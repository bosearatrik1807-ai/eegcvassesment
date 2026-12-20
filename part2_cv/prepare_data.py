"""Convert the Kaggle Face Mask Detection dataset (PASCAL VOC) to YOLO format and split it.

Features:
- Outputs true YOLO center coordinates (cx, cy, w, h) normalised 0-1, clipped to [0, W] x [0, H].
- Groups exact duplicates (SHA-256) and near-duplicates / same-scene bursts
  (dHash <= 6, flipped dHash <= 4, pHash <= 8, or z-scored 32x32 grayscale cosine >= 0.92)
  so no duplicate group ever crosses train / val / test.
- Greedy group-stratified split (default 60/20/20, seed 0) balancing
  mask_weared_incorrect boxes first, then without_mask, then image count.

Writes:
    <out>/images/{train,val,test}/*.png   (symlinks)
    <out>/labels/{train,val,test}/*.txt
    <out>/data.yaml
    split.csv                              (image, split)
    split_summary.json

Usage: python prepare_data.py --src path/to/kaggle_folder --out data_yolo
"""
import argparse
import csv
import glob
import hashlib
import json
import os
import random
import xml.etree.ElementTree as ET
from collections import defaultdict

import cv2
import numpy as np

CLASSES = ["with_mask", "without_mask", "mask_weared_incorrect"]


def parse_voc(xml_path):
    root = ET.parse(xml_path).getroot()
    fname = root.find("filename").text
    W = int(root.find("size/width").text)
    H = int(root.find("size/height").text)
    boxes = []
    for obj in root.findall("object"):
        b = obj.find("bndbox")
        x1, y1, x2, y2 = (float(b.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax"))
        boxes.append((obj.find("name").text, x1, y1, x2, y2))
    return fname, W, H, boxes


def to_yolo(box, W, H):
    _, x1, y1, x2, y2 = box
    x1, x2 = max(0.0, min(x1, W)), max(0.0, min(x2, W))
    y1, y2 = max(0.0, min(y1, H)), max(0.0, min(y2, H))
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    w, h = x2 - x1, y2 - y1
    return cx / W, cy / H, w / W, h / H


def _dhash(gray, hash_size=8):
    r = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    return (r[:, 1:] > r[:, :-1]).flatten().astype(np.uint8)


def _phash(gray, hash_size=8, highfreq_factor=4):
    s = hash_size * highfreq_factor
    r = cv2.resize(gray, (s, s), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(r)[:hash_size, :hash_size]
    return (dct > np.median(dct[1:, :])).flatten().astype(np.uint8)


def find_duplicate_groups(img_dir, fnames, dhash_thr=6, phash_thr=8, dflip_thr=4, cos_thr=0.92):
    D, DF, P, T, shas = [], [], [], [], []
    for fn in fnames:
        p = os.path.join(img_dir, fn)
        shas.append(hashlib.sha256(open(p, "rb").read()).hexdigest())
        gray = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2GRAY)
        D.append(_dhash(gray))
        DF.append(_dhash(cv2.flip(gray, 1)))
        P.append(_phash(gray))
        t = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32).flatten()
        T.append((t - t.mean()) / (t.std() + 1e-8))
    D, DF, P, T = np.stack(D), np.stack(DF), np.stack(P), np.stack(T)
    cos_mat = (T @ T.T) / T.shape[1]

    parent = list(range(len(fnames)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    n_pairs = 0
    for i in range(len(fnames) - 1):
        dd = np.sum(D[i] != D[i + 1:], axis=1)
        df = np.sum(D[i] != DF[i + 1:], axis=1)
        pd = np.sum(P[i] != P[i + 1:], axis=1)
        cs = cos_mat[i, i + 1:]
        same_sha = np.array([shas[i] == shas[j] for j in range(i + 1, len(fnames))], dtype=bool)
        hits = np.where(same_sha | (dd <= dhash_thr) | (pd <= phash_thr) | (df <= dflip_thr) | (cs >= cos_thr))[0]
        for off in hits:
            union(i, i + 1 + int(off))
            n_pairs += 1

    groups = defaultdict(list)
    for i in range(len(fnames)):
        groups[find(i)].append(i)
    return list(groups.values()), n_pairs


def group_stratified_split(items, groups, ratios=(0.60, 0.20, 0.20), seed=0):
    rng = random.Random(seed)
    split_names = ("train", "val", "test")
    target_r = dict(zip(split_names, ratios))

    # Compute per-group counts for each class and total images
    group_info = []
    totals = {c: 0 for c in CLASSES}
    for g in groups:
        cc = {c: 0 for c in CLASSES}
        for idx in g:
            for b in items[idx][3]:
                cc[b[0]] += 1
                totals[b[0]] += 1
        group_info.append({"idxs": g, "counts": cc, "n_img": len(g)})

    # Shuffle within tie tiers for reproducible randomness (seed 0)
    rng.shuffle(group_info)
    # Assign groups containing the rarest class first (largest count first), then next class, then rest
    group_info.sort(
        key=lambda gi: (
            gi["counts"]["mask_weared_incorrect"] > 0,
            gi["counts"]["mask_weared_incorrect"],
            gi["counts"]["without_mask"] > 0,
            gi["counts"]["without_mask"],
            gi["n_img"],
        ),
        reverse=True,
    )

    n_total_img = len(items)
    target_img = {s: target_r[s] * n_total_img for s in split_names}
    target_cls = {s: {c: target_r[s] * totals[c] for c in CLASSES} for s in split_names}

    cur_img = {s: 0 for s in split_names}
    cur_cls = {s: {c: 0 for c in CLASSES} for s in split_names}
    splits = {s: [] for s in split_names}

    for gi in group_info:
        # Choose split with greatest relative deficit on mask_weared_incorrect (if group has any),
        # else without_mask (if any), else image count.
        def deficit_key(s):
            if gi["counts"]["mask_weared_incorrect"] > 0:
                return (
                    (target_cls[s]["mask_weared_incorrect"] - cur_cls[s]["mask_weared_incorrect"])
                    / max(target_cls[s]["mask_weared_incorrect"], 1.0),
                    (target_img[s] - cur_img[s]) / max(target_img[s], 1.0),
                )
            if gi["counts"]["without_mask"] > 0:
                return (
                    (target_cls[s]["without_mask"] - cur_cls[s]["without_mask"])
                    / max(target_cls[s]["without_mask"], 1.0),
                    (target_img[s] - cur_img[s]) / max(target_img[s], 1.0),
                )
            return (
                (target_img[s] - cur_img[s]) / max(target_img[s], 1.0),
                (target_cls[s]["with_mask"] - cur_cls[s]["with_mask"]) / max(target_cls[s]["with_mask"], 1.0),
            )

        best_s = max(split_names, key=deficit_key)
        for idx in gi["idxs"]:
            splits[best_s].append(items[idx])
        cur_img[best_s] += gi["n_img"]
        for c in CLASSES:
            cur_cls[best_s][c] += gi["counts"][c]

    return splits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", default="data_yolo")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ratios", nargs=3, type=float, default=[0.60, 0.20, 0.20])
    args = ap.parse_args()

    xml_dir = os.path.join(args.src, "annotations")
    if not os.path.isdir(xml_dir):  # some mirrors call it xml/
        xml_dir = os.path.join(args.src, "xml")
    img_dir = os.path.join(args.src, "images")
    items = [parse_voc(p) for p in sorted(glob.glob(os.path.join(xml_dir, "*.xml")))]
    print(f"{len(items)} images, {sum(len(b) for _, _, _, b in items)} boxes")

    fnames = [it[0] for it in items]
    groups, n_pairs = find_duplicate_groups(img_dir, fnames)
    multi_groups = [sorted(fnames[i] for i in g) for g in groups if len(g) > 1]
    print(f"Found {len(multi_groups)} duplicate/near-duplicate groups ({sum(len(g) for g in multi_groups)} images, {n_pairs} pairs)")

    splits = group_stratified_split(items, groups, ratios=tuple(args.ratios), seed=args.seed)

    # Verify zero duplicate group crossings
    img_to_split = {it[0]: s for s, its in splits.items() for it in its}
    crossings = [g for g in multi_groups if len({img_to_split[fn] for fn in g}) > 1]
    assert not crossings, f"Duplicate group crossed splits: {crossings}"

    # Remove old split output if re-running
    for split in ("train", "val", "test"):
        for sub in ("images", "labels"):
            d = os.path.join(args.out, sub, split)
            if os.path.isdir(d):
                for old in glob.glob(os.path.join(d, "*")):
                    os.unlink(old)
            os.makedirs(d, exist_ok=True)

    rows = []
    summary = {
        "seed": args.seed,
        "ratios": args.ratios,
        "n_duplicate_groups": len(multi_groups),
        "n_images_in_duplicate_groups": sum(len(g) for g in multi_groups),
        "n_duplicate_pairs": n_pairs,
        "cross_split_duplicate_groups": len(crossings),
        "splits": {},
    }
    for split, its in splits.items():
        for fname, W, H, boxes in its:
            src_img = os.path.abspath(os.path.join(img_dir, fname))
            dst_img = os.path.join(args.out, "images", split, fname)
            os.symlink(src_img, dst_img)
            stem = os.path.splitext(fname)[0]
            with open(os.path.join(args.out, "labels", split, stem + ".txt"), "w") as f:
                for box in boxes:
                    cx, cy, w, h = to_yolo(box, W, H)
                    if w <= 0 or h <= 0:
                        continue
                    f.write(f"{CLASSES.index(box[0])} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")
            rows.append((fname, split))
        box_counts = {c: sum(b[0] == c for _, _, _, bs in its for b in bs) for c in CLASSES}
        img_counts = {c: sum(any(b[0] == c for b in bs) for _, _, _, bs in its) for c in CLASSES}
        summary["splits"][split] = {
            "n_images": len(its),
            "n_boxes_total": sum(box_counts.values()),
            "box_counts": box_counts,
            "image_counts_with_class": img_counts,
        }
        print(split, len(its), "images", box_counts)

    with open(os.path.join(args.out, "data.yaml"), "w") as f:
        f.write(f"path: {os.path.abspath(args.out)}\ntrain: images/train\nval: images/val\ntest: images/test\n")
        f.write("names:\n" + "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES)))
    with open("split.csv", "w", newline="") as f:
        csv.writer(f).writerows([("image", "split")] + sorted(rows))
    with open("split_summary.json", "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
