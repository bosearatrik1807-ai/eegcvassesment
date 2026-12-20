"""Evaluate a trained detector on one split.

1. Ultralytics AP per class (IoU 0.5 and 0.5:0.95)        -> eval_<split>/ap_per_class.json
2. Our own matching at IoU >= 0.5, every detection logged  -> eval_<split>/detections.csv, ground_truth.csv
3. A confidence threshold per class that reaches the target precision,
   and precision / recall at that threshold                -> eval_<split>/operating_point.json

Usage:
    python evaluate.py --weights runs/detect/mask/weights/best.pt --data data_yolo/data.yaml --split test
    python evaluate.py ... --scale 0.5        # evaluate on images downscaled by 2
"""
import argparse
import csv
import glob
import json
import os

import cv2
import numpy as np
import yaml
from ultralytics import YOLO

IOU_THR = 0.5


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def read_gt(label_path, W, H):
    gts = []
    if os.path.exists(label_path):
        for line in open(label_path):
            c, cx, cy, w, h = line.split()
            cx, cy, w, h = float(cx) * W, float(cy) * H, float(w) * W, float(h) * H
            gts.append((int(c), cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
    return gts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", default="data_yolo/data.yaml")
    ap.add_argument("--split", default="test")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--target-precision", type=float, default=0.90)
    ap.add_argument("--thresholds", default=None,
                    help="Optional JSON (e.g. eval_val/operating_point.json) with fixed per-class thresholds")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.data))
    names = cfg["names"]
    out = f"eval_{args.split}" + ("" if args.scale == 1.0 else f"_x{args.scale}")
    os.makedirs(out, exist_ok=True)
    model = YOLO(args.weights)

    # 1. Ultralytics AP (full resolution only)
    if args.scale == 1.0:
        m = model.val(data=args.data, split=args.split, imgsz=args.imgsz, verbose=False, plots=False)
        ap_rows = {names[int(c)]: {"AP50": round(float(m.box.ap50[i]), 4), "AP50_95": round(float(m.box.ap[i]), 4)}
                   for i, c in enumerate(m.box.ap_class_index)}
        ap_rows["mAP50"], ap_rows["mAP50_95"] = round(float(m.box.map50), 4), round(float(m.box.map), 4)
        json.dump(ap_rows, open(os.path.join(out, "ap_per_class.json"), "w"), indent=1)
        print(json.dumps(ap_rows, indent=1))

    # 2. Our own matching
    img_dir = os.path.join(cfg["path"], cfg[args.split])
    lbl_dir = img_dir.replace("images", "labels")
    dets, gts_all = [], []
    for p in sorted(glob.glob(os.path.join(img_dir, "*"))):
        img = cv2.imread(p)
        H, W = img.shape[:2]
        stem = os.path.splitext(os.path.basename(p))[0]
        gts = read_gt(os.path.join(lbl_dir, stem + ".txt"), W, H)
        if args.scale != 1.0:
            img = cv2.resize(img, (round(W * args.scale), round(H * args.scale)), interpolation=cv2.INTER_AREA)
        r = model.predict(img, imgsz=args.imgsz, conf=0.001, iou=0.7, max_det=300, verbose=False)[0]
        boxes = r.boxes.xyxy.numpy() / args.scale
        confs, clss = r.boxes.conf.numpy(), r.boxes.cls.numpy().astype(int)
        for j, g in enumerate(gts):
            gts_all.append({"image": stem, "gt_id": j, "cls": g[0],
                            "size_px": round(float(np.sqrt((g[3] - g[1]) * (g[4] - g[2]))), 1),
                            "box": g[1:]})
        matched = set()
        for k in np.argsort(-confs):
            best, best_j = 0.0, -1
            for j, g in enumerate(gts):
                if g[0] != clss[k] or j in matched:
                    continue
                v = iou(boxes[k], g[1:])
                if v > best:
                    best, best_j = v, j
            tp = best >= IOU_THR
            if tp:
                matched.add(best_j)
            dets.append({"image": stem, "cls": int(clss[k]), "conf": float(confs[k]), "tp": int(tp),
                         "gt_id": best_j if tp else -1, "box": boxes[k].tolist()})

    with open(os.path.join(out, "detections.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image", "cls", "conf", "tp", "gt_id", "x1", "y1", "x2", "y2"])
        w.writeheader()
        for d in dets:
            w.writerow({**{k: d[k] for k in ("image", "cls", "conf", "tp", "gt_id")},
                        **dict(zip(("x1", "y1", "x2", "y2"), d["box"]))})
    with open(os.path.join(out, "ground_truth.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image", "gt_id", "cls", "size_px", "x1", "y1", "x2", "y2"])
        w.writeheader()
        for g in gts_all:
            w.writerow({**{k: g[k] for k in ("image", "gt_id", "cls", "size_px")},
                        **dict(zip(("x1", "y1", "x2", "y2"), g["box"]))})

    # 3. Operating point per class (load fixed thresholds from val when provided)
    fixed_thrs = None
    if args.thresholds is not None:
        loaded = json.load(open(args.thresholds))
        fixed_thrs = {name: loaded[name]["threshold"] for name in names.values() if name in loaded}

    op = {}
    for c, name in names.items():
        dc = sorted([d for d in dets if d["cls"] == c], key=lambda d: -d["conf"])
        gc = [g for g in gts_all if g["cls"] == c]
        if fixed_thrs is not None:
            thr = fixed_thrs.get(name)
        else:
            thr = None
            for k in range(len(dc), 0, -1):  # lowest threshold that still meets the target
                tp = sum(d["tp"] for d in dc[:k])
                if tp / k >= args.target_precision:
                    thr = dc[k - 1]["conf"]
                    break
        if thr is None:
            op[name] = {"threshold": None, "n_gt": len(gc)}
            continue
        kept = [d for d in dc if d["conf"] >= thr]
        tp = sum(d["tp"] for d in kept)
        fp = len(kept) - tp
        # False negatives: every ground-truth face of this class not matched by a TP
        # (includes both faces labelled as another class and faces never detected at all).
        fn = len(gc) - tp
        op[name] = {
            "threshold": round(thr, 4),
            "threshold_source": args.thresholds if fixed_thrs is not None else args.split,
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "n_gt": len(gc),
            "precision": round(tp / (tp + fp), 4) if (tp + fp) else None,
            "recall": round(tp / (tp + fn), 4) if (tp + fn) else None,
        }
    json.dump(op, open(os.path.join(out, "operating_point.json"), "w"), indent=1)
    print(json.dumps(op, indent=1))


if __name__ == "__main__":
    main()
