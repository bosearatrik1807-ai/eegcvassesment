"""Run MediaPipe Face Landmarker on ground-truth face crops.

For each selected face: crop with a margin, upscale so the short side is at least --min-side,
run the landmarker, and log what it returns.

Usage: python landmarks.py --data data_yolo/data.yaml --splits val test --n-per-class 40
Writes landmarks.csv and landmark_examples/*.png
"""
import argparse
import csv
import glob
import os
import random
import urllib.request

import cv2
import mediapipe as mp
import numpy as np
import yaml
from mediapipe.tasks.python import BaseOptions, vision

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/1/face_landmarker.task")
MODEL_PATH = "face_landmarker.task"
NOSE_TIP, UPPER_LIP, LOWER_LIP = 1, 13, 14  # Face Mesh landmark indices


def load_faces(cfg, splits):
    faces = []
    for split in splits:
        img_dir = os.path.join(cfg["path"], cfg[split])
        for p in sorted(glob.glob(os.path.join(img_dir, "*"))):
            stem = os.path.splitext(os.path.basename(p))[0]
            lbl = os.path.join(img_dir.replace("images", "labels"), stem + ".txt")
            if not os.path.exists(lbl):
                continue
            for j, line in enumerate(open(lbl)):
                c, cx, cy, w, h = line.split()
                faces.append({"split": split, "path": p, "image": stem, "gt_id": j, "cls": int(c),
                              "yolo": tuple(map(float, (cx, cy, w, h)))})
    return faces


def crop(img, yolo, margin, min_side):
    H, W = img.shape[:2]
    cx, cy, w, h = yolo[0] * W, yolo[1] * H, yolo[2] * W, yolo[3] * H
    side = max(w, h) * (1 + 2 * margin)
    x1, y1 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
    x2, y2 = int(min(W, cx + side / 2)), int(min(H, cy + side / 2))
    c = img[y1:y2, x1:x2]
    s = max(1.0, min_side / min(c.shape[:2]))
    return cv2.resize(c, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC), float(np.sqrt(w * h))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data_yolo/data.yaml")
    ap.add_argument("--splits", nargs="+", default=["val", "test"])
    ap.add_argument("--n-per-class", type=int, default=40, help="faces sampled for classes 0 and 1")
    ap.add_argument("--margin", type=float, default=0.25)
    ap.add_argument("--min-side", type=int, default=256)
    ap.add_argument("--model", default=MODEL_PATH)
    args = ap.parse_args()

    if not os.path.exists(args.model):
        urllib.request.urlretrieve(MODEL_URL, args.model)
    cfg = yaml.safe_load(open(args.data))
    names = cfg["names"]
    faces = load_faces(cfg, args.splits)
    random.seed(0)
    chosen = []
    for c in names:
        fc = [f for f in faces if f["cls"] == c]
        chosen += fc if names[c] == "mask_weared_incorrect" else random.sample(fc, min(args.n_per_class, len(fc)))

    landmarker = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=args.model), num_faces=1,
        min_face_detection_confidence=0.5))
    os.makedirs("landmark_examples", exist_ok=True)
    rows, drawn = [], {c: 0 for c in names}
    for f in chosen:
        img = cv2.imread(f["path"])
        c_img, size_px = crop(img, f["yolo"], args.margin, args.min_side)
        res = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB,
                                         data=np.ascontiguousarray(c_img[:, :, ::-1])))
        row = {"image": f["image"], "gt_id": f["gt_id"], "cls": names[f["cls"]], "size_px": round(size_px, 1),
               "crop_h": c_img.shape[0], "crop_w": c_img.shape[1], "found": int(len(res.face_landmarks) > 0)}
        if res.face_landmarks:
            lm = res.face_landmarks[0]
            row["n_landmarks"] = len(lm)
            for nm, i in (("nose", NOSE_TIP), ("upper_lip", UPPER_LIP), ("lower_lip", LOWER_LIP)):
                row[f"{nm}_x"], row[f"{nm}_y"] = round(lm[i].x, 4), round(lm[i].y, 4)
                row[f"{nm}_visibility"], row[f"{nm}_presence"] = lm[i].visibility, lm[i].presence
            if drawn[f["cls"]] < 2:
                vis = c_img.copy()
                for p in lm:
                    cv2.circle(vis, (int(p.x * vis.shape[1]), int(p.y * vis.shape[0])), 1, (0, 255, 0), -1)
                for i in (NOSE_TIP, UPPER_LIP, LOWER_LIP):
                    cv2.circle(vis, (int(lm[i].x * vis.shape[1]), int(lm[i].y * vis.shape[0])), 4, (0, 0, 255), -1)
                cv2.imwrite(f"landmark_examples/{names[f['cls']]}_{f['image']}_{f['gt_id']}.png", vis)
                drawn[f["cls"]] += 1
        rows.append(row)

    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open("landmarks.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    for c in names.values():
        rc = [r for r in rows if r["cls"] == c]
        print(f"{c}: {len(rc)} faces, landmarks found on {sum(r['found'] for r in rc)}")


if __name__ == "__main__":
    main()
