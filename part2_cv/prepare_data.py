"""Convert the Kaggle Face Mask Detection dataset (PASCAL VOC) to YOLO format and split it.

Expected input layout (as downloaded from Kaggle):
    <src>/images/maksssksksss0.png ...
    <src>/annotations/maksssksksss0.xml ...

Writes:
    <out>/images/{train,val,test}/*.png   (symlinks)
    <out>/labels/{train,val,test}/*.txt   (YOLO: class cx cy w h, normalised 0-1)
    <out>/data.yaml
    split.csv                              (image, split)

Usage: python prepare_data.py --src path/to/kaggle_folder --out data_yolo
"""
import argparse
import csv
import glob
import os
import random
import xml.etree.ElementTree as ET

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
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    w, h = x2 - x1, y2 - y1
    return cx / W, cy / H, w / W, h / H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", default="data_yolo")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    xml_dir = os.path.join(args.src, "annotations")
    if not os.path.isdir(xml_dir):  # some mirrors call it xml/
        xml_dir = os.path.join(args.src, "xml")
    items = [parse_voc(p) for p in sorted(glob.glob(os.path.join(xml_dir, "*.xml")))]
    print(f"{len(items)} images, {sum(len(b) for _, _, _, b in items)} boxes")

    # 70 / 15 / 15 split by image
    random.seed(args.seed)
    random.shuffle(items)
    n = len(items)
    n_tr, n_va = int(0.70 * n), int(0.15 * n)
    splits = {"train": items[:n_tr], "val": items[n_tr:n_tr + n_va], "test": items[n_tr + n_va:]}

    rows = []
    for split, its in splits.items():
        os.makedirs(os.path.join(args.out, "images", split), exist_ok=True)
        os.makedirs(os.path.join(args.out, "labels", split), exist_ok=True)
        for fname, W, H, boxes in its:
            src_img = os.path.abspath(os.path.join(args.src, "images", fname))
            dst_img = os.path.join(args.out, "images", split, fname)
            if not os.path.exists(dst_img):
                os.symlink(src_img, dst_img)
            stem = os.path.splitext(fname)[0]
            with open(os.path.join(args.out, "labels", split, stem + ".txt"), "w") as f:
                for box in boxes:
                    cx, cy, w, h = to_yolo(box, W, H)
                    f.write(f"{CLASSES.index(box[0])} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")
            rows.append((fname, split))

    with open(os.path.join(args.out, "data.yaml"), "w") as f:
        f.write(f"path: {os.path.abspath(args.out)}\ntrain: images/train\nval: images/val\ntest: images/test\n")
        f.write("names:\n" + "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES)))
    with open("split.csv", "w", newline="") as f:
        csv.writer(f).writerows([("image", "split")] + sorted(rows))
    for split, its in splits.items():
        counts = {c: sum(b[0] == c for _, _, _, bs in its for b in bs) for c in CLASSES}
        print(split, len(its), "images", counts)


if __name__ == "__main__":
    main()
