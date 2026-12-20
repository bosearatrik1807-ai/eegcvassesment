"""Fine-tune a COCO-pretrained YOLO detector on the face mask data.

Usage: python train.py --data data_yolo/data.yaml [--model yolo11n.pt] [--epochs 50] [--imgsz 640]
Weights end up in runs/detect/<name>/weights/best.pt
"""
import argparse

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data_yolo/data.yaml")
    ap.add_argument("--model", default="yolo11n.pt")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cache", action="store_true")
    ap.add_argument("--device", default=None, help="e.g. 0 for GPU, cpu for CPU")
    ap.add_argument("--name", default="mask")
    args = ap.parse_args()

    model = YOLO(args.model)
    model.train(data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                workers=args.workers, cache=args.cache,
                seed=0, deterministic=True, device=args.device, name=args.name, exist_ok=True)


if __name__ == "__main__":
    main()
