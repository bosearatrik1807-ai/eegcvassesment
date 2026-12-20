# Part 2 starter: is the mask worn correctly?

Download the dataset from Kaggle (andrewmvd/face-mask-detection) and unzip it, so you have
`<folder>/images/*.png` and `<folder>/annotations/*.xml`.

```
pip install -r requirements.txt

python prepare_data.py --src path/to/face-mask-detection --out data_yolo     # writes data_yolo/ and split.csv
python train.py --data data_yolo/data.yaml                                    # add --device 0 on a GPU
python evaluate.py --weights runs/detect/mask/weights/best.pt --split val
python evaluate.py --weights runs/detect/mask/weights/best.pt --split test
python evaluate.py --weights runs/detect/mask/weights/best.pt --split test --scale 0.5
python landmarks.py --data data_yolo/data.yaml                                # downloads face_landmarker.task on first run
```

| File | What it does |
| --- | --- |
| `prepare_data.py` | Reads the VOC XML, writes YOLO labels, splits 70/15/15 by image (seed 0), writes `data.yaml` and `split.csv` |
| `train.py` | Fine-tunes COCO-pretrained YOLO11n with Ultralytics |
| `evaluate.py` | Ultralytics AP per class; matches every detection to ground truth at IoU 0.5 and logs it (`detections.csv`, `ground_truth.csv`); picks a confidence threshold per class for a target precision and reports precision and recall there (`operating_point.json`) |
| `landmarks.py` | Crops ground-truth faces from val and test, runs MediaPipe Face Landmarker, logs what it returns (`landmarks.csv`) and draws examples |

Class ids: 0 `with_mask`, 1 `without_mask`, 2 `mask_weared_incorrect`.

The code runs without errors. That does not mean it is correct.
