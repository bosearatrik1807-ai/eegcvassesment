# Part 2: Is the Mask Worn Correctly?

Dataset: Kaggle Face Mask Detection (`andrewmvd/face-mask-detection`, 853 images, 4,072 boxes).

Setup:
```bash
pip install -r requirements.txt
```

Commands to reproduce every number and figure in `ANSWERS.md` (seed `0`):
```bash
python audit_data.py --src /path/to/FaceMaskDetection
python prepare_data.py --src /path/to/FaceMaskDetection --out data_yolo
python train.py --data data_yolo/data.yaml --device mps --epochs 25 --imgsz 640 --batch 8 --workers 4 --cache --name mask
python evaluate.py --weights ../runs/detect/mask/weights/best.pt --data data_yolo/data.yaml --split val
python evaluate.py --weights ../runs/detect/mask/weights/best.pt --data data_yolo/data.yaml --split test --thresholds eval_val/operating_point.json
python evaluate.py --weights ../runs/detect/mask/weights/best.pt --data data_yolo/data.yaml --split test --scale 0.5 --thresholds eval_val/operating_point.json
python analyze_eval.py
python landmarks.py --data data_yolo/data.yaml --splits val test --n-per-class 40
python analyze_landmarks.py --csv landmarks.csv --out-json landmarks_analysis.json --out-png landmarks_analysis.png
```

Notes:
- `train_results.csv` stores the Ultralytics training metrics copied from `runs/detect/mask/results.csv`.
- `eval_test_buggy/` preserves the unfixed starter `evaluate.py` output on `test` for Task 2.2 comparison.
- `landmarks_starter.csv`, `landmarks_starter_analysis.json`, and `landmark_examples_starter/` preserve the unfixed starter `landmarks.py` output for Task 2.6 comparison.
- Model weights (`best.pt`, 5.2 MB) and dataset files are excluded via `.gitignore`.
