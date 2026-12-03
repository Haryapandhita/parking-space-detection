# Data

**PKLot** (Almeida et al., 2015), via Roboflow Universe: <https://universe.roboflow.com/brad-dwyer/pklot-1tros> (also listed at <https://public.roboflow.com/object-detection/pklot>). License: **CC BY 4.0**.

- 12,416 images from fixed surveillance cameras over three parking lots (PUCPR, UFPR04, UFPR05), in sunny, cloudy and rainy weather.
- Labels: bounding boxes, classes `space-empty` and `space-occupied` (the export also lists an unused parent class `spaces`).
- Format downloaded: YOLO txt (`yolov8` export, read directly by YOLO26).

## Subset used in this project
`src/parking/data.py → build_subset()` samples with a fixed seed (42):

| Split | Images | Taken from |
|---|---|---|
| train | 2,400 | PKLot train split |
| val | 300 | PKLot valid split |
| test | 300 | PKLot test split (never used in training) |

Box counts per split are written to `results/dataset_summary.json`.

## Cleaning / labelling
No manual labelling. Empty label files are kept as images with no spaces; the parent class `spaces` is ignored by the counting logic.

## Why the data is not in the repo
The images are downloaded at runtime with a free Roboflow API key (stored as a Colab secret, never in the code). `data/pklot_raw/`, `data/pklot_subset/` and `data/robustness/` are git-ignored.
