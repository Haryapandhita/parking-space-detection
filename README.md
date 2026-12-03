# Smart Parking Availability Detector

**ITAI 1378 Computer Vision and AI: Final Project (The Build)** · Mourinho Hernanto · **Tier 1**

A fixed parking-lot camera image goes in. Every parking space is labelled **empty** (green) or **occupied** (red), and the system outputs **"Free X of Y"**, an annotated image and a row in a CSV log.

| | Link |
|---|---|
| ▶️ Demo video | [youtu.be/fFsXcThD3qI](https://youtu.be/fFsXcThD3qI) |
| ⚡ Live demo only (Colab, ~2 min, no GPU) | [notebooks/Live_Demo.ipynb](https://colab.research.google.com/github/Haryapandhita/parking-space-detection/blob/main/notebooks/Live_Demo.ipynb) |
| 📓 Main notebook (Colab) | [notebooks/Smart_Parking_Final.ipynb](https://colab.research.google.com/github/Haryapandhita/parking-space-detection/blob/main/notebooks/Smart_Parking_Final.ipynb) |
| 📊 Slides | [docs/presentation.pdf](docs/presentation.pdf) |
| 🤖 AI usage log | [docs/AI_usage_log.md](docs/AI_usage_log.md) |
| 📐 Midterm Blueprint | [docs/blueprint_midterm.pptx](docs/blueprint_midterm.pptx) |

---

## The problem
Drivers lose time circling lots looking for a free space (INRIX 2017: ~17 hours and $345 per driver per year in the U.S.). Per-space sensors are expensive. One camera that is already watching the lot can do the same job.

## What I built
```
Camera image ──► YOLO26n (fine-tuned on PKLot) ──► empty / occupied boxes
             ──► de-duplication + counting ──► annotated image + "Free X of Y" + CSV log
                                              └─► Gradio web demo
```

## Results on the test split (images the model never saw)
| Metric | Blueprint target | Achieved | Met? |
|---|---|---|---|
| mAP50 (300 test images) | ≥ 0.90 | **0.993** | ✅ |
| Speed per image, T4 GPU | < 1 s | **0.017 s** (60 FPS) | ✅ |
| Speed per image, CPU | < 1 s | **0.100 s** (10 FPS) | ✅ |
| Precision / Recall | no target | 0.997 / 0.998 | |
| mAP50-95 | no target | 0.888 | |
| Free-space count error (MAE) | no target | **0.29 spaces** per image (avg. 54.9 spaces) | |
| Free count exactly right | no target | 78.7 % of images (98.3 % within ±2) | |
| Baseline (COCO car counter) free-count error | no target | 17.04 spaces | |

**Robustness** (100 test images with simulated conditions): night 1.000 mAP50 · fog 0.999 · rain 0.999 · blur 0.989 (count error 2.6) · **low resolution 0.778, only 30 % of spaces found** → the system needs a sharp camera image.

![robustness examples](results/robustness_examples.jpg)

**Honest reading of these numbers**
- The test images are unseen, but they come from the **same 3 cameras** as the training images, so 0.993 is an upper bound. A new lot or camera angle would score lower.
- Some of the "failures" are **label errors in PKLot**: in several PUCPR images, spaces with cars in them are labelled *empty* (see [`results/failure_cases/`](results/failure_cases)). The model sometimes copies that mistake.
- The confidence-threshold sweep ([`results/threshold_sweep.csv`](results/threshold_sweep.csv)) shows 0.6 gives a slightly lower count error (0.18) than 0.4 (0.29). I kept 0.4 because the sweep was measured on the test set itself; choosing the threshold there would leak test information.

Full numbers: [`results/metrics.json`](results/metrics.json) · per-image counts: [`results/test_counts.csv`](results/test_counts.csv) · robustness: [`results/robustness.csv`](results/robustness.csv)

## How it works
- **Technique:** object detection (one pass finds every space and labels it).
- **Model:** Ultralytics **YOLO26n**: a small, single-stage CNN detector (2.4 M parameters).
- **Training:** transfer learning from COCO-pretrained weights, 30 epochs (20 min on a Colab T4), 640 px, batch 16, early stopping (patience 10), seed 42, Colab T4 GPU.
- **Application logic** (`src/parking/detector.py`): confidence threshold 0.40, de-duplication when one spot gets both an *empty* and an *occupied* box (keep the more confident one), counting, drawing, CSV logging.
- **Baseline:** the same YOLO26n with its original COCO weights, counting cars/trucks/buses/motorcycles only. It cannot find spaces, so to give a free count it has to be told the true number of spaces.

## Data
- **PKLot** (Almeida et al., 2015), via Roboflow Universe (`brad-dwyer/pklot-1tros`), **CC BY 4.0**. 12,416 images from fixed cameras over 3 lots (sunny, cloudy, rainy), boxes labelled `space-empty` / `space-occupied`.
- **Subset used** (fixed seed 42): **2,400 train / 300 validation / 300 test** images, each from PKLot's own split, so test images are never used for training.
- The data is **downloaded at runtime** with a Roboflow API key and is not stored in this repo. Details: [`data/README.md`](data/README.md).

## Repository structure
```
├── notebooks/Smart_Parking_Final.ipynb   end-to-end Colab notebook (data → train → evaluate → demo)
├── src/parking/                          the system
│   ├── config.py      settings and Blueprint targets
│   ├── data.py        PKLot download + subset + label counting
│   ├── train.py       YOLO26n fine-tuning
│   ├── detector.py    ParkingDetector (detect, count, annotate, log) + COCO car-counter baseline
│   └── evaluate.py    mAP, counting error, speed, robustness, failure cases
├── src/app.py                            Gradio live demo
├── models/best.pt                        fine-tuned weights
├── results/                              metrics, tables, sample predictions, failure cases, training curves
├── docs/                                 slides, AI usage log, Blueprint
├── tests/                                quick tests on a tiny synthetic dataset (no GPU needed)
└── requirements.txt
```

## Run it
**Colab (recommended):** open the notebook link above → `Runtime → Change runtime type → T4 GPU` → add your Roboflow key as a Colab secret named `ROBOFLOW_API_KEY` → `Run all` (≈40–60 min).

**Locally, with the trained weights:**
```bash
pip install -r requirements.txt
python src/app.py --weights models/best.pt          # opens the web demo
python -m pytest tests -q                           # quick tests
```
```python
import sys; sys.path.insert(0, "src")
from parking import ParkingDetector
det = ParkingDetector("models/best.pt")
result, image = det.process("lot.jpg", out_dir="results/app_output", log_csv="results/parking_log.csv")
print(result.summary)    # e.g. "Free 12 of 40"
```

## What changed from the Blueprint
| Blueprint | Build | Why |
|---|---|---|
| YOLOv8s in the README draft, YOLO26n in the slides | **YOLO26n** | Newest small Ultralytics model, fast enough for CPU, reached the target |
| ~3,000-image subset | 2,400 train / 300 val / 300 test | As planned |
| Test on 30–50 of my own parking-lot photos | **Dropped**, replaced by simulated night/blur/fog/rain/low-resolution tests | I ran out of time to take the photos. The simulated tests still show where the system breaks |
| Try a different confidence threshold as a fix | Threshold sweep 0.25–0.6 + de-duplication of double boxes | Planned fix, done |
| Output: annotated image + "Free X of Y" + CSV log | As planned, plus a **Gradio web demo** | Makes a live demo possible on any computer |

## Limitations
- PKLot has only 3 lots and fixed, elevated cameras. Test images come from the same cameras as training, so the test score is an upper bound for a new lot.
- The system has no notion of a fixed space map: a space it misses is simply not counted, so "Y" can be lower than the real number of spaces.
- No own photos were tested. Robustness was measured with simulated night, blur, fog, rain and low resolution instead.
- PKLot labels contain errors (occupied spaces labelled empty in some PUCPR frames), which affects both training and the measured score.
- Low-resolution images break the system: only 30 % of the spaces are found.

## Next steps
Test on a real campus lot and fine-tune on a few labelled frames from it, add a fixed space map so missed spaces still count, run on a live video stream, and push the free count to a simple web or phone page.

## Acknowledgments
- Dataset: Almeida, P., Oliveira, L. S., Silva Jr, E., Britto Jr, A., Koerich, A. *PKLot – A robust dataset for parking lot classification*, Expert Systems with Applications 42(11), 2015. CC BY 4.0.
- Model and training framework: [Ultralytics](https://github.com/ultralytics/ultralytics).
- AI assistance is documented in [docs/AI_usage_log.md](docs/AI_usage_log.md).
