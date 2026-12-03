"""Measurement: detection metrics, counting accuracy, speed, baseline, robustness, failure cases."""
from __future__ import annotations

import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

from .config import Config, canonical, EMPTY, OCCUPIED
from .data import label_counts, test_pairs, read_names
from .detector import ParkingDetector, CarCounterBaseline, GREEN, RED


# ---------------------------------------------------------------- detection metrics
def detection_metrics(weights, data_yaml, cfg: Config, split: str = "test", name: str = "val_test") -> dict:
    """mAP50, mAP50-95, precision, recall on a split the model never trained on."""
    from ultralytics import YOLO

    m = YOLO(str(weights)).val(data=str(data_yaml), split=split, imgsz=cfg.imgsz, batch=cfg.batch,
                               project=str(Path(cfg.results_dir) / "runs"), name=name, exist_ok=True,
                               plots=True, verbose=False)
    out = {"mAP50": float(m.box.map50), "mAP50_95": float(m.box.map),
           "precision": float(m.box.mp), "recall": float(m.box.mr)}
    for i, c in enumerate(m.box.ap_class_index):
        out[f"mAP50_{canonical(m.names[int(c)]) or m.names[int(c)]}"] = float(m.box.ap50[i])
    return out


# ---------------------------------------------------------------- counting accuracy
def count_table(det: ParkingDetector, pairs, names, conf: float | None = None) -> pd.DataFrame:
    rows = []
    for img, lbl in pairs:
        gt = label_counts(lbl, names)
        r = det.detect(img, conf=conf)
        rows.append({"image": img.name, "gt_free": gt[EMPTY], "gt_occupied": gt[OCCUPIED],
                     "gt_total": gt[EMPTY] + gt[OCCUPIED], "pred_free": r.free,
                     "pred_occupied": r.occupied, "pred_total": r.total, "seconds": r.seconds})
    df = pd.DataFrame(rows)
    df["free_error"] = df.pred_free - df.gt_free
    return df


def count_summary(df: pd.DataFrame) -> dict:
    e = df.free_error.abs()
    return {"free_count_MAE": round(float(e.mean()), 2),
            "free_count_exact_%": round(float((e == 0).mean() * 100), 1),
            "free_count_within_2_%": round(float((e <= 2).mean() * 100), 1),
            "occupied_count_MAE": round(float((df.pred_occupied - df.gt_occupied).abs().mean()), 2),
            "spaces_found_%": round(float(df.pred_total.sum() / max(df.gt_total.sum(), 1) * 100), 1),
            "avg_spaces_per_image": round(float(df.gt_total.mean()), 1)}


def threshold_sweep(det: ParkingDetector, pairs, names, confs=(0.25, 0.4, 0.5, 0.6)) -> pd.DataFrame:
    rows = []
    for c in confs:
        s = count_summary(count_table(det, pairs, names, conf=c))
        rows.append({"conf": c, **s})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- speed
def speed(det: ParkingDetector, images, n: int = 50, device: str | None = None) -> dict:
    old = det.device
    det.device = device if device is not None else old
    imgs = list(images)[:n]
    det.detect(imgs[0])  # warm-up
    t = []
    for im in imgs:
        t0 = time.perf_counter()
        det.detect(im)
        t.append(time.perf_counter() - t0)
    det.device = old
    return {"device": device or "default", "images": len(imgs), "mean_s": round(float(np.mean(t)), 4),
            "p95_s": round(float(np.percentile(t, 95)), 4), "fps": round(1 / float(np.mean(t)), 1)}


# ---------------------------------------------------------------- baseline
def baseline_table(base: CarCounterBaseline, pairs, names) -> pd.DataFrame:
    rows = []
    for img, lbl in pairs:
        gt = label_counts(lbl, names)
        cars = base.count_vehicles(img)
        total = gt[EMPTY] + gt[OCCUPIED]
        # The baseline cannot see spaces, so it needs the true number of spaces from somewhere else.
        rows.append({"image": img.name, "gt_free": gt[EMPTY], "gt_occupied": gt[OCCUPIED],
                     "pred_occupied": cars, "pred_free": max(total - cars, 0), "gt_total": total,
                     "pred_total": total})
    df = pd.DataFrame(rows)
    df["free_error"] = df.pred_free - df.gt_free
    return df


# ---------------------------------------------------------------- robustness
def _dark(img):   return np.clip(img.astype(np.float32) * 0.35, 0, 255).astype(np.uint8)
def _blur(img):   return cv2.GaussianBlur(img, (0, 0), sigmaX=max(img.shape[:2]) / 250)
def _fog(img):    return cv2.addWeighted(img, 0.45, np.full_like(img, 210), 0.55, 0)


def _rain(img, seed=0):
    rng = np.random.default_rng(seed)
    out = img.copy()
    h, w = img.shape[:2]
    for _ in range(int(h * w / 900)):
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        cv2.line(out, (x, y), (x + 3, y + 18), (200, 200, 200), 1)
    return cv2.addWeighted(out, 0.8, cv2.GaussianBlur(out, (5, 5), 0), 0.2, -15)


def _lowres(img):
    h, w = img.shape[:2]
    small = cv2.resize(img, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


CORRUPTIONS = {"night (dark)": _dark, "blur": _blur, "fog": _fog, "rain": _rain, "low resolution": _lowres}


def make_corrupted_sets(data_yaml, cfg: Config, n: int = 100) -> dict:
    """Write corrupted copies of the first n test images; return {name: data.yaml}."""
    src = yaml.safe_load(open(data_yaml))
    pairs = test_pairs(data_yaml)[:n]
    out = {}
    for cname, fn in CORRUPTIONS.items():
        root = Path(cfg.data_dir) / "robustness" / cname.replace(" ", "_").replace("(", "").replace(")", "")
        if root.exists():
            shutil.rmtree(root)
        (root / "images").mkdir(parents=True)
        (root / "labels").mkdir(parents=True)
        for img, lbl in pairs:
            cv2.imwrite(str(root / "images" / img.name), fn(cv2.imread(str(img))))
            if Path(lbl).exists():
                shutil.copy2(lbl, root / "labels" / Path(lbl).name)
        y = root / "data.yaml"
        yaml.safe_dump({"path": str(root.resolve()), "train": "images", "val": "images", "test": "images",
                        "names": src["names"]}, open(y, "w"))
        out[cname] = y
    return out


def robustness(weights, data_yaml, det: ParkingDetector, names, cfg: Config, n: int = 100) -> pd.DataFrame:
    rows = []
    clean_pairs = test_pairs(data_yaml)[:n]
    clean_map = detection_metrics(weights, _subset_yaml(data_yaml, clean_pairs, cfg), cfg, split="test",
                                  name="robust_clean")
    rows.append({"condition": "original", "mAP50": clean_map["mAP50"],
                 **{k: v for k, v in count_summary(count_table(det, clean_pairs, names)).items()
                    if k in ("free_count_MAE", "spaces_found_%")}})
    for cname, y in make_corrupted_sets(data_yaml, cfg, n).items():
        m = detection_metrics(weights, y, cfg, split="test", name=f"robust_{cname.split()[0]}")
        root = Path(yaml.safe_load(open(y))["path"])
        pairs = [(i, root / "labels" / (i.stem + ".txt")) for i in sorted((root / "images").iterdir())]
        s = count_summary(count_table(det, pairs, names))
        rows.append({"condition": cname, "mAP50": m["mAP50"], "free_count_MAE": s["free_count_MAE"],
                     "spaces_found_%": s["spaces_found_%"]})
    df = pd.DataFrame(rows)
    df["mAP50"] = df["mAP50"].round(3)
    return df


def _subset_yaml(data_yaml, pairs, cfg: Config) -> Path:
    src = yaml.safe_load(open(data_yaml))
    root = Path(cfg.data_dir) / "robustness" / "original"
    if root.exists():
        shutil.rmtree(root)
    (root / "images").mkdir(parents=True)
    (root / "labels").mkdir(parents=True)
    for img, lbl in pairs:
        shutil.copy2(img, root / "images" / img.name)
        if Path(lbl).exists():
            shutil.copy2(lbl, root / "labels" / Path(lbl).name)
    y = root / "data.yaml"
    yaml.safe_dump({"path": str(root.resolve()), "train": "images", "val": "images", "test": "images",
                    "names": src["names"]}, open(y, "w"))
    return y


# ---------------------------------------------------------------- pictures
def draw_ground_truth(image, label_file, names) -> np.ndarray:
    img = cv2.imread(str(image))
    h, w = img.shape[:2]
    th = max(1, round(min(h, w) / 400))
    for line in Path(label_file).read_text().splitlines() if Path(label_file).exists() else []:
        p = line.split()
        if len(p) < 5:
            continue
        status = canonical(names[int(p[0])])
        cx, cy, bw, bh = map(float, p[1:5])
        x1, y1, x2, y2 = int((cx - bw / 2) * w), int((cy - bh / 2) * h), int((cx + bw / 2) * w), int((cy + bh / 2) * h)
        cv2.rectangle(img, (x1, y1), (x2, y2), GREEN if status == EMPTY else RED, th)
    gt = label_counts(label_file, names)
    cv2.putText(img, f"Ground truth: free {gt[EMPTY]} of {gt[EMPTY] + gt[OCCUPIED]}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, max(0.6, w / 900), (255, 255, 255), 2, cv2.LINE_AA)
    return img


def side_by_side(gt_img, pred_img) -> np.ndarray:
    h = min(gt_img.shape[0], pred_img.shape[0])
    a = cv2.resize(gt_img, (int(gt_img.shape[1] * h / gt_img.shape[0]), h))
    b = cv2.resize(pred_img, (int(pred_img.shape[1] * h / pred_img.shape[0]), h))
    return np.hstack([a, np.full((h, 8, 3), 255, np.uint8), b])


def save_examples(det: ParkingDetector, pairs, names, df: pd.DataFrame, out_dir, n_good=4, n_bad=4):
    """Best and worst test images (by free-count error), ground truth left, prediction right."""
    out_dir = Path(out_dir)
    lookup = {p[0].name: p for p in pairs}
    d = df.assign(abs_err=df.free_error.abs())
    picks = [("sample_predictions", d.sort_values("abs_err").head(n_good)),
             ("failure_cases", d.sort_values("abs_err", ascending=False).head(n_bad))]
    saved = {}
    for folder, rows in picks:
        (out_dir / folder).mkdir(parents=True, exist_ok=True)
        saved[folder] = []
        for _, row in rows.iterrows():
            img, lbl = lookup[row.image]
            res = det.detect(img)
            pic = side_by_side(draw_ground_truth(img, lbl, names), det.annotate(img, res))
            path = out_dir / folder / f"{Path(row.image).stem}_err{int(row.free_error):+d}.jpg"
            cv2.imwrite(str(path), pic)
            saved[folder].append(str(path))
    return saved
