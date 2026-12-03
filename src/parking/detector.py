"""The application: image in -> empty/occupied spaces, 'Free X of Y', annotated image, CSV log."""
from __future__ import annotations

import csv
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from .config import Config, canonical, EMPTY, OCCUPIED

GREEN, RED, WHITE, BLACK = (60, 200, 60), (40, 40, 230), (255, 255, 255), (0, 0, 0)


@dataclass
class ParkingResult:
    image_name: str
    free: int
    occupied: int
    boxes: list = field(default_factory=list)   # (x1, y1, x2, y2, status, conf)
    seconds: float = 0.0

    @property
    def total(self) -> int:
        return self.free + self.occupied

    @property
    def summary(self) -> str:
        return f"Free {self.free} of {self.total}"


def _iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def dedupe(boxes: list, iou_thr: float) -> list:
    """If one spot gets both an 'empty' and an 'occupied' box, keep the more confident one."""
    boxes = sorted(boxes, key=lambda b: -b[5])
    kept = []
    for b in boxes:
        if all(_iou(b, k) < iou_thr for k in kept):
            kept.append(b)
    return kept


class ParkingDetector:
    def __init__(self, weights: str | Path, cfg: Config | None = None, device: str | None = None):
        from ultralytics import YOLO

        self.cfg = cfg or Config()
        self.model = YOLO(str(weights))
        self.device = device
        self.status_of = {i: canonical(n) for i, n in self.model.names.items()}

    def detect(self, image, conf: float | None = None) -> ParkingResult:
        """image: file path or BGR numpy array."""
        conf = self.cfg.conf if conf is None else conf
        name = Path(image).name if isinstance(image, (str, Path)) else "frame"
        t0 = time.perf_counter()
        r = self.model.predict(image, conf=conf, imgsz=self.cfg.imgsz, device=self.device,
                               verbose=False, max_det=500)[0]
        secs = time.perf_counter() - t0
        boxes = []
        for (x1, y1, x2, y2), c, k in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist()):
            status = self.status_of.get(int(k))
            if status:
                boxes.append((x1, y1, x2, y2, status, c))
        boxes = dedupe(boxes, self.cfg.dedupe_iou)
        free = sum(b[4] == EMPTY for b in boxes)
        return ParkingResult(name, free, len(boxes) - free, boxes, secs)

    @staticmethod
    def annotate(image, result: ParkingResult) -> np.ndarray:
        img = cv2.imread(str(image)) if isinstance(image, (str, Path)) else image.copy()
        th = max(1, round(min(img.shape[:2]) / 400))
        for x1, y1, x2, y2, status, _ in result.boxes:
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), GREEN if status == EMPTY else RED, th)
        banner = f"{result.summary}  |  occupied {result.occupied}"
        scale = max(0.6, img.shape[1] / 900)
        (tw, tht), _ = cv2.getTextSize(banner, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
        cv2.rectangle(img, (0, 0), (tw + 20, tht + 20), BLACK, -1)
        cv2.putText(img, banner, (10, tht + 10), cv2.FONT_HERSHEY_SIMPLEX, scale, WHITE, 2, cv2.LINE_AA)
        return img

    def process(self, image, out_dir: str | Path | None = None, log_csv: str | Path | None = None):
        """Full application step: detect, save annotated image, append a row to the CSV log."""
        res = self.detect(image)
        vis = self.annotate(image, res)
        if out_dir:
            Path(out_dir).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(Path(out_dir) / f"pred_{res.image_name}"), vis)
        if log_csv:
            new = not Path(log_csv).exists()
            with open(log_csv, "a", newline="") as f:
                w = csv.writer(f)
                if new:
                    w.writerow(["timestamp", "image", "free", "occupied", "total", "seconds"])
                w.writerow([datetime.now().isoformat(timespec="seconds"), res.image_name, res.free,
                            res.occupied, res.total, round(res.seconds, 4)])
        return res, vis


class CarCounterBaseline:
    """Blueprint baseline: a pretrained COCO model that only counts vehicles (no notion of spaces)."""

    def __init__(self, weights: str = "yolo26n.pt", cfg: Config | None = None, device: str | None = None):
        from ultralytics import YOLO

        self.cfg = cfg or Config()
        self.model = YOLO(weights)
        self.device = device

    def count_vehicles(self, image, conf: float = 0.25) -> int:
        r = self.model.predict(image, conf=conf, imgsz=self.cfg.imgsz, device=self.device,
                               verbose=False, classes=list(self.cfg.coco_vehicle_ids), max_det=500)[0]
        return len(r.boxes)
