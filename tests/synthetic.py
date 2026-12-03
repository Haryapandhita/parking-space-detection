"""Tiny fake PKLot-style dataset (Roboflow YOLO export layout) to test the pipeline without downloads."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import yaml

NAMES = ["spaces", "space-empty", "space-occupied"]   # same names as the Roboflow PKLot export


def make_image(rng, w=640, h=640, rows=4, cols=8):
    img = np.full((h, w, 3), 90, np.uint8) + rng.integers(0, 15, (h, w, 3), dtype=np.uint8)
    labels = []
    sw, sh = w // (cols + 1), h // (rows + 1)
    for r in range(rows):
        for c in range(cols):
            x1, y1 = int(sw * (c + 0.5)), int(sh * (r + 0.5))
            x2, y2 = x1 + sw - 6, y1 + sh - 6
            cv2.rectangle(img, (x1, y1), (x2, y2), (230, 230, 230), 2)
            occupied = rng.random() < 0.55
            if occupied:
                color = tuple(int(v) for v in rng.integers(30, 255, 3))
                cv2.rectangle(img, (x1 + 6, y1 + 8), (x2 - 6, y2 - 8), color, -1)
                cv2.rectangle(img, (x1 + 12, y1 + 16), (x2 - 12, y1 + 30), (40, 40, 40), -1)
            cls = 2 if occupied else 1
            labels.append(f"{cls} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
    return img, labels


def make_dataset(root: Path, n=(24, 6, 8), seed=0) -> Path:
    rng = np.random.default_rng(seed)
    root = Path(root)
    for split, k in zip(("train", "valid", "test"), n):
        (root / split / "images").mkdir(parents=True, exist_ok=True)
        (root / split / "labels").mkdir(parents=True, exist_ok=True)
        for i in range(k):
            img, lbl = make_image(rng)
            cv2.imwrite(str(root / split / "images" / f"{split}_{i:03d}.jpg"), img)
            (root / split / "labels" / f"{split}_{i:03d}.txt").write_text("\n".join(lbl))
    yaml.safe_dump({"names": NAMES, "nc": len(NAMES), "train": "train/images", "val": "valid/images",
                    "test": "test/images"}, open(root / "data.yaml", "w"))
    return root
