"""Fine-tune YOLO26n on the PKLot subset (transfer learning from COCO weights)."""
from __future__ import annotations

import shutil
from pathlib import Path

from .config import Config


def train(data_yaml, cfg: Config | None = None, epochs: int | None = None, device=None) -> Path:
    from ultralytics import YOLO

    cfg = cfg or Config()
    model = YOLO(cfg.base_model)
    model.train(data=str(data_yaml), epochs=epochs or cfg.epochs, imgsz=cfg.imgsz, batch=cfg.batch,
                patience=cfg.patience, seed=cfg.seed, device=device,
                project=str(Path(cfg.results_dir) / "runs"), name="train", exist_ok=True,
                plots=True, verbose=True)
    run = Path(model.trainer.save_dir)
    best = run / "weights" / "best.pt"
    dst = Path(cfg.models_dir) / "best.pt"
    shutil.copy2(best, dst)
    # keep the training curves next to the other results
    for name in ("results.png", "results.csv", "confusion_matrix.png", "confusion_matrix_normalized.png",
                 "BoxPR_curve.png", "PR_curve.png", "BoxF1_curve.png", "F1_curve.png", "labels.jpg"):
        if (run / name).exists():
            (Path(cfg.results_dir) / "training").mkdir(exist_ok=True, parents=True)
            shutil.copy2(run / name, Path(cfg.results_dir) / "training" / name)
    return dst
