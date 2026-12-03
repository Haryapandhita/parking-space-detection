"""Central settings for the Smart Parking Availability Detector."""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


@dataclass
class Config:
    # Paths
    root: Path = ROOT
    data_dir: Path = ROOT / "data"
    raw_dir: Path = ROOT / "data" / "pklot_raw"
    subset_dir: Path = ROOT / "data" / "pklot_subset"
    results_dir: Path = ROOT / "results"
    models_dir: Path = ROOT / "models"

    # Dataset: PKLot (Almeida et al., 2015) on Roboflow Universe, CC BY 4.0
    rf_workspace: str = "brad-dwyer"
    rf_project: str = "pklot-1tros"
    rf_version: int = 0              # 0 = use the latest version
    rf_format: str = "yolov8"        # YOLO txt labels; also used by YOLO26

    # Subset sizes (Blueprint: a ~3,000-image subset)
    n_train: int = 2400
    n_val: int = 300
    n_test: int = 300
    seed: int = 42

    # Model and training
    base_model: str = "yolo26n.pt"   # Blueprint model (Ultralytics YOLO26 nano)
    epochs: int = 30
    imgsz: int = 640
    batch: int = 16
    patience: int = 10

    # Application logic
    conf: float = 0.40               # confidence threshold for counting
    dedupe_iou: float = 0.70         # empty/occupied boxes on the same spot -> keep one

    # Blueprint targets
    target_map50: float = 0.90
    target_seconds_per_image: float = 1.0

    # Baseline: COCO classes that count as a parked vehicle
    coco_vehicle_ids: tuple = (2, 3, 5, 7)   # car, motorcycle, bus, truck

    def __post_init__(self):
        for p in (self.data_dir, self.results_dir, self.models_dir):
            Path(p).mkdir(parents=True, exist_ok=True)


EMPTY, OCCUPIED = "empty", "occupied"


def canonical(name: str) -> str | None:
    """Map a dataset class name (e.g. 'space-empty') to 'empty' / 'occupied'."""
    n = name.lower()
    if "empty" in n or "free" in n or "vacant" in n:
        return EMPTY
    if "occupied" in n:
        return OCCUPIED
    return None   # e.g. Roboflow's parent class 'spaces' (no boxes)
