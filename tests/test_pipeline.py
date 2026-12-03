"""Fast checks of the application logic (no GPU, no downloads).  Run: python -m pytest tests -q"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from parking.config import canonical, Config, EMPTY, OCCUPIED  # noqa: E402
from parking.data import build_subset, label_counts, read_names  # noqa: E402
from parking.detector import dedupe, ParkingResult  # noqa: E402
from synthetic import make_dataset  # noqa: E402


def test_class_names_map_to_status():
    assert canonical("space-empty") == EMPTY
    assert canonical("space-occupied") == OCCUPIED
    assert canonical("spaces") is None


def test_dedupe_keeps_most_confident_box_per_spot():
    boxes = [(0, 0, 10, 10, EMPTY, 0.6), (0, 0, 10, 10.5, OCCUPIED, 0.9), (20, 0, 30, 10, EMPTY, 0.8)]
    kept = dedupe(boxes, 0.7)
    assert len(kept) == 2 and (0, 0, 10, 10.5, OCCUPIED, 0.9) in kept


def test_result_summary():
    r = ParkingResult("x.jpg", free=3, occupied=5)
    assert r.total == 8 and r.summary == "Free 3 of 8"


def test_subset_and_label_counts(tmp_path):
    raw = make_dataset(tmp_path / "raw", n=(10, 4, 4))
    cfg = Config(subset_dir=tmp_path / "subset", results_dir=tmp_path / "results",
                 data_dir=tmp_path, models_dir=tmp_path / "models", n_train=6, n_val=2, n_test=3)
    y = build_subset(raw, cfg)
    assert y.exists()
    assert len(list((tmp_path / "subset" / "test" / "images").iterdir())) == 3
    names = read_names(raw)
    lbl = next((tmp_path / "subset" / "test" / "labels").glob("*.txt"))
    c = label_counts(lbl, names)
    assert c[EMPTY] + c[OCCUPIED] == 32
