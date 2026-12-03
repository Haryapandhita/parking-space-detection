"""Download PKLot from Roboflow and build the ~3,000-image subset used in this project."""
from __future__ import annotations

import json
import os
import random
import shutil
from pathlib import Path

import yaml

from .config import Config, canonical, EMPTY, OCCUPIED

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def download_pklot(api_key: str, cfg: Config | None = None) -> Path:
    """Download PKLot (YOLO format) with the Roboflow API. Returns the dataset folder."""
    cfg = cfg or Config()
    from roboflow import Roboflow

    rf = Roboflow(api_key=api_key)
    project = rf.workspace(cfg.rf_workspace).project(cfg.rf_project)
    version_no = cfg.rf_version
    candidates = [version_no] if version_no else []
    if not version_no:
        try:
            nums = [int(str(v.version).split("/")[-1]) for v in project.versions()]
            candidates = sorted(nums, reverse=True)
        except Exception as e:  # API shape differs between roboflow releases
            print("Could not list versions:", e)
            candidates = list(range(10, 0, -1))
    last_err = None
    for v in candidates:
        try:
            print(f"Downloading PKLot version {v} ...")
            ds = project.version(v).download(cfg.rf_format, location=str(cfg.raw_dir), overwrite=False)
            return Path(ds.location)
        except Exception as e:
            last_err = e
            print(f"  version {v} not available: {e}")
    raise RuntimeError(f"PKLot download failed: {last_err}")


def _find_split(root: Path, split: str) -> tuple[Path, Path]:
    names = {"val": ["valid", "val"], "train": ["train"], "test": ["test"]}[split]
    for n in names:
        if (root / n / "images").exists():
            return root / n / "images", root / n / "labels"
    raise FileNotFoundError(f"No '{split}' split in {root}")


def _images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG_EXT)


def read_names(dataset_root: Path) -> list[str]:
    with open(Path(dataset_root) / "data.yaml") as f:
        names = yaml.safe_load(f)["names"]
    return list(names.values()) if isinstance(names, dict) else list(names)


def build_subset(raw_root: Path, cfg: Config | None = None, link: bool = True) -> Path:
    """Sample train/val/test images (fixed seed) into data/pklot_subset. Returns data.yaml path.

    The test images come from PKLot's own test split, so the model never sees them in training.
    """
    cfg = cfg or Config()
    raw_root = Path(raw_root)
    out = Path(cfg.subset_dir)
    if out.exists():
        shutil.rmtree(out)
    rng = random.Random(cfg.seed)
    summary = {}
    for split, n in (("train", cfg.n_train), ("val", cfg.n_val), ("test", cfg.n_test)):
        img_dir, lbl_dir = _find_split(raw_root, split)
        imgs = _images(img_dir)
        chosen = sorted(rng.sample(imgs, min(n, len(imgs))))
        (out / split / "images").mkdir(parents=True, exist_ok=True)
        (out / split / "labels").mkdir(parents=True, exist_ok=True)
        for img in chosen:
            lbl = lbl_dir / (img.stem + ".txt")
            dst_img = out / split / "images" / img.name
            dst_lbl = out / split / "labels" / lbl.name
            if link:
                os.symlink(img.resolve(), dst_img)
            else:
                shutil.copy2(img, dst_img)
            if lbl.exists():
                shutil.copy2(lbl, dst_lbl)
            else:
                dst_lbl.touch()
        summary[split] = {"available": len(imgs), "used": len(chosen)}

    names = read_names(raw_root)
    data_yaml = out / "data.yaml"
    with open(data_yaml, "w") as f:
        yaml.safe_dump({"path": str(out.resolve()), "train": "train/images", "val": "val/images",
                        "test": "test/images", "names": {i: n for i, n in enumerate(names)}}, f)
    stats = dataset_stats(out, names)
    summary["classes"] = names
    summary["boxes"] = stats
    with open(Path(cfg.results_dir) / "dataset_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    return data_yaml


def label_counts(label_file: Path, names: list[str]) -> dict:
    """Ground-truth number of empty / occupied spaces in one image."""
    counts = {EMPTY: 0, OCCUPIED: 0}
    p = Path(label_file)
    if not p.exists():
        return counts
    for line in p.read_text().splitlines():
        parts = line.split()
        if not parts:
            continue
        c = canonical(names[int(parts[0])])
        if c:
            counts[c] += 1
    return counts


def dataset_stats(subset_root: Path, names: list[str]) -> dict:
    stats = {}
    for split in ("train", "val", "test"):
        tot = {EMPTY: 0, OCCUPIED: 0}
        lbls = list((Path(subset_root) / split / "labels").glob("*.txt"))
        for lf in lbls:
            c = label_counts(lf, names)
            tot[EMPTY] += c[EMPTY]
            tot[OCCUPIED] += c[OCCUPIED]
        tot["images"] = len(lbls)
        tot["spaces_per_image"] = round((tot[EMPTY] + tot[OCCUPIED]) / max(len(lbls), 1), 1)
        stats[split] = tot
    return stats


def test_pairs(data_yaml: Path) -> list[tuple[Path, Path]]:
    """(image, label) pairs of the test split."""
    root = Path(yaml.safe_load(open(data_yaml))["path"])
    imgs = _images(root / "test" / "images")
    return [(i, root / "test" / "labels" / (i.stem + ".txt")) for i in imgs]
