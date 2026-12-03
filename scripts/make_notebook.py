"""Generate notebooks/Smart_Parking_Final.ipynb (the end-to-end Colab notebook)."""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
REPO = "https://github.com/Haryapandhita/parking-space-detection"

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(f"""
# Smart Parking Availability Detector: Final Build
**ITAI 1378 Computer Vision and AI · Mourinho Hernanto · Tier 1**

Fixed-camera parking-lot image in → every space labelled **empty** (green) or **occupied** (red) → `Free X of Y` + annotated image + CSV log.

Model: **YOLO26n** (Ultralytics), fine-tuned with transfer learning on a ~3,000-image subset of **PKLot**.

**Run it:** `Runtime → Change runtime type → T4 GPU`, add your Roboflow key (Step 2), then `Runtime → Run all`. Takes about 40–60 minutes.

[Open in Colab](https://colab.research.google.com/github/Haryapandhita/parking-space-detection/blob/main/notebooks/Smart_Parking_Final.ipynb) · [GitHub]({REPO})
""")

md("## Step 1 · Setup")
code(f"""
import os, sys, subprocess
IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    if not os.path.exists("/content/parking-space-detection"):
        subprocess.run(["git", "clone", "{REPO}", "/content/parking-space-detection"], check=True)
    else:
        subprocess.run(["git", "-C", "/content/parking-space-detection", "pull"], check=True)
    os.chdir("/content/parking-space-detection")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"], check=True)
else:
    os.chdir(os.path.dirname(os.getcwd()) if os.getcwd().endswith("notebooks") else os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), "src"))

import json, shutil, torch, pandas as pd
from pathlib import Path
from IPython.display import Image, display, Markdown
from parking import Config, ParkingDetector, CarCounterBaseline
from parking import evaluate as ev
from parking.data import download_pklot, build_subset, read_names, test_pairs
from parking.train import train

cfg = Config()
DEVICE = 0 if torch.cuda.is_available() else "cpu"
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (CPU, training will be slow)")
""")

md("""
## Step 2 · Download PKLot and build the subset
PKLot (Almeida et al., 2015, CC BY 4.0) comes from Roboflow Universe, which needs a free API key.

**Add the key once, without typing it into the notebook:** click the 🔑 *Secrets* icon on the left → *Add new secret* →
Name `ROBOFLOW_API_KEY`, Value = your key → switch on *Notebook access*.
""")
code("""
try:
    from google.colab import userdata
    RF_KEY = userdata.get("ROBOFLOW_API_KEY")
except Exception:
    import getpass
    RF_KEY = os.environ.get("ROBOFLOW_API_KEY") or getpass.getpass("Roboflow API key: ")

raw_root = download_pklot(RF_KEY, cfg)
data_yaml = build_subset(raw_root, cfg)          # fixed seed 42: 2,400 train / 300 val / 300 test
names = read_names(raw_root)
summary = json.load(open(cfg.results_dir / "dataset_summary.json"))
print("Classes:", names)
pd.DataFrame(summary["boxes"]).T
""")
code("""
# Three ground-truth examples (green = empty, red = occupied)
import cv2, matplotlib.pyplot as plt
pairs = test_pairs(data_yaml)
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
for ax, (img, lbl) in zip(axes, pairs[:3]):
    ax.imshow(cv2.cvtColor(ev.draw_ground_truth(img, lbl, names), cv2.COLOR_BGR2RGB)); ax.axis("off")
plt.tight_layout(); plt.savefig(cfg.results_dir / "ground_truth_examples.jpg", dpi=80); plt.show()
""")

md("""
## Step 3 · Baseline: pretrained COCO model that only counts cars
This is the Blueprint baseline. It has no idea where the spaces are, so to get a free count we have to give it the true number of spaces in the image.
""")
code("""
base = CarCounterBaseline("yolo26n.pt", cfg, device=DEVICE)
base_df = ev.baseline_table(base, pairs, names)
base_df.to_csv(cfg.results_dir / "baseline_counts.csv", index=False)
base_summary = ev.count_summary(base_df)
base_summary
""")

md("""
## Step 4 · Fine-tune YOLO26n (transfer learning)
30 epochs, 640 px, batch 16, early stopping after 10 epochs without improvement. About 20–30 minutes on a T4.
If `models/best.pt` already exists (for example after a restart) set `RETRAIN = False` to skip.
""")
code("""
RETRAIN = True
weights = cfg.models_dir / "best.pt"
if RETRAIN or not weights.exists():
    weights = train(data_yaml, cfg, device=DEVICE)
print("Weights:", weights)
display(Image(str(cfg.results_dir / "training" / "results.png"), width=900))
""")

md("""
## Step 5 · Results on the test split (images the model never saw)
""")
code("""
det = ParkingDetector(weights, cfg, device=DEVICE)

detm = ev.detection_metrics(weights, data_yaml, cfg, split="test")
count_df = ev.count_table(det, pairs, names)
count_df.to_csv(cfg.results_dir / "test_counts.csv", index=False)
counts = ev.count_summary(count_df)
gpu_speed = ev.speed(det, [p[0] for p in pairs], n=50, device=DEVICE)
cpu_speed = ev.speed(det, [p[0] for p in pairs], n=20, device="cpu")
sweep = ev.threshold_sweep(det, pairs, names)
sweep.to_csv(cfg.results_dir / "threshold_sweep.csv", index=False)

metrics = {"detection": detm, "counting": counts, "baseline_counting": base_summary,
           "speed_gpu": gpu_speed, "speed_cpu": cpu_speed, "conf_threshold": cfg.conf}
json.dump(metrics, open(cfg.results_dir / "metrics.json", "w"), indent=2)

table = pd.DataFrame([
    ["mAP50 (test split)", f"≥ {cfg.target_map50:.2f}", f"{detm['mAP50']:.3f}", "✅" if detm["mAP50"] >= cfg.target_map50 else "❌"],
    ["Speed per image (T4 GPU)", "< 1 s", f"{gpu_speed['mean_s']:.3f} s", "✅" if gpu_speed["mean_s"] < 1 else "❌"],
    ["Speed per image (CPU)", "< 1 s", f"{cpu_speed['mean_s']:.3f} s", "✅" if cpu_speed["mean_s"] < 1 else "❌"],
    ["Precision / Recall", "no target", f"{detm['precision']:.3f} / {detm['recall']:.3f}", ""],
    ["Free-space count error (MAE)", "no target", f"{counts['free_count_MAE']} spaces", ""],
    ["Baseline free-count error (MAE)", "no target", f"{base_summary['free_count_MAE']} spaces", ""],
], columns=["Metric", "Blueprint target", "Achieved", "Met?"])
table.to_csv(cfg.results_dir / "metrics_vs_targets.csv", index=False)
display(table)
print(json.dumps(detm, indent=2)); print(json.dumps(counts, indent=2))
""")
code("""
display(Markdown("**Confidence-threshold sweep (one of the fixes tried in the Blueprint plan)**"))
display(sweep)
cm = cfg.results_dir / "runs" / "val_test" / "confusion_matrix_normalized.png"
if cm.exists(): display(Image(str(cm), width=600))
""")

md("""
## Step 6 · Robustness: when does it struggle?
I could not take my own parking-lot photos, so instead I simulate harder conditions on 100 test images:
night (dark), blur, fog, rain and low resolution.
""")
code("""
robust = ev.robustness(weights, data_yaml, det, names, cfg, n=100)
robust.to_csv(cfg.results_dir / "robustness.csv", index=False)
robust
""")

md("## Step 7 · Best predictions and failure cases (left = ground truth, right = model)")
code("""
saved = ev.save_examples(det, pairs, names, count_df, cfg.results_dir, n_good=4, n_bad=4)
for folder, paths in saved.items():
    display(Markdown(f"### {folder.replace('_', ' ').title()}"))
    for p in paths[:3]:
        print(Path(p).name); display(Image(p, width=1100))
""")

md("""
## Step 8 · The application: process a folder of images
Annotated images go to `results/app_output/`, one row per image goes to `results/parking_log.csv`.
""")
code("""
log = cfg.results_dir / "parking_log.csv"
if log.exists(): log.unlink()
for img, _ in pairs[:10]:
    res, _ = det.process(img, cfg.results_dir / "app_output", log)
    print(f"{res.image_name[:40]:40s}  {res.summary:16s}  {res.seconds*1000:.0f} ms")
pd.read_csv(log).head()
""")

md("""
## Step 9 · Live demo (Gradio)
Opens a web page. With `share=True` you also get a public `gradio.live` link that works on any computer for 72 hours.
Try a PKLot test image first, then a photo from a different angle to show a failure case.
""")
code("""
ex_dir = Path("examples"); ex_dir.mkdir(exist_ok=True)
examples = []
for img, _ in pairs[:3]:
    dst = ex_dir / img.name; shutil.copy2(img, dst); examples.append(str(dst))
from app import build_demo
demo = build_demo(str(weights), examples)
demo.launch(share=True, debug=False)
""")

md("""
## Step 10 · Download the results
Downloads `final_results.zip` (results folder + `models/best.pt` + example images). Send it back so it can be added to the GitHub repo.
""")
code("""
import zipfile
out = Path("final_results.zip")
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for p in list(cfg.results_dir.rglob("*")) + [weights] + list(Path("examples").glob("*")):
        if p.is_file() and "weights" not in p.parts and p.suffix != ".cache":
            z.write(p, p.relative_to(Path.cwd()) if p.is_absolute() else p)
print(out, round(out.stat().st_size / 1e6, 1), "MB")
if IN_COLAB:
    from google.colab import files; files.download(str(out))
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
                  "kernelspec": {"display_name": "Python 3", "name": "python3"}}
(ROOT / "notebooks").mkdir(exist_ok=True)
nbf.write(nb, ROOT / "notebooks" / "Smart_Parking_Final.ipynb")
print("written")
