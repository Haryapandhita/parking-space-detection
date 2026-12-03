"""Live demo: upload a parking-lot image, get 'Free X of Y' and the annotated picture.

Run:  python src/app.py --weights models/best.pt [--share]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from parking import ParkingDetector, Config  # noqa: E402


def build_demo(weights: str, examples: list[str] | None = None):
    import gradio as gr

    det = ParkingDetector(weights, Config())
    log = Config().results_dir / "parking_log.csv"

    def run(image, conf):
        if image is None:
            return None, "Upload an image first."
        bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        det.cfg.conf = conf
        res = det.detect(bgr)
        vis = cv2.cvtColor(det.annotate(bgr, res), cv2.COLOR_BGR2RGB)
        text = (f"### {res.summary}\n\n- Empty spaces: **{res.free}**\n- Occupied: **{res.occupied}**\n"
                f"- Processing time: {res.seconds * 1000:.0f} ms")
        with open(log, "a") as f:
            from datetime import datetime
            f.write(f"{datetime.now().isoformat(timespec='seconds')},demo_upload,{res.free},"
                    f"{res.occupied},{res.total},{res.seconds:.4f}\n")
        return vis, text

    return gr.Interface(
        fn=run,
        inputs=[gr.Image(type="numpy", label="Parking lot image"),
                gr.Slider(0.1, 0.9, value=Config().conf, step=0.05, label="Confidence threshold")],
        outputs=[gr.Image(label="Result (green = empty, red = occupied)"), gr.Markdown()],
        title="Smart Parking Availability Detector",
        description="Fine-tuned YOLO26n on PKLot. Upload a fixed-camera parking-lot image.",
        examples=[[e, Config().conf] for e in (examples or [])] or None,
        flagging_mode="never",
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(Config().models_dir / "best.pt"))
    ap.add_argument("--share", action="store_true")
    a = ap.parse_args()
    build_demo(a.weights).launch(share=a.share)
