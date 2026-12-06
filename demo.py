"""Demo: upload a receipt photo, see the extracted fields, uncertain ones highlighted.

    python demo.py --ckpt runs/Full_s0/best.pt          # opens http://127.0.0.1:7860

Pipeline: Tesseract OCR -> local image quality -> reliability gate + LayoutLMv3 ->
fields grouped from BIO tags -> review score per field (max over its words).
Fields whose review score is above the threshold are marked "check".
"""
from __future__ import annotations

import argparse
import time

import torch
from PIL import Image, ImageDraw

from rde.cord_data import NUM_LABELS
from rde.encoding import Encoder
from rde.evaluation import predict
from rde.metrics import receipt_fields
from rde.model import VARIANTS, RobustLayoutLMv3
from rde.quality import all_word_quality, gray_array
from rde.track_b import DEGRADATIONS, degrade, run_tesseract


def load_model(ckpt, variant, device):
    model = RobustLayoutLMv3(NUM_LABELS, **VARIANTS[variant])
    sd = torch.load(ckpt, map_location="cpu")
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in sd.items()})
    return model.to(device).eval()


def extract(model, encoder, image: Image.Image, device, threshold: float):
    image = image.convert("RGB")
    t0 = time.perf_counter()
    words, boxes, conf = run_tesseract(image)
    t_ocr = time.perf_counter() - t0
    gray = gray_array(image)
    rec = dict(id="upload", words=words, boxes=boxes, tags=["O"] * len(words), conf=conf,
               quality=all_word_quality(gray, boxes), W=image.width, H=image.height,
               pixels=encoder.pixels(image).half(), gold_fields=[], ocr_correct=None)
    t1 = time.perf_counter()
    it = predict(model, encoder, [rec], device)[0]
    t_model = time.perf_counter() - t1
    fields = []
    for typ, value, idx in receipt_fields(words, it["pred_tags"]):
        score = max(it["review"][i] for i in idx)
        fields.append(dict(field=typ, value=value, review=score,
                           ocr_conf=sum(conf[i] for i in idx) / len(idx),
                           gate=(sum(it["g"][i] for i in idx) / len(idx)) if it["g"][0] is not None else None,
                           status="check" if score >= threshold else "ok", idx=idx))
    vis = image.copy()
    d = ImageDraw.Draw(vis)
    for f in fields:
        col = (210, 0, 0) if f["status"] == "check" else (0, 140, 60)
        for i in f["idx"]:
            d.rectangle(boxes[i], outline=col, width=3)
        b = boxes[f["idx"][0]]
        d.text((b[0], max(0, b[1] - 11)), f["field"], fill=col)
    return fields, vis, dict(ocr_ms=1000 * t_ocr, model_ms=1000 * t_model, n_words=len(words))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/Full_s0/best.pt")
    ap.add_argument("--variant", default="Full", choices=list(VARIANTS))
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()
    import gradio as gr
    device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    encoder = Encoder()
    model = load_model(args.ckpt, args.variant, device)

    def run(image, degradation, threshold):
        if image is None:
            return None, [], ""
        if degradation != "none":
            image, _ = degrade(image, degradation, seed=0)
        fields, vis, t = extract(model, encoder, image, device, threshold)
        rows = [[f["status"], f["field"], f["value"], round(f["review"], 3), round(f["ocr_conf"], 3),
                 None if f["gate"] is None else round(f["gate"], 3)] for f in fields]
        n_check = sum(f["status"] == "check" for f in fields)
        info = (f"{len(fields)} fields, {n_check} sent to human review · {t['n_words']} OCR words · "
                f"OCR {t['ocr_ms']:.0f} ms + model {t['model_ms']:.0f} ms")
        return vis, rows, info

    with gr.Blocks(title="Reliable receipt extraction") as app:
        gr.Markdown("## Reliable receipt extraction under OCR errors\n"
                    "Upload a receipt photo. Fields the review score flags are outlined in red (**check**); "
                    "accepted fields are green. Optionally degrade the photo to see how extraction holds up.")
        with gr.Row():
            with gr.Column():
                inp = gr.Image(type="pil", label="Receipt photo")
                deg = gr.Radio(["none"] + [k for k in DEGRADATIONS if k != "clean"], value="none",
                               label="Simulate photo degradation")
                thr = gr.Slider(0.05, 0.95, value=args.threshold, step=0.05, label="Review threshold")
                btn = gr.Button("Extract", variant="primary")
            with gr.Column():
                out_img = gr.Image(label="Fields (red = needs review)")
                info = gr.Markdown()
        table = gr.Dataframe(headers=["status", "field", "value", "review score", "OCR conf", "gate g"],
                             label="Extracted fields", wrap=True)
        btn.click(run, [inp, deg, thr], [out_img, table, info])
    app.launch(server_port=args.port)


if __name__ == "__main__":
    main()
