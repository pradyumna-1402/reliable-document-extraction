"""Mean Tesseract time per receipt (the OCR part of end-to-end latency).

    python measure_ocr.py   -> results/ocr_latency.json
"""
import json
import time
from pathlib import Path

from PIL import Image

from rde.track_b import run_tesseract

ROOT = Path(__file__).resolve().parent
recs = json.loads((ROOT / "data/trackB/test_clean.json").read_text())["records"][:30]
ts = []
for r in recs:
    img = Image.open(ROOT / r["image_path"]).convert("RGB")
    t = time.perf_counter()
    run_tesseract(img)
    ts.append(time.perf_counter() - t)
(ROOT / "results").mkdir(exist_ok=True)
out = {"tesseract_ms": 1000 * sum(ts[2:]) / len(ts[2:]), "n": len(ts) - 2, "engine": "Tesseract 5.5, --oem 1 --psm 6"}
(ROOT / "results/ocr_latency.json").write_text(json.dumps(out, indent=2))
print(out)
