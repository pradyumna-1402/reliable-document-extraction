"""docTR (Mindee) OCR: a strong open-source deep-learning OCR engine
(DBNet-ResNet50 detection + CRNN-VGG16 recognition), used as a stand-in for
production-grade OCR. Same output format as rde.track_b.run_tesseract."""
from __future__ import annotations

import numpy as np

_PRED = None


def run_doctr(image):
    global _PRED
    if _PRED is None:
        from doctr.models import ocr_predictor
        _PRED = ocr_predictor(det_arch="db_resnet50", reco_arch="crnn_vgg16_bn", pretrained=True)
    arr = np.asarray(image.convert("RGB"))
    H, W = arr.shape[:2]
    page = _PRED([arr]).pages[0]
    words, boxes, confs = [], [], []
    for block in page.blocks:
        for line in block.lines:
            for w in line.words:
                (x0, y0), (x1, y1) = w.geometry
                if w.value.strip() and x1 > x0 and y1 > y0:
                    words.append(w.value.strip())
                    boxes.append([x0 * W, y0 * H, x1 * W, y1 * H])
                    confs.append(float(w.confidence))
    return words, boxes, confs
