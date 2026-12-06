"""Local image quality features for each word box (input to the reliability gate).

Three numbers per word, computed on a half-resolution grayscale copy of the image:
    sharpness  log(1 + variance of the Laplacian) / 10   (blur lowers it)
    contrast   std of the crop / 128                     (faded print lowers it)
    darkness   1 - mean / 255                            (how much ink is in the box)
"""
from __future__ import annotations

import numpy as np

QUALITY_DIM = 3
DEFAULT_QUALITY = [0.0, 0.0, 0.0]
SCALE = 0.5


def gray_array(image) -> np.ndarray:
    W, H = image.size
    g = image.convert("L").resize((max(1, int(W * SCALE)), max(1, int(H * SCALE))))
    return np.asarray(g, dtype=np.uint8)


def word_quality(gray: np.ndarray, box) -> list[float]:
    h, w = gray.shape
    x0 = int(max(0, min(w - 1, box[0] * SCALE)))
    y0 = int(max(0, min(h - 1, box[1] * SCALE)))
    x1 = int(max(x0 + 1, min(w, np.ceil(box[2] * SCALE))))
    y1 = int(max(y0 + 1, min(h, np.ceil(box[3] * SCALE))))
    crop = gray[y0:y1, x0:x1].astype(np.float32)
    if crop.size < 4:
        return list(DEFAULT_QUALITY)
    if crop.shape[0] >= 3 and crop.shape[1] >= 3:
        lap = (4 * crop[1:-1, 1:-1] - crop[:-2, 1:-1] - crop[2:, 1:-1]
               - crop[1:-1, :-2] - crop[1:-1, 2:])
        sharp = float(np.log1p(lap.var()) / 10.0)
    else:
        sharp = 0.0
    return [min(sharp, 1.5), float(crop.std() / 128.0), float(1.0 - crop.mean() / 255.0)]


def all_word_quality(gray: np.ndarray, boxes) -> list[list[float]]:
    return [word_quality(gray, b) for b in boxes]
