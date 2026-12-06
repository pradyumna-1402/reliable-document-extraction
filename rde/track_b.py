"""Track B: real OCR errors.

We degrade the receipt photo (blur, rotation, contrast loss, noise, down-sampling,
JPEG compression), run Tesseract on it, and align the OCR words with CORD's
reference words so that every OCR word gets a field label.

Alignment rule (audited in prepare_data.py):
  * reference word boxes go through the same geometric transform as the image;
  * an OCR word is *in scope* if it overlaps a reference line (CORD-v2 does not
    annotate store headers, addresses, etc., so words outside every reference line
    are dropped and counted in the audit);
  * an in-scope OCR word takes the label of the reference word it overlaps most
    (overlap / smaller box area >= 0.4); otherwise it is labelled O.
"""
from __future__ import annotations

import io
import math
import random

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

from .cord_data import bio_from_entities

# name -> blur radius, max |rotation| deg, contrast factor, noise std, downscale, jpeg quality
DEGRADATIONS = {
    "clean":  dict(blur=0.0, rot=0.0, contrast=1.00, noise=0.0, down=1.00, jpeg=95),
    "low":    dict(blur=0.6, rot=1.0, contrast=0.90, noise=3.0, down=1.00, jpeg=70),
    "medium": dict(blur=1.0, rot=2.0, contrast=0.80, noise=6.0, down=0.85, jpeg=45),
    "high":   dict(blur=1.4, rot=3.5, contrast=0.65, noise=10.0, down=0.70, jpeg=30),
}


def degrade(image: Image.Image, level: str, seed: int):
    """Returns the degraded image and the rotation angle (degrees, CCW) applied."""
    p = DEGRADATIONS[level]
    rng = random.Random(seed)
    img = image.convert("RGB")
    angle = 0.0
    if p["rot"] > 0:
        angle = rng.uniform(0.5, 1.0) * p["rot"] * rng.choice([-1, 1])
        img = img.rotate(angle, resample=Image.BICUBIC, expand=False, fillcolor=(255, 255, 255))
    if p["down"] < 1.0:
        W, H = img.size
        img = img.resize((int(W * p["down"]), int(H * p["down"])), Image.BILINEAR).resize((W, H), Image.BILINEAR)
    if p["blur"] > 0:
        img = img.filter(ImageFilter.GaussianBlur(p["blur"]))
    if p["contrast"] < 1.0:
        img = ImageEnhance.Contrast(img).enhance(p["contrast"])
        img = ImageEnhance.Brightness(img).enhance(1.0 + (1.0 - p["contrast"]) * 0.4)
    if p["noise"] > 0:
        arr = np.asarray(img, dtype=np.float32)
        nrng = np.random.default_rng(seed)
        arr = arr + nrng.normal(0, p["noise"], arr.shape)
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=p["jpeg"])
    buf.seek(0)
    return Image.open(buf).convert("RGB"), angle


def rotate_box(box, angle_deg: float, W: int, H: int):
    """Bounding box of `box` after PIL's rotate(angle, expand=False) about the centre."""
    if angle_deg == 0:
        return list(box)
    t = math.radians(angle_deg)
    cx, cy = W / 2.0, H / 2.0
    c, s = math.cos(t), math.sin(t)
    xs, ys = [], []
    for x, y in ((box[0], box[1]), (box[2], box[1]), (box[2], box[3]), (box[0], box[3])):
        dx, dy = x - cx, y - cy
        xs.append(cx + dx * c + dy * s)
        ys.append(cy - dx * s + dy * c)
    return [min(xs), min(ys), max(xs), max(ys)]


def run_tesseract(image: Image.Image, psm: int = 6):
    """Word-level OCR. Returns words, pixel boxes and confidences in [0, 1]."""
    import pytesseract
    d = pytesseract.image_to_data(image, config=f"--oem 1 --psm {psm}",
                                  output_type=pytesseract.Output.DICT)
    words, boxes, confs = [], [], []
    for i, text in enumerate(d["text"]):
        text = (text or "").strip()
        conf = float(d["conf"][i])
        if not text or conf < 0:
            continue
        x, y, w, h = d["left"][i], d["top"][i], d["width"][i], d["height"][i]
        if w <= 0 or h <= 0:
            continue
        words.append(text)
        boxes.append([float(x), float(y), float(x + w), float(y + h)])
        confs.append(max(0.0, min(1.0, conf / 100.0)))
    return words, boxes, confs


def _inter(a, b):
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def _area(a):
    return max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))


def align(ocr_words, ocr_boxes, ref: dict, angle: float, match_thr: float = 0.4):
    """Label OCR words with the reference receipt's fields.

    Returns (keep_idx, cats, ent, src, stats) for the kept (in-scope) OCR words.
    `src` is the matched reference word index or -1.
    """
    W, H = ref["W"], ref["H"]
    rboxes = [rotate_box(b, angle, W, H) for b in ref["boxes"]]
    # reference lines = union box of each entity's words, padded by 30% of height
    lines: dict[int, list[float]] = {}
    for b, e in zip(rboxes, ref["ent"]):
        if e in lines:
            l = lines[e]
            lines[e] = [min(l[0], b[0]), min(l[1], b[1]), max(l[2], b[2]), max(l[3], b[3])]
        else:
            lines[e] = list(b)
    padded = []
    for l in lines.values():
        ph = 0.3 * (l[3] - l[1])
        padded.append([l[0] - ph, l[1] - ph, l[2] + ph, l[3] + ph])

    keep, cats, ent, src = [], [], [], []
    for i, ob in enumerate(ocr_boxes):
        if not any(_inter(ob, l) > 0.3 * _area(ob) for l in padded):
            continue  # outside the annotated region
        best, best_j = 0.0, -1
        for j, rb in enumerate(rboxes):
            ov = _inter(ob, rb) / min(_area(ob), _area(rb))
            if ov > best:
                best, best_j = ov, j
        keep.append(i)
        if best >= match_thr:
            cats.append(ref["cats"][best_j]); ent.append(ref["ent"][best_j]); src.append(best_j)
        else:
            cats.append("O"); ent.append(-1); src.append(-1)

    matched_ref = set(s for s in src if s >= 0)
    exact = sum(1 for k, s in zip(keep, src) if s >= 0 and ocr_words[k] == ref["words"][s])
    stats = dict(n_ocr=len(ocr_words), n_in_scope=len(keep), n_matched=sum(s >= 0 for s in src),
                 n_ref=len(ref["words"]), n_ref_recalled=len(matched_ref), n_exact_text=exact)
    return keep, cats, ent, src, stats


def build_track_b_receipt(ref: dict, level: str, seed: int, psm: int = 6):
    """Degrade, OCR and align one reference receipt. Returns (record, degraded_image, stats)."""
    img, angle = degrade(ref["image"], level, seed)
    words, boxes, confs = run_tesseract(img, psm=psm)
    keep, cats, ent, src, stats = align(words, boxes, ref, angle)
    rec = dict(
        id=f"{ref['id']}_B{level}", split=ref["split"], W=ref["W"], H=ref["H"],
        words=[words[k] for k in keep], boxes=[boxes[k] for k in keep],
        conf=[confs[k] for k in keep], cats=cats, ent=ent, src=src,
        tags=bio_from_entities(ent, cats),
        # OCR word text correct? (only defined for matched words)
        ocr_correct=[(s >= 0 and words[k] == ref["words"][s]) if s >= 0 else None
                     for k, s in zip(keep, src)],
        all_conf=confs, all_words=words,
        angle=angle, level=level, ref_id=ref["id"],
    )
    return rec, img, stats
