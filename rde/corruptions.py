"""Track A: controlled OCR errors applied to CORD's words and boxes.

Three error types, each at three severities:
    char   character swaps   "Milk 3.20" -> "Mi1k 3.2O"   (OCR confusions + random edits)
    drop   missing words     "Milk 3.20" -> "3.20"
    shift  shifted boxes / reading order   box jitter + local word-order swaps

`corrupt()` returns a new word list together with `src`, the index of the clean
word each output word came from. The consistency loss uses `src` to pair words
across the clean and corrupted copies.
"""
from __future__ import annotations

import random
import string

from .cord_data import bio_from_entities

ERROR_TYPES = ["char", "drop", "shift"]
SEVERITIES = ["low", "medium", "high"]

CHAR_FRAC = {"low": 0.10, "medium": 0.25, "high": 0.45}          # fraction of words edited
DROP_FRAC = {"low": 0.05, "medium": 0.12, "high": 0.25}          # fraction of words removed
SHIFT = {"low": (0.15, 0.3), "medium": (0.30, 0.6), "high": (0.50, 1.0)}  # (fraction of words, jitter x box height)

# Typical OCR confusions (both directions are added below).
_CONFUSIONS = [
    ("0", "O"), ("0", "o"), ("0", "D"), ("1", "l"), ("1", "I"), ("1", "i"), ("1", "7"),
    ("2", "Z"), ("5", "S"), ("5", "s"), ("6", "G"), ("6", "b"), ("8", "B"), ("8", "3"),
    ("9", "g"), ("9", "q"), ("4", "A"), (",", "."), (".", ","), ("m", "rn"), ("w", "vv"),
    ("c", "e"), ("a", "o"), ("u", "v"), ("n", "h"), ("E", "F"), ("C", "G"), ("T", "I"),
]
CONFUSION_MAP: dict[str, list[str]] = {}
for a, b in _CONFUSIONS:
    CONFUSION_MAP.setdefault(a, []).append(b)
    if len(b) == 1:
        CONFUSION_MAP.setdefault(b, []).append(a)

_ALPHABET = string.ascii_letters + string.digits + ".,:-/"


def corrupt_word(w: str, rng: random.Random) -> str:
    n_edits = 1 if len(w) <= 4 else rng.choice([1, 2])
    chars = list(w)
    for _ in range(n_edits):
        if not chars:
            break
        i = rng.randrange(len(chars))
        r = rng.random()
        if chars[i] in CONFUSION_MAP and r < 0.7:
            chars[i] = rng.choice(CONFUSION_MAP[chars[i]])
        elif r < 0.85:
            chars[i] = rng.choice(_ALPHABET)
        elif r < 0.93 and len(chars) > 1:
            del chars[i]
        else:
            chars.insert(i, rng.choice(_ALPHABET))
    out = "".join(chars)
    if out == w or not out.strip():
        out = w[:-1] + rng.choice([c for c in _ALPHABET if c != w[-1]]) if len(w) > 1 else rng.choice(_ALPHABET.replace(w, ""))
    return out


def corrupt(rec: dict, types: dict[str, str], rng: random.Random, words=None, boxes=None):
    """Apply the error types in `types` ({type: severity}) to a clean receipt.

    Returns dict(words, boxes, src, char_err, tags, cats, ent).
    """
    words = list(rec["words"] if words is None else words)
    boxes = [list(b) for b in (rec["boxes"] if boxes is None else boxes)]
    n = len(words)
    src = list(range(n))
    char_err = [False] * n

    if "drop" in types and n > 1:
        k = max(1, round(DROP_FRAC[types["drop"]] * n))
        k = min(k, n - 1)
        dropped = set(rng.sample(range(n), k))
        src = [i for i in src if i not in dropped]

    out_words = [words[i] for i in src]
    out_boxes = [boxes[i] for i in src]
    out_err = [False] * len(src)

    if "char" in types:
        m = len(src)
        k = max(1, round(CHAR_FRAC[types["char"]] * m))
        for j in rng.sample(range(m), min(k, m)):
            out_words[j] = corrupt_word(out_words[j], rng)
            out_err[j] = True

    if "shift" in types:
        frac, jit = SHIFT[types["shift"]]
        m = len(src)
        W, H = rec["W"], rec["H"]
        for j in rng.sample(range(m), max(1, round(frac * m))):
            b = out_boxes[j]
            h = b[3] - b[1]
            dx, dy = rng.gauss(0, jit * h), rng.gauss(0, jit * h)
            sw = 1.0 + rng.gauss(0, 0.15 * jit)
            cx = (b[0] + b[2]) / 2 + dx
            half = max(1.0, (b[2] - b[0]) / 2 * sw)
            out_boxes[j] = [max(0, cx - half), max(0, b[1] + dy), min(W, cx + half), min(H, b[3] + dy)]
            if out_boxes[j][2] <= out_boxes[j][0] or out_boxes[j][3] <= out_boxes[j][1]:
                out_boxes[j] = b
        # local reading-order errors: swap neighbours
        order = list(range(m))
        for j in range(m - 1):
            if rng.random() < frac / 2:
                order[j], order[j + 1] = order[j + 1], order[j]
        src = [src[o] for o in order]
        out_words = [out_words[o] for o in order]
        out_boxes = [out_boxes[o] for o in order]
        out_err = [out_err[o] for o in order]

    cats = [rec["cats"][i] for i in src]
    ent = [rec["ent"][i] for i in src]
    return dict(words=out_words, boxes=out_boxes, src=src, char_err=out_err,
                cats=cats, ent=ent, tags=bio_from_entities(ent, cats))


def sample_training_corruption(rng: random.Random) -> dict[str, str]:
    """Training mix: one error type per receipt at a random severity.
    Combinations of types are kept for the held-out 'unseen combination' test."""
    return {rng.choice(ERROR_TYPES): rng.choice(SEVERITIES)}
